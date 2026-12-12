"""单块路径的回归：两个一步算例交给存盘的内区守恒量，和 ``experiment/single_block_samples.npz`` 相同。

参考有两份，在采样的设备上逐位比（``support.same_bits``），别的设备上按验收的阈值
（``support.compare``）：

- FP64 的（``{算例}_cons_{c}``）：V1.0 计划 Step 1 动代码之前（2026-12-02）在 WSL 的 GPU 上采的；
  测试里显式给 ``precision_plan="fp64"`` 去对。
- 显式 ``state-fp32-compensated`` 的（``{算例}_state_cons_{c}``，2026-12-12 补采）：缺省精度策略
  2026-12-11 换成混合精度以后，jisen 定的验收线是「缺省跑的与显式指定 state-fp32-compensated 跑的
  逐位相同」；这份参考就是显式那一路采的，测试里不写这个键、走缺省路径去对。

以后改推进循环、格式、边界的每一步（Step 3 起）都拿它守"什么都没改的地方逐位不变"。Step 0 的
激波边界层算例是验证基准，太贵，不进回归。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import io, main, runtime_config  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402

SAMPLES = REPO / "experiment" / "single_block_samples.npz"
PLATE_MESH = REPO / "Grid" / "testcgnstest.cgns"
CASES = {"sod": "experiment/cases/sod_1step.json", "plate": "experiment/cases/plate_cgns_step49.json"}
# (写进参数里的 precision_plan, 参考数组名里多出来的那一段)：None 表示不写这个键，走缺省策略
PLANS = [pytest.param(None, "_state", id="default"), pytest.param("fp64", "", id="fp64")]
needs = pytest.mark.skipif(not SAMPLES.exists() or not PLATE_MESH.exists(),
                           reason="reference samples or plate mesh missing")


def _one_step(name, tmp_path, plan):
    """走正式入口跑一步，返回 (交给存盘的内区守恒量 (5, nk, nj, ni), 算出它的设备)。

    ``plan`` 是写进参数里的 ``precision_plan``，``None`` 表示不写（走缺省策略）。
    盯的是 ``io.primitive_array``（推进循环在显卡上备原始量走的那个函数）：它拿到的已经是
    内区的守恒量，不用再切内区。
    """
    cfg = runtime_config.load_config(str(REPO / CASES[name]))
    args = runtime_config.resolve_args({}, cfg, main.build_parser().parse_args([]))
    args.out_dir = str(tmp_path)
    if plan is not None:
        args.precision_plan = plan
    handed, where = [], []
    convert = io.primitive_array

    def recording(cons, phys):
        handed.append(np.asarray(cons).copy())
        where.append(support.computed_on(cons))
        return convert(cons, phys)

    io.primitive_array = recording
    try:
        main.run(args)
    finally:
        io.primitive_array = convert
    assert len(handed) == 1
    return handed[0], where[0]


def _reference(name, tag):
    """参考：((5, n) 的抽样, 抽样间隔, 采样的设备, 内区的形状)。"""
    with np.load(SAMPLES) as data:
        meta = json.loads(str(data["_meta"]))
        cases = meta["state_cases"] if tag else meta["cases"]
        return (np.stack([data[f"{name}{tag}_cons_{c}"] for c in range(5)]), meta["stride"][name],
                [list(w) for w in cases[name]["computed_on"]], cases[name]["shape"])


def _assert_matches(name, got, on, tag):
    want, stride, sampled_on, shape = _reference(name, tag)
    assert list(got.shape[1:]) == shape, (got.shape, shape)
    picked = got.reshape(5, -1)[:, ::stride]
    label = f"{name}: one step, interior conservative variables"
    if [list(w) for w in on] == sampled_on:
        support.same_bits(picked, want, label)
    else:
        support.compare(want, picked, label)


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("plan, tag", PLANS)
@needs
def test_one_step_matches_the_samples(name, plan, tag, tmp_path):
    _assert_matches(name, *_one_step(name, tmp_path, plan), tag)


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("plan, tag", PLANS)
@needs
def test_the_comparison_notices_damage(name, plan, tag, tmp_path):
    """比较有判别力。采样的设备上，守恒量里翻转一个最低位，比较必须失败：换成原始变量以后一个位
    都不变，直接比才看得出来。别的设备上和存下来的数据本来就不逐位相同，改坏一个远大于阈值的量。"""
    got, on = _one_step(name, tmp_path, plan)
    if [list(w) for w in on] == _reference(name, tag)[2]:
        bits = np.uint32 if got.dtype == np.float32 else np.uint64      # 缺省策略下状态是 FP32
        got[4].view(bits)[0, 0, 0] ^= bits(1)
    else:
        got[0, 0, 0, 0] *= 1.0 + 1e-6
    with pytest.raises(AssertionError):
        _assert_matches(name, got, on, tag)
