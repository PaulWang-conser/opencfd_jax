"""单块路径的回归：两个一步算例交给存盘的内区守恒量，和 ``experiment/single_block_samples.npz`` 相同。

参考是 V1.0 计划 Step 1 动代码之前（2026-12-02）在 WSL 的 GPU 上采的：内置网格的 Sod（无粘、有激波）
和单 zone CGNS 的平板（黏性 CD8、带边条），各走正式入口一步，内区守恒量抽样存下。在采样的设备上
逐位比（``support.same_bits``），别的设备上按验收的阈值（``support.compare``）。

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
needs = pytest.mark.skipif(not SAMPLES.exists() or not PLATE_MESH.exists(),
                           reason="reference samples or plate mesh missing")


def _one_step(name, tmp_path):
    """走正式入口跑一步，返回 (交给存盘的内区守恒量 (5, nk, nj, ni), 算出它的设备)。

    盯的是 ``io.primitive_array``（推进循环在显卡上备原始量走的那个函数）：它拿到的已经是
    内区的守恒量，不用再切内区。
    """
    cfg = runtime_config.load_config(str(REPO / CASES[name]))
    args = runtime_config.resolve_args({}, cfg, main.build_parser().parse_args([]))
    args.out_dir = str(tmp_path)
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


def _reference(name):
    """参考：((5, n) 的抽样, 抽样间隔, 采样的设备, 内区的形状)。"""
    with np.load(SAMPLES) as data:
        meta = json.loads(str(data["_meta"]))
        return (np.stack([data[f"{name}_cons_{c}"] for c in range(5)]), meta["stride"][name],
                [list(w) for w in meta["cases"][name]["computed_on"]], meta["cases"][name]["shape"])


def _assert_matches(name, got, on):
    want, stride, sampled_on, shape = _reference(name)
    assert list(got.shape[1:]) == shape, (got.shape, shape)
    picked = got.reshape(5, -1)[:, ::stride]
    label = f"{name}: one step, interior conservative variables"
    if [list(w) for w in on] == sampled_on:
        support.same_bits(picked, want, label)
    else:
        support.compare(want, picked, label)


@pytest.mark.parametrize("name", sorted(CASES))
@needs
def test_one_step_matches_the_samples(name, tmp_path):
    _assert_matches(name, *_one_step(name, tmp_path))


@pytest.mark.parametrize("name", sorted(CASES))
@needs
def test_the_comparison_notices_damage(name, tmp_path):
    """比较有判别力。采样的设备上，守恒量里翻转一个最低位，比较必须失败：换成原始变量以后一个位
    都不变，直接比才看得出来。别的设备上和存下来的数据本来就不逐位相同，改坏一个远大于阈值的量。"""
    got, on = _one_step(name, tmp_path)
    if [list(w) for w in on] == _reference(name)[2]:
        got[4].view(np.uint64)[0, 0, 0] ^= np.uint64(1)
    else:
        got[0, 0, 0, 0] *= 1.0 + 1e-6
    with pytest.raises(AssertionError):
        _assert_matches(name, got, on)
