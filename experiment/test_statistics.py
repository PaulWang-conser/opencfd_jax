"""时间平均（V1.0 计划 Step 6）：配置组 statistics、每采一次写的 _FILEm.npz、跟着检查点走的累加状态。

锁十件事：
  1. 配置：istride 和 time_mean 一起给，istride 至少是 1，time_mean 不为负；time.resetmean 只在续算时才有意义；
  2. 没配 statistics 就什么都不写，检查点和以前一样；
  3. 平均场逐位等于采过样的那几步的场的平均；每块一个数组，精度跟着算例；新数据记着样本数、首末样本的时间；
  4. 采样：全局步号能被 istride 整除、且时间过了 time_mean 的那一步；正好到点的不漏；
  5. 存检查点的步写一次 _FILEm.npz，就是那张检查点里的和除以样本数；没采过样本的存盘步不写；
  6. 续算默认接着平均，累加状态在检查点里；
  7. time.resetmean 为 true 时从零重新平均；
  8. 没开统计时写的检查点（没有累加状态）从零开始，启动时提示一句；反过来，检查点里有累加状态而这次没配
     statistics，提示一句；
  9. 内置算例也能平均；和留在显卡上累加，精度跟着算例（FP32 的算例直接用 float32，不转 float64）；写失败就停算；
  10. 续算时核对检查点里的累加状态（2026-12-12 收紧）：数组的块号规范、唯一、从 0 连续，``statistics``
     一节的样本数是正整数、首末时间是有限数，累加和的块数、形状对得上并且全部有限；不合的报配置错误并
     指向 ``time.resetmean``；给了 ``time.resetmean`` 或这次没配 statistics 时不拦。这一节和全套
``_meanN`` 数组必须成对出现，累加和是 float32 或 float64，首末样本的时间落在 0 和检查点自己的时间
之间（sol 第 53 轮）。
"""

import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import advance, io, main, runner, runtime_config, statistics  # noqa: E402
from opencfd_jax.src.errors import RuntimeExecutionError  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402

DT = 1e-4
pytestmark = pytest.mark.skipif(not support.SOURCE.exists(), reason="source mesh missing")


def _statistics(stride=1, start=0.0):
    return {"statistics_stride": stride, "statistics_start": start}


def _args(out, steps, restart=None, kstep_save=1, **changes):
    """x2 走 ``steps`` 步，每 ``kstep_save`` 步存盘；``changes`` 加在参数上。

    时间平均是行为测试，不靠 FP64 阈值：走缺省精度策略（step6_support 给的是显式 fp64）。"""
    return support.on_default_plan(support.run_args(
        "x2", out_dir=str(out), end_time=steps * DT, kstep_save=kstep_save, kstep_show=steps,
        **({"restart": str(restart)} if restart else {}), **changes))


def _mean_of(fields_per_step):
    """几步的场的平均：和程序一样一步一步累加，精度跟着场。"""
    return [_running([np.asarray(step[index]) for step in fields_per_step])
            for index in range(len(fields_per_step[0]))]


def _running(values):
    total = values[0].copy()
    for value in values[1:]:
        total += value
    return total / len(values)


def _filem(out, prefix="x2"):
    return io.load_checkpoint(str(out / f"{prefix}_FILEm.npz"))


def _checkpoint(out, step, prefix="x2"):
    return io.load_checkpoint(str(out / io.checkpoint_name(prefix, step)))


# ---- 配置 ----

def test_the_two_keys_come_together_and_are_checked():
    def bad(raw, text):
        with pytest.raises(runtime_config.ConfigError, match=text):
            parsed = runtime_config.config_from_dict(raw)
            runtime_config.resolve_args({}, parsed, main.build_parser().parse_args([]))

    bad({"statistics": {"istride": 2}}, r"statistics needs istride and time_mean together; missing \['time_mean'\]")
    bad({"statistics": {"time_mean": 0.5}}, r"missing \['istride'\]")
    bad({"statistics": {"istride": 0, "time_mean": 0.0}}, "statistics.istride cannot be less than 1")
    bad({"statistics": {"istride": 1.5, "time_mean": 0.0}}, "statistics.istride needs an integer")
    bad({"statistics": {"istride": 1, "time_mean": -1.0}}, "statistics.time_mean cannot be negative")
    bad({"statistics": {"istride": 1, "time_mean": 0.0}, "time": {"resetmean": "yes"}},
        "time.resetmean needs a boolean")
    bad({"statistics": {"istride": 1, "time_mean": 0.0}, "time": {"resetmean": True}},
        "time.resetmean only applies to a restart: give time.restart")
    with pytest.raises(runtime_config.ConfigError, match="unknown top-level fields: \\['statistic'\\]"):
        runtime_config.config_from_dict({"statistic": {}})


def test_the_group_reads_into_one_value_per_key():
    """JSON 的键落到参数上，参数再变成采样计划；``time.resetmean`` 和 ``restart`` 一起读进来。"""
    parsed = runtime_config.config_from_dict({
        "time": {"dt": 1e-4, "restart": "old.npz", "resetmean": True},
        "statistics": {"istride": 10, "time_mean": 0.5}})
    picked = {key: parsed.values[key] for key in ("statistics_stride", "statistics_start", "resetmean")}
    assert picked == {"statistics_stride": 10, "statistics_start": 0.5, "resetmean": True}
    assert parsed.sources["statistics_start"] == "statistics.time_mean"
    args = runtime_config.resolve_args({}, parsed, main.build_parser().parse_args([]))
    assert statistics.plan_for(args) == statistics.Plan(stride=10, start=0.5) and args.resetmean is True
    plain = runtime_config.resolve_args({}, None, main.build_parser().parse_args([]))
    assert statistics.plan_for(plain) is None                    # 没配就是没有，参数上也没这两个键


# ---- 运行 ----

def test_nothing_is_written_without_the_statistics(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    main.run(_args(out, 2))
    assert not list(out.glob("*_FILEm.npz"))
    assert io.load_mean(str(out / io.checkpoint_name("x2", 2))) is None


def test_the_mean_is_the_average_of_the_sampled_steps(tmp_path):
    """每存一次盘写一次；平均场逐位等于前三步检查点的平均（FP64 的算例，float64）；检查点里带着累加状态。"""
    out = tmp_path / "out"
    out.mkdir()
    main.run(_args(out, 3, **_statistics()))
    meta, listed, fields = _filem(out)
    assert meta == {"step": 3, "samples": 3, "first_t": DT, "last_t": 3 * DT, "istride": 1,
                    "time_mean": 0.0}
    assert [entry["name"] for entry in listed["blocks"]] == [block.name for block in support.blocks("x2").blocks]
    steps = [_checkpoint(out, step)[2] for step in (1, 2, 3)]
    for field, want in zip(fields, _mean_of(steps)):
        assert field.dtype == np.float64 and field.shape == want.shape
        support.same_bits(field, want)
    sums, info = io.load_mean(str(out / io.checkpoint_name("x2", 2)))
    assert info == {"samples": 2, "first_t": DT, "last_t": 2 * DT}
    support.same_bits(sums[0], np.asarray(steps[0][0], np.float64) + np.asarray(steps[1][0], np.float64))


def test_samples_come_every_istride_steps_from_time_mean(tmp_path):
    def sampled(name, stride, start, steps):
        out = tmp_path / name
        out.mkdir()
        main.run(_args(out, steps, **_statistics(stride, start)))
        return out, _filem(out) if (out / "x2_FILEm.npz").exists() else None

    out, (meta, _, fields) = sampled("early", 2, 1.5 * DT, 6)      # 第 2、4、6 步
    assert meta["samples"] == 3 and meta["first_t"] == 2 * DT and meta["last_t"] == 6 * DT
    for got, want in zip(fields, _mean_of([_checkpoint(out, step)[2] for step in (2, 4, 6)])):
        support.same_bits(got, want)
    # 正好到点（浮点里累加的时间不小于它）也不漏：第 2、4、6 步
    assert sampled("exact", 2, 2 * DT, 6)[1][0]["samples"] == 3
    assert sampled("three", 3, 0.0, 7)[1][0]["samples"] == 2       # 第 3、6 步
    assert sampled("late", 1, 8 * DT, 7)[1] is None        # 还没到 time_mean，一个样本都没采，不写文件


def test_the_mean_file_goes_with_each_checkpoint(tmp_path):
    """存检查点的步写一次：就是那张检查点里的和除以样本数；没采过样本的存盘步不写。"""
    out = tmp_path / "out"
    out.mkdir()
    args = _args(out, 4, kstep_save=2, **_statistics(1, 2.5 * DT))     # 每步采样，第 3 步起才过 time_mean
    started = runner.start(runner.prepare(args, runner.select_mesh(args)))
    run = advance.run(started)
    next(run)                                      # 第 1 步：不存盘
    next(run)                                      # 第 2 步：存了检查点，但还没有样本，不写
    assert (out / io.checkpoint_name("x2", 2)).exists() and not (out / "x2_FILEm.npz").exists()
    taken = [[io.primitive_field(cons[block.name], block.grid, started.params)
              for block in started.blocks] for _, _, cons in run]     # 第 3、4 步的两个样本；第 4 步存盘时写
    meta, _, fields = _filem(out)
    assert meta == {"step": 4, "samples": 2, "first_t": 3 * DT, "last_t": 4 * DT, "istride": 1,
                    "time_mean": 2.5 * DT}
    for got, want in zip(fields, _mean_of(taken)):
        support.same_bits(got, want)
    assert io.load_mean(str(out / io.checkpoint_name("x2", 4)))[1] == {
        "samples": 2, "first_t": 3 * DT, "last_t": 4 * DT}


def test_a_restarted_run_goes_on_averaging(tmp_path):
    """续算默认接着平均：累加状态从检查点读回来，前后两段合成一份，和一口气算的在阈值内一致。"""
    whole = tmp_path / "whole"
    whole.mkdir()
    main.run(_args(whole, 4, **_statistics()))
    first = tmp_path / "first"
    first.mkdir()
    main.run(_args(first, 2, **_statistics()))
    again = tmp_path / "again"
    again.mkdir()
    main.run(_args(again, 4, restart=first / io.checkpoint_name("x2", 2), **_statistics()))
    meta, _, fields = _filem(again)
    assert meta["samples"] == 4 and meta["first_t"] == DT and meta["last_t"] == 4 * DT
    for got, want in zip(fields, _filem(whole)[2]):
        support.compare(want, got, "续算的平均")
    for got, want in zip(_filem(whole)[2], _mean_of([_checkpoint(whole, step)[2] for step in (1, 2, 3, 4)])):
        support.same_bits(got, want)


def test_resetmean_starts_the_averages_anew(tmp_path):
    first = tmp_path / "first"
    first.mkdir()
    main.run(_args(first, 2, **_statistics()))
    again = tmp_path / "again"
    again.mkdir()
    main.run(_args(again, 4, restart=first / io.checkpoint_name("x2", 2), resetmean=True,
                   **_statistics()))
    meta, _, fields = _filem(again)
    assert meta["samples"] == 2 and meta["first_t"] == 3 * DT and meta["last_t"] == 4 * DT
    for got, want in zip(fields, _mean_of([_checkpoint(again, step)[2] for step in (3, 4)])):
        support.same_bits(got, want)


def test_a_checkpoint_written_without_statistics_starts_the_averages_anew(tmp_path, capsys):
    """没开统计时写的检查点里没有累加状态（Step 6 以前的检查点也是这样）：从零开始，启动时提示一句。"""
    first = tmp_path / "first"
    first.mkdir()
    main.run(_args(first, 2))
    again = tmp_path / "again"
    again.mkdir()
    main.run(_args(again, 4, restart=first / io.checkpoint_name("x2", 2), **_statistics()))
    meta, _, fields = _filem(again)
    assert meta["samples"] == 2 and meta["first_t"] == 3 * DT
    assert "the restart checkpoint holds no time averages" in capsys.readouterr().out
    for got, want in zip(fields, _mean_of([_checkpoint(again, step)[2] for step in (3, 4)])):
        support.same_bits(got, want)


def test_a_restart_without_statistics_drops_the_averages_and_says_so(tmp_path, capsys):
    """检查点里有累加状态、这次没配 statistics：这次写出的检查点不再带它，启动时提示一句。"""
    first = tmp_path / "first"
    first.mkdir()
    main.run(_args(first, 2, **_statistics()))
    again = tmp_path / "again"
    again.mkdir()
    main.run(_args(again, 4, restart=first / io.checkpoint_name("x2", 2)))
    assert "the restart checkpoint holds time averages but statistics is not configured" \
        in capsys.readouterr().out
    assert not (again / "x2_FILEm.npz").exists()
    assert io.load_mean(str(again / io.checkpoint_name("x2", 3))) is None


def test_the_sums_stay_on_the_device():
    """累加尽可能快（jisen 2026-12-04 定）：和留在显卡上，每采一个样本不出显卡；精度跟着算例。"""
    acc = statistics.update(statistics.Accumulator(), {0: jnp.ones((5, 2, 3, 4))}, 0.0)
    assert isinstance(acc.sums[0], jax.Array) and acc.sums[0].dtype == jnp.float64
    try:
        config.disable_x64()
        acc = statistics.update(statistics.Accumulator(), {0: jnp.ones((5, 2, 3, 4), jnp.float32)}, 0.0)
    finally:
        config.enable_x64()
    assert isinstance(acc.sums[0], jax.Array) and acc.sums[0].dtype == jnp.float32


def test_a_builtin_case_averages_too(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    args = argparse.Namespace(**{
        **vars(main.build_parser().parse_args(
            ["--case", "sod", "--dt", "1e-4", "--ni", "16", "--nj", "8", "--nk", "4",
             "--out-dir", str(out), "--end-time", "2e-4", "--kstep-save", "1"])),
        **_statistics()})
    main.run(args)
    meta, _, [field] = _filem(out, "sod")
    assert meta["samples"] == 2 and field.dtype == np.float64
    support.same_bits(field, _mean_of([_checkpoint(out, step, "sod")[2] for step in (1, 2)])[0])


def test_an_fp32_run_averages_in_fp32(tmp_path):
    """FP32 的算例直接用 float32 累加，不转 float64（jisen 2026-12-04 定）：检查点和平均场都是 float32，
    平均场逐位等于采过样的那几步检查点的 float32 平均。"""
    out = tmp_path / "out"
    out.mkdir()
    try:
        main.run(_args(out, 2, fp32=True, fp64=False, **_statistics()))
    finally:
        config.enable_x64()
    steps = [_checkpoint(out, step)[2] for step in (1, 2)]
    assert all(field.dtype == np.float32 for step in steps for field in step)
    meta, _, fields = _filem(out)
    assert meta["samples"] == 2
    for got, want in zip(fields, _mean_of(steps)):
        assert got.dtype == np.float32
        support.same_bits(got, want)


def test_a_failed_write_stops_the_run(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    real = io.save_checkpoint

    def full(path, *args, **kwargs):            # 只有 _FILEm.npz 写不出去，检查点照常
        if "_FILEm" in str(path):
            raise OSError("No space left on device")
        return real(path, *args, **kwargs)
    monkeypatch.setattr(statistics.io, "save_checkpoint", full)
    with pytest.raises(RuntimeExecutionError, match=r"saving statistics.*No space left on device"):
        main.run(_args(out, 2, **_statistics()))
    assert not list(out.glob("*_FILEm.npz")) and not list(out.glob("*.tmp"))
    assert io.load_mean(str(out / io.checkpoint_name("x2", 1)))[1]["samples"] == 1   # 这一步的累加已经进了检查点


# ---- 续算时核对累加状态（2026-12-12 收紧）----

def _checkpoint_arrays(tmp_path):
    """跑一段正常的 x2（两块，开统计）到第 2 步，把那张检查点拆成零件交回去：(各数组, ``_meta``)。"""
    whole = tmp_path / "whole"
    whole.mkdir()
    main.run(_args(whole, 2, **_statistics()))
    with np.load(whole / io.checkpoint_name("x2", 2), allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    meta = json.loads(arrays.pop("_meta").tobytes().decode("utf-8"))
    return arrays, meta


def _forged(tmp_path, arrays, meta, means=None):
    """按给定的数组和 ``_meta`` 直接写一张检查点（绕过写入口）：``means`` 给出时用它换掉原来的
    ``_mean*`` 数组（键名照给）。"""
    arrays = {key: value for key, value in arrays.items() if not key.startswith("_mean")}
    arrays.update(means or {})
    arrays["_meta"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    path = tmp_path / "forged.npz"
    np.savez(path, **arrays)
    return path


@pytest.mark.parametrize("keys", [["_mean1"], ["_mean0", "_mean2"], ["_mean0", "_mean00"], ["_meanX"]],
                         ids=["只有 _mean1", "缺 _mean1", "重复的块号", "连块号都不是"])
def test_the_time_average_arrays_are_numbered_from_zero_without_gaps(tmp_path, keys):
    """统计数组的块号必须规范、唯一、从 0 连续：只有 ``_mean1``、缺一块、``_mean00``、``_meanX`` 都不能
    悄悄接到别的块上（2026-12-12）。读不了；续算报配置错误，并指向 time.resetmean。"""
    arrays, meta = _checkpoint_arrays(tmp_path)
    path = _forged(tmp_path, arrays, meta, {key: arrays["_mean0"] for key in keys})
    with pytest.raises(io.CheckpointError, match="_mean0, _mean1"):
        io.load_mean(str(path))
    again = tmp_path / "again"
    again.mkdir()
    with pytest.raises(runtime_config.ConfigError, match="time.resetmean"):
        main.run(_args(again, 4, restart=path, **_statistics()))
    assert not (again / "x2_FILEm.npz").exists()


@pytest.mark.parametrize("how, words", [
    ("no-section", "missing or damaged"),
    ("no-samples", "missing or damaged"),
    ("zero-samples", "missing or damaged"),
    ("float-samples", "missing or damaged"),
    ("nan-first", "missing or damaged"),
    ("nan-sum", "non-finite values"),
    ("shape", "has shape"),
    ("three-blocks", r"of 3 block\(s\)"),
], ids=["没有 statistics 一节", "缺样本数", "样本数不是正数", "样本数不是整数", "首末时间不是有限数",
        "累加和里有 NaN", "累加和的形状不对", "累加和的块数不对"])
def test_a_damaged_time_average_state_is_refused(tmp_path, how, words):
    """检查点里的累加状态坏了（``statistics`` 一节缺项或不是有限数、累加和不是有限数、形状或块数对不上）：
    报配置错误，不悄悄接着平均；提示用 time.resetmean 重新开始。"""
    arrays, meta = _checkpoint_arrays(tmp_path)
    means = {"_mean0": arrays["_mean0"], "_mean1": arrays["_mean1"]}
    if how == "no-section":
        meta.pop("statistics")
    elif how == "no-samples":
        meta["statistics"] = {"first_t": DT, "last_t": 2 * DT}
    elif how == "zero-samples":
        meta["statistics"] = dict(meta["statistics"], samples=0)
    elif how == "float-samples":
        meta["statistics"] = dict(meta["statistics"], samples=2.0)
    elif how == "nan-first":
        meta["statistics"] = dict(meta["statistics"], first_t=float("nan"))
    elif how == "nan-sum":
        broken = arrays["_mean0"].copy()
        broken[0, 0, 0, 0] = np.nan
        means["_mean0"] = broken
    elif how == "shape":
        means["_mean1"] = arrays["_mean1"][:, :-1]
    else:
        means["_mean2"] = arrays["_mean0"]
    path = _forged(tmp_path, arrays, meta, means)
    again = tmp_path / "again"
    again.mkdir()
    with pytest.raises(runtime_config.ConfigError, match=words):
        main.run(_args(again, 4, restart=path, **_statistics()))
    assert not (again / "x2_FILEm.npz").exists()


def test_a_statistics_section_without_its_arrays_is_refused(tmp_path):
    """``_meta`` 里记着 ``statistics`` 一节、``_meanN`` 数组却不在：接着平均会把历史悄悄丢掉，
    当坏文件拒（sol 第 53 轮）。没记这一节、也没有数组的才是"没有平均"，照常从零开始。"""
    arrays, meta = _checkpoint_arrays(tmp_path)
    path = _forged(tmp_path, arrays, meta, {})            # means 给空：_mean* 全删
    again = tmp_path / "again"
    again.mkdir()
    with pytest.raises(runtime_config.ConfigError, match="records time averages in _meta"):
        main.run(_args(again, 4, restart=path, **_statistics()))
    assert not (again / "x2_FILEm.npz").exists()


def test_a_statistics_section_that_is_explicitly_null_is_refused(tmp_path):
    """``_meta`` 里显式写 ``"statistics": null``、``_meanN`` 数组也不在：写入口从不写 null，这是损坏记录，
    不悄悄从零开始（sol 第 54 轮）。"""
    arrays, meta = _checkpoint_arrays(tmp_path)
    meta["statistics"] = None
    path = _forged(tmp_path, arrays, meta, {})            # means 给空：_mean* 全删
    again = tmp_path / "again"
    again.mkdir()
    with pytest.raises(runtime_config.ConfigError, match="records time averages in _meta"):
        main.run(_args(again, 4, restart=path, **_statistics()))
    assert not (again / "x2_FILEm.npz").exists()


def test_a_time_average_that_is_not_a_real_float_is_refused(tmp_path):
    """累加和必须是 float32 或 float64：complex128 这样的别的 dtype 读回来只会接着算出错的平均。"""
    arrays, meta = _checkpoint_arrays(tmp_path)
    path = _forged(tmp_path, arrays, meta,
                   {key: arrays[key].astype(np.complex128) for key in ("_mean0", "_mean1")})
    again = tmp_path / "again"
    again.mkdir()
    with pytest.raises(runtime_config.ConfigError, match="time averages cannot be read"):
        main.run(_args(again, 4, restart=path, **_statistics()))
    assert not (again / "x2_FILEm.npz").exists()


@pytest.mark.parametrize("first_t, last_t", [
    (2 * DT, -3 * DT),            # 首末倒挂
    (-DT, DT),                    # 起点是负的
    (DT, 2 * DT + 1e-9),          # 末样本比这张检查点还晚
], ids=["首末倒挂", "起点是负的", "末样本晚于检查点"])
def test_time_averages_outside_the_checkpoint_clock_are_refused(tmp_path, first_t, last_t):
    """首末样本的时间必须落在 0 和检查点自己的时间之间：读错时钟的累加状态不能接着平均（sol 第 53 轮）。"""
    arrays, meta = _checkpoint_arrays(tmp_path)
    meta["statistics"] = dict(meta["statistics"], first_t=first_t, last_t=last_t)
    path = _forged(tmp_path, arrays, meta,
                   {"_mean0": arrays["_mean0"], "_mean1": arrays["_mean1"]})
    again = tmp_path / "again"
    again.mkdir()
    with pytest.raises(runtime_config.ConfigError, match="not within 0 and the checkpoint's time"):
        main.run(_args(again, 4, restart=path, **_statistics()))
    assert not (again / "x2_FILEm.npz").exists()


def test_resetmean_goes_on_with_damaged_time_averages(tmp_path):
    """给了 time.resetmean：明确要求重新开始，旧统计再坏也不拦，从零开始平均。"""
    arrays, meta = _checkpoint_arrays(tmp_path)
    path = _forged(tmp_path, arrays, meta, {"_mean1": arrays["_mean0"]})
    again = tmp_path / "again"
    again.mkdir()
    main.run(_args(again, 4, restart=path, resetmean=True, **_statistics()))
    got, _, fields = _filem(again)
    assert got["samples"] == 2 and got["first_t"] == 3 * DT and got["last_t"] == 4 * DT
    for field, want in zip(fields, _mean_of([_checkpoint(again, step)[2] for step in (3, 4)])):
        support.same_bits(field, want)


def test_a_restart_without_statistics_only_notes_damaged_time_averages(tmp_path, capsys):
    """这次没配 statistics：检查点里的累加状态再坏也只是提示不接着平均，照常续算。"""
    arrays, meta = _checkpoint_arrays(tmp_path)
    path = _forged(tmp_path, arrays, meta, {"_meanX": arrays["_mean0"]})
    again = tmp_path / "again"
    again.mkdir()
    main.run(_args(again, 4, restart=path))
    assert "holds time averages but statistics is not configured" in capsys.readouterr().out
    assert not (again / "x2_FILEm.npz").exists()
