"""切片保存（V1.0 计划 Step 5）：配置组 ``collection`` 和每片的 npz。

锁九件事：
  1. 没配 collection 就什么都不写；
  2. 配置本身的校验：四个键一起给，slices 的项数等于 N_coll，每项恰好七个整数，块号不小于 0、
     下标不小于 1，time_coll 不为负；
  3. 每种切片一个文件，<前缀>-slice-<种类号>-<八位步号>.npz；片里是内区的原始变量，逐位等于同一
     步检查点那一块的窗口（存检查点的步用现成的整块换算，别的步只换算窗口）；新数据记着步号、时间、
     块、区间；
  4. 时间：按每一步实际到达的时间判，越过 time_coll、time_coll + stridecoll·dt、… 的那一步取片；
     末步截短不会提前取片，从截短的检查点续算不错位，正好到点的不漏；
  5. 续算接着取，和一口气算出来的文件一样；
  6. 块号和区间对着这次的块核：块号超出、区间落到内区以外，启动时报带出处的配置错误；
  7. 内置算例也能取；
  8. 写失败就停算，报错里带着是哪个文件；写到一半失败不留正式名字的坏文件，也不留临时文件。
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import io, main, runtime_config, slices  # noqa: E402
from opencfd_jax.src.errors import RuntimeExecutionError  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402

DT = 1e-4
pytestmark = pytest.mark.skipif(not support.SOURCE.exists(), reason="source mesh missing")
TWO = ({"iblk": 0, "ib": 1, "ie": 10, "jb": 5, "je": 15, "kb": 1, "ke": 4},      # 左块上的一个小窗口
       {"iblk": 1, "ib": 20, "ie": 50, "jb": 1, "je": 40, "kb": 1, "ke": 40})    # 右块上的半个


def _collection(n=2, time=0.0, stride=1, listed=None):
    return {"collection_n": n, "collection_time": time, "collection_stride": stride,
            "collection_slices": TWO if listed is None else listed}


def _default_args(preset, **changes):
    """切片保存是行为测试，不靠 FP64 阈值：走缺省精度策略（step6_support 给的是显式 fp64）。"""
    return support.on_default_plan(support.run_args(preset, **changes))


def _run(tmp_path, steps, name, **changes):
    """x2 走 ``steps`` 步，最后一个保存步存盘；``changes`` 加在参数上。返回 (输出目录, 参数)。"""
    out = tmp_path / name
    out.mkdir(parents=True)
    args = _default_args("x2", out_dir=str(out), end_time=steps * DT, kstep_save=steps,
                         kstep_show=steps, **changes)
    main.run(args)
    return out, args


def _slices_written(out):
    return sorted(path.name for path in out.glob("*-slice-*.npz"))


def _read(path):
    with np.load(path, allow_pickle=False) as z:
        return z["slice"], json.loads(z["_meta"].tobytes().decode("utf-8"))


# ---- 配置本身 ----

def test_the_four_keys_come_together():
    for drop in ("N_coll", "time_coll", "stridecoll", "slices"):
        collection = {"N_coll": 2, "time_coll": 0.0, "stridecoll": 1,
                      "slices": [{**TWO[0]}, {**TWO[1]}]}
        collection.pop(drop)
        with pytest.raises(runtime_config.ConfigError,
                           match="collection needs N_coll, time_coll, stridecoll and slices together; "
                                  f"missing \\['{drop}'\\]"):
            runtime_config.config_from_dict({"collection": collection})


def test_each_entry_and_the_count_are_checked():
    def bad(collection, text):
        with pytest.raises(runtime_config.ConfigError, match=text):
            runtime_config.config_from_dict({"collection": collection})

    bad({"N_coll": 2, "time_coll": 0.0, "stridecoll": 1, "slices": [TWO[0]]},
        r"collection.slices has 1 slice\(s\) but N_coll is 2 \(from JSON\)")
    bad({"N_coll": 1, "time_coll": -1.0, "stridecoll": 1, "slices": [TWO[0]]},
        "collection.time_coll cannot be negative")
    bad({"N_coll": 1, "time_coll": 0.0, "stridecoll": 0, "slices": [TWO[0]]},
        "collection.stridecoll cannot be less than 1")
    bad({"N_coll": 1, "time_coll": 0.0, "stridecoll": 1, "slices": "iblk 0"},
        "collection.slices needs a list")
    bad({"N_coll": 1, "time_coll": 0.0, "stridecoll": 1, "slices": [{**TWO[0], "extra": 1}]},
        r"collection.slices\[0\] needs exactly iblk, ib, ie, jb, je, kb, ke; missing \[\], unknown \['extra'\]")
    bad({"N_coll": 1, "time_coll": 0.0, "stridecoll": 1, "slices": [{k: v for k, v in TWO[0].items() if k != "ke"}]},
        r"missing \['ke'\], unknown \[\]")
    bad({"N_coll": 1, "time_coll": 0.0, "stridecoll": 1, "slices": [{**TWO[0], "iblk": -1}]},
        r"collection.slices\[0\].iblk cannot be less than 0, got -1")
    bad({"N_coll": 1, "time_coll": 0.0, "stridecoll": 1, "slices": [{**TWO[0], "ib": 0}]},
        r"collection.slices\[0\].ib cannot be less than 1, got 0")
    bad({"N_coll": 1, "time_coll": 0.0, "stridecoll": 1, "slices": [{**TWO[0], "jb": 2.5}]},
        r"collection.slices\[0\].jb needs an integer, got float")
    with pytest.raises(runtime_config.ConfigError, match="unknown top-level fields: \\['colection'\\]"):
        runtime_config.config_from_dict({"colection": {}})


def test_the_group_reads_into_one_value_per_key():
    parsed = runtime_config.config_from_dict({"collection": {
        "N_coll": 2, "time_coll": 0.5, "stridecoll": 10, "slices": [{**TWO[0]}, {**TWO[1]}]}})
    picked = {key: parsed.values[key] for key in (
        "collection_n", "collection_time", "collection_stride", "collection_slices")}
    assert picked == {"collection_n": 2, "collection_time": 0.5, "collection_stride": 10,
                      "collection_slices": TWO}
    assert parsed.sources["collection_slices"] == "collection.slices"


# ---- 运行 ----

def test_nothing_is_written_without_the_collection(tmp_path):
    out, _ = _run(tmp_path, 2, "plain")
    assert not _slices_written(out)


def test_each_kind_is_one_file_holding_its_interior_window(tmp_path):
    out, args = _run(tmp_path, 2, "two", **_collection())
    assert _slices_written(out) == [
        "x2-slice-0-00000001.npz", "x2-slice-0-00000002.npz",
        "x2-slice-1-00000001.npz", "x2-slice-1-00000002.npz"]
    _, _, fields = io.load_checkpoint(str(out / io.checkpoint_name("x2", 2)))
    for kind, window in enumerate(TWO):
        piece, meta = _read(out / f"x2-slice-{kind}-00000002.npz")
        ib, ie, jb, je, kb, ke = (window[key] for key in ("ib", "ie", "jb", "je", "kb", "ke"))
        assert piece.shape == (5, ke - kb + 1, je - jb + 1, ie - ib + 1)
        support.same_bits(piece, fields[window["iblk"]][:, kb - 1:ke, jb - 1:je, ib - 1:ie])
        assert meta == {"step": 2, "t": 2 * DT, "dt": DT, "kind": kind, "iblk": window["iblk"],
                        "block": support.blocks("x2").blocks[window["iblk"]].name,
                        **{key: window[key] for key in ("ib", "ie", "jb", "je", "kb", "ke")}}


def test_slices_start_at_time_coll_and_come_every_stridecoll_steps(tmp_path):
    out, _ = _run(tmp_path, 6, "strided", **_collection(n=1, listed=(TWO[0],), time=1.5 * DT, stride=2))
    assert _slices_written(out) == [f"x2-slice-0-{step:08d}.npz" for step in (2, 4, 6)]


def test_time_coll_that_is_a_whole_number_of_steps_is_not_rounded_up(tmp_path):
    """0.0007/0.0001 在浮点里是 7.000000000000001，第一片要在第 7 步，不是第 8 步。"""
    out, _ = _run(tmp_path, 7, "exact", **_collection(n=1, listed=(TWO[0],), time=7 * DT, stride=100))
    assert _slices_written(out) == ["x2-slice-0-00000007.npz"]


def test_a_restarted_run_goes_on_taking_slices(tmp_path):
    whole, _ = _run(tmp_path / "a", 6, "whole", **_collection(n=1, listed=(TWO[0],), time=1.5 * DT, stride=2))
    settings = _collection(n=1, listed=(TWO[0],), time=1.5 * DT, stride=2)
    first, _ = _run(tmp_path / "b", 3, "first", **settings)
    out = tmp_path / "b" / "again"
    out.mkdir()
    args = _default_args("x2", out_dir=str(out), end_time=6 * DT, kstep_save=3, kstep_show=3,
                         restart=str(first / io.checkpoint_name("x2", 3)), **settings)
    main.run(args)
    assert _slices_written(first) == ["x2-slice-0-00000002.npz"]
    assert _slices_written(out) == ["x2-slice-0-00000004.npz", "x2-slice-0-00000006.npz"]
    # 第 2 步那片在续算以前取的，和一口气算的逐位相同；续算以后的差在舍入量级（检查点读回时原始量
    # 和守恒量来回换算了一次），按验收的阈值比
    support.same_bits(_read(whole / "x2-slice-0-00000002.npz")[0],
                      _read(first / "x2-slice-0-00000002.npz")[0])
    for name in ("x2-slice-0-00000004.npz", "x2-slice-0-00000006.npz"):
        support.compare(_read(whole / name)[0], _read(out / name)[0], f"续算的 {name}")


def test_the_block_number_and_ranges_are_checked_against_the_blocks(tmp_path):
    far = {"iblk": 2, "ib": 1, "ie": 10, "jb": 1, "je": 4, "kb": 1, "ke": 4}
    with pytest.raises(runtime_config.ConfigError, match=r"collection.slices\[0\].iblk = 2 but this run has "
                                                         r"only 2 block\(s\), numbered from 0"):
        _run(tmp_path, 1, "block", **_collection(n=1, listed=(far,)))
    for number, (window, text) in enumerate((
            ({**far, "iblk": 0, "ie": 60}, "the i range 1..60 must lie within the interior 1..51"),
            ({**far, "iblk": 1, "ie": 50, "je": 41}, "the j range 1..41 must lie within the interior 1..40"),
            ({**far, "iblk": 0, "ie": 10, "je": 4, "kb": 9}, "the k range 9..4 must lie within the interior 1..40"))):
        with pytest.raises(runtime_config.ConfigError, match=text) as info:
            _run(tmp_path, 1, f"range{number}", **_collection(n=1, listed=(window,)))
        assert "collection_slices (JSON collection.slices): collection.slices[0]" in str(info.value)


def test_a_builtin_case_takes_slices_too(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    window = {"iblk": 0, "ib": 1, "ie": 8, "jb": 1, "je": 4, "kb": 1, "ke": 4}
    args = argparse.Namespace(**{
        **vars(main.build_parser().parse_args(
            ["--case", "sod", "--dt", "1e-4", "--ni", "16", "--nj", "8", "--nk", "4",
             "--out-dir", str(out), "--end-time", "1e-4"])),
        **_collection(n=1, listed=(window,))})
    main.run(args)
    piece, meta = _read(out / "sod-slice-0-00000001.npz")
    assert piece.shape == (5, 4, 4, 8) and meta["block"] == "b0" and meta["iblk"] == 0
    _, _, [field] = io.load_checkpoint(str(out / io.checkpoint_name("sod", 1)))
    support.same_bits(piece, field[:, 0:4, 0:4, 0:8])


def test_a_failed_write_stops_the_run(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    real = io.save_npz

    def full(path, *args, **kwargs):            # 只有切片文件写不出去，检查点照常
        if "-slice-" in str(path):
            raise OSError("No space left on device")
        return real(path, *args, **kwargs)
    monkeypatch.setattr(slices.io, "save_npz", full)
    args = _default_args("x2", out_dir=str(out), end_time=2 * DT, kstep_save=1, kstep_show=1,
                         **_collection(n=1, listed=(TWO[0],)))
    with pytest.raises(RuntimeExecutionError, match=r"saving slices.*No space left on device") as bad:
        main.run(args)
    assert f"while writing slice 0 of block 0: {out}{os.sep}x2-slice-0-00000001.npz" in str(bad.value)
    assert not _slices_written(out)
    assert (out / io.checkpoint_name("x2", 1)).exists()        # 这一步的 npz 已经写好，留着


def test_a_write_that_fails_halfway_leaves_no_file_under_the_final_name(tmp_path, monkeypatch):
    """写出 4 个字节磁盘就满了：正式名字的文件不留，临时文件也不留（先写临时文件、写完才替换）。"""
    out = tmp_path / "out"
    out.mkdir()

    real = np.savez

    def half(target, *args, **kwargs):          # 切片文件是写进文件句柄的：写出 4 个字节就满
        # 只让切片文件失败（它的数组名是 slice）：主检查点现在也是原子写（写进文件句柄）
        if not hasattr(target, "write") or "slice" not in kwargs:
            return real(target, *args, **kwargs)
        target.write(b"PK\x03\x04")
        raise OSError("No space left on device")
    monkeypatch.setattr(slices.np, "savez", half)
    args = _default_args("x2", out_dir=str(out), end_time=DT, kstep_save=1, kstep_show=1,
                         **_collection(n=1, listed=(TWO[0],)))
    with pytest.raises(RuntimeExecutionError, match="No space left on device"):
        main.run(args)
    assert not _slices_written(out) and not list(out.glob("*.tmp"))
    assert (out / io.checkpoint_name("x2", 1)).exists()


# ---- 时间：按这一步实际到达的时间判 ----

def test_a_shortened_last_step_does_not_take_a_slice_before_time_coll(tmp_path):
    """sol 第 20 轮的例子：算到 1.5e-4，第 2 步只到 1.5e-4，没到 time_coll = 1.75e-4，不取片。"""
    out = tmp_path / "out"
    out.mkdir()
    args = _default_args("x2", out_dir=str(out), end_time=1.5 * DT, kstep_save=1, kstep_show=1,
                         **_collection(n=1, listed=(TWO[0],), time=1.75 * DT))
    main.run(args)
    assert not _slices_written(out)
    assert (out / io.checkpoint_name("x2", 2)).exists()


def test_a_restarted_run_keeps_the_rhythm_after_a_shortened_step(tmp_path):
    """从截短的那张检查点以同样的步长续算：按实际到达的时间判，第一片在第 7 步、第二片在第 9 步；
    按步号算是第 6、8 步，都早了半拍（sol 第 20 轮）。"""
    out = tmp_path / "out"
    out.mkdir()
    main.run(_default_args("x2", out_dir=str(out), end_time=1.5 * DT, kstep_save=1, kstep_show=1))
    again = tmp_path / "again"
    again.mkdir()
    main.run(_default_args(
        "x2", out_dir=str(again), end_time=9.5 * DT, kstep_save=100, kstep_show=100,
        restart=str(out / io.checkpoint_name("x2", 2)),
        **_collection(n=1, listed=(TWO[0],), time=5.65 * DT, stride=2)))
    assert _slices_written(again) == ["x2-slice-0-00000007.npz", "x2-slice-0-00000009.npz"]
    assert _read(again / "x2-slice-0-00000007.npz")[1]["t"] == pytest.approx(6.5 * DT)


def test_a_time_that_is_reached_exactly_is_not_missed():
    """0.3 + 0.3 + 0.3 在浮点里是 0.8999999999999999，比 0.9 小：第 3 步正好到点，要取片。"""
    plan = slices.Plan(start=0.9, stride=1, dt=0.3, windows=())
    assert not slices.due(plan, 0.3 + 0.3, 0.3)
    assert slices.due(plan, 0.3 + 0.3 + 0.3, 0.3 + 0.3)
    assert not slices.due(plan, 0.9 - 1e-6, 0.6)               # 真没到点的还是不取
    assert not slices.due(slices.Plan(start=1e300, stride=1, dt=0.3, windows=()), 1.0, 0.3)
