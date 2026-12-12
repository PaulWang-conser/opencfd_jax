"""滚动输出 plt（V1.0 计划 Step 4）：每个保存步存完 npz 顺手写一张 Tecplot 的 .plt。

锁六件事：
  1. 缺省不写；开了以后文件是输出目录下的 <前缀>-field.plt；
  2. 一块一个 zone，名字是块名；坐标和流场是这一块内区的真值，变量依次是 x、y、z、ρ、u、v、w、T、
     p、Ma，一律 float32；p、Ma 按算例的 gamma、Ama 现算；
  3. 每个保存步替换同一个文件，zone 的时间和辅助数据记着这一步的步号和时间；
  4. 写失败就停算：报运行期错误，这一步的 npz 留着，旧的 plt 原样不动，临时文件不留；清理也失败时
     报的还是真正的原因；两个运行往同一个文件写，临时文件各是各的；
  5. 内置算例开了报配置错误（没有坐标，写不了），命令行只输出一行；
  6. 编码器本身：float32、float64 两种精度写出去读得回来，几个 zone 各是各的（离线转换脚本
     和滚动输出共用这一份）；不改调用方的字典。
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import io, main, runtime_config, tecplot  # noqa: E402
from opencfd_jax.src.cases import physical_params  # noqa: E402
from opencfd_jax.src.errors import RuntimeExecutionError  # noqa: E402
from opencfd_jax.src.mesh import COORD_KEYS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402

PROJECT = REPO.parent
DT = 1e-4
pytestmark = pytest.mark.skipif(not support.SOURCE.exists(), reason="source mesh missing")


def _default_args(preset, **changes):
    """滚动输出是行为测试，不靠 FP64 阈值：走缺省精度策略（step6_support 给的是显式 fp64）。"""
    return support.on_default_plan(support.run_args(preset, **changes))


def _run(tmp_path, steps, **changes):
    """x2 走 ``steps`` 步，每步存盘；``changes`` 加在参数上。返回 (输出目录, 参数)。"""
    out = tmp_path / f"out{steps}"
    out.mkdir()
    args = _default_args("x2", out_dir=str(out), end_time=steps * DT, kstep_save=1, kstep_show=1,
                         **changes)
    main.run(args)
    return out, args


def test_nothing_is_written_unless_switched_on(tmp_path):
    out, args = _run(tmp_path, 2)
    assert not list(out.glob("*.plt"))
    assert sorted(p.name for p in out.iterdir()) == [io.checkpoint_name("x2", 1), io.checkpoint_name("x2", 2)]


def test_each_save_replaces_one_file_with_one_zone_per_block(tmp_path):
    """多块：一块一个 zone，坐标、流场、派生量都是这一块内区的真值；第二个保存步替换第一个写的。"""
    out, args = _run(tmp_path, 2, rolling_plt=True)
    path = out / f"{args.out_prefix}-field.plt"
    assert path.exists() and not list(out.glob("*.tmp"))
    plt = tecplot.read_plt(path)
    assert plt["title"] == f"{args.case} step 2 t={2 * DT:g}"
    assert plt["variables"] == list(tecplot.VARIABLES)
    blocks = support.blocks("x2").blocks
    assert [zone["name"] for zone in plt["zones"]] == [block.name for block in blocks]
    meta, _, fields = io.load_checkpoint(str(out / io.checkpoint_name("x2", 2)))
    assert meta["step"] == 2
    params = physical_params(args)
    for zone, block, field in zip(plt["zones"], blocks, fields):
        ni, nj, nk = block.grid.ni, block.grid.nj, block.grid.nk
        assert (zone["i"], zone["j"], zone["k"]) == (ni, nj, nk)
        assert zone["solution_time"] == pytest.approx(2 * DT)
        assert dict(zone["aux"]) == {"step": "2", "time": "%g" % (2 * DT)}
        assert zone["data"].dtype == np.float32 and zone["formats"] == [1] * len(tecplot.VARIABLES)
        shape, inner = (nk, nj, ni), block.grid.inner()[1:]
        for index, key in enumerate(COORD_KEYS):
            want = np.asarray(block.coords[key])[inner].astype(np.float32)
            assert zone["data"][index].reshape(shape).tobytes() == want.tobytes()
        assert zone["data"][3:8].reshape(5, *shape).tobytes() == field.astype(np.float32).tobytes()
        rho, u, v, w, temp = (np.float64(a) for a in field)
        mach = params.Ama * np.sqrt(u * u + v * v + w * w) / np.sqrt(temp)
        assert zone["data"][8].reshape(shape).tobytes() == (
            rho * temp / (params.gamma * params.Ama ** 2)).astype(np.float32).tobytes()
        assert zone["data"][9].reshape(shape).tobytes() == mach.astype(np.float32).tobytes()


def test_a_single_zone_mesh_writes_one_zone(tmp_path):
    base = vars(support.on_default_plan(support.external_flow_args(support.SOURCE)))
    out = tmp_path / "out"
    out.mkdir()
    args = argparse.Namespace(**{**base, "out_dir": str(out), "end_time": DT,
                                 "kstep_save": 1, "kstep_show": 1, "rolling_plt": True})
    main.run(args)
    [zone] = tecplot.read_plt(out / f"{args.out_prefix}-field.plt")["zones"]
    assert (zone["name"], zone["i"], zone["j"], zone["k"]) == ("blk-1", 100, 40, 40)


def test_a_failed_write_stops_the_run_and_keeps_the_old_file(tmp_path, monkeypatch):
    """替换那一步失败（磁盘满了）：停算，报运行期错误；旧的 plt 原样不动，临时文件不留，
    这一步的 npz 已经写好、留着。"""
    out = tmp_path / "out"
    out.mkdir()
    old = out / "x2-field.plt"
    old.write_bytes(b"the previous picture")
    args = _default_args("x2", out_dir=str(out), end_time=2 * DT, kstep_save=1, kstep_show=1,
                         rolling_plt=True)

    real_replace = os.replace

    def full(src, dst, *_, **__):
        if str(dst).endswith(".plt"):          # 只让 plt 的替换失败：主检查点的原子写也走 os.replace
            raise OSError("No space left on device")
        return real_replace(src, dst)
    monkeypatch.setattr(tecplot.os, "replace", full)
    with pytest.raises(RuntimeExecutionError, match=r"saving plt.*No space left on device") as bad:
        main.run(args)
    assert isinstance(bad.value.__cause__, OSError)
    assert old.read_bytes() == b"the previous picture"
    assert not list(out.glob("*.tmp"))
    assert (out / io.checkpoint_name("x2", 1)).exists()        # 这一步的 npz 已经写好，留着
    assert not (out / io.checkpoint_name("x2", 2)).exists()    # 停在这一步


def test_a_cleanup_failure_does_not_hide_the_original_cause(tmp_path, monkeypatch):
    """替换失败、接着临时文件也删不掉：报的还是替换失败（真正的原因），删不掉的那一个作为附注
    写在同一行里（sol 第 19 轮）。"""
    out = tmp_path / "out"
    out.mkdir()
    args = _default_args("x2", out_dir=str(out), end_time=DT, kstep_save=1, kstep_show=1,
                         rolling_plt=True)

    real_replace, real_remove = os.replace, os.remove

    def replace(src, dst, *_, **__):
        if str(dst).endswith(".plt"):          # 只让 plt 的替换失败：主检查点的原子写也走 os.replace
            raise OSError("No space left on device")
        return real_replace(src, dst)

    def remove(path, *_, **__):
        if ".plt" in str(path):                # 只让 plt 的临时文件删不掉
            raise OSError("cannot remove")
        return real_remove(path)
    monkeypatch.setattr(tecplot.os, "replace", replace)
    monkeypatch.setattr(tecplot.os, "remove", remove)
    with pytest.raises(RuntimeExecutionError) as bad:
        main.run(args)
    assert "No space left on device" in str(bad.value.__cause__)
    assert "could not be removed: cannot remove" in str(bad.value)
    assert len(list(out.glob("*.tmp"))) == 1                 # 删不掉的那一个留在那儿，名字在附注里


def test_two_writes_to_one_target_do_not_share_a_temporary_file(tmp_path, monkeypatch):
    """两个运行往同一个文件写：第一个写到“正要替换”时，第二个已经整个写完。临时文件各是各的，
    最后留下的是第一个写的那张完整的图，没有临时文件留下。"""
    zone = {"name": "a", "i": 2, "j": 2, "k": 2, "solution_time": 0.0, "aux": [],
            "data": np.arange(10 * 8, dtype=np.float64)}
    path = tmp_path / "t.plt"
    real_replace = os.replace
    nested = []

    def reentrant(src, dst):
        if not nested:                       # 第一个写到这里时，第二个从头到尾写完
            nested.append(True)
            tecplot.write_plt("second", list(tecplot.VARIABLES), [zone], dst)
        real_replace(src, dst)
    monkeypatch.setattr(tecplot.os, "replace", reentrant)
    tecplot.write_plt("first", list(tecplot.VARIABLES), [zone], path)
    assert tecplot.read_plt(path)["title"] == "first"
    assert not list(tmp_path.glob("*.tmp"))


def test_a_builtin_case_refuses_the_switch(tmp_path):
    """内置算例没有坐标，写不了：配置阶段就报错，消息带出处；命令行只输出一行。"""
    parser = main.build_parser(explicit_only=True)
    _, explicit = main.resolve_cli(vars(parser.parse_args(["--rolling-plt"])))
    with pytest.raises(runtime_config.ConfigError, match="output.rolling_plt only applies to a CGNS mesh") as info:
        runtime_config.resolve_args(explicit, None, main.build_parser().parse_args([]))
    assert "rolling_plt (CLI --rolling-plt, JSON output.rolling_plt)" in str(info.value)
    done = subprocess.run(
        [sys.executable, "-m", "opencfd_jax.src.main", "--case", "sod", "--dt", "1e-4",
         "--ni", "16", "--nj", "8", "--nk", "4", "--rolling-plt", "--out-dir", str(tmp_path / "out")],
        cwd=PROJECT, capture_output=True, text=True)
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    reported = [line for line in done.stderr.splitlines() if "config error" in line]
    assert len(reported) == 1 and "rolling_plt" in reported[0], done.stderr


@pytest.mark.parametrize("precision, dtype", [("float32", np.float32), ("float64", np.float64)])
def test_the_encoder_round_trips_every_zone(tmp_path, precision, dtype):
    """写出去读得回来：标题、变量、每个 zone 的名字、尺寸、时间、辅助数据和数据本身；
    写完没有临时文件留下。"""
    rng = np.random.default_rng(5)
    zones = []
    for name, (ni, nj, nk) in (("a", (4, 3, 2)), ("b", (5, 2, 3))):
        zones.append({"name": name, "i": ni, "j": nj, "k": nk, "solution_time": 0.25,
                      "aux": [("step", "7")], "data": rng.uniform(-1.0, 2.0, (10, ni * nj * nk))})
    path = tmp_path / "t.plt"
    path.write_bytes(b"stale")
    tecplot.write_plt("title", list(tecplot.VARIABLES), zones, path, precision)
    assert not list(tmp_path.glob("*.tmp"))
    assert zones[0] == {"name": "a", "i": 4, "j": 3, "k": 2, "solution_time": 0.25,      # 不改调用方的字典
                        "aux": [("step", "7")], "data": zones[0]["data"]}
    plt = tecplot.read_plt(path)
    assert plt["title"] == "title" and plt["variables"] == list(tecplot.VARIABLES)
    assert plt["trailing"] == 0 and len(plt["zones"]) == 2
    for zone, want in zip(plt["zones"], zones):
        assert (zone["name"], zone["i"], zone["j"], zone["k"]) == (
            want["name"], want["i"], want["j"], want["k"])
        assert zone["solution_time"] == 0.25 and zone["aux"] == [("step", "7")]
        assert zone["data"].dtype == dtype
        np.testing.assert_array_equal(zone["data"], want["data"].astype(dtype))


def test_the_encoder_writes_non_ascii_strings_as_utf8_bytes(tmp_path):
    """非 ASCII 的标题、zone 名和辅助数据写出去读得回来。字符串按 UTF-8 的字节逐个写成 INT32，
    里面不留提前的 0 结尾：按码点写的话「开」(U+5F00) 的低字节是 0，Tecplot 会把它当成字符串
    提前结束，后面的头段整段错位（报 invalid header in binary datafile）。"""
    zone = {"name": "块-1", "i": 2, "j": 2, "k": 2, "solution_time": 0.0,
            "aux": [("source", "平板 1000 步，开（手写核）")],
            "data": np.arange(10 * 8, dtype=np.float64)}
    path = tmp_path / "t.plt"
    tecplot.write_plt("标题：平板", list(tecplot.VARIABLES), [zone], path)
    plt = tecplot.read_plt(path)
    assert plt["title"] == "标题：平板" and plt["variables"] == list(tecplot.VARIABLES)
    [got] = plt["zones"]
    assert got["name"] == "块-1" and got["aux"] == [("source", "平板 1000 步，开（手写核）")]
    assert plt["trailing"] == 0
