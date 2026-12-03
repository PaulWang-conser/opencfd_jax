"""自由来流和入口剖面（新计划 W2，Covers AE4 到 AE7）。

jisen 2026-11-27 定的写法：自由来流由 ``boundary.aoa``、``boundary.aoss`` 两个角给出，用在
远场面和初场上；入口面（``BCInflow``）用 ``boundary.inflow_profile`` 指的剖面文件。整张网格
有没有入口面，决定剖面文件是必须给还是不能给。

锁五件事：
  1. 两个角同时不为 0：远场面和初场上的速度等于按公式手算的三个数，入口面用的还是剖面
     文件里的值（两个角不控制 inflow 边界）；能跑完一步。
  2. 网格有入口面而不给剖面、没有入口面却给了剖面：都是带出处的配置错误，单块和多块
     都一样。
  3. 单块给剖面：入口那一列的中段等于剖面（两头各一行被壁面和顶面写掉）；换一份剖面，
     结果跟着变；行数不对、入口面不在 i 方向，报错说清楚。
  4. 多块逐块取行：远场和入口混在一块、没有入口面的块、入口横跨两块、两块共用一行，各核
     对手算的行号；多块没有旁记可用时报错。
  5. 参考网格的常数剖面：每一行读进来都是原来的自由来流；两个角都是 0 时，自由来流和原来
     写 ``(1, 1, 0, 0, 1)`` 逐位相同。
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import inflow, init, io, main, mesh_cgns, multiblock, runtime_config  # noqa: E402
from opencfd_jax.src.boundary import LAP  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402
from Grid.assemble_single import write_assembled  # noqa: E402
from Grid.make_cgns_fixture import ZoneSpec, build_fixture, build_multizone  # noqa: E402
from Grid.split_cgns import split_zone  # noqa: E402

SOURCE = support.SOURCE                   # 100×40×40，i- 是入口面
CONST = REPO / "Grid" / "testcgnstest-inlet-const.dat"
JISEN = REPO / "Grid" / "Multi" / "Multiblock.cgns"
needs_mesh = pytest.mark.skipif(not SOURCE.exists(), reason="source mesh missing")
needs_jisen = pytest.mark.skipif(not JISEN.exists(), reason="jisen's multi-block mesh is not present")
ORIGIN = "inflow_profile (CLI --inflow-profile, JSON boundary.inflow_profile)"


def _config(mesh, profile=None, aoa=0.0, aoss=0.0, flux_scale=None, out="out"):
    """external_flow 的一份配置；``profile`` 是入口剖面文件。"""
    boundary = {"aoa": aoa, "aoss": aoss, "wall_temperature": 1.0}
    if profile is not None:
        boundary["inflow_profile"] = str(profile)
    numerics = {"scheme": "WENO7", "viscous": False, "vis_order": "CD8"}
    numerics["flux_scale"] = list(flux_scale if flux_scale is not None else support.scale_of(mesh))
    return {"case": {"name": "external_flow"}, "mesh": {"format": "cgns", "file": str(mesh)},
            "boundary": boundary,
            "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
            "numerics": numerics, "time": {"dt": 1e-4, "end_time": 1e-4},
            "output": {"dir": out, "kstep_show": 1, "kstep_save": 1}}


def _write(tmp_path, cfg, name="case.json"):
    path = tmp_path / name
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def _resolve(path, *argv):
    """按 main.main 的顺序解析：默认值、显式命令行、JSON。"""
    parser = main.build_parser(explicit_only=True)
    _, explicit = main.resolve_cli(vars(parser.parse_args(argv)))
    return runtime_config.resolve_args(explicit, runtime_config.load_config(str(path)),
                                       main.build_parser().parse_args([]))


def _startup(capsys, *argv):
    """走正式入口启动一次应当在启动时失败的运行，返回 stderr 的各行。"""
    with pytest.raises(SystemExit) as excinfo:
        main.main(list(argv))
    assert excinfo.value.code == 2
    return capsys.readouterr().err.splitlines()


def _run(tmp_path, cfg, name):
    out = Path(cfg["output"]["dir"])
    main.main(["--config", str(_write(tmp_path, cfg, name))])
    return io.load_checkpoint(str(next(out.iterdir())))


def _profile(tmp_path, u, name="flow1d-inlet.dat", rows=40):
    """写一份剖面文件：每一行的 u 是 ``u(j)``，其余是 rho=1、v=0、T=1。返回 (路径, u 的数组)。"""
    values = np.array([float(f"{u(j):.6f}") for j in range(rows)])
    path = tmp_path / name
    path.write_text("y rho u v T\n" + "\n".join(
        f"{0.1 * j:.6f} 1.0 {value:.6f} 0.0 1.0" for j, value in enumerate(values)) + "\n",
        encoding="utf-8")
    return path, values


def _conserved(u, cv):
    """rho=1、v=0、T=1 的剖面换成的守恒量 (5, 行数)，手算。"""
    return np.stack([np.ones_like(u), u, 0.0 * u, 0.0 * u, cv + 0.5 * u * u])


def _free_stream(cv):
    """两个角都是 0 的自由来流，手算。"""
    return np.array([1.0, 1.0, 0.0, 0.0, cv + 0.5])


def _state(tmp_path, cfg):
    return support.single_state(_resolve(_write(tmp_path, cfg)))


def _cv(state):
    return state.case["params"].Cv


def _cv_of(built):
    """多块装配结果里的 Cv。"""
    return built.blocks[0].execution.phys.Cv


# ---- 1. 两个角 ----

@needs_mesh
def test_two_angles_set_the_direction_of_the_free_stream(tmp_path):
    state = _state(tmp_path, _config(SOURCE, CONST, aoa=5.0, aoss=3.0))
    aoa, aoss = np.deg2rad([5.0, 3.0])
    u, v, w = np.cos(aoa) * np.cos(aoss), np.sin(aoa), np.cos(aoa) * np.sin(aoss)
    expected = [1.0, u, v, w, _cv(state) + 0.5 * (u * u + v * v + w * w)]
    start = np.asarray(state.cons0)[state.desc.grid.inner()][:, 0, 0, 0]
    for where in (np.asarray(state.execution.farfield), start):
        np.testing.assert_allclose(where, expected, rtol=1e-14)
    # 入口面不跟角转：还是剖面文件里的值（这里每一行都是 u = 1 沿 x）
    inlet = np.asarray(state.execution.inflow)
    np.testing.assert_array_equal(inlet[1], np.ones_like(inlet[1]))
    np.testing.assert_array_equal(inlet[2], np.zeros_like(inlet[2]))
    saved = _run(tmp_path, _config(SOURCE, CONST, aoa=5.0, aoss=3.0, out=str(tmp_path / "out")), "run.json")
    assert np.all(np.isfinite(saved[2][0]))


@needs_mesh
def test_zero_angles_are_the_old_free_stream(tmp_path):
    """两个角都是 0：自由来流和初场与原来写 (1, 1, 0, 0, 1) 逐位相同。"""
    state = _state(tmp_path, _config(SOURCE, CONST))
    old = _free_stream(_cv(state))
    np.testing.assert_array_equal(np.asarray(state.execution.farfield), old)
    inner = state.desc.grid.inner()
    np.testing.assert_array_equal(np.asarray(state.cons0)[inner], np.broadcast_to(
        old[:, None, None, None], np.asarray(state.cons0)[inner].shape))


# ---- 2. 有没有入口面，和给没给剖面，要对得上 ----

@needs_mesh
def test_an_inlet_face_without_a_profile_is_a_config_error(tmp_path, capsys):
    lines = _startup(capsys, "--config", str(_write(tmp_path, _config(SOURCE, out=str(tmp_path / "out")))))
    assert lines == [f"config error: {ORIGIN}: the mesh has an inflow face, a profile file must be given"]


def test_a_profile_without_an_inlet_face_is_a_config_error(tmp_path, capsys):
    """没有入口面的单块网格：i、k 周期，j 两面是壁面。"""
    mesh = tmp_path / "box.cgns"
    build_fixture(mesh, ni=16, nj=16, nk=8)
    cfg = _config(mesh, CONST, out=str(tmp_path / "out"))
    lines = _startup(capsys, "--config", str(_write(tmp_path, cfg)))
    assert lines == [f"config error: {ORIGIN}: the mesh has no inflow face, do not give a profile file (from JSON)"]
    bare = _config(mesh, out=str(tmp_path / "out"))
    lines = _startup(capsys, "--config", str(_write(tmp_path, bare, "bare.json")),
                     "--inflow-profile", str(CONST))
    assert lines == [f"config error: {ORIGIN}: the mesh has no inflow face, do not give a profile file (from CLI)"]


@needs_mesh
def test_multiblock_inlet_without_a_profile_is_a_config_error(tmp_path, capsys):
    x2 = support.mesh_path("x2")                     # 第一块的 i- 面是入口
    cfg = _config(x2, flux_scale=support.FLUX_SCALE, out=str(tmp_path / "out"))
    lines = _startup(capsys, "--config", str(_write(tmp_path, cfg)))
    assert lines == [f"config error: {ORIGIN}: the mesh has an inflow face, a profile file must be given"]


@needs_jisen
def test_jisen_mesh_has_no_inlet_face(tmp_path, capsys):
    cfg = _config(JISEN, CONST, flux_scale=(2401, 14651, 14651), out=str(tmp_path / "out"))
    lines = _startup(capsys, "--config", str(_write(tmp_path, cfg)))
    assert lines == [f"config error: {ORIGIN}: the mesh has no inflow face, do not give a profile file (from JSON)"]


# ---- 3. 单块的剖面 ----

@needs_mesh
def test_the_inlet_column_holds_the_profile(tmp_path):
    profile, u = _profile(tmp_path, lambda j: 0.5 + 0.01 * j)
    state = _state(tmp_path, _config(SOURCE, profile))
    grid = state.desc.grid
    q = np.asarray(state.execution.prepare(state.cons0))
    # 入口那一列：i- 的四层鬼胞和第一个内点。j 向两头各留一行：壁面点和远场点被后写的面写掉
    column = q[:, LAP:LAP + grid.nk, LAP + 1:LAP + grid.nj - 1, LAP:LAP + 1]
    np.testing.assert_array_equal(column[:, :, :, 0], np.broadcast_to(
        _conserved(u, _cv(state))[:, 1:grid.nj - 1][:, None, :], (5, grid.nk, grid.nj - 2)))
    np.testing.assert_array_equal(q[1:4, LAP, LAP, LAP], 0.0)         # 壁面点：无滑移
    np.testing.assert_array_equal(q[:, LAP, LAP + grid.nj - 1, LAP], np.asarray(state.execution.farfield))


@needs_mesh
def test_another_profile_changes_the_result(tmp_path):
    finals = []
    for index, base in enumerate((0.5, 1.0)):
        profile, _ = _profile(tmp_path, lambda j, base=base: base + 0.01 * j, f"p{index}.dat")
        finals.append(_run(tmp_path, _config(SOURCE, profile, out=str(tmp_path / f"out{index}")),
                           f"run{index}.json")[2][0])
    assert not np.array_equal(finals[0], finals[1])


@needs_mesh
def test_a_profile_with_the_wrong_number_of_rows_is_a_config_error(tmp_path, capsys):
    profile, _ = _profile(tmp_path, lambda j: 1.0, rows=30)
    lines = _startup(capsys, "--config", str(_write(tmp_path, _config(SOURCE, profile, out=str(tmp_path / "out")))))
    assert lines == [f"config error: {ORIGIN}: inflow profile {profile} has 30 points, the mesh "
                     "has 40 points along j; the profile must match the grid points one for one "
                     "(the program does not interpolate) (from JSON)"]


@needs_mesh
def test_an_inlet_face_off_the_i_direction_is_a_config_error(tmp_path, capsys):
    """把入口面挪到 j+（原来的远场面挪到 i-）：剖面对不上这样的入口面。"""
    zone = mesh_cgns.read_cgns_zone(SOURCE, validate=False)
    swap = {"BCInflow": "BCFarfield", "BCFarfield": "BCInflow"}
    mesh = tmp_path / "inlet-on-j.cgns"
    build_multizone(mesh, [ZoneSpec(zone.name, dict(zone.coords), tuple(
        (bc.name, swap.get(bc.bc_type, bc.bc_type),
         tuple(tuple(v + 1 for v in end) for end in bc.point_range)) for bc in zone.bcs))])
    lines = _startup(capsys, "--config", str(_write(tmp_path, _config(mesh, CONST, out=str(tmp_path / "out")))))
    assert lines == [f"config error: {ORIGIN}: the mesh has inflow faces on j+; the inflow profile only supports "
                     "inflow faces whose normal is in the i direction (from JSON)"]


# ---- 4. 多块逐块取行 ----

def _split_inlet_mesh(tmp_path):
    """左半在 j=20 切成上下两块、右半整块的验收网格（从源网格切出）：入口面 i- 横跨左边的
    两块。返回 (网格, 拼整块工具的输出；它的多块副本旁边有旁记)。"""
    zone = mesh_cgns.read_cgns_zone(SOURCE, validate=False)
    blocks = [("blk-llo", (0, 51, 0, 21, 0, 40)), ("blk-lhi", (0, 51, 20, 40, 0, 40)),
              ("blk-r", (50, 100, 0, 40, 0, 40))]
    mesh = tmp_path / "split-inlet.cgns"
    build_multizone(mesh, split_zone(zone, blocks))
    return mesh, write_assembled(mesh, tmp_path / "work")


@needs_mesh
def test_multiblock_takes_the_profile_rows_of_each_block(tmp_path):
    mesh, done = _split_inlet_mesh(tmp_path)
    profile, u = _profile(tmp_path, lambda j: 1.0 + 0.01 * j)
    args = _resolve(_write(tmp_path, _config(done.copy, profile, flux_scale=support.FLUX_SCALE)))
    built = multiblock.build_blocks(
        multiblock.build_topology(mesh_cgns.read_cgns_zones(done.copy)), args)
    cv = _cv_of(built)
    want, free = _conserved(u, cv), _free_stream(cv)
    rows = {block.name: None if block.execution.inflow is None
            else np.asarray(block.execution.inflow)[:, 0, :] for block in built.blocks}
    assert list(rows) == ["blk-llo", "blk-lhi", "blk-r"]
    assert rows["blk-r"] is None                               # 没有入口面的块
    np.testing.assert_array_equal(rows["blk-llo"], want[:, 0:21])    # 行 0 到 20
    np.testing.assert_array_equal(rows["blk-lhi"], want[:, 20:40])   # 行 20 到 39，和上一块共用第 20 行
    for block in built.blocks:            # 远场面和各块的初场都是自由来流；blk-lhi 远场和入口都有
        np.testing.assert_array_equal(np.asarray(block.execution.farfield), free)
        np.testing.assert_array_equal(np.asarray(block.cons0)[block.grid.inner()][:, 0, 0, 0], free)


@needs_mesh
def test_multiblock_runs_a_step_with_the_profile(tmp_path):
    _, done = _split_inlet_mesh(tmp_path)
    meta, blocks, fields = _run(tmp_path, _config(done.copy, CONST, flux_scale=support.FLUX_SCALE,
                                                   out=str(tmp_path / "out")), "run.json")
    assert [entry["name"] for entry in blocks["blocks"]] == ["blk-llo", "blk-lhi", "blk-r"]
    assert all(np.all(np.isfinite(field)) for field in fields) and meta["step"] == 1


@needs_mesh
def test_multiblock_without_a_sidecar_cannot_take_the_rows(tmp_path, capsys):
    mesh, _ = _split_inlet_mesh(tmp_path)                 # 原文件旁边没有旁记
    cfg = _config(mesh, CONST, flux_scale=support.FLUX_SCALE, out=str(tmp_path / "out"))
    lines = _startup(capsys, "--config", str(_write(tmp_path, cfg)))
    assert lines == [f"config error: {ORIGIN}: the multi-block mesh has an inflow face but has no "
                     "usable sidecar next to it, so the profile rows of each block cannot be "
                     "determined; generate one with Grid/assemble_single.py (from JSON)"]
    assert not list((tmp_path / "out").iterdir())


# ---- 4b. 旁记错位会被划分校验拒掉 ----

@needs_mesh
def test_a_shifted_sidecar_is_rejected(tmp_path, capsys):
    """把第一块的 j 向窗口平移一行（尺寸仍对得上），剖面配成错位后的行数：照样拒绝，
    不会静默取错剖面的行（sol 第 3 轮复现的情形）。"""
    note = support.sidecar("x2")
    note["blocks"][0]["start"][1] += 1
    note["blocks"][0]["stop"][1] += 1
    mesh = tmp_path / "shifted.cgns"
    shutil.copyfile(support.mesh_path("x2"), mesh)
    mesh.with_suffix(".json").write_text(json.dumps(note), encoding="utf-8")
    profile, _ = _profile(tmp_path, lambda j: 1.0 + 0.01 * j, rows=41)
    cfg = _config(mesh, profile, flux_scale=support.FLUX_SCALE, out=str(tmp_path / "out"))
    lines = _startup(capsys, "--config", str(_write(tmp_path, cfg)))
    assert lines == [f"config error: {ORIGIN}: in the sidecar of the multi-block mesh, 3861 face "
                     "cells of the equivalent whole block belong to no block; the sidecar windows "
                     "do not match the mesh (from JSON)"]


@needs_mesh
def test_a_sidecar_whose_global_size_disagrees_with_the_windows_is_rejected(tmp_path, capsys):
    """旁记的 global_vertices 和各块窗口拼起来的尺寸对不上（sol 第 4 轮）：窗口仍盖住
    100 列，全局尺寸多写一列。以前划分校验和尺寸校验各过各的，检查点记下错的整块
    尺寸、拼出来多一列没赋值；现在装配以前拒绝。"""
    note = support.sidecar("x2")
    note["global_vertices"][0] += 1
    mesh = tmp_path / "off.cgns"
    shutil.copyfile(support.mesh_path("x2"), mesh)
    mesh.with_suffix(".json").write_text(json.dumps(note), encoding="utf-8")
    cfg = _config(mesh, CONST, flux_scale=support.FLUX_SCALE, out=str(tmp_path / "out"))
    lines = _startup(capsys, "--config", str(_write(tmp_path, cfg)))
    assert lines == [f"init error: the sidecar {mesh.with_suffix('.json')} of the multi-block "
                     "mesh contradicts itself: global_vertices=(101, 40, 40), but the block "
                     "windows add up to (100, 40, 40); both must use the same equivalent "
                     "whole-block size"]
    assert not list((tmp_path / "out").iterdir())       # 没写出任何检查点


# ---- 5. 参考网格的常数剖面 ----

@needs_mesh
def test_the_constant_profile_is_the_free_stream(tmp_path):
    state = _state(tmp_path, _config(SOURCE, CONST))
    free = _free_stream(_cv(state))
    np.testing.assert_array_equal(inflow.read_inflow_profile(CONST, 40, _cv(state)),
                                  np.broadcast_to(free[:, None], (5, 40)))
    assert np.asarray(state.execution.inflow).shape == (5, 1, 40)
    np.testing.assert_array_equal(np.asarray(state.execution.inflow)[:, 0, :],
                                  np.broadcast_to(free[:, None], (5, 40)))
