"""启动时报告的对流 CFL 数（新计划 W5，Covers AE9）。

jisen 2026-11-27 定的：开始运行时报告一下现在的 CFL 数，只报告，不改步长。三个网格方向各
一个，再报其中最大的一个；标明是对流 CFL。

锁四件事：
  1. 直方体网格上，三个方向报告的数等于手算的 dt·(|u|+c)/Δx。
  2. 斜网格（x 随 j 平移，沿 y 剪切）上，等于按度量手算的数：i 向的面是斜的，面积跟着变。
  3. 续算时用的是检查点里的状态，不是初场。
  4. 多块每个方向先跨块取最大：x2 的两个块报告的数，和它的整块相同。

自由来流是 (ρ, u, v, w, T) = (1, 1, 0, 0, 1)，Ama = 0.1，声速 c = 10。
"""

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import init, io, main, runtime_config  # noqa: E402
from opencfd_jax.src.cases import cons_from_state  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402
from Grid.make_cgns_fixture import ZoneSpec, build_multizone  # noqa: E402

needs_mesh = pytest.mark.skipif(not support.SOURCE.exists(), reason="source mesh missing")
NI, NJ, NK = 12, 10, 9
C = 10.0                      # Ama = 0.1、T = 1 时的声速
LINE = re.compile(r"cfl_convective: i=(\S+) j=(\S+) k=(\S+) max=(\S+)")


def _box(path, steps, shear=0.0):
    """一个均匀的长方体网格，可以沿 y 剪切：x = i·dx + j·shear，y = j·dy，z = k·dz。
    六个面都是远场。"""
    dx, dy, dz = steps
    k, j, i = np.meshgrid(*(np.arange(n) for n in (NK, NJ, NI)), indexing="ij")
    faces = []
    for axis in range(3):
        for side, edge in ((0, 1), (1, (NI, NJ, NK)[axis])):
            lo, hi = [1, 1, 1], [NI, NJ, NK]
            lo[axis] = hi[axis] = edge
            faces.append(("ijk"[axis] + ("-" if side == 0 else "+"), "BCFarfield", (tuple(lo), tuple(hi))))
    build_multizone(path, [ZoneSpec(
        "Zone 1", {"Axx": i * dx + j * shear, "Ayy": j * dy, "Azz": k * dz}, tuple(faces))])
    return path


def _config(mesh, dt, out, **changes):
    """external_flow 的一份配置：无粘、WENO7、走一步、每步存盘。``changes`` 按点路径改。"""
    cfg = {"case": {"name": "external_flow"},
           "mesh": {"format": "cgns", "file": str(mesh)},
           "boundary": {"aoa": 0.0, "aoss": 0.0, "wall_temperature": 1.0},
           "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
           "numerics": {"scheme": "WENO7", "viscous": False, "vis_order": "CD8",
                        "flux_scale": list(support.scale_of(mesh))},
           "time": {"dt": dt, "end_time": dt},
           "output": {"dir": str(out), "kstep_show": 1, "kstep_save": 1}}
    for dotted, value in changes.items():
        section, key = dotted.split(".")
        cfg[section][key] = value
    path = out.parent / f"{out.name}.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    out.mkdir()
    parser = main.build_parser(explicit_only=True)
    _, explicit = main.resolve_cli(vars(parser.parse_args([])))
    return runtime_config.resolve_args(explicit, runtime_config.load_config(str(path)),
                                       main.build_parser().parse_args([])), path


def _reported(text):
    """启动信息里报告对流 CFL 数的那一行，拆成 (i, j, k, 最大)。"""
    [line] = [line for line in text.splitlines() if line.startswith("cfl_convective:")]
    found = LINE.fullmatch(line)
    assert found, line
    return tuple(float(value) if value != "-" else math.nan for value in found.groups())


def _run(tmp_path, capsys, mesh, dt, name, **changes):
    """走正式入口跑一步，返回报告的 (i, j, k, 最大)。"""
    _, path = _config(mesh, dt, tmp_path / name, **changes)
    main.main(["--config", str(path)])
    return _reported(capsys.readouterr().out)


# ---- 1. 直方体网格 ----

def test_a_cartesian_box_reports_dt_times_u_plus_c_over_dx(tmp_path, capsys):
    dx, dy, dz, dt = 0.4, 0.05, 0.25, 1e-3
    mesh = _box(tmp_path / "box.cgns", (dx, dy, dz))
    assert _run(tmp_path, capsys, mesh, dt, "box") == pytest.approx(
        (dt * (1 + C) / dx, dt * C / dy, dt * C / dz, dt * C / dy), rel=1e-5)


# ---- 2. 斜网格 ----

def test_a_sheared_mesh_is_reported_with_the_metrics(tmp_path, capsys):
    """x = i·dx + j·shear 时，i 向的余子式向量是 (dy·dz, −shear·dz, 0)：面积是 dz·√(dy²+shear²)，
    法向速度是 u·dy·dz，Ajac 是 1/(dx·dy·dz)。j、k 两个方向的面不斜，照直角网格的算法。"""
    dx, dy, dz, shear, dt = 0.1, 0.05, 0.2, 0.05, 1e-4
    mesh = _box(tmp_path / "shear.cgns", (dx, dy, dz), shear=shear)
    along_i = dt * (dy * dz + C * dz * math.hypot(dy, shear)) / (dx * dy * dz)
    assert _run(tmp_path, capsys, mesh, dt, "shear") == pytest.approx(
        (along_i, dt * C / dy, dt * C / dz, dt * C / dy), rel=1e-5)
    assert along_i > dt * (1 + C) / dx                 # 面斜了，比直角网格的大


# ---- 3. 续算 ----

def test_a_restart_reports_the_cfl_of_the_checkpoint_state(tmp_path, capsys):
    """检查点里的内区是 u = 2 的均匀状态：i 向按 u = 2 算，最大的那一个也跟着变。"""
    dx, dy, dz, dt = 0.1, 0.2, 0.25, 1e-3
    mesh = _box(tmp_path / "box.cgns", (dx, dy, dz))
    args, _ = _config(mesh, dt, tmp_path / "cold")
    main.run(args)                                      # 先看不续算时报告的数
    assert _reported(capsys.readouterr().out) == pytest.approx(
        (dt * (1 + C) / dx, dt * C / dy, dt * C / dz, dt * (1 + C) / dx), rel=1e-5)
    state = support.single_state(args)
    grid, params = state.desc.grid, state.case["params"]
    start = np.zeros(grid.shape)
    start[grid.inner()] = np.asarray(cons_from_state(
        {"rho": 1.0, "u": 2.0, "v": 0.0, "w": 0.0, "T": 1.0}, params)).reshape(5, 1, 1, 1)
    saved = tmp_path / "start.npz"
    io.save_checkpoint(
        str(saved), {"b0": io.primitive_field(start, grid, params)},
        meta=io.checkpoint_meta(args, params, 0.0, 0, dt, False,
                                main._mesh_meta(args, grid), ni=grid.ni))
    assert _run(tmp_path, capsys, mesh, dt, "again", **{"time.restart": str(saved)}) == pytest.approx(
        (dt * (2 + C) / dx, dt * C / dy, dt * C / dz, dt * (2 + C) / dx), rel=1e-5)


# ---- 4. 多块 ----

@needs_mesh
def test_multiblock_takes_the_largest_over_blocks(tmp_path, capsys):
    """x2 的两个块各自取最大再合起来，和它的整块（切之前的源网格）报告的数相同。"""
    whole = _run(tmp_path, capsys, support.SOURCE, 1e-4, "whole",
                 **{"boundary.inflow_profile": str(support.CONST_PROFILE)})
    out = tmp_path / "x2"
    out.mkdir()
    main.run(support.run_args("x2", out_dir=str(out), end_time=1e-4, kstep_show=1, kstep_save=1))
    assert _reported(capsys.readouterr().out) == pytest.approx(whole, rel=1e-9)
