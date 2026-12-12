"""Step 8 精度专项的第一版候选：FP64 状态 + FP32 通量链（``numerics.precision_plan``）。

覆盖：配置键的取值域和缺省；RHS 的 dtype 契约（通量链 FP32、RK 阶段组合 FP64）；黏性链同样降到 FP32；
策略开过再关掉以后 FP64 路径逐位不变；短跑有限且与 FP64 的差在 FP32 量级。
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from opencfd_jax.src import config                                # noqa: E402

config.enable_x64()

import jax.numpy as jnp                                           # noqa: E402
import numpy as np                                                # noqa: E402
import pytest                                                     # noqa: E402

from opencfd_jax.src import init, main, runner, runtime_config, solver, viscous   # noqa: E402


def _state(ni=16, nj=8, nk=8):
    """一个不均匀的守恒量场和它要用的网格接口（周期边界）。"""
    x = jnp.linspace(0.0, 2.0 * jnp.pi, ni + 8)
    rho = 1.0 + 0.1 * jnp.sin(x)
    cons = jnp.stack([rho, rho, 0.1 * rho, 0.05 * rho, 2.5 * rho])
    cons = jnp.broadcast_to(cons[:, None, None, :], (5, nk + 8, nj + 8, ni + 8))
    grid = SimpleNamespace(
        ni=ni, nj=nj, nk=nk, shape=(5, nk + 8, nj + 8, ni + 8),
        inner=lambda: (slice(None), slice(4, nk + 4), slice(4, nj + 4), slice(4, ni + 4)))
    return cons, grid, (1.0 / ni, 1.0 / nj, 1.0 / nk)


def test_the_precision_plan_is_validated(tmp_path):
    path = tmp_path / "input.json"
    path.write_text(json.dumps({"numerics": {"precision_plan": "flux-fp32"}}), encoding="utf-8")
    assert runtime_config.load_config(str(path)).values["precision_plan"] == "flux-fp32"
    path.write_text(json.dumps({"numerics": {"precision_plan": "fp16"}}), encoding="utf-8")
    with pytest.raises(runtime_config.ConfigError, match="precision_plan"):
        runtime_config.load_config(str(path))


def test_the_default_plan_is_the_compensated_one():
    """缺省策略是 state-fp32-compensated（jisen 2026-12-11 定）：没给这个键时两个开关都开着；
    显式给 fp64 才把整条链留在 FP64；FP32 的运行没给策略时退回 fp64。"""
    try:
        init.configure_runtime(SimpleNamespace())            # 没给这个键：走缺省策略
        assert (config.flux_fp32(), config.state_fp32(), config.precision_plan()) == (
            True, True, "state-fp32-compensated")
        init.configure_runtime(SimpleNamespace(precision_plan="flux-fp32"))
        assert (config.flux_fp32(), config.state_fp32(), config.precision_plan()) == (
            True, False, "flux-fp32")
        init.configure_runtime(SimpleNamespace(precision_plan="fp64"))
        assert (config.flux_fp32(), config.state_fp32(), config.precision_plan()) == (
            False, False, "fp64")
        init.configure_runtime(SimpleNamespace(fp32=True))   # FP32 的运行：退回 fp64
        assert (config.flux_fp32(), config.state_fp32(), config.precision_plan()) == (
            False, False, "fp64")
    finally:
        config.set_flux_fp32(False)
        config.set_state_fp32(False)
        config.enable_x64()


def test_the_rhs_is_fp32_and_the_stage_stays_fp64():
    cons, grid, dxs = _state()
    bcs = (solver.PERIODIC, solver.PERIODIC, solver.PERIODIC)
    try:
        config.set_flux_fp32(False)
        du64 = solver.inviscid_rhs(cons, grid, 1.4, 0.0, bcs, (0, 1, 2), dxs, scheme="WENO7")
        assert du64.dtype == jnp.float64
        config.set_flux_fp32(True)
        du32 = solver.inviscid_rhs(cons, grid, 1.4, 0.0, bcs, (0, 1, 2), dxs, scheme="WENO7")
        assert du32.dtype == jnp.float32
        assert solver.rk3_q1(cons, 1e-4, du32).dtype == jnp.float64     # 阶段组合跟着状态走
        gap = np.abs(np.asarray(du32, dtype=np.float64) - np.asarray(du64)).max()
        assert gap < 1e-5 * np.abs(np.asarray(du64)).max()
    finally:
        config.set_flux_fp32(False)


def test_the_viscous_chain_is_fp32_too():
    cons, grid, dxs = _state()
    bcs = (solver.PERIODIC, solver.PERIODIC, solver.PERIODIC)
    params = viscous.PhysParams(gamma=1.4, Ama=2.0, Re=1000.0)
    try:
        config.set_flux_fp32(True)
        ev = viscous.viscous_fluxes(cons, grid, params, bcs, axes=(0, 1, 2), dx=dxs, order=8)
        assert ev.dtype == jnp.float32
        # 正式路径传进来的 dtype 是守恒量的精度（FP64）：策略打开时散度仍压在 FP32
        du = viscous.viscous_divergence(ev, grid, axes=(0, 1, 2), dx=dxs, order=8,
                                         dtype=jnp.float64)
        assert du.dtype == jnp.float32
    finally:
        config.set_flux_fp32(False)


def test_turning_the_plan_on_and_off_leaves_the_fp64_path_untouched():
    cons, grid, dxs = _state()
    bcs = (solver.PERIODIC, solver.PERIODIC, solver.PERIODIC)
    before = np.asarray(solver.inviscid_rhs(cons, grid, 1.4, 0.0, bcs, (0, 1, 2), dxs,
                                            scheme="WENO7"))
    try:
        config.set_flux_fp32(True)
        solver.inviscid_rhs(cons, grid, 1.4, 0.0, bcs, (0, 1, 2), dxs, scheme="WENO7")
    finally:
        config.set_flux_fp32(False)
    after = np.asarray(solver.inviscid_rhs(cons, grid, 1.4, 0.0, bcs, (0, 1, 2), dxs,
                                           scheme="WENO7"))
    assert np.array_equal(before, after)


def test_a_short_run_with_the_plan_is_finite_and_close(tmp_path):
    def run(plan, tag):
        out = tmp_path / tag
        out.mkdir()
        args = main.build_parser().parse_args(
            ["--case", "sod", "--ni", "64", "--nj", "4", "--scheme", "WENO7", "--dt", "1.3e-3",
             "--end-time", "0.05", "--kstep-show", "1000000", "--kstep-save", "1000000",
             "--out-dir", str(out)])
        args.precision_plan = plan
        started = runner.start(runner.prepare(args, runner.select_mesh(args)))
        for _, _, cons in runner.advance(started):
            pass
        return np.asarray(cons["b0"])[started.blocks[0].grid.inner()]

    try:
        base = run("fp64", "fp64")
        mixed = run("flux-fp32", "mixed")
    finally:
        config.set_flux_fp32(False)
    assert np.all(np.isfinite(mixed))
    assert np.abs(mixed - base).max() < 1e-4 * np.abs(base).max()
