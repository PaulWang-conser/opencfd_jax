"""Sod 激波管端到端验证（验证方案 9.3 层）：与 Riemann 精确解对比。

UP7 + Steger-Warming + RK3，CFL=0.4，t=0.2。
断言：无 NaN；密度 L1 误差在激波捕捉格式合理范围（< 0.05）；
密度范围无严重非物理过冲（< 1.3 倍初值）。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opencfd_jax.src import config  # noqa: E402
config.enable_x64()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from opencfd_jax.src.utils.exact_riemann import sod_exact  # noqa: E402
from opencfd_jax.src.fields import OUTFLOW, PERIODIC, Grid  # noqa: E402
from opencfd_jax.src.solver import inviscid_rhs, rk3_step  # noqa: E402

GAMMA = 1.4


def sod_initial(grid, dx, x_diaphragm=0.5):
    c_global = np.arange(grid.ni + 2 * 4)
    x_cell = (c_global - 4 + 0.5) * dx
    left = x_cell < x_diaphragm
    d0 = np.where(left, 1.0, 0.125)
    u0 = np.where(left, 0.0, 0.0)
    p0 = np.where(left, 1.0, 0.1)
    cons = grid.alloc()
    cons = cons.at[0, :, :, :].set(d0)
    cons = cons.at[1, :, :, :].set(d0 * u0)
    cons = cons.at[4, :, :, :].set(p0 / (GAMMA - 1.0) + 0.5 * d0 * u0 ** 2)
    return cons


@pytest.mark.parametrize("N", [256])
def test_sod_vs_exact(N):
    grid = Grid(N, 4, 4)
    dx = 1.0 / N
    cons = sod_initial(grid, dx)
    bcs = (OUTFLOW, PERIODIC, PERIODIC)
    rhs = jax.jit(lambda c: inviscid_rhs(c, grid, gamma=GAMMA, bcs=bcs, axes=(0,), dx=1.0/N))

    t = 0.0
    while t < 0.2:
        dt = min(1.3e-3, 0.2 - t)   # 固定步长（sod 初态等效原 CFL(0.4)）
        cons = rk3_step(cons, dt, rhs)
        t += dt

    rho_inner = np.asarray(cons[grid.inner()])       # (5, 4, 4, 256)
    rho_num = rho_inner[0]                            # (4, 4, 256) 取 rho 分量
    assert np.all(np.isfinite(rho_num))
    assert rho_num.max() < 1.3, f"max rho = {rho_num.max()}"
    assert rho_num.min() > 0.05, f"min rho = {rho_num.min()}"

    x_face = (np.arange(N) + 0.5) * dx
    rho_exact, _, _ = sod_exact(x_face, t=0.2, gamma=GAMMA)
    l1 = np.mean(np.abs(rho_num[0, 0] - rho_exact))
    assert l1 < 0.05, f"L1(rho) = {l1:.4e}"
