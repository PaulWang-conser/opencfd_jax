"""守恒律自检（验证方案 9.4 层）：周期域内质量/动量/能量漂移。

有限差分 + 通量差分形式在周期域内 telescoping，理论上严格守恒。
FP64 档漂移应 < 1e-12（本机 CPU 跑）。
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

from opencfd_jax.src.fields import PERIODIC, Grid  # noqa: E402
from opencfd_jax.src.solver import inviscid_rhs, rk3_step  # noqa: E402

GAMMA = 1.4


def acoustic_initial(grid, dx):
    """小扰动等熵声波（周期）：u' 与 rho' 同相，p 由等熵关系给出。"""
    c_global = np.arange(grid.ni + 2 * 4)  # LAP=4
    x_cell = (c_global - 4 + 0.5) * dx
    d0 = 1.0 + 0.01 * np.sin(2.0 * np.pi * x_cell)
    u0 = 0.01 * np.sin(2.0 * np.pi * x_cell)
    p0 = d0 ** GAMMA                     # 等熵
    cons = grid.alloc()
    cons = cons.at[0, :, :, :].set(d0)
    cons = cons.at[1, :, :, :].set(d0 * u0)
    cons = cons.at[4, :, :, :].set(p0 / (GAMMA - 1.0) + 0.5 * d0 * u0 ** 2)
    return cons


@pytest.mark.parametrize("N", [64])
def test_periodic_conservation(N):
    grid = Grid(N, 4, 4)
    dx = 1.0 / N
    cons = acoustic_initial(grid, dx)
    bcs = (PERIODIC, PERIODIC, PERIODIC)
    rhs = jax.jit(lambda c: inviscid_rhs(c, grid, gamma=GAMMA, bcs=bcs, axes=(0,), dx=1.0/N))

    totals0 = None
    for _ in range(30):
        dt = 5e-3   # 固定步长（线性声波 c≈1.18 恒定，等效原 CFL(0.4)）
        cons = rk3_step(cons, dt, rhs)
        inner = cons[grid.inner()]
        totals = np.asarray(inner.sum(axis=(1, 2, 3))) * (dx * (1.0 / 4) * (1.0 / 4))
        if totals0 is None:
            totals0 = totals
        else:
            drift = np.abs(totals - totals0).max()
            assert drift < 1e-12, f"conservation drift = {drift:.3e}"
    # 终值再断言一次（循环内 30 次断言已足够）
