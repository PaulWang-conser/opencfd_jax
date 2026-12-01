"""周期边界全轴验证：x/y/z 各轴作为唯一求解方向时的守恒律。

背景（方案 12.3 节教训）：fill_halos_j/z 的周期左鬼胞曾因目标索引写错
只在 y/z 方向使用时暴露——本测试确保三轴周期填充都被守恒律覆盖。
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


def _acoustic_initial(grid, dxs):
    """三轴独立的小幅等熵声波（每轴一个波，互不重叠的频率标记）。"""
    cons = grid.alloc()
    wnum = (1.0, 2.0, 3.0)   # x/y/z 各用不同波数便于区分轴
    amp = 0.01
    gz, gy, gx = jnp.meshgrid(
        jnp.arange(grid.nk + 8) - 4, jnp.arange(grid.nj + 8) - 4,
        jnp.arange(grid.ni + 8) - 4, indexing="ij")
    dx, dy, dz = dxs
    phase = (2.0 * np.pi * wnum[0] * gx * dx
             + 2.0 * np.pi * wnum[1] * gy * dy
             + 2.0 * np.pi * wnum[2] * gz * dz)
    d0 = 1.0 + amp * jnp.sin(phase)
    u0 = amp * jnp.sin(phase)
    p0 = d0 ** GAMMA
    cons = cons.at[0].set(d0)
    cons = cons.at[1].set(d0 * u0)
    cons = cons.at[4].set(p0 / (GAMMA - 1.0) + 0.5 * d0 * u0 ** 2)
    return cons


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_periodic_conservation_per_axis(axis):
    """每轴单独作为求解方向，周期域守恒律漂移 < 1e-12（FP64）。"""
    N = 24
    grid = Grid(N, N, N)
    dxs = (2.0 * np.pi / N,) * 3
    cons = _acoustic_initial(grid, dxs)
    bcs = (PERIODIC, PERIODIC, PERIODIC)
    rhs = jax.jit(lambda q: inviscid_rhs(q, grid, gamma=GAMMA, bcs=bcs,
                                         axes=(axis,), dx=dxs))

    totals0 = None
    for _ in range(20):
        dt = 8e-2   # 固定步长（单轴线性声波，等效原 CFL(0.4)）
        cons = rk3_step(cons, dt, rhs)
        inner = cons[grid.inner()]
        totals = np.asarray(inner.sum(axis=(1, 2, 3))) * (dxs[0] * dxs[1] * dxs[2])
        if totals0 is None:
            totals0 = totals
        else:
            drift = np.abs(totals - totals0).max()
            assert drift < 1e-12, f"axis {axis}: drift = {drift:.3e}"
