"""wall 镜像鬼胞的单元验证。

1) 速度反号、rho/rhoE 同号；
2) 关于对称轴反号的线性速度场，wall fill 后保持线性延拓。

Poiseuille 端到端的那条 2026-12-02 删了：jisen 定以后不做泊肃叶流。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opencfd_jax.src import config  # noqa: E402
config.enable_x64()

import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from opencfd_jax.src.fields import LAP, Grid, fill_wall_j  # noqa: E402


def test_wall_linear_extension():
    """物理断言：关于对称轴反号的线性速度场，wall fill 后保持线性延拓。

    构造 u = c*(y_arr - axis)（axis = ny+LAP-1，内区末格中心，原码 ker_p
    的对称轴），wall fill 后上壁鬼胞 u 应 = +c*(q+1)（线性通过对称轴）。
    """
    N = 16
    ny = 16
    grid = Grid(N, ny, 4)
    c = 0.7
    axis_arr = ny + LAP - 1
    cons = grid.alloc()
    y_arr = jnp.arange(grid.shape[2])          # y 轴（-2，len 24 含鬼胞）
    for v in (1, 2, 3):
        cons = cons.at[v].set(c * (y_arr - axis_arr)[None, :, None])
    cons = cons.at[0].set(1.0)
    cons = cons.at[4].set(1.0 / (1.4 - 1.0))
    f2 = np.asarray(fill_wall_j(cons, ny))
    for q in range(4):
        expect = c * (q + 1)
        for v in (1, 2, 3):
            got = f2[v, 5, ny + LAP + q, 8]
            assert abs(got - expect) < 1e-12,                 f"q={q}, var={v}: got {got:.4f}, expect {expect:.4f}"


def test_wall_mirror_units():
    """wall 镜像单元验证：速度反号、rho/rhoE 同号。"""
    N = 16
    grid = Grid(N, 16, 4)
    cons = grid.alloc()
    vals = np.arange(int(np.prod(grid.shape))).reshape(grid.shape).astype(np.float64)
    cons = cons.at[...].set(vals)
    f2 = np.asarray(fill_wall_j(cons, 16))
    # 布局 (var, z, y, x)：取固定 z/x 片段检查 y 镜像
    zi, xi = 5, 8
    # 下壁：ghost[p] = -f[2*LAP - p]（速度分量反号、rho/rhoE 同号）
    for p in range(4):
        assert np.allclose(f2[1, zi, p, xi], -vals[1, zi, 2 * LAP - p, xi]), f"p={p}"
        assert np.allclose(f2[0, zi, p, xi], vals[0, zi, 2 * LAP - p, xi]), f"p={p}"
        assert np.allclose(f2[4, zi, p, xi], vals[4, zi, 2 * LAP - p, xi]), f"p={p}"
    # 上壁（对齐原码 ker_p，对称轴 = 内区末格中心 ny+LAP-1）：
    # ghost[ny+LAP+q] = -f[ny+LAP-2-q]
    ny = 16
    for q in range(4):
        assert np.allclose(f2[1, zi, ny + LAP + q, xi], -vals[1, zi, ny + LAP - 2 - q, xi])
    # 内区不变
    assert np.allclose(f2[:, zi, LAP:LAP + ny, :], vals[:, zi, LAP:LAP + ny, :])
