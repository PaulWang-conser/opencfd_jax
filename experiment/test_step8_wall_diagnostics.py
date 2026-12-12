"""``ana.wall_pressure`` / ``ana.skin_friction`` 的单元测试（Step 8 精度专项，M5/M10 的壁面阈值用）。

两个诊断都是纯附加函数（生产路径没接），口径是：壁面点就在 ``cons`` 里（下壁 ``j = LAP``、
上壁 ``j = LAP + nj − 1``，动量清零、``ρE = ρ·Cv·Tw``，见 ``boundary._write_wall_point``），
壁压直接读那一行；壁面摩擦系数按壁温走 Sutherland，法向梯度取一阶差分 ``(u_1 − 0)/spacing``。
"""

import jax.numpy as jnp
import numpy as np

from opencfd_jax.src import ana
from opencfd_jax.src.fields import Grid, LAP
from opencfd_jax.src.viscous import PhysParams


def _state(grid, rho_w=1.0, temp_w=1.0, u1=0.5, w1=0.0, temp1=1.0):
    """合成场：两侧壁面点无滑移等温，第一个离壁点给已知速度。"""
    params = PhysParams(gamma=1.4, Ama=2.0, Re=1000.0)
    q = grid.alloc()
    q = q.at[0].set(1.0)
    q = q.at[4].set(params.Cv * temp1)                 # 静止：ρE = ρ·Cv·T
    for j_wall, j_next in ((LAP, LAP + 1), (LAP + grid.nj - 1, LAP + grid.nj - 2)):
        q = q.at[0, :, j_wall, :].set(rho_w)
        q = q.at[1:4, :, j_wall, :].set(0.0)           # 无滑移
        q = q.at[4, :, j_wall, :].set(rho_w * params.Cv * temp_w)
        q = q.at[1, :, j_next, :].set(u1)              # ρ = 1，所以 ρu = u
        q = q.at[3, :, j_next, :].set(w1)
    return q, params


def test_wall_pressure_reads_the_wall_row_on_both_sides():
    grid = Grid(ni=7, nj=9, nk=5)
    rho_w, temp_w = 1.3, 0.8
    q, params = _state(grid, rho_w=rho_w, temp_w=temp_w)
    expected = rho_w * temp_w / (params.gamma * params.Ama ** 2)
    for side in ("j-", "j+"):
        got = np.asarray(ana.wall_pressure(q, grid, params, side=side))
        assert got.shape == (grid.nk, grid.ni)
        np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-14)


def test_wall_pressure_ignores_lateral_ghosts():
    """壁面那一行的横向鬼胞（k、i 鬼层）不能漏进结果。"""
    grid = Grid(ni=7, nj=9, nk=5)
    q, params = _state(grid)
    dirty = q.at[0, :LAP, LAP, :].set(99.0).at[0, -LAP:, LAP, :].set(99.0)
    dirty = dirty.at[0, :, LAP, :LAP].set(99.0).at[0, :, LAP, -LAP:].set(99.0)
    np.testing.assert_allclose(np.asarray(ana.wall_pressure(dirty, grid, params, side="j-")),
                               np.asarray(ana.wall_pressure(q, grid, params, side="j-")),
                               rtol=0.0, atol=0.0)


def test_skin_friction_matches_hand_calculation():
    grid = Grid(ni=6, nj=8, nk=4)
    u1, w1, spacing = 0.5, -0.25, 0.02
    q, params = _state(grid, temp_w=1.0, u1=u1, w1=w1)
    mu_w = params.amu_C0 * 1.0 ** 1.5 / (params.Tsb + 1.0)
    assert abs(mu_w - 1.0 / params.Re) < 1e-15          # T = 1 时 μ = 1/Re
    cf_x, cf_z = ana.skin_friction(q, grid, params, spacing, side="j-", q_inf=0.5)
    assert cf_x.shape == (grid.nk, grid.ni) and cf_z.shape == (grid.nk, grid.ni)
    np.testing.assert_allclose(np.asarray(cf_x), mu_w * (u1 / spacing) / 0.5,
                               rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(np.asarray(cf_z), mu_w * (w1 / spacing) / 0.5,
                               rtol=1e-13, atol=0.0)


def test_skin_friction_accepts_array_spacing():
    """拉伸网格给 ``(nk, ni)`` 的间距数组，和等价的标量结果一致。"""
    grid = Grid(ni=6, nj=8, nk=4)
    q, params = _state(grid, u1=0.4)
    spacing = jnp.full((grid.nk, grid.ni), 0.03)
    scalar = ana.skin_friction(q, grid, params, 0.03, side="j+")
    array = ana.skin_friction(q, grid, params, spacing, side="j+")
    np.testing.assert_allclose(np.asarray(array[0]), np.asarray(scalar[0]), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(array[1]), np.asarray(scalar[1]), rtol=0.0, atol=0.0)


def test_wall_side_must_be_j_minus_or_j_plus():
    grid = Grid(ni=6, nj=8, nk=4)
    q, params = _state(grid)
    for call in (lambda: ana.wall_pressure(q, grid, params, side="i-"),
                 lambda: ana.skin_friction(q, grid, params, 0.01, side="k+")):
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("未知的壁面侧应当抛 ValueError")
