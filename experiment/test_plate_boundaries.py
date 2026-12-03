"""平板边界与非周期鬼层的回归检查。"""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from opencfd_jax.src import cases, init, multiblock, plate, runner
from opencfd_jax.src.fields import Grid, INFLOW, LAP, PERIODIC, PLATE, zero_nonperiodic_ghosts
from opencfd_jax.src.viscous import PhysParams, viscous_rhs
from opencfd_jax.src.solver import rk3_step
from opencfd_jax.src.schemes import _omp6_face_P, steger_warming


def test_zero_ghosts_preserves_periodic_axis_and_interior():
    grid = Grid(10, 11, 6)
    values = jnp.ones(grid.shape)
    actual = np.asarray(zero_nonperiodic_ghosts(values, (INFLOW, PLATE, PERIODIC)))
    expected = np.ones(grid.shape)
    expected[..., :LAP] = expected[..., -LAP:] = 0
    expected[:, :, :LAP, :] = expected[:, :, -LAP:, :] = 0
    np.testing.assert_array_equal(actual, expected)


def test_state_ghosts_preserve_inlet_profile():
    grid = Grid(10, 11, 6)
    actual = np.asarray(zero_nonperiodic_ghosts(
        jnp.ones(grid.shape), (INFLOW, PLATE, PERIODIC), preserve_inflow=True))
    assert np.all(actual[:, LAP, LAP + 1, :LAP] == 1)
    assert np.all(actual[:, LAP, LAP + 1, -LAP:] == 0)


def test_plate_callback_writes_wall_point_only():
    """回调职责（8906c42 起）：只写下壁壁面点，顶部远场归通用 FARFIELD。"""
    grid = Grid(8, 8, 6)
    phys = SimpleNamespace(Cv=2.0)
    q = grid.alloc().at[0].set(1.0).at[4].set(2.0)
    q = q.at[4, :, LAP + 1, :].set(4.0)
    q = q.at[4, :, LAP + 2, :].set(6.0)
    q = q.at[4, :, LAP + 3, :].set(20.0)
    inflow = jnp.ones((5, grid.nk, grid.nj))
    far = jnp.array([1.0, 1.0, 0.0, 0.0, 2.5])
    actual = np.asarray(plate.apply(q, grid, phys, inflow, far))
    # 壁面 ρ 由 ρT 两点外推：(4·ρT₁ − ρT₂)/(3·Tw)，Tw 由 far 的 ρE 反解
    np.testing.assert_allclose(actual[0, LAP, LAP, LAP + 1], (4 * 2 - 3) / 3)
    # 顶部行不被回调改动（与输入逐位相同）——顶部由执行链的 FARFIELD 写
    np.testing.assert_array_equal(actual[:, :, LAP + grid.nj - 1, :],
                                  np.asarray(q)[:, :, LAP + grid.nj - 1, :])


def test_execution_farfield_writes_top_point():
    """顶部远场点由 boundary.write_faces 的通用 FARFIELD 分支写入。"""
    from opencfd_jax.src import boundary
    from opencfd_jax.src.mesh_data import FaceBoundary

    grid = Grid(8, 8, 6)
    q = grid.alloc().at[0].set(1.0).at[4].set(2.0)
    far = jnp.array([1.0, 1.0, 0.0, 0.0, 2.5])
    face = FaceBoundary("j+", 1, "farfield", "halo", False)
    actual = np.asarray(boundary.write_faces(q, (face,), grid, farfield=far))
    # 只写最后一层内点（j+ 顶行），横向为物理内区窗口
    np.testing.assert_allclose(actual[:, LAP, LAP + grid.nj - 1, LAP + 1], far)
    # 顶行以内不受影响（首行仍是原值）
    np.testing.assert_allclose(actual[0, LAP, LAP, LAP + 1], 1.0)


def test_zero_state_temperature_affects_upper_viscous_flux():
    grid = Grid(8, 16, 6)
    phys = PhysParams(Re=100.0)
    q = grid.alloc().at[0].set(1.0).at[4].set(phys.Cv)
    du = viscous_rhs(q, grid, phys, (PERIODIC, PLATE, PERIODIC),
                     axes=(1,), dx=(0.1, 0.1, 0.1), order=8,
                     zero_state_ghosts=True)
    assert abs(float(du[4, LAP, LAP + grid.nj - 2, LAP])) > 0.01


def test_rk3_applies_boundary_to_each_intermediate_state():
    """边界不由 RK 函数做（它不收 bc_apply）：每个子步的右端项函数自己先做，正式入口里是
    execution.prepare；整步做完以后调用方再做一次。"""
    def bc(q):
        return q.at[0].set(0.0)

    def rhs(q):
        return jnp.array([2.0, bc(q)[0]])

    result = bc(rk3_step(jnp.array([0.0, 1.0]), 0.1, rhs))
    np.testing.assert_allclose(result, [0.0, 1.0])


def test_omp6_positive_limiter_uses_upstream_curvature():
    stencil = jnp.array([-0.1546568923, -0.2133074408, -1.6423163990,
                         -1.8898335858, 1.3279218277, 0.9548046696,
                         -2.6758142196, -0.7973332661])
    result = _omp6_face_P(stencil, 3)[0]
    np.testing.assert_allclose(result, -0.6141487426, rtol=1e-6)


def test_split_zero_state_ghost_is_finite_and_zero():
    q = jnp.zeros((5, 1))
    positive, negative = steger_warming(q, gamma=1.4)
    np.testing.assert_array_equal(positive, np.zeros((5, 1)))
    np.testing.assert_array_equal(negative, np.zeros((5, 1)))


def test_plate_rhs_preserves_uniform_inlet_flux():
    args = SimpleNamespace(case="plate", ni=20, nj=32, nk=6, Re=10000.0,
                           Ama=0.0955, ref_t=1.0, pr=0.7,
                           scheme="OMP6_CD8", vis_order="CD8", viscous=False,
                           plate_x0=0.05, plate_x1=0.25,
                           plate_h=0.12, plate_dif_bound="0 0 0 0 1 0")
    case = cases.build_case(args)
    q = case["bc_apply"](case["cons0"])
    trace = multiblock.solve_step(runner.single_kernels(init.state_of(case, args)), {"b0": q}, 1e-4)
    du = np.asarray(trace.du[0]["b0"])
    # 远离壁面和顶部：入口内外同一均匀来流，应没有通量散度。
    np.testing.assert_allclose(du[:, LAP, LAP + 12, LAP], 0.0, atol=1e-8)
