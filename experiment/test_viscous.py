"""粘性项验证（方案 9.1/9.2 层）：

1. CD6/CD8 对光滑场一阶导数的收敛率（6 阶 / 8 阶）；
2. 粘性链解析验证：const μ + u=sin(2πx) 的 du[1] 与 du[4] 有解析式：
     du[1] = d(s11)/dx = -(16/3)*pi^2*mu*sin(2*pi*x)
     du[4] = d(E1)/dx = (8/3)*pi^2*mu*cos(4*pi*x)
   （u=sin, v=w=0, T=const=1：div=ux，s11=(2ux-2/3 ux)mu=(4/3)mu*2pi*cos，
     E1 = u*s11（Tx=0），d(sin*cos)/dx = 2pi*cos(4pi x)）
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opencfd_jax.src import config  # noqa: E402
config.enable_x64()

import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402

from opencfd_jax.src.fields import PERIODIC, Grid  # noqa: E402
from opencfd_jax.src.fields import LAP
from opencfd_jax.src.viscous import PhysParams, cd_along_axis, viscous_rhs  # noqa: E402


@pytest.mark.parametrize("order,expect", [(6, 5.5), (8, 7.5)])
def test_cd_order(order, expect):
    """CD6/CD8 对光滑周期场一阶导数的收敛率。"""
    errs = []
    for N in [32, 64, 128]:   # N=256 起 CD8 误差触机器精度底
        dx = 1.0 / N
        a = np.arange(N + 8)
        x = ((a - 4) + 0.5) * dx
        g = jnp.asarray(np.sin(2.0 * np.pi * x))
        d = np.asarray(cd_along_axis(g, -1, dx, order))
        exact = 2.0 * np.pi * np.cos(2.0 * np.pi * x[4:4 + N])
        errs.append(np.sqrt(np.mean((d[4:4 + N] - exact) ** 2)))
    rates = [np.log2(e1 / e2) for e1, e2 in zip(errs[:-1], errs[1:])]
    assert all(r > expect for r in rates), f"order={order}, rates={rates}"


def test_viscous_analytic():
    """const μ + u=sin(2πx)：粘性源项 du[1]、du[4] 与解析式比对。"""
    N = 64
    dx = 1.0 / N
    grid = Grid(N, 4, 4)
    params = PhysParams(gamma=1.4, Ama=0.1, Re=100.0)
    mu_const = params.amu_C0 * 1.0 ** 1.5 / (params.Tsb + 1.0)   # T=1

    a = np.arange(N + 8)
    x_cell = ((a - 4) + 0.5) * dx
    u0 = np.sin(2.0 * np.pi * x_cell)
    rho = np.ones_like(x_cell)
    T = np.ones_like(x_cell)
    # 守恒量：E = T*Cv + 0.5*u^2（rho=1）
    cons = grid.alloc()
    cons = cons.at[0].set(rho)
    cons = cons.at[1].set(rho * u0)
    cons = cons.at[4].set(T * params.Cv + 0.5 * rho * u0 ** 2)

    bcs = (PERIODIC, PERIODIC, PERIODIC)
    du = np.asarray(viscous_rhs(cons, grid, params, bcs, axes=(0,), dx=dx))
    inner = (slice(None), slice(4, 4 + N))
    du1 = du[1, 4:8, 4:8, 4:4 + N][0, 0]
    du4 = du[4, 4:8, 4:8, 4:4 + N][0, 0]

    xi = (np.arange(N) + 0.5) * dx
    du1_exact = -(16.0 / 3.0) * np.pi ** 2 * mu_const * np.sin(2.0 * np.pi * xi)
    du4_exact = (16.0 / 3.0) * np.pi ** 2 * mu_const * np.cos(4.0 * np.pi * xi)
    e1 = np.max(np.abs(du1 - du1_exact))
    e4 = np.max(np.abs(du4 - du4_exact))
    scale1 = np.max(np.abs(du1_exact))
    assert e1 < 1e-6, f"du1 err = {e1:.3e}"   # 容差含 CD6 在 N=64 的离散误差 ~1e-8
    assert e4 < 1e-6, f"du4 err = {e4:.3e}"


def test_the_divergence_adds_in_the_common_precision_before_rounding():
    """守恒量是 FP32、导数是 FP64 时，累加按旧口径：先提升到共同精度相加、再转回累加器的精度。两个方向的
    贡献 16777216.0 和 −16777215.5 相消得 0.5；先把加数舍成 FP32 再相加会得 0.0（sol 第 54 轮）。"""
    from opencfd_jax.src.viscous import viscous_divergence
    grid = Grid(8, 8, 4)
    fluxes = np.zeros((8, grid.nk + 8, grid.nj + 8, grid.ni + 8), dtype=np.float64)
    along_i = np.arange(grid.ni + 8, dtype=np.float64)
    along_j = np.arange(grid.nj + 8, dtype=np.float64)
    fluxes[0] = 16777216.0 * along_i[None, None, :]      # 方向 i、var=1：CD6 的导数是 16777216.0
    fluxes[4] = -16777215.5 * along_j[None, :, None]     # 方向 j、var=1：CD6 的导数是 −16777215.5
    before = config.flux_fp32()
    config.set_flux_fp32(False)
    try:
        du = viscous_divergence(jnp.asarray(fluxes), grid, axes=(0, 1), dx=(1.0, 1.0, 1.0),
                                order=6, dtype=jnp.float32)
    finally:
        config.set_flux_fp32(before)
    got = np.asarray(du[1][grid.inner()[1:]])
    assert np.all(got == 0.5)                             # 导数是常数：每个内点都是两方向相消剩下的 0.5
    assert not np.count_nonzero(np.asarray(du[2:][grid.inner()]))   # 其余三个分量照旧是 0


def test_viscous_zero_h_axis_finite():
    """dxs 含 0 分量（该方向不求解）时 viscous_rhs 输出有限（T4）。"""
    grid = Grid(16, 16, 4)
    dxs = (1.0 / 16, 1.0 / 16, 0.0)
    params = PhysParams(gamma=1.4, Ama=0.05, Re=50.0)
    cons = grid.alloc()
    cons = cons.at[0].set(1.0)
    cons = cons.at[4].set(params.Cv)
    du = viscous_rhs(cons, grid, params, (PERIODIC,) * 3, axes=(0, 1), dx=dxs)
    d = np.asarray(du[grid.inner()])
    assert np.all(np.isfinite(d)), "NaN/inf with h=0 axis"


def test_ev_wall_mirror_linear_extension():
    """R1 验收：Ev 层（4 分量堆叠）的 y 壁面镜像，上壁对齐原码 ker_p。

    构造 4 分量随 y 线性且关于对称轴（ny+LAP-1，原码 ker_p 的对称轴）
    反号的场：Ev_i = s_i * c * (y_arr - axis)。镜像后上壁鬼胞值应 =
    对称点值 * s_i 逐格成立（符号表 _EV_WALL_SIGNS 按方向取）。
    """
    from opencfd_jax.src.viscous import _EV_WALL_SIGNS, fill_ev_wall_j
    N = 16
    ny = 16
    grid = Grid(N, ny, 4)
    c = 0.7
    axis_arr = ny + LAP - 1
    y_arr = np.arange(grid.shape[2])
    signs = _EV_WALL_SIGNS[1]           # y 方向 Ev 的符号表（原码）
    Ev_stack = jnp.stack([
        jnp.broadcast_to((c * (y_arr - axis_arr))[None, :, None],
                         (grid.shape[2], grid.shape[2], grid.shape[3]))
        for _ in signs
    ])                                   # (4, z, y, x) 物理量（无符号）
    filled = np.asarray(fill_ev_wall_j(Ev_stack, ny, signs))
    for i, si in enumerate(signs):
        for q in range(4):
            # 上壁：ghost[ny+LAP+q] = s_i * c * (y' - axis)，y' = ny+LAP-2-q
            expect = si * c * ((ny + LAP - 2 - q) - axis_arr)
            got = filled[i, 5, ny + LAP + q, 8]
            assert abs(got - expect) < 1e-12,                 f"i={i}, q={q}: got {got:.4f}, expect {expect:.4f}"
        # 下壁：ghost[p] = s_i * c * (2*LAP - p - axis)
        for p in range(4):
            expect = si * c * ((2 * LAP - p) - axis_arr)
            got = filled[i, 5, p, 8]
            assert abs(got - expect) < 1e-12,                 f"lower p={p}: got {got:.4f}, expect {expect:.4f}"
