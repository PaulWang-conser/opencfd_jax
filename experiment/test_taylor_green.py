"""Taylor-Green 涡端到端验证（方案 9.3 层）。

2D 不可压 TG 精确解（Ma→0 极限）：
    u = A*cos(x)*sin(y)*exp(-2*nu*t),  v = -A*sin(x)*cos(y)*exp(-2*nu*t)
    KE 平均 = A^2/4 * exp(-4*nu*t)

可压求解器跑低 Ma 初值（Ma=0.05），判据（容差含 O(Ma^2) 可压偏差与离散误差）：
1. 动能衰减比 vs exp(-4*nu*t)，相对误差 < 3%
2. 末时刻 u 场与解析解 L2 相对误差 < 3%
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
from opencfd_jax.src.viscous import PhysParams, viscous_rhs  # noqa: E402


def tg_initial(grid, params, A):
    """TG 初值：rho=1，T=1（均匀），u/v 为 TG 场。域 [0, 2*pi]^2（x-y 平面）。"""
    nx, ny = grid.ni, grid.nj
    dx = 2.0 * np.pi / nx
    dy = 2.0 * np.pi / ny
    ix = np.arange(nx) + 0.5
    iy = np.arange(ny) + 0.5
    x = ix * dx
    y = iy * dy
    u = A * np.cos(x)[None, :] * np.sin(y)[:, None]          # (ny, nx)
    v = -A * np.sin(x)[None, :] * np.cos(y)[:, None]
    cons = grid.alloc()
    cons = cons.at[0].set(1.0)
    cons = cons.at[(1,) + grid.inner()[1:]].set(
        jnp.broadcast_to(u[None], (grid.nk, ny, nx)))
    cons = cons.at[(2,) + grid.inner()[1:]].set(
        jnp.broadcast_to(v[None], (grid.nk, ny, nx)))
    cons = cons.at[(4,) + grid.inner()[1:]].set(params.Cv * 1.0)   # T=1, 静止内能
    return cons


@pytest.mark.parametrize("Re", [50.0])
def test_taylor_green_decay(Re):
    N = 64
    grid = Grid(N, N, 4)
    dx = 2.0 * np.pi / N
    params = PhysParams(gamma=1.4, Ama=0.05, Re=Re)
    nu = params.amu_C0 * 1.0 ** 1.5 / (params.Tsb + 1.0)      # T=1, rho=1
    A = 1.0                                                    # u_max=1, Ma=1/c=0.05

    cons = tg_initial(grid, params, A)
    bcs = (PERIODIC, PERIODIC, PERIODIC)
    # 注意：viscous 的 dx 三元组是导数步长，必须全部合法（z 方向均匀 → 导数为 0）；
    # inviscid 的 dx 三元组中 0 表示该方向不求解。
    rhs = jax.jit(lambda q: inviscid_rhs(q, grid, gamma=params.gamma, bcs=bcs,
                                         axes=(0, 1), dx=(dx, dx, 0.0))
                  + viscous_rhs(q, grid, params, bcs, axes=(0, 1),
                                dx=(dx, dx, dx)))

    def ke_mean(q):
        inner = q[grid.inner()]
        u = np.asarray(inner[1])
        v = np.asarray(inner[2])
        return np.mean(0.5 * (u ** 2 + v ** 2))

    ke0 = ke_mean(cons)
    T_end = 0.5
    t = 0.0
    n = 0
    n_max = 3000   # 防死循环（dt 异常时 t 不增长）
    while t < T_end and n < n_max:
        dt = 9e-4   # 固定步长（Ama=0.05 下 c=20、|u|~1，等效原 CFL(0.4)）
        assert np.isfinite(dt) and dt > 0.0, f"bad dt={dt} at step {n}"
        dt = min(dt, T_end - t)
        cons = rk3_step(cons, dt, rhs)
        t += dt
        n += 1
    assert t >= T_end, f"did not reach T_end in {n_max} steps (t={t}, n={n})"

    ke1 = ke_mean(cons)
    ratio_num = ke1 / ke0
    ratio_exact = np.exp(-4.0 * nu * T_end)
    assert abs(ratio_num / ratio_exact - 1.0) < 0.03, \
        f"KE ratio num={ratio_num:.4f}, exact={ratio_exact:.4f}"

    # 末时刻 u 场 vs 解析（衰减后）
    ix = (np.arange(N) + 0.5) * dx
    iy = (np.arange(N) + 0.5) * dx
    u_exact = A * np.cos(ix)[None, :] * np.sin(iy)[:, None] * np.exp(-2.0 * nu * T_end)
    u_num = np.asarray(cons[grid.inner()][1])[0]
    l2 = np.sqrt(np.mean((u_num - u_exact) ** 2)) / A
    assert l2 < 0.03, f"u field L2 rel err = {l2:.4f}"
