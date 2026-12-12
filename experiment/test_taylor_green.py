"""Taylor-Green 涡端到端验证（方案 9.3 层）：走正式入口。

2D 不可压 TG 精确解（Ma→0 极限）：
    u = A*cos(x)*sin(y)*exp(-2*nu*t),  v = -A*sin(x)*cos(y)*exp(-2*nu*t)
    KE 平均 = A^2/4 * exp(-4*nu*t)

内置的 tg 算例，64×64×4，UP7 + CD6，dt = 9e-4，推到 t = 0.5；低 Ma 初值（Ama=0.05，c = 20，
Ma = 1/c）。判据（容差含 O(Ma^2) 可压偏差与离散误差）：
1. 动能衰减比 vs exp(-4*nu*t)，相对误差 < 3%
2. 末时刻 u 场与解析解 L2 相对误差 < 3%
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opencfd_jax.src import config  # noqa: E402
config.enable_x64()

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from opencfd_jax.src import main, runner  # noqa: E402

A = 1.0                       # u_max = 1
T_END = 0.5


@pytest.mark.parametrize("Re", [50.0])
def test_taylor_green_decay(Re, tmp_path):
    N = 64
    args = main.build_parser().parse_args(
        ["--case", "tg", "--ni", str(N), "--nj", str(N), "--scheme", "UP7",
         "--Ama", "0.05", "--Re", str(Re), "--viscous", "--vis-order", "CD6",
         "--dt", "9e-4", "--end-time", str(T_END),
         "--kstep-show", "1000000", "--kstep-save", "1000000", "--out-dir", str(tmp_path)])
    started = runner.start(runner.prepare(args, runner.select_mesh(args)))
    grid, params = started.blocks[0].grid, started.params
    nu = params.amu_C0 * 1.0 ** 1.5 / (params.Tsb + 1.0)      # T=1, rho=1

    def ke_mean(q):
        inner = q[grid.inner()]
        u = np.asarray(inner[1])
        v = np.asarray(inner[2])
        return np.mean(0.5 * (u ** 2 + v ** 2))

    ke0 = ke_mean(started.cons["b0"])
    for _, t, cons in runner.advance(started):
        pass
    assert t >= T_END - 1e-12, f"stopped at t={t}"

    ke1 = ke_mean(cons["b0"])
    ratio_num = ke1 / ke0
    ratio_exact = np.exp(-4.0 * nu * T_END)
    assert abs(ratio_num / ratio_exact - 1.0) < 0.03, \
        f"KE ratio num={ratio_num:.4f}, exact={ratio_exact:.4f}"

    # 末时刻 u 场 vs 解析（衰减后）
    dx = 2.0 * np.pi / N
    ix = (np.arange(N) + 0.5) * dx
    iy = (np.arange(N) + 0.5) * dx
    u_exact = A * np.cos(ix)[None, :] * np.sin(iy)[:, None] * np.exp(-2.0 * nu * T_END)
    u_num = np.asarray(cons["b0"])[grid.inner()][1][0]
    l2 = np.sqrt(np.mean((u_num - u_exact) ** 2)) / A
    assert l2 < 0.03, f"u field L2 rel err = {l2:.4f}"
