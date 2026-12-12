"""Sod 激波管端到端验证（验证方案 9.3 层）：走正式入口，与 Riemann 精确解对比。

内置的 sod 算例，UP7 + Steger-Warming + RK3，dt = 1.3e-3，t=0.2。
断言：无 NaN；密度 L1 误差在激波捕捉格式合理范围（< 0.05）；
密度范围无严重非物理过冲（< 1.3 倍初值）。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opencfd_jax.src import config  # noqa: E402
config.enable_x64()

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from opencfd_jax.src import main, runner  # noqa: E402
from opencfd_jax.src.utils.exact_riemann import sod_exact  # noqa: E402

GAMMA = 1.4


@pytest.mark.parametrize("N", [256])
def test_sod_vs_exact(N, tmp_path):
    args = main.build_parser().parse_args(
        ["--case", "sod", "--ni", str(N), "--nj", "4", "--scheme", "UP7", "--dt", "1.3e-3",
         "--end-time", "0.2", "--kstep-show", "1000000", "--kstep-save", "1000000",
         "--out-dir", str(tmp_path)])
    started = runner.start(runner.prepare(args, runner.select_mesh(args)))
    for _, t, cons in runner.advance(started):
        pass
    rho_num = np.asarray(cons["b0"])[started.blocks[0].grid.inner()][0]       # (nk, nj, ni) 取 rho 分量
    assert np.all(np.isfinite(rho_num))
    assert rho_num.max() < 1.3, f"max rho = {rho_num.max()}"
    assert rho_num.min() > 0.05, f"min rho = {rho_num.min()}"

    dx = 1.0 / N
    x_face = (np.arange(N) + 0.5) * dx
    rho_exact, _, _ = sod_exact(x_face, t=t, gamma=GAMMA)
    l1 = np.mean(np.abs(rho_num[0, 0] - rho_exact))
    assert l1 < 0.05, f"L1(rho) = {l1:.4e}"
