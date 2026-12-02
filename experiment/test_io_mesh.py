"""P1 验证：io npz 往返 + mesh 度量解析验证（柱坐标 + 仿射网格）。

度量解析验证选两个网格：
1. 仿射网格 x=2i*h（拉伸）：度量 ∂x/∂i = 2h → Akx = 2h·(雅可比链)，
   Ajac = 1/(2h·h·h)。简单验证 CD6 对线性场精确（中心差分对线性函数
   误差为机器精度级）。
2. 柱坐标剖面网格（对齐原码默认算例）：x = i*hx，y = r*cos(θ)，
   z = r*sin(θ)（θ = j*hθ, r = r0 + k*hr）。解析度量：
     xi=hx, xj=xk=0; yj=-r sinθ·hθ, yk=cosθ·hr; zj=r cosθ·hθ, zk=sinθ·hr
     J = hx · (yj*zk - zj*yk) = hx * hr*hθ * r  → Ajac = 1/(hx*hr*hθ*r)
     Akx = yj*zk - zj*yk = hr*hθ*r  （k≡x 轴的 x 分量？此处按公式数值验证）
   数值度量与解析式比对（内区，容差按 CD6 6 阶离散误差）。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opencfd_jax.src import config  # noqa: E402
config.enable_x64()

import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402

from opencfd_jax.src import io  # noqa: E402
from opencfd_jax.src.fields import Grid  # noqa: E402
from opencfd_jax.src.mesh import compute_metrics_from_coords, make_or_load_metrics  # noqa: E402


def test_npz_roundtrip(tmp_path):
    fields = {"a": np.arange(12.0).reshape(3, 4), "b": np.ones(5)}
    meta = {"N": 64, "case": "sod", "t": 0.2}
    p = tmp_path / "test.npz"
    io.save_npz(p, fields, meta)
    f2, m2 = io.load_npz(p)
    assert set(f2) == {"a", "b"}
    assert np.allclose(f2["a"], fields["a"])
    assert m2 == meta


def test_metrics_affine(tmp_path):
    """仿射网格：线性坐标场的 CD6 中心差分应精确（到舍入误差）。"""
    N = 32
    grid = Grid(N, N, 4)
    hx, hy, hz = 1.0 / N, 1.0 / N, 1.0 / N
    dxs = (hx, hy, hz)
    a = np.arange(N + 8)
    cx = (a - 4)                      # 计算索引（cell 中心整数化）
    Axx = np.full((N + 8, N + 8, N + 8), 0.0)
    Axx += (2.0 * hx) * cx[None, None, :]           # x = 2*hx*i（i≡x 轴 2，拉伸 2 倍）
    Ayy = np.broadcast_to((1.0 * hy) * cx[None, :, None],
                          (N + 8, N + 8, N + 8)).copy()   # y = hy*j（j≡y 轴 1）
    Azz = np.broadcast_to((3.0 * hz) * cx[:, None, None],
                          (N + 8, N + 8, N + 8)).copy()   # z = 3*hz*k（k≡z 轴 0）
    m = compute_metrics_from_coords(
        {"Axx": jnp.asarray(Axx), "Ayy": jnp.asarray(Ayy),
         "Azz": jnp.asarray(Azz)}, dxs)
    sl = (slice(4, 4 + N), slice(4, 4 + N), slice(4, 4 + N))
    # 解析度量：xi = 2hx/hx = 2, yj = 1, zk = 3，其余偏导为 0
    assert np.allclose(np.asarray(m["Akx"][sl]), 1.0 * 3.0, atol=1e-12)   # yj*zk
    assert np.allclose(np.asarray(m["Aiy"][sl]), 3.0 * 2.0, atol=1e-12)   # zk*xi
    assert np.allclose(np.asarray(m["Asz"][sl]), 2.0 * 1.0, atol=1e-12)   # xi*yj
    assert np.allclose(np.asarray(m["Ajac"][sl]), 1.0 / 6.0, atol=1e-12)


def test_metrics_cylindrical():
    """柱坐标剖面对齐原码默认算例：x=i*hx，y=r*cosθ，z=r*sinθ。"""
    N = 32
    hx = 1.0 / N
    hr = 1.0 / N
    hth = np.pi / N
    dxs = (hx, hth, hr)   # 轴顺序：i(x) hx、j(θ) hθ、k(r) hr
    a = np.arange(N + 8)
    ii = (a - 4)
    jj = (a - 4)
    kk = (a - 4)
    X = hx * ii[None, None, :] * np.ones((N + 8, N + 8, 1))    # x 沿轴 2（i≡x）
    R = 1.0 + hr * kk[:, None, None]                            # r 沿轴 0（k≡z）
    TH = hth * jj[None, :, None]                                # θ 沿轴 1（j≡y）
    Axx = np.broadcast_to(X, (N + 8, N + 8, N + 8)).copy()
    Ayy = (R * np.cos(TH))
    Azz = (R * np.sin(TH))
    m = compute_metrics_from_coords(
        {"Axx": jnp.asarray(Axx), "Ayy": jnp.asarray(Ayy),
         "Azz": jnp.asarray(Azz)}, dxs, jac_bound=(0, 0, 0))
    # jac_bound=(0,0,0)：本测试只验 Jacobian **公式**（原码 JAC_BOUND=0 的口径）；
    # 边界单侧带（JAC_BOUND=1）由 test_boundary_bands.py 覆盖。
    sl = (slice(8, 8 + N - 4), slice(8, 8 + N - 4), slice(8, 8 + N - 4))
    # 解析度量（cd 输出为物理导数，步长已抵消）：
    #   xi = dx/dx = 1;  yj = d(r cosθ)/dθ = -r sinθ;  zk = d(r sinθ)/dr = sinθ
    #   zj = r cosθ;  yk = cosθ
    #   Akx = yj*zk - zj*yk = -r(sin²θ+cos²θ) = -r
    #   J = xi*(yj*zk - zj*yk) = -r  →  Ajac = -1/r
    r_mid = 1.0 + hr * kk[8:8 + N - 4]
    Ajac_num = np.asarray(m["Ajac"][sl])
    assert np.allclose(Ajac_num, -1.0 / r_mid[:, None, None], atol=1e-8), \
        f"Ajac deviates: max err = {np.abs(Ajac_num + 1.0 / r_mid[:, None, None]).max():.3e}"
    Akx_num = np.asarray(m["Akx"][sl])
    assert np.allclose(Akx_num, -r_mid[:, None, None], atol=1e-8)


def test_metrics_cache(tmp_path):
    """缓存往返：第一次计算写盘，第二次读盘结果一致。"""
    grid = Grid(16, 16, 4)
    p = tmp_path / "metrics.npz"
    m1 = make_or_load_metrics(p, grid, cartesian=True)
    assert np.allclose(np.asarray(m1["Ajac"]), 1.0)
    m2 = make_or_load_metrics(p, grid, cartesian=False)   # 走缓存，忽略 cartesian
    assert np.allclose(np.asarray(m2["Ajac"]), 1.0)
    assert (tmp_path / "metrics.npz").exists()


def test_steps_to_end_rounds_up_with_a_tolerance():
    """从 t 走到 end_time 的整步数：剩下的时间是 dt 的整数倍时，舍入差一位也得整数；不是整数倍时向上
    取整，最后一步截短；t 离 end_time 只差累加出来的舍入时算到了，不再多走一步。"""
    assert io.steps_to_end(0.0, 3e-4, 1e-4) == 3                 # 商是 2.9999999999999996
    assert io.steps_to_end(0.0, 0.1 + 0.2, 0.1) == 3              # 商是 3.0000000000000004
    assert io.steps_to_end(0.0, 4.5e-4, 1e-4) == 5                # 4.5 步 → 走 5 步，末步半个 dt
    assert io.steps_to_end(0.0, 5e-5, 1e-4) == 1
    assert io.steps_to_end(4.5e-4, 7e-4, 1e-4) == 3               # 从截短的末步续算，按剩余时间算
    assert io.steps_to_end(12.499999999977538, 12.5, 5e-5) == 0   # 25 万步累加的 t 差 2e-11：算到了
    assert io.steps_to_end(3.0, 3.0, 1e-4) == 0                   # 续算时已经到了终点
