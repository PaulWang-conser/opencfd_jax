"""数字滤波湍流入口的生成器（V1.0 计划 Step 7）：目标文件、卷积核、时间递推和鬼胞历史的搬运。

锁八件事：
  1. read_target：带表头的列文件逐点读进来，六个应力、三个长度和 y 都对得上；壁面整行 0 也行
     （amat 那一列是 0）；行数不等于 nj（不插值）、列数不够、长度尺度不大于 0、应力不是半正定、
     文件不存在，各自报 SetupError，消息里带着关键的那句话；
  2. Cholesky：随机的对称正定矩阵，A @ A.T 等于原矩阵；
  3. 卷积核：by、bz 每行平方和是 1，核尾的平方和占比不超过 tail；展向点数少于相关长度时按周期
     下标合并（nk=10、Lz/dz=20：合并的方差是 1，不合并明显不是 1，约 2.5）；
  4. advance 对着 NumPy 的参考实现逐项比：vf、新的 key、plane、history（chi 取 0 和 0.5 各一次，
     手造的四层历史每层温度不同、密度按行压力给，每层 rho*T == rho_mean*T_mean）；
  5. 递推系数 a**2 + c**2 == 1（对几个 dt/tau 的值）；dt/tau = 1e-8 时 c 不为 0；
  6. 入口面的公式：chi=0 时 rho、T 等于均值；chi=1 时 T 是公式值；rho*T 不变（压力不变）；
  7. 搬鬼胞历史：往里挪一层，已知的四层原始量、已知的间距，手算出期望的四层（速度和温度线性
     插值，密度由行压力反算）；每层的 rho*T 都不变；
  8. 统计（独立跑生成器，不接求解器）：40000 步的均值、六个协方差、展向/时间的相关（用 uf）、
     法向相关（用乘 Cholesky 以前的 vf 第 0 分量）、壁面行全 0；步和累加都留在显卡上（lax.scan）；
  9. FP32：关掉 x64，initial_state 的数组是 float32、jit 的 advance 能跑，dt/tau 很小时 c 不为 0。
"""

import math
import sys
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import digitalfilter  # noqa: E402
from opencfd_jax.src.errors import SetupError  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

HEADER = "y uu uv uw vv vw ww Lx Ly Lz"


def _write_target(path, rows):
    """写一个目标文件：第一行表头，其后每行 10 个数（逗号当空格）。"""
    lines = [HEADER]
    for row in rows:
        lines.append(", ".join(repr(float(v)) for v in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _stress_row(y, stress, lengths):
    """一行目标数据：y + 六个应力分量 + 三个长度尺度。"""
    stress = np.asarray(stress, dtype=np.float64)
    uu, uv, uw, vv, vw, ww = stress[0, 0], stress[0, 1], stress[0, 2], \
        stress[1, 1], stress[1, 2], stress[2, 2]
    return [y, uu, uv, uw, vv, vw, ww, *lengths]


def _random_stress(rng, scale):
    """一个随机的对称正定应力矩阵：tril 的乘积加对角。"""
    lower = np.tril(rng.normal(size=(3, 3))) * scale
    return lower @ lower.T + 0.5 * np.eye(3)


def _primitives_to_cons(pr, cv):
    """原始量 (5, ...) 换守恒量 (5, ...)：rho、rho*u、rho*v、rho*w、rhoE。"""
    rho, u, v, w, t = pr
    return np.stack([rho, rho * u, rho * v, rho * w,
                     rho * (cv * t + 0.5 * (u * u + v * v + w * w))])


def _cons_to_primitives(cons, cv):
    """守恒量 (5, ...) 换原始量 (5, ...)：rho、u、v、w、T。"""
    rho = cons[0]
    vel = cons[1:4] / rho
    kinetic = 0.5 * (vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2)
    return np.stack([rho, vel[0], vel[1], vel[2], (cons[4] / rho - kinetic) / cv])


def _make_inlet(tmp_path, chi):
    """小算例：nj=6、nk=8、half 自适应；壁面行应力全 0，均值剖面简单给。"""
    rng = np.random.default_rng(42)
    rows = [_stress_row(0.0, np.zeros((3, 3)), (1.0 + 0.2 * 0, 1.0, 1.0))]
    for j in range(5):
        rows.append(_stress_row(0.1 * (j + 1), _random_stress(rng, 0.4),
                                (1.0 + 0.2 * (j + 1), 1.0, 1.0 + 0.1 * (j + 1))))
    path = tmp_path / "target.dat"
    _write_target(path, rows)
    target = digitalfilter.read_target(path, nj=6)
    plan = digitalfilter.build_plan(target, dy=np.full(6, 0.5), dz=0.5, nk=8, u0=1.0)
    plan = replace(plan, gaps=(0.4, 0.6, 0.8))
    mean = np.zeros((5, 6))
    mean[0] = 1.0
    mean[1] = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    mean[4] = [1.0, 0.99, 0.98, 0.97, 0.96, 0.95]
    return digitalfilter.Inlet(plan=plan, mean=jnp.asarray(mean), gamma=1.4, ama=0.8,
                               temperature=chi)


def _jit_advance(inlet):
    """把 advance 包成 jit 的：inlet 闭包在外面，数组直接过边界（State 在里面装配）。"""

    @jax.jit
    def step(vf, key, history, dt):
        state, plane, t_row_min = digitalfilter.advance(
            inlet, digitalfilter.State(vf=vf, key=key, history=history), dt)
        return state.vf, state.key, state.history, plane, t_row_min

    return step


def test_read_target_reads_columns_and_all_zero_wall_row(tmp_path):
    rows = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.5],          # 壁面：应力整行 0
        [0.5, 4.0, 1.2, -0.3, 2.0, 0.4, 1.0, 1.5, 0.8, 1.1],
        [1.0, 1.0, 0.2, 0.1, 0.5, -0.1, 0.3, 1.0, 1.0, 1.0],
    ]
    path = tmp_path / "target.dat"
    _write_target(path, rows)
    target = digitalfilter.read_target(path, nj=3)
    assert target.y.dtype == target.stress.dtype == target.length.dtype == np.float64
    np.testing.assert_allclose(target.y, [0.0, 0.5, 1.0], rtol=1e-15)
    np.testing.assert_allclose(target.length, [[2.0, 1.5, 1.0], [1.0, 0.8, 1.0], [0.5, 1.1, 1.0]],
                               rtol=1e-15)
    for col, row in enumerate(rows):
        uu, uv, uw, vv, vw, ww = row[1:7]
        np.testing.assert_allclose(
            target.stress[:, :, col], [[uu, uv, uw], [uv, vv, vw], [uw, vw, ww]], rtol=1e-15)
    np.testing.assert_allclose(target.amat[:, :, 0], 0.0, atol=1e-300)   # 壁面那一列是 0
    for col in (1, 2):
        np.testing.assert_allclose(
            target.amat[:, :, col], np.linalg.cholesky(target.stress[:, :, col]), rtol=1e-12)


def test_read_target_rejects_bad_files(tmp_path):
    good = [_stress_row(0.0, np.diag([1.0, 1.0, 1.0]), (1.0, 1.0, 1.0)),
            _stress_row(1.0, np.diag([1.0, 1.0, 1.0]), (1.0, 1.0, 1.0))]
    path = tmp_path / "target.dat"
    _write_target(path, good)
    with pytest.raises(SetupError, match="does not interpolate"):        # 行数不等于 nj
        digitalfilter.read_target(path, nj=3)
    short = tmp_path / "short.dat"
    short.write_text(HEADER + "\n0.0, 1.0, 1.0\n", encoding="utf-8")
    with pytest.raises(SetupError, match="needs 10 columns"):            # 列数不够
        digitalfilter.read_target(short, nj=1)
    bad_length = tmp_path / "length.dat"
    _write_target(bad_length, [_stress_row(0.0, np.diag([1.0, 1.0, 1.0]), (1.0, -0.5, 1.0))])
    with pytest.raises(SetupError, match="must be positive"):            # 长度尺度不大于 0
        digitalfilter.read_target(bad_length, nj=1)
    not_psd = tmp_path / "psd.dat"
    _write_target(not_psd, [_stress_row(0.0, [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                                       (1.0, 1.0, 1.0))])
    with pytest.raises(SetupError, match="positive semidefinite"):       # 应力不是半正定
        digitalfilter.read_target(not_psd, nj=1)
    with pytest.raises(SetupError, match="does not exist"):              # 文件不存在
        digitalfilter.read_target(tmp_path / "missing.dat", nj=1)


def test_cholesky_reproduces_random_spd_matrix(tmp_path):
    rng = np.random.default_rng(2026)
    rows, references = [], []
    for j in range(5):
        stress = _random_stress(rng, 0.6)
        rows.append(_stress_row(0.1 * j, stress, (1.0, 1.0, 1.0)))
        references.append(stress)
    path = tmp_path / "target.dat"
    _write_target(path, rows)
    target = digitalfilter.read_target(path, nj=5)
    for col, stress in enumerate(references):
        amat = target.amat[:, :, col]
        assert np.all(amat == np.tril(amat))                             # 下三角
        recovered = amat @ amat.T
        np.testing.assert_allclose(recovered, stress, rtol=1e-12, atol=1e-12)


def test_plan_kernels_normalized_and_tail_truncated(tmp_path):
    rows = [_stress_row(0.0, np.diag([1.0, 1.0, 1.0]), (1.0, 1.0, 1.0)),
            _stress_row(0.5, np.diag([1.0, 1.0, 1.0]), (1.0, 2.0, 1.5))]
    path = tmp_path / "target.dat"
    _write_target(path, rows)
    target = digitalfilter.read_target(path, nj=2)
    dy, dz, tail = np.array([0.5, 0.5]), 0.1, 1e-6
    plan = digitalfilter.build_plan(target, dy=dy, dz=dz, nk=16, u0=1.0)
    np.testing.assert_allclose(np.sum(plan.by ** 2, axis=-1), 1.0, rtol=1e-13)   # 每行平方和 1
    np.testing.assert_allclose(np.sum(plan.bz ** 2, axis=-1), 1.0, rtol=1e-13)
    n = np.arange(-400, 401)
    for j in range(2):                                                   # 核尾的占比不超过 tail
        b_y = np.exp(-math.pi * np.abs(n) * dy[j] / target.length[1, j])
        assert np.sum(b_y[np.abs(n) > plan.half] ** 2) / np.sum(b_y ** 2) <= tail
        b_z = np.exp(-math.pi * np.abs(n) * dz / target.length[2, j])
        assert np.sum(b_z[np.abs(n) > plan.half] ** 2) / np.sum(b_z ** 2) <= tail


def test_spanwise_wrap_merging_keeps_unit_variance(tmp_path):
    path = tmp_path / "target.dat"
    _write_target(path, [_stress_row(0.0, np.diag([1.0, 1.0, 1.0]), (1.0, 1.0, 2.0))])
    target = digitalfilter.read_target(path, nj=1)
    nk = 10
    plan = digitalfilter.build_plan(target, dy=np.array([1.0]), dz=0.1, nk=nk, u0=1.0)
    # Lz/dz = 20，半宽自适应后是 44，比周期 10 大得多：很多个 n 落到同一个 q 上。
    assert plan.half > nk
    rng = np.random.default_rng(7)
    x = rng.normal(size=(20000, nk))                                     # 20 万个独立样本
    w = plan.bz[0, 0]
    merged = sum(w[q] * np.roll(x, -q, axis=1) for q in range(nk))       # 按周期下标合并的
    assert 0.9 < np.var(merged) < 1.1
    nn = np.arange(-plan.half, plan.half + 1)
    b = np.exp(-math.pi * np.abs(nn) * 0.1 / target.length[2, 0])
    b /= np.sqrt(np.sum(b ** 2))
    naive = sum(b[q] * np.roll(x, -q, axis=1) for q in nn)               # 不合并直接卷
    assert np.var(naive) > 2.0                                           # 这个数大约是 2.5


def _reference_advance(inlet, state, dt):
    """NumPy 的参考实现：老老实实按五步算一遍（随机场还是用 jax 生成，保证同一个 key）。"""
    plan = inlet.plan
    nj, nk, half = plan.nj, plan.nk, plan.half
    by = np.asarray(plan.by, dtype=np.float64)
    bz = np.asarray(plan.bz, dtype=np.float64)
    amat = np.asarray(plan.amat, dtype=np.float64)
    tau = np.asarray(plan.tau, dtype=np.float64)
    gaps = np.asarray(plan.gaps, dtype=np.float64)
    mean = np.asarray(inlet.mean, dtype=np.float64)
    rho_m, u_m, v_m, w_m, t_m = (mean[index][:, None] for index in range(5))   # 每行沿 k 广播
    cv = inlet.cv
    chi = inlet.temperature

    key, subkey = jax.random.split(state.key)
    rf = np.asarray(jax.random.normal(subkey, (3, nj + 2 * half, nk), dtype=jnp.float64))

    rfy = np.zeros((3, nj, nk))                                          # 1+2. 法向、展向
    for m in range(3):
        for j in range(nj):
            for i in range(nj + 2 * half):
                rfy[m, j] += by[m, j, i] * rf[m, i]
    f = np.zeros((3, nj, nk))
    for m in range(3):
        for j in range(nj):
            for q in range(nk):
                f[m, j] += bz[m, j, q] * np.roll(rfy[m, j], -q)

    a = np.exp(-np.pi * dt / (2.0 * tau))                                # 3. 时间递推
    c = np.sqrt(-np.expm1(-np.pi * dt / tau))
    vf_old = np.asarray(state.vf, dtype=np.float64)
    vf = np.zeros_like(rfy)
    for m in range(3):
        for j in range(nj):
            for k in range(nk):
                vf[m, j, k] = a[j] * vf_old[m, j, k] + c[j] * f[m, j, k]

    uf = np.zeros_like(vf)                                               # 4. Cholesky、入口面
    for m in range(3):
        for l in range(3):
            for j in range(nj):
                uf[m, j] += amat[m, l, j] * vf[l, j]
    u = u_m + uf[0]
    v = v_m + uf[1]
    w = w_m + uf[2]
    t = t_m - chi * (inlet.gamma - 1.0) * inlet.ama ** 2 * u_m * uf[0]
    rho = rho_m * t_m / t
    plane = _primitives_to_cons(np.stack([rho, u, v, w, t]), cv)

    old = np.asarray(state.history, dtype=np.float64)                    # 5. 搬鬼胞历史：
    old_vel = old[1:4] / old[0]                                          #    速度和温度线性插值，
    old_t = (old[4] / old[0] - 0.5 * np.sum(old_vel ** 2, axis=0)) / cv  #    密度由行压力反算
    layers = [np.stack([rho, u, v, w, t])]
    for g in (1, 2, 3):
        frac = plan.u0 * dt / gaps[g - 1]
        vel_g = old_vel[:, g] + frac * (old_vel[:, g - 1] - old_vel[:, g])
        t_layer = old_t[g] + frac * (old_t[g - 1] - old_t[g])
        layers.append(np.stack([rho_m * t_m / t_layer,
                                vel_g[0], vel_g[1], vel_g[2], t_layer]))
    new_pr = np.stack(layers[1:], axis=1)                 # (5, 3, nj, nk) 第 1..3 层
    history = np.zeros((5, 4, nj, nk))
    history[:, 0] = plane
    for g in (1, 2, 3):
        history[:, g] = _primitives_to_cons(new_pr[:, g - 1], cv)
    return key, vf, plane, history


@pytest.mark.parametrize("chi", [0.0, 0.5])
def test_advance_matches_numpy_reference(tmp_path, chi):
    inlet = _make_inlet(tmp_path, chi)
    state = digitalfilter.initial_state(inlet, seed=42)
    mean = np.asarray(inlet.mean)
    pr = np.zeros((5, 4, inlet.plan.nj, inlet.plan.nk))  # 手造的四层历史：每层温度不同，密度按行
    for g in range(4):                                   # 压力给（每层 rho*T == rho_mean*T_mean）
        pr[4, g] = mean[4][:, None] * (1.0 - 0.03 * g)
        pr[0, g] = mean[0][:, None] * mean[4][:, None] / pr[4, g]
        pr[1, g] = mean[1][:, None] + 0.2 * g
        pr[2, g] = 0.05 * (g - 1.5)
        pr[3, g] = -0.02 * g
    history = jnp.asarray(_primitives_to_cons(pr, inlet.cv))
    state = digitalfilter.State(vf=state.vf, key=state.key, history=history)
    dt = 0.01
    vf_j, key_j, history_j, plane_jax, t_row_min = _jit_advance(inlet)(
        jnp.asarray(state.vf), state.key, jnp.asarray(state.history), dt)
    key_ref, vf_ref, plane_ref, history_ref = _reference_advance(inlet, state, dt)
    np.testing.assert_allclose(np.asarray(vf_j), vf_ref, rtol=1e-10)
    np.testing.assert_array_equal(digitalfilter.key_data(key_j),               # key_data 相同
                                  digitalfilter.key_data(key_ref))
    np.testing.assert_allclose(np.asarray(plane_jax), plane_ref, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(history_j), history_ref, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(t_row_min),                       # 每行沿 k 的最小温度
                               _cons_to_primitives(plane_ref, inlet.cv)[4].min(axis=-1),
                               rtol=1e-10)


def test_time_recursion_coefficients():
    for ratio in (1e-8, 1e-3, 0.02, 0.2, 2.0):
        a, c = digitalfilter._time_coeffs(ratio * 2.0, 2.0)              # dt/tau = ratio
        np.testing.assert_allclose(float(a) ** 2 + float(c) ** 2, 1.0, rtol=1e-12)
    small = digitalfilter._time_coeffs(1e-8 * 2.0, 2.0)                  # dt/tau = 1e-8
    assert float(small[1]) != 0.0


@pytest.mark.parametrize("chi", [0.0, 1.0])
def test_inlet_plane_formulas(tmp_path, chi):
    inlet = _make_inlet(tmp_path, chi)
    state = digitalfilter.initial_state(inlet, seed=7)
    new_state, plane, t_row_min = digitalfilter.advance(inlet, state, 0.01)
    pr = _cons_to_primitives(np.asarray(plane), inlet.cv)
    mean = np.asarray(inlet.mean)
    amat = np.asarray(inlet.plan.amat)
    uf0 = np.einsum("lj,ljk->jk", amat[0], np.asarray(new_state.vf))     # 流向脉动
    if chi == 0.0:                                                       # rho 和 T 等于均值
        np.testing.assert_allclose(pr[0], np.broadcast_to(mean[0][:, None], pr[0].shape),
                                   rtol=1e-15)
        np.testing.assert_allclose(pr[4], np.broadcast_to(mean[4][:, None], pr[4].shape),
                                   rtol=1e-15)
    else:                                                                # T 是公式值
        expected_t = mean[4][:, None] - chi * (inlet.gamma - 1.0) * inlet.ama ** 2 \
            * mean[1][:, None] * uf0
        np.testing.assert_allclose(pr[4], np.broadcast_to(expected_t, pr[4].shape), rtol=1e-12)
    np.testing.assert_allclose(pr[0] * pr[4],                             # 压力不变
                               np.broadcast_to((mean[0] * mean[4])[:, None], pr[0].shape),
                               rtol=1e-12)
    np.testing.assert_allclose(np.asarray(t_row_min), pr[4].min(axis=-1), rtol=1e-12)


def test_history_shift_matches_hand_computation(tmp_path):
    rows = [[0.1 * j, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0] for j in range(6)]
    path = tmp_path / "target.dat"
    _write_target(path, rows)                                            # 应力全 0：脉动为 0
    target = digitalfilter.read_target(path, nj=6)
    plan = replace(digitalfilter.build_plan(target, dy=np.full(6, 0.5), dz=0.5, nk=8, u0=1.0),
                   gaps=(0.5, 1.0, 2.0))
    mean = np.zeros((5, 6))
    mean[0] = 1.0
    mean[1] = 0.8
    mean[4] = 1.0
    inlet = digitalfilter.Inlet(plan=plan, mean=jnp.asarray(mean), gamma=1.4, ama=0.8,
                                temperature=0.0)
    state = digitalfilter.initial_state(inlet, seed=11)
    nj, nk = plan.nj, plan.nk
    pr = np.zeros((5, 4, nj, nk))   # 四层原始量都不同：温度各层不同、密度按行压力给（rho*T = 1）
    for g in range(4):
        pr[4, g] = 1.0 + 0.05 * g
        pr[0, g] = 1.0 / pr[4, g]              # rho_mean*T_mean = 1，密度由行压力反算
        pr[1, g] = 0.05 * (g + 1)
        pr[2, g] = 0.01 * (g + 1)
        pr[3, g] = -0.02 * (g + 1)
    history = jnp.asarray(_primitives_to_cons(pr, inlet.cv))
    state = digitalfilter.State(vf=state.vf, key=state.key, history=history)
    new_state, plane, _ = digitalfilter.advance(inlet, state, dt=0.05)   # u0*dt/gaps = .1/.05/.025
    got = np.asarray(new_state.history)
    fracs = 1.0 * 0.05 / np.array([0.5, 1.0, 2.0])
    expected_pr = pr.copy()  # 手算：速度和温度线性插值，密度 = rho_mean*T_mean / T = 1 / T
    for g in (1, 2, 3):
        frac = fracs[g - 1]
        expected_pr[1:4, g] = pr[1:4, g] + frac * (pr[1:4, g - 1] - pr[1:4, g])
        expected_pr[4, g] = pr[4, g] + frac * (pr[4, g - 1] - pr[4, g])
        expected_pr[0, g] = 1.0 / expected_pr[4, g]
    expected = _primitives_to_cons(expected_pr, inlet.cv)
    np.testing.assert_allclose(got[:, 0], np.asarray(plane), rtol=1e-15) # 新的最外层是入口面
    np.testing.assert_allclose(got[:, 1:], expected[:, 1:], rtol=1e-12)  # 最里面三层手算对上
    for g in range(4):                                                   # rho*T 守住了
        layer = _cons_to_primitives(got[:, g], inlet.cv)
        np.testing.assert_allclose(layer[0] * layer[4], 1.0, atol=1e-12)


def test_statistics_of_generated_fluctuations(tmp_path):
    rng = np.random.default_rng(2026)
    nj, nk = 6, 64
    rows, stresses = [], []
    for j in range(nj):
        stress = np.zeros((3, 3)) if j == 0 else _random_stress(rng, 0.5)   # 第 0 行应力全 0
        stresses.append(stress)
        rows.append(_stress_row(0.1 * j, stress, (2.0, 1.0 + 0.2 * j, 1.0)))
    path = tmp_path / "target.dat"
    _write_target(path, rows)
    target = digitalfilter.read_target(path, nj)
    dy, dz, u0, dt = np.full(nj, 0.5), 0.2, 1.0, 0.04    # Lz/dz = 5；tau = Lx/u0 = 2 → dt/tau = 0.02
    plan = replace(digitalfilter.build_plan(target, dy=dy, dz=dz, nk=nk, u0=u0),
                   gaps=(1.0, 1.0, 1.0))
    mean = np.zeros((5, nj))
    mean[0] = 1.0
    mean[1] = 1.0
    mean[4] = 1.0
    inlet = digitalfilter.Inlet(plan=plan, mean=jnp.asarray(mean), gamma=1.4, ama=0.8,
                                temperature=0.0)
    state = digitalfilter.initial_state(inlet, seed=1234)
    amat = jnp.asarray(plan.amat)
    jc = nj // 2
    steps = 40000   # a≈0.969，积分自相关时间约 63 步；展向 64 个点里独立的只有 6 个上下，多跑

    # 40000 步和累加都在显卡上（jax.lax.scan），跑完再取回：逐步同步回主机太慢（2026-12-05）
    def body(carry, _):
        vf, key, history = carry
        new_state, _, _ = digitalfilter.advance(
            inlet, digitalfilter.State(vf=vf, key=key, history=history), dt)
        uf = jnp.einsum("mlj,ljk->mjk", amat, new_state.vf)   # 乘完 Cholesky 的速度脉动
        flat = uf[:, jc, :]                                   # (3, nk) 中心行
        center = uf[:, jc, nk // 2]                           # (3,) 中间那个点
        vf0 = new_state.vf[0]                                 # (nj, nk) 乘 Cholesky 以前的第 0 分量
        return (new_state.vf, new_state.key, new_state.history), (
            uf.sum(axis=-1),                                  # 均值用：Σ_k uf
            jnp.einsum("mjk,njk->mnj", uf, uf),               # 协方差用：Σ_k uf_m uf_n
            jnp.sum(flat ** 2),                               # 展向：平方和
            jnp.sum(flat * jnp.roll(flat, -1, axis=-1)),      # 展向：滞后 1 的分子
            jnp.sum(flat * jnp.roll(flat, -2, axis=-1)),      # 展向：滞后 2 的分子
            jnp.sum(vf0[jc] ** 2),                            # 法向：中心行（乘 Cholesky 以前）
            jnp.sum(vf0[jc + 1] ** 2),                        # 法向：相邻行
            jnp.sum(vf0[jc] * vf0[jc + 1]),                   # 法向：分子
            center)                                           # 时间相关用

    (_, _, _), (sum_uf, sum_ufuf, span_sq, span1, span2, norm_sq0, norm_sq1, norm_num,
                centers) = jax.lax.scan(body, (state.vf, state.key, state.history),
                                        xs=None, length=steps)
    sum_uf = np.asarray(sum_uf).sum(axis=0)                       # (3, nj) scan 的输出是逐步的，对时间求和
    sum_ufuf = np.asarray(sum_ufuf).sum(axis=0)                   # (3, 3, nj)
    span_sq, span1, span2 = float(np.sum(span_sq)), float(np.sum(span1)), float(np.sum(span2))
    norm_sq0, norm_sq1, norm_num = (float(np.sum(norm_sq0)), float(np.sum(norm_sq1)),
                                    float(np.sum(norm_num)))
    centers = np.asarray(centers)                                 # (steps, 3)
    time_num = float(np.sum(centers[1:] * centers[:-1]))
    time_cur = float(np.sum(centers[1:] ** 2))
    time_prev = float(np.sum(centers[:-1] ** 2))

    # 均值接近 0：阈值 0.05 乘该行应力的最大对角元，最小 1e-3。
    sample_mean = sum_uf / (steps * nk)                                      # (3, nj)
    for j in range(nj):
        tol = max(0.05 * float(np.max(np.diag(stresses[j]))), 1e-3)
        assert np.all(np.abs(sample_mean[:, j]) <= tol), (j, sample_mean[:, j])

    # 六个协方差对上目标：容差 max(相对 10%, 目标最大对角元的 5%)。
    cov = sum_ufuf / (steps * nk)                                            # (3, 3, nj)
    for j in range(nj):
        stress, maxdiag = stresses[j], float(np.max(np.diag(stresses[j])))
        for m in range(3):
            for n in range(3):
                tol = max(0.10 * abs(stress[m, n]), 0.05 * maxdiag)
                assert abs(cov[m, n, j] - stress[m, n]) <= tol, \
                    (j, m, n, cov[m, n, j], stress[m, n])

    # 展向相关：滞后 1 和 2，等于 bz 那一行的离散自相关。
    w = plan.bz[0, jc]
    for lag, num in ((1, span1), (2, span2)):
        empirical = num / span_sq
        expected = sum(w[q] * w[(q + lag) % nk] for q in range(nk)) / np.sum(w ** 2)
        assert abs(empirical - expected) < 0.03, (lag, empirical, expected)

    # 法向相关：中心行和相邻行，滞后 1 个点（用 vf 的第 0 分量；期望是两个核的互相关）。
    empirical = norm_num / math.sqrt(norm_sq0 * norm_sq1)
    b0, b1 = plan.by[0, jc], plan.by[0, jc + 1]
    expected = float(np.dot(b0, b1)) / math.sqrt(float(np.dot(b0, b0)) * float(np.dot(b1, b1)))
    assert abs(empirical - expected) < 0.05, (empirical, expected)

    # 时间相关：中心行中间那个点，滞后 1 步的相关系数等于 a。
    empirical = time_num / math.sqrt(time_cur * time_prev)
    a = digitalfilter._time_coeffs(dt, float(plan.tau[jc]))[0]
    assert abs(empirical - float(a)) < 0.03, (empirical, float(a))

    # 壁面那一行（应力全 0）的 uf 全是 0。
    assert np.all(sum_uf[:, 0] == 0.0)
    assert np.all(sum_ufuf[:, :, 0] == 0.0)


def test_fp32_run_and_recursion_coefficients(tmp_path):
    """关掉 x64：initial_state 的数组是 float32，jit 的 advance 能跑；dt/tau 很小时 c 不为 0。

    FP32 下 expm1 保住低位：c² = -expm1(-pi*dt/tau)，dt/tau = 1e-8 时 c 约 1.8e-4；
    写成 sqrt(1 - exp(...)) 就丢成 0 了，脉动就不会随时间更新。
    """
    config.disable_x64()
    try:
        path = tmp_path / "target.dat"
        _write_target(path, [_stress_row(0.0, np.diag([1.0, 1.0, 1.0]), (1.0, 1.0, 1.0))])
        target = digitalfilter.read_target(path, nj=1)
        plan = replace(digitalfilter.build_plan(target, dy=np.array([0.5]), dz=0.5, nk=8, u0=1.0),
                       gaps=(0.5, 0.5, 0.5))
        mean = np.zeros((5, 1))
        mean[0] = 1.0
        mean[1] = 1.0
        mean[4] = 1.0
        inlet = digitalfilter.Inlet(plan=plan, mean=jnp.asarray(mean), gamma=1.4, ama=0.8,
                                    temperature=0.0)
        assert inlet.mean.dtype == jnp.float32
        state = digitalfilter.initial_state(inlet, seed=5)
        assert state.vf.dtype == jnp.float32 and state.history.dtype == jnp.float32
        step = jax.jit(lambda vf, key, history: digitalfilter.advance(
            inlet, digitalfilter.State(vf=vf, key=key, history=history), 1e-4))
        new_state, plane, t_row_min = step(state.vf, state.key, state.history)
        assert new_state.vf.dtype == jnp.float32
        assert plane.dtype == jnp.float32 and t_row_min.dtype == jnp.float32
        assert np.all(np.isfinite(np.asarray(plane)))
        a, c = digitalfilter._time_coeffs(jnp.float32(1e-8) * 2.0, 2.0)   # dt/tau = 1e-8
        assert float(c) != 0.0 and 0.0 < float(a) ** 2 + float(c) ** 2 < 1.0 + 1e-6
    finally:
        config.enable_x64()
