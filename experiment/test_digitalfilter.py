"""数字滤波湍流入口的生成器（V1.0 计划 Step 7）：目标文件、卷积核、时间递推和鬼胞历史的搬运。

锁八件事：
  1. read_target：带表头的列文件逐点读进来，六个应力、三个长度和 y 都对得上；壁面整行 0 也行
     （amat 那一列是 0）；行数不等于 nj（不插值）、列数不够、长度尺度不大于 0、应力不是半正定、
     文件不存在，各自报 SetupError，消息里带着关键的那句话；
  2. Cholesky：随机的对称正定矩阵，A @ A.T 等于原矩阵；
  3. 卷积核：by、bz 每行平方和是 1，核尾的平方和占比不超过 tail（拉伸的网格上按实际距离选出来的
     半宽逐点核过，再减 1 就超；等距时等于闭式解；恰好等于上限 5000 的要通过）；展向点数少于相关
     长度时按周期下标合并（nk=10、Lz/dz=20：合并的方差是 1，不合并明显不是 1，约 2.5）；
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
    rows = [_stress_row(0.0, np.zeros((3, 3)), (1.0, 1.0, 1.0))]
    for j in range(5):
        rows.append(_stress_row(0.1 * (j + 1), _random_stress(rng, 0.4),
                                (1.0 + 0.2 * (j + 1), 1.0, 1.0 + 0.1 * (j + 1))))
    path = tmp_path / "target.dat"
    _write_target(path, rows)
    target = digitalfilter.read_target(path, nj=6)
    dn = np.full((6, 8), 0.5)
    s = _along_j(np.arange(6) * 0.5, 8)          # 沿 j 等距的累计弧长
    arc = np.tile(np.arange(8) * 0.5, (6, 1))
    period = np.full(6, 4.0)
    gap = np.full((3, 6, 8), 0.5)
    plan = digitalfilter.build_plan(target, dn, s, arc, period, gap, 8, 1.0)
    mean = np.zeros((5, 6))
    mean[0] = 1.0
    mean[1] = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    mean[4] = [1.0, 0.99, 0.98, 0.97, 0.96, 0.95]
    return digitalfilter.Inlet(plan=plan, mean=jnp.asarray(mean), gamma=1.4, ama=0.8,
                               temperature=chi)


def _along_j(values, nk):
    """沿 j 的一个量（每个 j 一个值）铺成 (nj, nk)，沿 k 不变。"""
    values = np.asarray(values, dtype=np.float64)
    return np.broadcast_to(values[:, None], (values.shape[0], nk))


def _jit_advance(inlet):
    """把 advance 包成 jit 的：inlet 闭包在外面，数组直接过边界（State 在里面装配）。"""

    @jax.jit
    def step(vf, key, history, dt):
        state, plane, bad = digitalfilter.advance(
            inlet, digitalfilter.State(vf=vf, key=key, history=history), dt)
        return state.vf, state.key, state.history, plane, bad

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


def test_rank_deficient_stress_reads_and_zero_pivot_cross_terms_are_rejected(tmp_path):
    """合法的秩亏行（ww=0 且 uw=vw=0）和整行全 0 照旧能读，A @ A.T 等于原矩阵；
    主元为 0 的列还剩交叉分量（uu=0、uv=1，有负特征值）不再放行。"""
    legal = [_stress_row(0.0, np.zeros((3, 3)), (1.0, 1.0, 1.0)),
             _stress_row(0.5, [[1.0, 0.5, 0.0], [0.5, 0.25, 0.0], [0.0, 0.0, 0.0]],
                         (1.0, 1.0, 1.0))]
    path = tmp_path / "legal.dat"
    _write_target(path, legal)
    target = digitalfilter.read_target(path, nj=2)
    for col in range(2):
        amat = target.amat[:, :, col]
        np.testing.assert_allclose(amat @ amat.T, target.stress[:, :, col],
                                   rtol=1e-12, atol=1e-12)
    illegal = tmp_path / "illegal.dat"
    for scale in (1.0, 1e-11, 1e6):      # 整体缩小或放大，都还是同一个非法矩阵：容差按这一行的量级定
        bad_matrix = scale * np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        _write_target(illegal, [_stress_row(0.0, bad_matrix, (1.0, 1.0, 1.0))])
        with pytest.raises(SetupError, match="positive semidefinite"):
            digitalfilter.read_target(illegal, nj=1)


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


def _uniform_plan(tmp_path, nj=6, nk=16, dy=0.1, dz=0.05, ly=0.5, lz=1.0, stress=1e-4):
    """等距的小算例：dn 常数、arc 线性、period 常数；ly/lz 来自目标文件。"""
    rows = [_stress_row(0.1 * j, np.diag([stress, stress, stress]), (1.0, ly, lz))
            for j in range(nj)]
    path = tmp_path / "uniform.dat"
    _write_target(path, rows)
    target = digitalfilter.read_target(path, nj=nj)
    dn = np.full((nj, nk), dy)
    s = _along_j(np.arange(nj) * dy, nk)
    arc = np.tile(np.arange(nk) * dz, (nj, 1))
    period = np.full(nj, nk * dz)
    gap = np.full((3, nj, nk), dz)
    plan = digitalfilter.build_plan(target, dn, s, arc, period, gap, nk, 1.0)
    # 均匀间距：首点和末点的圆弧距离 = 一个步长（它们是相邻的）
    assert np.allclose(plan.period, nk * dz, rtol=1e-14)
    assert np.allclose(plan.arc[:, -1], (nk - 1) * dz, rtol=1e-14)
    return plan, dn, dz


def _old_filter(rf, dy, dz, ly, lz, half_y, half_z, nj, nk):
    """照旧公式（法向带状矩阵 + 展向按周期下标合并）现算一份，给等距的对照用。

    法向用 ``half_y``，展向用 ``half_z``（旧代码里 half 是两个方向共享的 max；新代码里
    展向不截断，闭式已经加满，所以对照的展向半宽要给足够大让旧公式也不截断）。"""
    n_y = np.arange(-half_y, half_y + 1)
    by = np.zeros((3, nj, nj + 2 * half_y))
    for j in range(nj):
        b = np.exp(-math.pi * np.abs(n_y) * dy / ly[j])
        b /= np.sqrt(np.sum(b * b))
        by[:, j, j + half_y + n_y] = b
    rfy = np.einsum("mji,mik->mjk", by, rf)
    n_z = np.arange(-half_z, half_z + 1)
    f = np.zeros_like(rfy)
    for j in range(nj):
        b = np.exp(-math.pi * np.abs(n_z) * dz / lz[j])
        w = np.zeros(nk)
        np.add.at(w, n_z % nk, b)
        w /= np.sqrt(np.sum(w * w))
        for q in range(nk):
            f[:, j] += w[q] * np.roll(rfy[:, j], -q, axis=-1)
    return f


def _closed_form_half(ratio, tail=1e-6):
    """等距核 ``exp(-pi*|n|*ratio)`` 按闭式选的半宽：核尾（``|n| > half``）的平方和占比不超过
    ``tail``（全部平方和 ``(1+q)/(1-q)``、尾巴 ``2*q**(half+1)/(1-q)``，``q = exp(-2*pi*ratio)``）。
    程序以前就按它选；现在按实际距离选，只在等距的网格上和它对得上。"""
    s = 2.0 * math.pi * ratio
    q = math.exp(-s)
    return max(1, math.ceil(math.log(tail * (1.0 + q) / 2.0) / -s) - 1)


def test_uniform_filter_matches_the_old_banded_and_merged_kernels(tmp_path):
    """等距的小算例：jit 里现算的核和照旧公式是同一份——法向等于现在的带状矩阵，半宽等于
    闭式解；展向的半宽（44）大于周期点数（16），按周期下标合并的核就是闭式的满镜像和。"""
    plan, dy, dz = _uniform_plan(tmp_path, nj=6, nk=16, dy=0.1, dz=0.05, ly=0.5, lz=1.0)
    assert plan.half == 11 == _closed_form_half(0.1 / 0.5)   # 只由法向定：dy/ly = 0.2、tail=1e-6
    rng = np.random.default_rng(11)
    rf = rng.normal(size=(3, plan.nj + 2 * plan.half, plan.nk))
    new = np.asarray(digitalfilter._spatial_filter(
        jnp.asarray(rf), jnp.asarray(plan.s), jnp.asarray(plan.dn), jnp.asarray(plan.ly), jnp.asarray(plan.arc),
        jnp.asarray(plan.period), jnp.asarray(plan.lz), plan.half))
    old = _old_filter(rf, float(dy.flat[0]), dz, np.asarray(plan.ly), np.asarray(plan.lz),
                      plan.half, max(_closed_form_half(dz / 1.0), plan.nk), plan.nj, plan.nk)
    np.testing.assert_allclose(new, old, rtol=1e-3, atol=1e-3)


def test_spanwise_wrap_keeps_unit_variance(tmp_path):
    """周期回绕：nk=10、Lz/dz=20 时很多个 n 落到同一个周期点上——闭式的满镜像和
    （按 k 归一化）让滤波输出的方差是 1，不是不合并时的 2.5。"""
    plan, _, _ = _uniform_plan(tmp_path, nj=2, nk=10, dy=1.0, dz=0.05, ly=1.0, lz=1.0)
    # Lz/dz = 20：相邻点的相关长度跨过周期，镜像闭式把所有 wrap 的贡献都加满。
    key = jax.random.key(7)
    samples = []
    for _ in range(2000):
        key, subkey = jax.random.split(key)
        rf = jax.random.normal(subkey, (3, plan.nj + 2 * plan.half, plan.nk))
        samples.append(np.asarray(digitalfilter._spatial_filter(
            rf, jnp.asarray(plan.s), jnp.asarray(plan.dn), jnp.asarray(plan.ly), jnp.asarray(plan.arc),
            jnp.asarray(plan.period), jnp.asarray(plan.lz), plan.half)))
    out = np.stack(samples)                                   # (样本, 3, nj, nk)
    variance = out.var(axis=0)
    assert np.abs(variance - 1.0).max() < 0.1, (float(variance.min()), float(variance.max()))


def test_filter_on_stretched_geometry_keeps_unit_variance(tmp_path):
    """非等距：沿展向拉伸的 arc、随 k 变化的 dn（每行的核逐点不同）——滤波以后每个点的
    方差都在 1 附近。"""
    nj, nk = 3, 12
    rows = [_stress_row(0.1 * j, np.diag([1.0, 1.0, 1.0]), (1.0, 0.4, 0.8)) for j in range(nj)]
    path = tmp_path / "stretched.dat"
    _write_target(path, rows)
    target = digitalfilter.read_target(path, nj=nj)
    dz = 0.05 * (1.0 + 0.5 * np.arange(nk))                   # 沿展向拉伸
    arc = np.tile(np.concatenate([[0.0], np.cumsum(dz)[:-1]]), (nj, 1))
    period = np.full(nj, arc[0, -1] + dz[-1])
    dn = np.tile(0.05 + 0.05 * np.arange(nk) / (nk - 1), (nj, 1))
    s = _along_j(np.arange(nj) * 0.05, nk)                  # 沿 j 等距
    gap = np.full((3, nj, nk), 0.05)
    plan = digitalfilter.build_plan(target, dn, s, arc, period, gap, nk, 1.0)
    key = jax.random.key(13)
    samples = []
    for _ in range(400):
        key, subkey = jax.random.split(key)
        rf = jax.random.normal(subkey, (3, plan.nj + 2 * plan.half, plan.nk))
        samples.append(np.asarray(digitalfilter._spatial_filter(
            rf, jnp.asarray(plan.s), jnp.asarray(plan.dn), jnp.asarray(plan.ly), jnp.asarray(plan.arc),
            jnp.asarray(plan.period), jnp.asarray(plan.lz), plan.half)))
    out = np.stack(samples)
    variance = out.var(axis=0)                                # 每个点 (3, nj, nk) 的方差
    assert 0.7 < variance.min() and variance.max() < 1.4, \
        (float(variance.min()), float(variance.max()))


def test_build_plan_rejects_a_huge_kernel(tmp_path):
    """长度尺度相对网格间距太大：法向的半宽（只由法向定）要到 5000 才够，报 SetupError。"""
    rows = [_stress_row(0.01 * j, np.diag([1.0, 1.0, 1.0]), (1.0, 50.0, 0.1))
            for j in range(40)]
    path = tmp_path / "huge.dat"
    _write_target(path, rows)
    target = digitalfilter.read_target(path, nj=40)
    with pytest.raises(digitalfilter.SetupError,
                       match="needs a half width of"):
        digitalfilter.build_plan(target, np.full((40, 40), 0.01),
                                 _along_j(np.arange(40) * 0.01, 40),
                                 np.tile(np.arange(40) * 0.077, (40, 1)),
                                 np.full(40, 3.08), np.full((3, 40, 40), 0.077), 40, 1.0)


def test_half_width_at_exactly_the_limit_is_accepted():
    """半宽恰好等于上限（5000）的核要通过，要多一格才达标的才报错（sol 第 26 轮必改 1）。两个比值都是
    等距核按闭式解挑的：一个的半宽正好是 5000，另一个是 5001。"""
    nj, nk = 3, 2
    exactly = 0.0027631028 / (2.0 * math.pi)                # 闭式解：5000（4999 的核尾 1.0014e-6）
    beyond = 13.815510557964274 / 5001.0 / (2.0 * math.pi)  # 闭式解：5001（5000 的核尾 1.0014e-6）
    assert _closed_form_half(exactly) == 5000 and _closed_form_half(beyond) == 5001
    ly = np.full(nj, 1.0)
    half = digitalfilter._half_width(_along_j(np.arange(nj) * exactly, nk),
                                     np.full((nj, nk), exactly), ly, 1e-6)
    assert half == 5000
    with pytest.raises(digitalfilter.SetupError, match="needs a half width of 5000 or more"):
        digitalfilter._half_width(_along_j(np.arange(nj) * beyond, nk),
                                  np.full((nj, nk), beyond), ly, 1e-6)


def _tap_distance(plan, j, k, n):
    """点 (j, k) 到法向抽头 ``j+n`` 的实际距离，照定义算：抽头在域内是累计弧长的差；落在首行
    以外按首行的间距、末行以外按末行的间距往外延。"""
    nj = plan.nj
    s, dn = np.asarray(plan.s), np.asarray(plan.dn)
    if j + n < 0:
        return s[j, k] - s[0, k] + (-(j + n)) * dn[0, k]
    if j + n > nj - 1:
        return s[nj - 1, k] - s[j, k] + (j + n - (nj - 1)) * dn[nj - 1, k]
    return abs(s[j + n, k] - s[j, k])


def _missing_fraction(plan, j, k, half):
    """截掉的核尾（``|n| > half``）的平方和占整个核的比例：留着的抽头逐个加，两侧域外各是
    一条几何级数（每往外一步，权重的平方按 ``exp(-2*pi*dn/ly)`` 缩小）。"""
    ly = float(np.asarray(plan.ly)[j])
    dn = np.asarray(plan.dn)

    def weight2(n):
        return math.exp(-2.0 * math.pi * _tap_distance(plan, j, k, n) / ly)

    kept = sum(weight2(n) for n in range(-half, half + 1))
    below = weight2(-half - 1) / -math.expm1(-2.0 * math.pi * float(dn[0, k]) / ly)
    above = weight2(half + 1) / -math.expm1(-2.0 * math.pi * float(dn[-1, k]) / ly)
    return 1.0 - kept / (kept + below + above)


def test_half_width_meets_the_tail_target_on_a_stretched_grid(tmp_path):
    """半宽按实际距离选（sol 第 25 轮必改 2）：15 段从 0.01 起每段 1.3 倍、每行 Ly = 4·dn 的
    网格。按每个点自己的局部间距当等距核估，半宽是 9，最差的一点漏掉约 5% 的核平方和；按实际
    距离选出来的半宽让每个点的核尾占比都不超过 1e-6，再减 1 就有哪个点超了（选的是最小的）。
    等距的网格上两种选法一致（test_uniform_filter_matches…）。"""
    nj, nk = 16, 2
    edges = np.concatenate([[0.0], np.cumsum(0.01 * 1.3 ** np.arange(nj - 1))])
    spacing = np.gradient(edges)                              # 逐点的法向间距，沿 j 递增
    rows = [_stress_row(edges[j], np.diag([1.0, 1.0, 1.0]), (1.0, 4.0 * spacing[j], 0.5))
            for j in range(nj)]
    path = tmp_path / "stretched-half.dat"
    _write_target(path, rows)
    plan = digitalfilter.build_plan(
        digitalfilter.read_target(path, nj=nj), _along_j(spacing, nk), _along_j(edges, nk),
        np.tile(np.arange(nk) * 0.1, (nj, 1)), np.full(nj, nk * 0.1),
        np.full((3, nj, nk), 0.1), nk, 1.0)
    points = [(j, k) for j in range(nj) for k in range(nk)]
    local = _closed_form_half(0.25)                           # 局部间距当等距核：dn/Ly = 1/4
    assert local == 9 and plan.half > 9
    assert max(_missing_fraction(plan, j, k, local) for j, k in points) > 0.04
    worst = max(_missing_fraction(plan, j, k, plan.half) for j, k in points)
    assert worst <= 1e-6, worst
    shorter = max(_missing_fraction(plan, j, k, plan.half - 1) for j, k in points)
    assert shorter > 1e-6, shorter


def _reference_filter(rf, plan):
    """空间滤波的 NumPy 参考：法向按沿 j 的实际距离取权重（抽头落在域外时按首、末行的间距
    往外延拓），展向按圆弧距离把所有周期镜像加满。都是循环，照定义老老实实算。"""
    nj, nk, half = plan.nj, plan.nk, plan.half
    dn = np.asarray(plan.dn, dtype=np.float64)
    ly = np.asarray(plan.ly, dtype=np.float64)
    arc = np.asarray(plan.arc, dtype=np.float64)
    period = np.asarray(plan.period, dtype=np.float64)
    lz = np.asarray(plan.lz, dtype=np.float64)
    s_arc = np.asarray(plan.s, dtype=np.float64)
    rfy = np.zeros((3, nj, nk))
    norm = np.zeros((nj, nk))
    for n in range(-half, half + 1):
        tap = np.arange(nj) + n
        dist = np.empty((nj, nk))
        for j in range(nj):
            if tap[j] < 0:
                dist[j] = s_arc[j] - s_arc[0] + (-tap[j]) * dn[0]
            elif tap[j] > nj - 1:
                dist[j] = s_arc[nj - 1] - s_arc[j] + (tap[j] - (nj - 1)) * dn[nj - 1]
            else:
                dist[j] = np.abs(s_arc[tap[j]] - s_arc[j])
        weight = np.exp(-np.pi * dist / ly[:, None])
        rfy += weight[None] * rf[:, np.arange(nj) + half + n, :]
        norm += weight ** 2
    rfy /= np.sqrt(norm)[None]
    f = np.zeros((3, nj, nk))
    for j in range(nj):
        d = np.abs(arc[j][None, :] - arc[j][:, None])
        d = np.minimum(d, period[j] - d)
        w = np.exp(-np.pi * d / lz[j]) + np.exp(-np.pi * (period[j] - d) / lz[j])
        w = w / np.sqrt(np.sum(w ** 2, axis=1, keepdims=True))
        f[:, j] = rfy[:, j] @ w.T
    return f


def _reference_advance(inlet, state, dt):
    """NumPy 的参考实现：老老实实按五步算一遍（随机场还是用 jax 生成，保证同一个 key）。"""
    plan = inlet.plan
    nj, nk, half = plan.nj, plan.nk, plan.half
    amat = np.asarray(plan.amat, dtype=np.float64)
    tau = np.asarray(plan.tau, dtype=np.float64)
    gap = np.asarray(plan.gap, dtype=np.float64)
    mean = np.asarray(inlet.mean, dtype=np.float64)
    rho_m, u_m, v_m, w_m, t_m = (mean[index][:, None] for index in range(5))   # 每行沿 k 广播
    cv = inlet.cv
    chi = inlet.temperature

    key, subkey = jax.random.split(state.key)
    rf = np.asarray(jax.random.normal(subkey, (3, nj + 2 * half, nk), dtype=jnp.float64))
    f = _reference_filter(rf, plan)

    a = np.exp(-np.pi * dt / (2.0 * tau))                                # 3. 时间递推
    c = np.sqrt(-np.expm1(-np.pi * dt / tau))
    vf_old = np.asarray(state.vf, dtype=np.float64)
    vf = np.zeros_like(f)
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
        frac = plan.u0 * dt / gap[g - 1]                                 # (nj, nk) 逐点
        vel_g = old_vel[:, g] + frac * (old_vel[:, g - 1] - old_vel[:, g])
        t_layer = old_t[g] + frac * (old_t[g - 1] - old_t[g])
        layers.append(np.stack([rho_m * t_m / t_layer,
                                vel_g[0], vel_g[1], vel_g[2], t_layer]))
    new_pr = np.stack(layers[1:], axis=1)                 # (5, 3, nj, nk) 第 1..3 层
    history = np.zeros((5, 4, nj, nk))
    history[:, 0] = plane
    for g in (1, 2, 3):
        history[:, g] = _primitives_to_cons(new_pr[:, g - 1], cv)
    bad = (~np.isfinite(t)) | (t <= 0.0)                  # 温度逐点判：不大于 0 或不是有限数
    return key, vf, plane, history, bad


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
    vf_j, key_j, history_j, plane_jax, bad_j = _jit_advance(inlet)(
        jnp.asarray(state.vf), state.key, jnp.asarray(state.history), dt)
    key_ref, vf_ref, plane_ref, history_ref, bad_ref = _reference_advance(inlet, state, dt)
    np.testing.assert_allclose(np.asarray(vf_j), vf_ref, rtol=1e-10)
    np.testing.assert_array_equal(digitalfilter.key_data(key_j),               # key_data 相同
                                  digitalfilter.key_data(key_ref))
    np.testing.assert_allclose(np.asarray(plane_jax), plane_ref, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(history_j), history_ref, rtol=1e-10)
    assert not bad_ref.any() and not np.asarray(bad_j).any()   # 这个算例的温度都是正的：没有非法点


def test_normal_kernel_follows_the_real_distance_on_a_stretched_grid(tmp_path):
    """法向拉伸（行位置像 [0, 0.01, 0.02, 1.02] 那样一头密一头疏）：到每个抽头的权重按沿 j 的
    实际距离算，不是“这个点自己的间距 × 隔了几行”。逐位对着 NumPy 的参考实现；再量一下远处
    那一行的权重确实比按局部等距估的小得多。"""
    nj, nk = 4, 6
    rows = [_stress_row(0.0, np.diag([1.0, 1.0, 1.0]), (1.0, 0.1, 0.5)) for _ in range(nj)]
    path = tmp_path / "stretched-j.dat"
    _write_target(path, rows)
    target = digitalfilter.read_target(path, nj=nj)
    height = np.array([0.0, 0.01, 0.02, 1.02])
    dn = _along_j(np.gradient(height), nk)                    # 逐点的法向间距，沿 k 不变
    s = _along_j(height, nk)                                 # 沿 j 的累计弧长
    arc = np.tile(np.arange(nk) * 0.1, (nj, 1))
    plan = digitalfilter.build_plan(target, dn, s, arc, np.full(nj, nk * 0.1),
                                    np.full((3, nj, nk), 0.1), nk, 1.0)
    rng = np.random.default_rng(3)
    rf = rng.normal(size=(3, nj + 2 * plan.half, nk))
    new = np.asarray(digitalfilter._spatial_filter(
        jnp.asarray(rf), jnp.asarray(plan.s), jnp.asarray(plan.dn), jnp.asarray(plan.ly),
        jnp.asarray(plan.arc), jnp.asarray(plan.period), jnp.asarray(plan.lz), plan.half))
    np.testing.assert_allclose(new, _reference_filter(rf, plan), rtol=1e-12, atol=1e-15)
    # 第 2 行（高 0.02）到第 3 行（高 1.02）的实际距离是 1.0，按 Ly = 0.1 衰减到 exp(-10π)；
    # 按局部等距（间距 0.01 × 1 行）估会是 exp(-0.1π)，大了三十多个数量级。
    weight_real = math.exp(-math.pi * 1.0 / 0.1)
    weight_local = math.exp(-math.pi * 0.01 / 0.1)
    assert weight_real < 1e-13 and weight_local > 0.7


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
    new_state, plane, bad = digitalfilter.advance(inlet, state, 0.01)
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
    assert not np.asarray(bad).any() and bad.shape == pr[4].shape   # 温度都是正的有限数：没有非法点


def test_history_shift_matches_hand_computation(tmp_path):
    rows = [[0.1 * j, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0] for j in range(6)]
    path = tmp_path / "target.dat"
    _write_target(path, rows)                                            # 应力全 0：脉动为 0
    target = digitalfilter.read_target(path, nj=6)
    plan = digitalfilter.build_plan(
        target, np.full((6, 8), 0.5), _along_j(np.arange(6) * 0.5, 8),
        np.tile(np.arange(8) * 0.5, (6, 1)), np.full(6, 4.0),
        np.broadcast_to(np.array([0.5, 1.0, 2.0])[:, None, None], (3, 6, 8)), 8, 1.0)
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
    plan = digitalfilter.build_plan(
        target, np.full((nj, nk), 0.5), _along_j(np.arange(nj) * 0.5, nk),
        np.tile(np.arange(nk) * dz, (nj, 1)),
        np.full(nj, nk * dz), np.full((3, nj, nk), 1.0), nk, u0)
    ly_row = np.asarray(plan.ly)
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

    # 展向相关：滞后 1 和 2，等于行 jc 的展向核（两项镜像和，和程序里的一样；常数因子在比值里消掉）
    # 的离散自相关。
    period, lz_row = float(plan.period[jc]), float(plan.lz[jc])
    d = np.minimum(np.arange(nk) * dz, period - np.arange(nk) * dz)
    w = np.exp(-np.pi * d / lz_row) + np.exp(-np.pi * (period - d) / lz_row)
    for lag, num in ((1, span1), (2, span2)):
        empirical = num / span_sq
        expected = float(np.sum(w * np.roll(w, -lag)) / np.sum(w ** 2))
        assert abs(empirical - expected) < 0.03, (lag, empirical, expected)

    # 法向相关：中心行和相邻行，滞后 1 个点（用 vf 的第 0 分量；期望是两个核的互相关）。
    empirical = norm_num / math.sqrt(norm_sq0 * norm_sq1)

    def _normal_kernel(r):
        n = np.arange(-plan.half, plan.half + 1)
        qq = np.exp(-2 * np.pi * r)
        s = 1 + 2 * qq * (-np.expm1(-2 * np.pi * r * plan.half)) / (-np.expm1(-2 * np.pi * r))
        return np.exp(-np.pi * np.abs(n) * r) / np.sqrt(s)

    b0 = _normal_kernel(float(dy[jc]) / float(ly_row[jc]))
    b1 = _normal_kernel(float(dy[jc + 1]) / float(ly_row[jc + 1]))
    # 相邻行的核差一个格点的偏移：Σ b0[n]·b1[n-1]（不是简单 dot，两行的核不同时不一样）
    expected = float(np.dot(b0[1:], b1[:-1])) / \
        math.sqrt(float(np.dot(b0[1:], b0[1:])) * float(np.dot(b1[:-1], b1[:-1])))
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
        plan = digitalfilter.build_plan(
            target, np.full((1, 8), 0.5), np.zeros((1, 8)), np.tile(np.arange(8) * 0.5, (1, 1)),
            np.full(1, 4.0), np.full((3, 1, 8), 0.5), 8, 1.0)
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
        new_state, plane, bad = step(state.vf, state.key, state.history)
        assert new_state.vf.dtype == jnp.float32
        assert plane.dtype == jnp.float32 and bad.dtype == jnp.bool_
        assert np.all(np.isfinite(np.asarray(plane)))
        a, c = digitalfilter._time_coeffs(jnp.float32(1e-8) * 2.0, 2.0)   # dt/tau = 1e-8
        assert float(c) != 0.0 and 0.0 < float(a) ** 2 + float(c) ** 2 < 1.0 + 1e-6
    finally:
        config.enable_x64()
