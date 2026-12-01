"""WENO7/边界带 epsilon 的通量尺度换算测试（Step 4.9，Astra 2026-11-22 审查建议②）。

背景：CGNS 单块口径下 JAX 的分裂通量与 OCFD 差常数因子
``s_axis = ∏_{m≠axis}(N_m - 1)``（JAX dxs=1，OCFD hx=1/(N-1)）。
光顺指标是通量的二次式，因此 epsilon 需按方向除以 ``s²``。
干净 HEAD 定点复算（experiment/step49_clean_split_20261119）：主模板与
边界带同时换算后，(24,2,98) 点 rho_u 无粘 RHS 与 CUDA 差 1.04 → 2.65e-13。

锁四件事：
  1. 齐次性：du(s·f; ε) == s·du(f; ε/s²)——主模板与边界带都成立
     （等价于"JAX 用 ε/s² 复现 OCFD 用 ε 的权重"）；
  2. 缺省回归：不传 eps/band_eps 时与全局常量路径逐位相同；
  3. 显式 flux_scale 参数与"改全局常量"的诊断 hack 逐位一致；
  4. flux_scales_for 的口径推断：dxs=(1,1,1) 且带度量 → 逐轴 s；
     直角（无度量）与显式物理 dxs 不换算。
"""

import numpy as np

from opencfd_jax.src import config

config.enable_x64()

import jax.numpy as jnp  # noqa: E402

from opencfd_jax.src import schemes, solver  # noqa: E402
from opencfd_jax.src.fields import Grid  # noqa: E402
from opencfd_jax.src.schemes import (_BAND_EP, _WENO5_EPS, _WENO7_EPS,
                                     SOLVE_SCHEMES, flux_band_faces)  # noqa: E402
from opencfd_jax.src.solver import _rhs_along_axis, flux_scales_for  # noqa: E402


def _assert_scaled_equal(du_scaled, du_plain, s):
    """du 过零点时 rtol 逐点失效，按全场尺度归一判据：

    max|du(s·f; ε) - s·du(f; ε/s²)| / max|s·du(f; ε/s²)| <= 1e-12
    （FP64 舍入 ~1e-16，权重链放大后留两个量级余量）。
    """
    scaled = s * np.asarray(du_plain)
    diff = np.abs(np.asarray(du_scaled) - scaled)
    assert diff.max() <= 1e-12 * max(np.abs(scaled).max(), 1e-300), (
        f"scaled mismatch: max|diff|={diff.max():.3e}, "
        f"scale={np.abs(scaled).max():.3e}")


def _smooth_field(n, seed=0):
    """带梯度与近常值区的混合一维场（含鬼胞，长度 n+2*LAP）。"""
    rng = np.random.default_rng(seed)
    x = np.arange(n + 8, dtype=np.float64)
    f = 1.0 + 1e-3 * np.sin(0.3 * x) + 1e-4 * rng.standard_normal(x.size)
    f[20:26] = f[19]  # 一段常值区，让 epsilon 真正参与权重
    return jnp.asarray(f)


def test_weno7_main_template_homogeneity():
    """主模板：du(s·f; ε) == s·du(f; ε/s²)。"""
    s = 39.0 * 39.0  # plate i 向的另两轴 (N-1) 乘积
    f = _smooth_field(40)
    weno7 = SOLVE_SCHEMES["WENO7"]
    du_plain = weno7(f, f, 1.0, eps=_WENO7_EPS / (s * s))
    du_scaled = weno7(s * f, s * f, 1.0, eps=_WENO7_EPS)
    _assert_scaled_equal(du_scaled, du_plain, s)


def test_weno7_band_homogeneity():
    """边界带：du(s·f; ε, εb) == s·du(f; ε/s², εb/s²)，两侧带都覆盖。"""
    s = 39.0 * 39.0
    f = _smooth_field(40)
    weno7 = SOLVE_SCHEMES["WENO7"]
    du_plain = weno7(f, f, 1.0, bound=(1, 1),
                     eps=_WENO7_EPS / (s * s), band_eps=_BAND_EP / (s * s))
    du_scaled = weno7(s * f, s * f, 1.0, bound=(1, 1),
                      eps=_WENO7_EPS, band_eps=_BAND_EP)
    _assert_scaled_equal(du_scaled, du_plain, s)


def test_default_epsilon_unchanged():
    """缺省：不传 eps/band_eps 与传全局常量逐位相同。"""
    f = _smooth_field(40)
    weno7 = SOLVE_SCHEMES["WENO7"]
    np.testing.assert_array_equal(
        np.asarray(weno7(f, f, 1.0)),
        np.asarray(weno7(f, f, 1.0, eps=_WENO7_EPS)))
    # bound 路径：直接对 flux_band_faces 比较显式/缺省 band_eps
    f5 = jnp.stack([f] * 5)
    faces_def = flux_band_faces(f5, f5, f5, f5, lo=True, hi=True,
                                p_template=(-3, 3), m_template=(-3, 3),
                                m_boundary="p")
    faces_exp = flux_band_faces(f5, f5, f5, f5, lo=True, hi=True,
                                p_template=(-3, 3), m_template=(-3, 3),
                                m_boundary="p", band_eps=_BAND_EP)
    for a, b in zip(faces_def, faces_exp):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_flux_scale_param_matches_diagnostic_hack():
    """显式 flux_scale 与"改全局常量"的诊断 hack 逐位一致。

    守恒量从正密度、正温度的原始量构造（随机守恒量可能给出负内能，
    分裂时对负数开平方产生 NaN，使逐位断言假通过/假失败——Astra 复审）。
    """
    grid = Grid(12, 13, 14)
    rng = np.random.default_rng(1)
    sl = grid.inner()
    rho = 1.0 + 0.1 * rng.random((grid.nk, grid.nj, grid.ni))
    u = 0.01 * rng.random((grid.nk, grid.nj, grid.ni))
    v = 0.01 * rng.random((grid.nk, grid.nj, grid.ni))
    w = 0.01 * rng.random((grid.nk, grid.nj, grid.ni))
    temperature = 1.0 + 0.1 * rng.random((grid.nk, grid.nj, grid.ni))
    cv = 1.0 / (1.4 * 0.4 * 0.1 * 0.1)  # 1/(gamma*(gamma-1)*Ama^2)，Ama=0.1
    e = cv * temperature + 0.5 * (u * u + v * v + w * w)
    cons = np.zeros(grid.shape)
    cons[sl] = np.stack([rho, rho * u, rho * v, rho * w, rho * e])
    cons = jnp.asarray(cons)

    # axis=2 是计算方向 k（nxi=(ni,nj,nk)[axis]），尺度取另两轴 (ni-1)(nj-1)
    scale = (grid.ni - 1) * (grid.nj - 1)
    kw = dict(gamma=1.4, epsl_sw=0.0, bcs=("outflow",) * 3, dxs=(1.0, 1.0, 1.0),
              scheme="WENO7", bound=(1, 0))

    via_param = _rhs_along_axis(cons, 2, grid, flux_scale=scale, **kw)
    assert np.isfinite(np.asarray(via_param)).all(), "参数路径出现非有限值"

    eps0, band0 = schemes._WENO7_EPS, schemes._BAND_EP
    try:
        schemes._WENO7_EPS = eps0 / (scale * scale)
        schemes._BAND_EP = band0 / (scale * scale)
        via_hack = _rhs_along_axis(cons, 2, grid, **kw)
    finally:
        schemes._WENO7_EPS, schemes._BAND_EP = eps0, band0
    assert np.isfinite(np.asarray(via_hack)).all(), "hack 路径出现非有限值"

    np.testing.assert_array_equal(np.asarray(via_param), np.asarray(via_hack))
    # 且换算后确实不同于不换算（防止两侧同为缺省的假等价）
    no_scale = _rhs_along_axis(cons, 2, grid, **kw)
    assert np.isfinite(np.asarray(no_scale)).all()
    assert not np.array_equal(np.asarray(via_param), np.asarray(no_scale))


def test_flux_scales_for_inference():
    """口径推断：dxs=(1,1,1)+度量 → 逐轴 s；其余情形不换算。"""
    grid = Grid(11, 12, 13)
    metrics = {"Ajac": jnp.ones((grid.nk, grid.nj, grid.ni))}
    assert flux_scales_for(grid, (1.0, 1.0, 1.0), metrics) == (
        (12 - 1) * (13 - 1), (11 - 1) * (13 - 1), (11 - 1) * (12 - 1))
    assert flux_scales_for(grid, (1.0, 1.0, 1.0), None) is None
    assert flux_scales_for(grid, (0.1, 0.2, 0.3), metrics) is None


def test_fp32_scaled_weno7_finite_on_flat_templates():
    """FP32 + flux_scale：平坦/常值/出口量级模板都必须有限。

    stable 归一化（min(b)^k）：平坦模板防 ε⁶ 下溢（0/0）；出口量级模板
    防未归一化权重乘积溢出（真实 plate 出口模板曾达 ~1e88 > FP32 上限）。
    """
    grid = Grid(12, 13, 14)
    kw = dict(gamma=1.4, epsl_sw=0.0, bcs=("outflow",) * 3, dxs=(1.0, 1.0, 1.0),
              scheme="WENO7", bound=(1, 0))
    scale = (grid.ni - 1) * (grid.nj - 1)
    cv = 1.0 / (1.4 * 0.4 * 0.1 * 0.1)  # 合法常值态：rho=1、u=v=w=0、T=1
    constant = jnp.array([1.0, 0.0, 0.0, 0.0, cv], dtype=jnp.float32)
    rng = np.random.default_rng(7)
    big = np.zeros(grid.shape)  # 出口量级态：E~1e3、强跳变
    big[0], big[4] = 1.0, 1.0e3
    big[4][grid.inner()[1:]] += (rng.random(
        (grid.nk, grid.nj, grid.ni)) - 0.5) * 4.0e2
    for cons32 in (jnp.zeros(grid.shape, dtype=jnp.float32),
                   jnp.broadcast_to(constant[:, None, None, None], grid.shape),
                   jnp.asarray(big, dtype=jnp.float32)):
        du = _rhs_along_axis(cons32, 2, grid, flux_scale=scale, **kw)
        arr = np.asarray(du)
        assert arr.dtype == np.float32
        assert np.isfinite(arr).all(), "平坦/常值/出口量级模板出现非有限值"


def test_fp32_scaled_weno7_matches_fp64():
    """FP32(stable) 与 FP64 一致（rtol 按单精度舍入放宽到 1e-4）。"""
    grid = Grid(12, 13, 14)
    rng = np.random.default_rng(8)
    big = np.zeros(grid.shape)
    big[0], big[4] = 1.0, 1.0e3
    big[4][grid.inner()[1:]] += (rng.random(
        (grid.nk, grid.nj, grid.ni)) - 0.5) * 4.0e2
    kw = dict(gamma=1.4, epsl_sw=0.0, bcs=("outflow",) * 3, dxs=(1.0, 1.0, 1.0),
              scheme="WENO7", bound=(1, 0))
    scale = (grid.ni - 1) * (grid.nj - 1)
    du64 = np.asarray(_rhs_along_axis(jnp.asarray(big), 2, grid,
                                      flux_scale=scale, **kw))
    du32 = np.asarray(_rhs_along_axis(jnp.asarray(big, dtype=jnp.float32), 2,
                                      grid, flux_scale=scale, **kw))
    # 强跳变场下 FP32 舍入经 WENO 链放大；按全场尺度归一（实测 ~1.5e-6）
    assert np.abs(du32 - du64).max() <= 1e-4 * np.abs(du64).max()


def test_weno5_main_template_homogeneity():
    """WENO5 主模板同样满足 du(s·f; ε) == s·du(f; ε/s²)。"""
    s = 39.0 * 39.0
    f = _smooth_field(40)
    weno5 = SOLVE_SCHEMES["WENO5"]
    du_plain = weno5(f, f, 1.0, eps=_WENO5_EPS / (s * s))
    du_scaled = weno5(s * f, s * f, 1.0, eps=_WENO5_EPS)
    _assert_scaled_equal(du_scaled, du_plain, s)


def test_omp6_threshold_rescaled_by_flux_scale():
    """OMP6 的极值判据阈值按 s² 换算：开/关换算在近阈值场上结果不同且有限。"""
    grid = Grid(12, 13, 14)
    rng = np.random.default_rng(5)
    cons = np.zeros(grid.shape)
    sl = grid.inner()
    rho = 1.0 + 0.1 * rng.random((grid.nk, grid.nj, grid.ni))
    u = 0.01 * rng.random((grid.nk, grid.nj, grid.ni))
    e = 2.5 + 0.1 * rng.random((grid.nk, grid.nj, grid.ni))
    cons[sl] = np.stack([rho, rho * u, 0 * u, 0 * u, rho * e])
    cons = jnp.asarray(cons)
    scale = (grid.ni - 1) * (grid.nj - 1)
    # 关带：带也随 flux_scale 换算 band_eps，开着会让"thr 失效"的断言
    # 被带差异掩盖（Astra 复审）——本测试只隔离极值判据阈值
    kw = dict(gamma=1.4, epsl_sw=0.0, bcs=("outflow",) * 3, dxs=(1.0, 1.0, 1.0),
              scheme="OMP6-2", bound=None)
    with_scale = np.asarray(_rhs_along_axis(cons, 2, grid, flux_scale=scale, **kw))
    no_scale = np.asarray(_rhs_along_axis(cons, 2, grid, **kw))
    assert np.isfinite(with_scale).all() and np.isfinite(no_scale).all()
    assert not np.array_equal(with_scale, no_scale), "OMP6 thr 换算未生效"


def test_up7_band_eps_rescaled_by_flux_scale():
    """UP7 无主模板 epsilon，但其边界带 band_eps 随 s² 换算（开/关换算不同）。"""
    grid = Grid(12, 13, 14)
    rng = np.random.default_rng(9)
    cons = np.zeros(grid.shape)
    sl = grid.inner()
    rho = 1.0 + 0.1 * rng.random((grid.nk, grid.nj, grid.ni))
    u = 0.01 * rng.random((grid.nk, grid.nj, grid.ni))
    cons[sl] = np.stack([rho, rho * u, 0 * u, 0 * u, rho * 2.5])
    cons = jnp.asarray(cons)
    scale = (grid.ni - 1) * (grid.nj - 1)
    kw = dict(gamma=1.4, epsl_sw=0.0, bcs=("outflow",) * 3, dxs=(1.0, 1.0, 1.0),
              scheme="UP7", bound=(1, 0))
    with_scale = np.asarray(_rhs_along_axis(cons, 2, grid, flux_scale=scale, **kw))
    no_scale = np.asarray(_rhs_along_axis(cons, 2, grid, **kw))
    assert np.isfinite(with_scale).all() and np.isfinite(no_scale).all()
    # axis=2 是计算 k 向：带影响 k 0..3（输出轴序 (5,nk,nj,ni) 的轴 1）；
    # 带内行应有差异，带外行（k>=4，含 k=5 边界点）逐位相同
    assert not np.array_equal(with_scale[:, :4], no_scale[:, :4])
    np.testing.assert_array_equal(with_scale[:, 4:], no_scale[:, 4:])


def test_symbo_rejected_with_flux_scale():
    """WENO7-SYMBO 未接入换算：s≠1 时必须明确拒绝（不静默跑错口径）。"""
    grid = Grid(12, 13, 14)
    cons = jnp.ones(grid.shape)
    kw = dict(gamma=1.4, epsl_sw=0.0, bcs=("outflow",) * 3,
              dxs=(1.0, 1.0, 1.0), scheme="WENO7-SYMBO")
    import pytest as _pytest
    with _pytest.raises(ValueError, match="SYMBO"):
        _rhs_along_axis(cons, 2, grid, flux_scale=99.0, **kw)


def test_omp6_thr_value_reaches_face():
    """flux_scale 路径给 OMP6 的阈值必须是 1e-10/s²（错的指数也能让
    "有差异"断言通过——直接捕获 face 收到的值，Astra 复审）。"""
    grid = Grid(12, 13, 14)
    rng = np.random.default_rng(11)
    cons = np.zeros(grid.shape)
    sl = grid.inner()
    rho = 1.0 + 0.1 * rng.random((grid.nk, grid.nj, grid.ni))
    u = 0.01 * rng.random((grid.nk, grid.nj, grid.ni))
    cons[sl] = np.stack([rho, rho * u, 0 * u, 0 * u, rho * 2.5])
    cons = jnp.asarray(cons)
    scale = (grid.ni - 1) * (grid.nj - 1)
    kw = dict(gamma=1.4, epsl_sw=0.0, bcs=("outflow",) * 3, dxs=(1.0, 1.0, 1.0),
              scheme="OMP6-2", bound=None)
    received = {}
    orig = schemes._omp6_face_P

    def spy(g, flag, thr=None):
        received["thr"] = thr
        return orig(g, flag, thr)

    schemes._omp6_face_P = spy
    try:
        _rhs_along_axis(cons, 2, grid, flux_scale=scale, **kw)
    finally:
        schemes._omp6_face_P = orig
    assert received.get("thr") is not None
    np.testing.assert_allclose(received["thr"], 1.0e-10 / (scale * scale),
                               rtol=1e-15)


def test_fp32_weno5_and_band_finite_and_consistent():
    """WENO5 主模板与边界带在 FP32(stable) 下有限，且与 FP64 逐分量一致。"""
    grid = Grid(12, 13, 14)
    rng = np.random.default_rng(12)
    big = np.zeros(grid.shape)
    big[0], big[4] = 1.0, 1.0e3
    big[4][grid.inner()[1:]] += (rng.random(
        (grid.nk, grid.nj, grid.ni)) - 0.5) * 4.0e2
    for scheme, bound in (("WENO5", (1, 0)), ("WENO7", (1, 1))):
        kw = dict(gamma=1.4, epsl_sw=0.0, bcs=("outflow",) * 3,
                  dxs=(1.0, 1.0, 1.0), scheme=scheme, bound=bound)
        scale = (grid.ni - 1) * (grid.nj - 1)
        du64 = np.asarray(_rhs_along_axis(jnp.asarray(big), 2, grid,
                                          flux_scale=scale, **kw))
        du32 = np.asarray(_rhs_along_axis(
            jnp.asarray(big, dtype=jnp.float32), 2, grid,
            flux_scale=scale, **kw))
        assert np.isfinite(du32).all(), f"{scheme} FP32 非有限"
        # 逐分量断言（全场最大值归一会用强分量遮住弱分量——Astra 复审）
        for v in range(5):
            d = np.abs(du32[v] - du64[v]).max()
            assert d <= 1e-4 * max(np.abs(du64[v]).max(), 1e-30), \
                f"{scheme} 分量 {v}: {d}"


def test_fp32_nnd2_both_faces_finite():
    """终审 P1：NND2 的 M 面（flip 包装）在 FP32 下也必须吃下 stable。"""
    grid = Grid(12, 13, 14)
    kw = dict(gamma=1.4, epsl_sw=0.0, bcs=("outflow",) * 3, dxs=(1.0, 1.0, 1.0),
              scheme="NND2")
    scale = (grid.ni - 1) * (grid.nj - 1)
    cv = 1.0 / (1.4 * 0.4 * 0.1 * 0.1)
    cons32 = jnp.broadcast_to(
        jnp.array([1.0, 0.0, 0.0, 0.0, cv], dtype=jnp.float32)[:, None, None, None],
        grid.shape)
    for bound in (None, (1, 0)):
        du = np.asarray(_rhs_along_axis(cons32, 2, grid,
                                        flux_scale=scale, bound=bound, **kw))
        assert du.dtype == np.float32 and np.isfinite(du).all()


def test_fp32_two_candidate_band_finite_at_large_s():
    """终审 P1：双候选带分支在 s=4096²、平坦模板下必须有限。

    Astra 反例配置：16 个内点、常数通量、双侧开带——lo2/hi2 分支的
    1/(e+s)² 曾在此溢出。
    """
    from opencfd_jax.src.schemes import flux_band_faces
    n = 16
    g = jnp.full((5, n + 8), 1.0, dtype=jnp.float32)
    s2 = 4096.0 ** 2
    Fp = jnp.zeros((5, n + 1), dtype=jnp.float32)
    Fm = jnp.zeros((5, n + 1), dtype=jnp.float32)
    for faces in flux_band_faces(Fp, Fm, g, g, lo=True, hi=True,
                                 band_eps=1e-6 / s2, stable=True):
        arr = np.asarray(faces)
        assert np.isfinite(arr).all(), "双候选带 FP32 非有限"
