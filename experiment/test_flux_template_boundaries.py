"""无粘面通量边界带：覆盖范围随 OCFD 的 P/M 模板变化。"""

import numpy as np
import jax.numpy as jnp
import pytest

from opencfd_jax.src import schemes
from opencfd_jax.src.fields import LAP


def test_omp6_lower_wall_uses_ocfd_weno_faces():
    """OMP6 的 P 面 3 和 M 面 1～3 应切换到边界 WENO5。"""
    n = 16
    rng = np.random.default_rng(21)
    fp = jnp.asarray(rng.normal(size=n + 2 * LAP))
    fm = jnp.asarray(rng.normal(size=n + 2 * LAP))
    p = schemes._omp6_face_P(fp, 2)
    m = schemes._omp6_face_M(fm, 2)
    actual_p, actual_m = schemes.flux_band_faces(p, m, fp, fm, hi=False)
    expected_p = schemes._weno5_face_P(fp)
    expected_m = schemes._weno5_face_M(fm)
    assert float(actual_p[3]) == pytest.approx(float(expected_p[3]))
    np.testing.assert_allclose(actual_m[2:4], expected_m[2:4], rtol=1e-12)
    # M 面 1 的双候选：OCFD_weno5_kernel_M_lift_plus。
    a, b, c, d = np.asarray(fm[LAP:LAP + 4])
    s1 = 13 * (c - 2*b + a)**2 + 3 * (c - a)**2
    s2 = 13 * (d - 2*c + b)**2 + 3 * (d - 4*c + 3*b)**2
    w1, w2 = 6 / (12e-6 + s1)**2, 1 / (12e-6 + s2)**2
    expected = (w1 * (-c + 5*b + 2*a) + w2 * (2*d - 7*c + 11*b)) / (6 * (w1 + w2))
    assert float(actual_m[1]) == pytest.approx(expected)


def test_nnd2_uses_its_own_boundary_width():
    """窄模板不能继承 OMP6 的边界覆盖范围。"""
    n = 16
    f = jnp.asarray(np.random.default_rng(8).normal(size=n + 2 * LAP))
    p, m = schemes._nnd2_face_P(f), schemes._nnd2_face_M(f)
    actual_p, actual_m = schemes.flux_band_faces(
        p, m, f, f, lo=True, hi=True, p_template=(-2, 2), m_template=(-2, 2))
    np.testing.assert_array_equal(actual_p[3:n], p[3:n])
    np.testing.assert_array_equal(actual_m[2:n-2], m[2:n-2])


@pytest.mark.parametrize("p_template,m_template,m_boundary,p_faces,m_faces", [
    ((-3, 4), (-4, 3), "m", {0, 1, 2, 3, 14, 15, 16},
     {0, 1, 2, 3, 13, 14, 15, 16}),
    ((-2, 2), (-2, 2), "m", {0, 1, 2, 16}, {0, 1, 14, 15, 16}),
    ((-3, 3), (-3, 3), "p", {0, 1, 2, 3, 15, 16},
     {0, 1, 2, 3, 15, 16}),
])
def test_boundary_coverage_matches_macro(p_template, m_template, m_boundary,
                                         p_faces, m_faces):
    """用哨兵面值检查两侧分支，包括 WENO7 M 调用 P 宏。"""
    n = 16
    f = jnp.asarray(np.random.default_rng(13).normal(size=n + 2 * LAP))
    sentinel = jnp.full(n + 1, 999.0)
    p, m = schemes.flux_band_faces(sentinel, sentinel, f, f, p_template=p_template,
                                   m_template=m_template, m_boundary=m_boundary)
    assert set(np.flatnonzero(np.asarray(p) != 999.0)) == p_faces
    assert set(np.flatnonzero(np.asarray(m) != 999.0)) == m_faces


def test_custom_rhs_uses_declared_templates():
    """自定义格式可用公开接口指定 P/M 范围并得到相应 RHS。"""
    n = 16
    f = jnp.asarray(np.random.default_rng(9).normal(size=n + 2 * LAP))
    p = lambda x: schemes._omp6_face_P(x, 2)
    m = lambda x: schemes._omp6_face_M(x, 2)
    rhs = schemes.make_flux_rhs(p, m, (-2, 2), (-2, 2))
    bp, bm = schemes.flux_band_faces(p(f), m(f), f, f, p_template=(-2, 2),
                                     m_template=(-2, 2))
    np.testing.assert_allclose(rhs(f, f, bound=(1, 1)), -(bp[1:] + bm[1:] - bp[:-1] - bm[:-1]))


def test_invalid_template_is_rejected():
    f = jnp.ones(24)
    with pytest.raises(ValueError, match="stencil"):
        schemes.flux_band_faces(jnp.ones(17), jnp.ones(17), f, f, p_template=(-4, 4))


def test_omp6_upper_wall_uses_ocfd_weno_faces():
    """上壁完整 WENO5 面和单候选外推按原码取节点。"""
    n = 16
    rng = np.random.default_rng(28)
    fp, fm = (jnp.asarray(rng.normal(size=n + 2 * LAP)) for _ in range(2))
    p, m = schemes.flux_band_faces(schemes._omp6_face_P(fp, 2),
                                   schemes._omp6_face_M(fm, 2), fp, fm, lo=False)
    assert float(p[n - 2]) == pytest.approx(float(schemes._weno5_face_P(fp)[n - 2]))
    assert float(m[n - 3]) == pytest.approx(float(schemes._weno5_face_M(fm)[n - 3]))
    assert float(p[n]) == pytest.approx(float(1.5 * fp[LAP + n - 1] - 0.5 * fp[LAP + n - 2]))
    assert float(m[n]) == pytest.approx(float(fm[LAP + n - 1]))


def test_symbo_rhs_applies_boundary_flags():
    n = 16
    f = jnp.asarray(np.random.default_rng(35).normal(size=n + 2 * LAP))
    p, m = schemes._weno7_symbo_face_P(f), schemes.weno7_symbo_face_M(f)
    p, m = schemes.flux_band_faces(p, m, f, f, lo=True, hi=False)
    expected = -(p[1:] + m[1:] - p[:-1] - m[:-1])
    np.testing.assert_allclose(schemes.weno7_symbo_rhs_along_last_axis(f, f, bound=(1, 0)), expected)
