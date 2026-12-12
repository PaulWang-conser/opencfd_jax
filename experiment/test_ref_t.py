"""Ref_T / Pr 口径测试（原码 T_REF / PR）。

Ref_T 是**有量纲的参考温度（K）**，与原码 in 文件的 T_REF 同义；JAX 侧的
无损计算公式与原码逐字同式：
    Tsb = 110.4/Ref_T,  amu_C0 = (1 + 110.4/Ref_T)/Re
    μ   = amu_C0 * T^1.5 / (Tsb + T)
所以：
- μ(T=1) = 1/Re 与 Ref_T 取值无关（分子分母同因子抵消）；
- T≠1 时 Sutherland 曲线随 Ref_T 变，且不是常数倍，无法整体折抵；
- 对拍/物性计算必须让 Ref_T 与 in 文件同值（--ref-t / --pr）。

旧版 build_case 未透传这两个参数，静默用了占位值 1.0 K，这是对拍链上
"du 粘性部分必然差"的根因（2026-11-14 口径核对）。
"""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from opencfd_jax.src.cases import build_case  # noqa: E402
from opencfd_jax.src.viscous import PhysParams  # noqa: E402


def _mu(params, T):
    """Sutherland 无量纲黏度（与原码 commen_kernel.cu 同式）。"""
    return params.amu_C0 * T ** 1.5 / (params.Tsb + T)


def test_mu_at_unit_temperature_is_reference_viscosity():
    """μ(T=1) = 1/Re，与 Ref_T 无关——这是"看上去一致"的来源。"""
    for ref_t in (1.0, 108.1, 288.15):
        p = PhysParams(gamma=1.4, Ama=1.0, Re=1000.0, Ref_T=ref_t)
        assert p.Tsb == pytest.approx(110.4 / ref_t, rel=1e-15)
        assert p.amu_C0 == pytest.approx((1.0 + 110.4 / ref_t) / 1000.0, rel=1e-15)
        assert _mu(p, 1.0) == pytest.approx(1.0 / 1000.0, rel=1e-14)


def test_mu_curve_depends_on_ref_t_not_a_constant_factor():
    """T≠1 时 Ref_T 改变 Sutherland 曲线，且不能用一个常数倍吸收。"""
    p_place = PhysParams(gamma=1.4, Ama=1.0, Re=1000.0, Ref_T=1.0)   # 旧版占位（非物理）
    p_ocfd = PhysParams(gamma=1.4, Ama=1.0, Re=1000.0, Ref_T=108.1)  # 老 in 文件 T_REF

    # Sod 左态 T≈1.4：占位值给出的 μ 偏高 ~19%
    assert 1.15 < _mu(p_place, 1.4) / _mu(p_ocfd, 1.4) < 1.25
    # Sod 右态 T≈0.14：同一对参数却偏低 ~42%
    assert 0.52 < _mu(p_place, 0.14) / _mu(p_ocfd, 0.14) < 0.63
    # 两个比值差 >0.5 → 不是常数倍
    assert abs(_mu(p_place, 1.4) / _mu(p_ocfd, 1.4)
               - _mu(p_place, 0.14) / _mu(p_ocfd, 0.14)) > 0.5


def test_build_case_passes_ref_t_and_pr():
    """算例参数透传：旧版 build_case 未传，静默用 1.0 K / Pr=0.7。"""
    base = dict(case="sod", ni=16, nj=4, Re=1000.0, Ama=1.0, p_grad=0.1,
                scheme="UP7", viscous=True)
    case = build_case(types.SimpleNamespace(ref_t=108.1, pr=0.72, **base))
    assert case["params"].Ref_T == 108.1
    assert case["params"].Pr == 0.72
    assert case["params"].Tsb == pytest.approx(110.4 / 108.1, rel=1e-15)

    # 不传时退回缺省 288.15 K（与原码 read_parameters 的缺省一致，不是 1 K）
    case2 = build_case(types.SimpleNamespace(**base))
    assert case2["params"].Ref_T == 288.15
    assert case2["params"].Pr == 0.7

    # 显式 None（CLI 未给 --ref-t）也落到 288.15
    case3 = build_case(types.SimpleNamespace(ref_t=None, **base))
    assert case3["params"].Ref_T == 288.15
