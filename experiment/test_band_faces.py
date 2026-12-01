"""边界带内的面重构：线性通量开带时，内点的差分必须精确。

原码的 WENO 内核在壁面、远场附近凑不齐模板，要换成缩小的模板（``OCFD_bound_Scheme.cu`` 的
boundp1/boundp2、boundm1/boundm2）。正通量用 P 宏、负通量用 M 宏，两者的面差一格：P 线程 x
算面 x+1/2，M 线程 x 算面 x−1/2。原码 ``OCFD_weno7_M_kernel`` 在带内调的是 P 宏，负通量的面值
整体偏到右边那个面，离壁第 4 格的负通量差分被抵消，只剩正通量的一半（Maeder 算例的层流剖面
在这一格多出 −5.9e-2 的汇，近壁层被拖慢）。2026-12-01 起 WENO7 的负通量改用 M 宏，和原码的
WENO5、WENO7_SYMBO 内核一致。

这里不跑求解器：把 fp = fm = x 交给注册表里的格式，面 k 的 P+M 精确值是 2(k−1/2)，每个格的
差分都是 −2。壁面节点（低端格 0）和最外面的边界面（高端面 n）靠鬼面取值，原码也不完整，
不在断言里。
"""

import jax.numpy as jnp
import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src.schemes import LAP, SOLVE_SCHEMES  # noqa: E402

N = 16
SCHEMES = ("NND2", "WENO5", "WENO7", "OMP6-1", "OMP6-2", "OMP6-3")


def _differences(scheme, lo, hi, stable):
    """线性分裂通量 fp = fm = x 开带后的每格差分 −(P+M)[k+1] − (P+M)[k]，形状 (N,)。"""
    g = jnp.arange(N + 2 * LAP, dtype=float)[None, :]          # 节点值 = 节点编号
    rhs = SOLVE_SCHEMES[scheme]
    return np.asarray(rhs(g, g, h=1.0, bound=(lo, hi), stable=stable))[0]


@pytest.mark.parametrize("stable", [False, True], ids=["fp64", "stable"])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_linear_flux_low_end_open(scheme, stable):
    """低端开带（壁面）：格 1 起的差分都是 −2。"""
    du = _differences(scheme, True, False, stable)
    assert np.allclose(du[1:], -2.0, rtol=0, atol=1e-10), du


@pytest.mark.parametrize("stable", [False, True], ids=["fp64", "stable"])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_linear_flux_high_end_open(scheme, stable):
    """高端开带（远场）：到格 n−2 为止的差分都是 −2。"""
    du = _differences(scheme, False, True, stable)
    assert np.allclose(du[:-1], -2.0, rtol=0, atol=1e-10), du
