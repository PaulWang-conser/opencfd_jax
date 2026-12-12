"""UP7 管线的精度阶数验证（独立于求解器，验证方案 9.2 层）。

重要结论（2026-11-14 数值实验确认）：OpenCFD 的 UP7 是"7 点面重构 P/M +
面差分"与"8 点 7 阶迎风差分"的等价双写——P 系数相邻项之差
(3,-28,126,-420,105,252,-42,4)/420 恰为原码注释掉的 8 点系数（经典 7 阶
迎风导数）。面重构本身对点值只有 2 阶（矩 -1/12），但与面差分/点导数的
O(h^2) 差异精确抵消，du 对 -f' 为 7 阶。因此阶数测试必须测 du 管线，
不能测 face vs 点值。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opencfd_jax.src import config  # noqa: E402  入口先设精度
config.enable_x64()

import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402

from opencfd_jax.src.fields import LAP, fill_halos_i  # noqa: E402
from opencfd_jax.src.schemes import _face_flux_along_last_axis, _du_from_faces  # noqa: E402
from opencfd_jax.src.schemes import UP7_M_COEFFS, UP7_M_OFF_LO, UP7_P_COEFFS, UP7_P_OFF_LO  # noqa: E402


def _du_pipeline(N, coeffs_p=UP7_P_COEFFS, off_p=UP7_P_OFF_LO,
                 coeffs_m=UP7_M_COEFFS, off_m=UP7_M_OFF_LO, split_half=True):
    """光滑周期场走完整 P/M 面重构 + 差分管线，返回内区 du（numpy）。"""
    dx = 1.0 / N
    a = np.arange(N + 2 * LAP)
    x_cell = ((a - LAP) + 0.5) * dx
    g = np.sin(2.0 * np.pi * x_cell)
    fp = 0.5 * g if split_half else g
    fm = 0.5 * g if split_half else 0.0 * g
    gp = fill_halos_i(jnp.asarray(fp), "periodic", N)
    gm = fill_halos_i(jnp.asarray(fm), "periodic", N)
    face = (_face_flux_along_last_axis(gp, coeffs_p, off_p)
            + _face_flux_along_last_axis(gm, coeffs_m, off_m))
    return np.asarray(_du_from_faces(face)) / dx, dx


def _exact_du(N):
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    return -2.0 * np.pi * np.cos(2.0 * np.pi * x), dx


def test_up7_seventh_order():
    """du 对 -f' 的收敛率应为 7 阶（数值实验 2026-11-14 确认）。"""
    Ns = [16, 32, 64, 128]   # N=256 起误差触 FP64 机器精度底，rate 失真
    errs = []
    for N in Ns:
        du, _ = _du_pipeline(N)
        ex, _ = _exact_du(N)
        errs.append(np.sqrt(np.mean((du - ex) ** 2)))
    rates = [np.log2(e1 / e2) for e1, e2 in zip(errs[:-1], errs[1:])]
    assert all(r > 6.5 for r in rates), f"rates = {rates}, errs = {errs}"


def test_up7_constant_preserved():
    """常数值场的面通量必须精确等于常数（权重和 = 1，P 与 M 各自成立）。"""
    N = 16
    g = jnp.ones(N + 2 * LAP)
    face_p = _face_flux_along_last_axis(g, UP7_P_COEFFS, UP7_P_OFF_LO)
    face_m = _face_flux_along_last_axis(g, UP7_M_COEFFS, UP7_M_OFF_LO)
    assert np.allclose(np.asarray(face_p), 1.0, atol=1e-14)
    assert np.allclose(np.asarray(face_m), 1.0, atol=1e-14)


def test_up7_matches_8pt_difference():
    """P/M 面重构+差分 与 原码注释掉的 8 点 7 阶迎风差分系数 等价。"""
    d8 = np.array([3, -28, 126, -420, 105, 252, -42, 4]) / 420.0
    N = 32
    du, dx = _du_pipeline(N, split_half=True)
    a = np.arange(N + 2 * LAP)
    x_cell = ((a - LAP) + 0.5) * dx
    g = np.sin(2.0 * np.pi * x_cell)
    du_direct = np.array([
        -sum(d8[m + 4] * g[(i + m) + LAP] for m in range(-4, 4)) / dx
        for i in range(N)])
    assert np.allclose(du, du_direct, atol=1e-14)
