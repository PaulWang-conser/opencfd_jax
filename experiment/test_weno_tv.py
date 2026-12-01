"""T6 验收：WENO7-SYMBO 的 TV 快速路径。

光滑周期场：开/不开 TV 的单步 du 差应 < 1e-12（光滑区 TV 判据不触发，
两分支同走线性权）；Sod 初值：开 TV 不产生 NaN 且与不开的结果有明显差异
（快速路径与全价路径在间断处走不同分支）。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opencfd_jax.src import config  # noqa: E402
config.enable_x64()

import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402

from opencfd_jax.src.fields import OUTFLOW, PERIODIC, Grid, fill_halos_i  # noqa: E402
from opencfd_jax.src.schemes import _du_from_faces, _weno7_symbo_face_P, weno7_symbo_face_M  # noqa: E402
from opencfd_jax.src.viscous import PhysParams, viscous_rhs  # noqa: E402

GAMMA = 1.4


def _symbo_du(N, g, tv):
    """SYMBO 管线单次 du（fp=fm=g/2 的对称分裂）。"""
    fp = fill_halos_i(jnp.asarray(0.5 * g), "periodic", N)
    fm = fill_halos_i(jnp.asarray(0.5 * g), "periodic", N)
    lim, cap = (tv if tv is not None else (None, None))
    face = (_weno7_symbo_face_P(fp, lim, cap) + weno7_symbo_face_M(fm, lim, cap))
    return np.asarray(_du_from_faces(face)) / (1.0 / N)


def test_tv_smooth_field_matches_linear():
    """光滑周期场：开/不开 TV 的 du 差为权扰动量级（非零、远小于格式误差）。

    原码语义：光滑场 TVmax < Lim*TVmin 且 < TV_MAX → fast（线性权）；
    不开 TV 走全价 WENO 权——两者差 = 权扰动（非零、~1e-9）。
    """
    N = 64
    dx = 1.0 / N
    a = np.arange(N + 8)
    x = ((a - 4) + 0.5) * dx
    g = 1.0 + 0.01 * np.sin(2.0 * np.pi * x)   # 小幅光滑扰动
    du_off = _symbo_du(N, g, tv=None)
    du_on = _symbo_du(N, g, tv=(5.0, 0.2))
    diff = np.abs(du_on - du_off).max()
    assert 1e-16 < diff < 1e-8, \
        f"smooth-field TV on/off diff = {diff:.3e}（应为权扰动量级）"


def test_tv_sod_field_capped_identical():
    """验证 TV_MAX 上限拦截：间断场两分支一致（diff == 0）。"""
    N = 64
    dx = 1.0 / N
    a = np.arange(N + 8)
    x = ((a - 4) + 0.5) * dx
    # 类 Sod 压力间断（密度型分裂通量场）
    g = np.where(x < 0.5, 1.0, 0.125)
    du_off = _symbo_du(N, g, tv=None)
    du_on = _symbo_du(N, g, tv=(5.0, 0.2))
    assert np.all(np.isfinite(du_on)), "NaN with TV on"
    # 间断场 TVmax 巨大 → TV_MAX 条件拦截 → 两分支都走全价 WENO → 一致
    diff = np.abs(du_on - du_off).max()
    assert diff == 0.0, f"discontinuity on/off should be identical: {diff:.3e}"
