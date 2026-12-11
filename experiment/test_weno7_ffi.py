"""手写算子第一刀：WENO7 面重构的 typed XLA FFI FP64 核（src/weno7_ffi.py）。

锁四件事：

1. 面通量：手写核和 JAX 的 ``_weno7_face_P`` 及其镜像比，差在 1e-13 量级——核允许 FMA 收缩，
   所以按阈值比，不逐位；
2. 特殊值：NaN、Inf、次正规、极大值上，非有限的个数和 JAX FP64 一致；
3. 右端项：边界带和非反射开关打开时，手写核接进来的 RHS 和纯 JAX 的比；
4. 整步：同一个算例把开关打开和关上各算一次三方向无粘右端项，按阈值比。

没有 GPU、CuPy 或 gcc 时整份跳过。
"""

import shutil

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from opencfd_jax.src import schemes, weno7_ffi  # noqa: E402
from opencfd_jax.src.fields import OUTFLOW, PERIODIC, Grid, fill_halos_i  # noqa: E402
from opencfd_jax.src.schemes import _WENO7_EPS, SOLVE_SCHEMES  # noqa: E402
from opencfd_jax.src.solver import inviscid_rhs, rk3_step  # noqa: E402

GAMMA = 1.4


def _available() -> bool:
    if jax.default_backend() != "gpu" or shutil.which("gcc") is None:
        return False
    try:
        import cupy  # noqa: F401
    except Exception:                       # noqa: BLE001
        return False
    return True


pytestmark = pytest.mark.skipif(not _available(), reason="手写核要 GPU、CuPy 和 gcc")


def _field(rows, nx, seed=3, mean=1.0, amp=0.2):
    """周期光滑场加小噪声，含 4 层周期鬼胞；形状 (rows, nx+8)。"""
    rng = np.random.default_rng(seed)
    x = 2.0 * np.pi * np.arange(nx) / nx
    g = mean + amp * np.sin(x)[None, :] + 0.02 * amp * rng.standard_normal((rows, nx))
    return np.concatenate([g[:, -4:], g, g[:, :4]], axis=1)


def test_faces_match_jax():
    rows, nx = 37, 40
    fp = jnp.asarray(_field(rows, nx, seed=3))
    fm = jnp.asarray(_field(rows, nx, seed=5, mean=-0.7, amp=0.3))
    Fp, Fm = weno7_ffi.faces(fp, fm, _WENO7_EPS)
    ref_p = np.asarray(schemes._weno7_face_P(fp, eps=_WENO7_EPS))
    ref_m = np.asarray(schemes._weno7_face_M(fm, eps=_WENO7_EPS))
    scale = max(np.abs(ref_p).max(), np.abs(ref_m).max())
    assert np.abs(np.asarray(Fp) - ref_p).max() <= 1e-12 * scale
    assert np.abs(np.asarray(Fm) - ref_m).max() <= 1e-12 * scale


def test_faces_special_values():
    rows, nx = 6, 30
    g = _field(rows, nx, seed=11)
    g[0, 4 + 10] = np.nan
    g[1, 4 + 10] = np.inf
    g[2, 4 + 10] = np.finfo(np.float64).tiny * 1e-10
    g[3, 4 + 10] = np.finfo(np.float64).max
    fp = jnp.asarray(g)
    Fp, _ = weno7_ffi.faces(fp, fp, _WENO7_EPS)
    got, ref = np.asarray(Fp), np.asarray(schemes._weno7_face_P(fp, eps=_WENO7_EPS))
    for row, what in ((0, "NaN"), (1, "Inf"), (2, "次正规"), (3, "极大值")):
        assert int(np.sum(~np.isfinite(got[row]))) == int(np.sum(~np.isfinite(ref[row]))), what


@pytest.mark.parametrize("bound,nonref", [(None, (False, False)),
                                          ((True, True), (False, False)),
                                          ((True, True), (True, True))])
def test_rhs_matches_jax(bound, nonref):
    rows, nx, h = 30, 40, 0.7
    fp = jnp.asarray(_field(rows, nx, seed=21))
    fm = jnp.asarray(_field(rows, nx, seed=22, mean=-0.5))
    ref = np.asarray(SOLVE_SCHEMES["WENO7"](fp, fm, h, bound=bound, eps=_WENO7_EPS,
                                            nonref=nonref))
    Fp, Fm = weno7_ffi.faces(fp, fm, _WENO7_EPS)
    got = np.asarray(schemes.weno7_rhs_from_faces(Fp, Fm, fp, fm, h, bound=bound,
                                                  nonref=nonref))
    assert np.abs(got - ref).max() <= 1e-11 * np.abs(ref).max()


def test_convergence_order():
    """光滑周期场上的收敛率：手写核和 JAX 走同一条链，阶数应一致（WENO7 实测约 5.5 阶）。"""
    errs = []
    for N in (16, 32, 64, 128):
        dx = 1.0 / N
        x_cell = ((np.arange(N + 8) - 4) + 0.5) * dx
        g = jnp.asarray(0.5 * np.sin(2.0 * np.pi * x_cell))
        fp = fill_halos_i(g, "periodic", N)
        Fp, Fm = weno7_ffi.faces(fp, fp, _WENO7_EPS)
        du = np.asarray(schemes.weno7_rhs_from_faces(Fp, Fm, fp, fp, dx))
        exact = -2.0 * np.pi * np.cos(2.0 * np.pi * ((np.arange(N) + 0.5) * dx))
        errs.append(np.sqrt(np.mean((du - exact) ** 2)))
    rates = [np.log2(e1 / e2) for e1, e2 in zip(errs[:-1], errs[1:])]
    assert all(rate > 5.5 for rate in rates), f"rates = {rates}, errs = {errs}"


def test_inviscid_rhs_switch():
    """三方向无粘右端项：开关打开和关上各算一次。开关是 trace 时读的，所以要两个 jit。"""
    N, M = 24, 6
    grid = Grid(N, M, M)
    dx = 1.0 / N
    a = np.arange(N + 8)
    left = ((a - 4) + 0.5) * dx < 0.5
    cons = grid.alloc()
    cons = cons.at[0].set(jnp.where(left, 1.0, 0.125)[None, None, :])
    cons = cons.at[4].set((jnp.where(left, 1.0, 0.1) / (GAMMA - 1.0))[None, None, :])
    bcs = (OUTFLOW, PERIODIC, PERIODIC)

    def make():
        return jax.jit(lambda q: inviscid_rhs(q, grid, gamma=GAMMA, bcs=bcs,
                                              axes=(0, 1, 2), dx=dx, scheme="WENO7"))

    plain = np.asarray(make()(cons))
    config.set_weno7_ffi(True)
    try:
        hand = np.asarray(make()(cons))
    finally:
        config.set_weno7_ffi(False)
    assert np.abs(hand - plain).max() <= 1e-11 * np.abs(plain).max()


def test_whole_step_state():
    """同一个算例开关各走 5 步 RK3，末态按阈值比。"""
    N, M = 32, 6
    grid = Grid(N, M, M)
    dx = 1.0 / N
    a = np.arange(N + 8)
    left = ((a - 4) + 0.5) * dx < 0.5
    cons = grid.alloc()
    cons = cons.at[0].set(jnp.where(left, 1.0, 0.125)[None, None, :])
    cons = cons.at[4].set((jnp.where(left, 1.0, 0.1) / (GAMMA - 1.0))[None, None, :])
    bcs = (OUTFLOW, PERIODIC, PERIODIC)
    dt = 1.0e-3

    def make():
        return jax.jit(lambda q: inviscid_rhs(q, grid, gamma=GAMMA, bcs=bcs,
                                              axes=(0, 1, 2), dx=dx, scheme="WENO7"))

    plain = cons
    rhs_plain = make()
    for _ in range(5):
        plain = rk3_step(plain, dt, rhs_plain)
    config.set_weno7_ffi(True)
    try:
        hand = cons
        rhs_hand = make()
        for _ in range(5):
            hand = rk3_step(hand, dt, rhs_hand)
    finally:
        config.set_weno7_ffi(False)
    plain = np.asarray(plain)
    assert np.abs(np.asarray(hand) - plain).max() <= 1e-10 * np.abs(plain).max()
