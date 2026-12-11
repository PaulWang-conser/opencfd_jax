"""手写算子第一刀：WENO7 面重构的 typed XLA FFI FP64 核（src/weno7_ffi.py）。

锁六件事：

1. 面通量：手写核和 JAX 的 ``_weno7_face_P`` 及其镜像比，差在 1e-13 量级——核允许 FMA 收缩，
   所以按阈值比，不逐位；四种尾组余数（面数模 4）各测一次；
2. 特殊值：NaN、Inf、次正规、极大值上，正负两组面通量的非有限位置和 JAX FP64 一致，有限位置
   按阈值比；全零和次正规量级的模板不出 NaN；
3. 错输入：``faces()`` 拒绝非 float64、形状不一致、空数组、非法 eps；绕过它直接喂 target 的
   FP32 缓冲和元素数对不上的缓冲，handler 要报错（核按 double 读四个缓冲区，不检查会越界）；
4. 右端项：边界带和非反射开关打开时，手写核接进来的 RHS 和纯 JAX 的比；
5. 整步：同一个算例把开关打开和关上各算一次三方向无粘右端项、各走 5 步 RK3，按阈值比；
6. 编译缓存：同一套块 关 → 开 → 关，得到的是两批求解函数，target 出现和消失。

没有 GPU、CuPy 或 gcc 时整份跳过。
"""

import shutil

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import ffi as jffi  # noqa: E402

from opencfd_jax.src import multiblock, schemes, weno7_ffi  # noqa: E402
from opencfd_jax.src.fields import OUTFLOW, PERIODIC, Grid, fill_halos_i  # noqa: E402
from opencfd_jax.src.main import build_parser  # noqa: E402
from opencfd_jax.src.runner import prepare_state  # noqa: E402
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


@pytest.mark.parametrize("nx", [39, 40, 41, 42])        # 面数 40~43：四种尾组余数
def test_faces_tail_remainders(nx):
    rows = 5
    fp = jnp.asarray(_field(rows, nx, seed=17))
    fm = jnp.asarray(_field(rows, nx, seed=18, mean=-0.4))
    Fp, Fm = weno7_ffi.faces(fp, fm, _WENO7_EPS)
    assert Fp.shape == (rows, nx + 1) and Fm.shape == (rows, nx + 1)
    ref_p = np.asarray(schemes._weno7_face_P(fp, eps=_WENO7_EPS))
    ref_m = np.asarray(schemes._weno7_face_M(fm, eps=_WENO7_EPS))
    scale = max(np.abs(ref_p).max(), np.abs(ref_m).max())
    assert np.abs(np.asarray(Fp) - ref_p).max() <= 1e-12 * scale
    assert np.abs(np.asarray(Fm) - ref_m).max() <= 1e-12 * scale


@pytest.mark.parametrize("nx", [39, 40, 41, 42])        # 面数 40~43：四种尾组余数
def test_constant_row_bitwise(nx):
    """常数行（模板值全相同）上，同一行里各面的面值逐位相同：正、负两组都查。

    核里每线程算 4 个面（展开 4 份），编译器自己收缩时各份舍入不同，同一行里会差 1 ulp；这一条
    守住"相同模板的面值逐位一致"，对称算例的展向对称性靠它。
    """
    rows = 3
    fp = jnp.full((rows, nx + 8), 0.7)
    fm = jnp.full((rows, nx + 8), -0.3)
    Fp, Fm = weno7_ffi.faces(fp, fm, _WENO7_EPS)
    for label, faces in (("正", np.asarray(Fp)), ("负", np.asarray(Fm))):
        assert np.all(faces == faces[..., :1]), f"{label}：同一行里有面值不一样"


def test_large_mean_small_gradient():
    """大均值、小梯度的模板（epsilon 按真实 flux_scale 换算）：正负面值和面差分都和 JAX 对。

    核里的乘加结合顺序和 JAX 不同（lin4 从右累加、18·(s1−s2) 拆成两项、分母两两相加），这类模板上
    消去误差会变，所以单独盯一下。
    """
    eps = _WENO7_EPS / 1521.0 ** 2                   # M5 那张网格 i 向的参考尺度
    rows, nx = 6, 40
    rng = np.random.default_rng(5)
    x = np.arange(nx + 8, dtype=np.float64)
    line = 1.0e4 + 1.0e-3 * np.sin(0.3 * x) + 1.0e-6 * rng.standard_normal(x.size)
    fp = jnp.asarray(np.broadcast_to(line, (rows, nx + 8)))
    fm = jnp.asarray(np.broadcast_to(-line, (rows, nx + 8)))
    Fp, Fm = weno7_ffi.faces(fp, fm, eps)
    for label, got, ref in (("正", np.asarray(Fp), np.asarray(schemes._weno7_face_P(fp, eps=eps))),
                            ("负", np.asarray(Fm), np.asarray(schemes._weno7_face_M(fm, eps=eps)))):
        scale = float(np.abs(ref).max())
        assert np.abs(got - ref).max() <= 1e-11 * scale, f"{label}面值"
        dg, dr = np.diff(got, axis=-1), np.diff(ref, axis=-1)
        assert np.abs(dg - dr).max() <= 1e-10 * scale, f"{label}面差分"


def test_faces_special_values():
    """正负两组都看：非有限的位置要一模一样，有限的位置按阈值比。"""
    rows, nx = 6, 30
    g = _field(rows, nx, seed=11)
    g[0, 4 + 10] = np.nan
    g[1, 4 + 10] = np.inf
    g[2, 4 + 10] = np.finfo(np.float64).tiny * 1e-10
    g[3, 4 + 10] = np.finfo(np.float64).max
    fp = jnp.asarray(g)
    Fp, Fm = weno7_ffi.faces(fp, fp, _WENO7_EPS)
    pairs = ((np.asarray(Fp), np.asarray(schemes._weno7_face_P(fp, eps=_WENO7_EPS)), "正"),
             (np.asarray(Fm), np.asarray(schemes._weno7_face_M(fp, eps=_WENO7_EPS)), "负"))
    for got, ref, sign in pairs:
        assert np.array_equal(np.isfinite(got), np.isfinite(ref)), sign
        finite = np.isfinite(ref)
        assert np.abs(got[finite] - ref[finite]).max() <= 1e-11 * np.abs(ref[finite]).max(), sign


def test_faces_zero_and_subnormal():
    """全零和次正规量级的模板：不出 NaN，次正规不被冲成零。"""
    rows, nx = 4, 30
    zero = jnp.zeros((rows, nx + 8))
    Fp, Fm = weno7_ffi.faces(zero, zero, _WENO7_EPS)
    assert np.all(np.asarray(Fp) == 0.0) and np.all(np.asarray(Fm) == 0.0)
    tiny = jnp.full((rows, nx + 8), np.finfo(np.float64).tiny * 1e-6)
    Fp, _ = weno7_ffi.faces(tiny, tiny, _WENO7_EPS)
    got, ref = np.asarray(Fp), np.asarray(schemes._weno7_face_P(tiny, eps=_WENO7_EPS))
    assert np.all(np.isfinite(got))
    assert np.abs(got - ref).max() <= 1e-11 * max(np.abs(ref).max(), 1e-320)
    if np.any(ref != 0.0):
        assert np.any(got != 0.0)


def test_faces_rejects_bad_inputs():
    fp = jnp.asarray(_field(4, 20))
    bad_eps = (0.0, -1.0, float("nan"), float("inf"))
    with pytest.raises(ValueError):
        weno7_ffi.faces(fp.astype(jnp.float32), fp.astype(jnp.float32), _WENO7_EPS)
    with pytest.raises(ValueError):
        weno7_ffi.faces(fp, jnp.asarray(_field(3, 20)), _WENO7_EPS)
    with pytest.raises(ValueError):
        weno7_ffi.faces(fp[..., :8], fp[..., :8], _WENO7_EPS)
    with pytest.raises(ValueError):
        weno7_ffi.faces(jnp.zeros((0, 28)), jnp.zeros((0, 28)), _WENO7_EPS)
    for eps in bad_eps:
        with pytest.raises(ValueError):
            weno7_ffi.faces(fp, fp, eps)


def test_handler_rejects_bad_buffers():
    """绕过 faces() 直接给 target 喂错的缓冲区：handler 要报错，不能按 double 读。"""
    weno7_ffi._register()
    rows, nx = 4, 20
    out = jax.ShapeDtypeStruct((rows, nx + 1), jnp.float64)

    def call(fp, fm, **attrs):
        fn = jffi.ffi_call(weno7_ffi.TARGET, (out, out), custom_call_api_version=4)
        return jax.block_until_ready(jax.jit(lambda a, b: fn(a, b, **attrs))(fp, fm))

    fp32 = jnp.asarray(_field(rows, nx), dtype=jnp.float32)
    with pytest.raises(Exception, match="weno7_ffi"):
        call(fp32, fp32, rows=rows, nx=nx, eps=_WENO7_EPS)
    wide = jnp.asarray(_field(rows, nx + 2))            # 元素数比 rows × (nx + 2*LAP) 多
    with pytest.raises(Exception, match="weno7_ffi"):
        call(wide, wide, rows=rows, nx=nx, eps=_WENO7_EPS)
    good = jnp.asarray(_field(rows, nx))
    with pytest.raises(Exception, match="weno7_ffi"):
        call(good, good, rows=rows, nx=nx, eps=0.0)      # eps 不是有限正数
    with pytest.raises(Exception, match="weno7_ffi"):
        call(good, good, rows=rows, nx=nx, eps="abc")    # eps 不是标量属性
    swapped = jnp.asarray(_field(rows, nx).T.copy())     # 元素数一样，末轴错位
    with pytest.raises(Exception, match="weno7_ffi"):
        call(swapped, swapped, rows=rows, nx=nx, eps=_WENO7_EPS)
    with pytest.raises(Exception, match="weno7_ffi"):
        call(good, good, rows=2 ** 40, nx=nx, eps=_WENO7_EPS)   # 属性值超出核里 int 索引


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


def test_compile_cache_follows_switch(tmp_path):
    """同一套块 关 → 开 → 关：得到两批求解函数，target 出现和消失（缓存键含开关）。"""
    args = build_parser().parse_args(
        ["--case", "sod", "--dt", "1e-4", "--ni", "16", "--nj", "8", "--nk", "4",
         "--scheme", "WENO7", "--out-dir", str(tmp_path)])
    state = prepare_state(args)
    built = multiblock.build_single(state)
    q = jnp.asarray(state.cons0)

    def compiled():
        return multiblock.compile_blocks(built, None, None, "WENO7")

    try:
        config.set_weno7_ffi(False)
        off = compiled()
        config.set_weno7_ffi(True)
        on = compiled()
    finally:
        config.set_weno7_ffi(False)
    again = compiled()
    assert off is again and on is not off
    assert weno7_ffi.TARGET not in jax.jit(off.rhs[0]).lower(q).as_text()
    assert weno7_ffi.TARGET in jax.jit(on.rhs[0]).lower(q).as_text()
