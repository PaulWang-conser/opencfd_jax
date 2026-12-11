"""WENO7 面重构的手写 FP64 核，经 typed XLA FFI 接进 jit（V1.0 计划 Step 8 手写算子第一刀）。

核做的事和 :func:`opencfd_jax.src.schemes._weno7_face_P`（正通量）及其镜像（负通量）一样，
代数也照生产式写（权重是各 ``ε+S`` 的乘积，只做一次除法），区别只在：

* 一个核同时算正、负两组面通量，两组的模板是同一段数据的正序和逆序，8 个值共用；
* 每个线程算 ``FPT`` 个相邻面，模板值在寄存器里复用；
* 乘加写成显式的 ``__fma_rn``（编译加 ``--fmad=false``，编译器不再自己收缩），所以每一份展开的循环
  走同一串操作、同一行里相同模板的面值逐位相同；和 JAX 的结果差在 1e-15 量级，不是逐位。

接入方式（两段胶水）：

* ``weno7_ffi_handler.c``：native C 的 typed FFI handler。XLA 给它 stream、缓冲区指针和属性，
  它用 CUDA Driver API 把 :data:`FUNCTION` 启动到那条 stream 上，不同步、不分配。
* 本模块：CuPy 调 NVRTC 把核编成 cubin、gcc 把 handler 编成 ``.so``（都缓存在
  ``~/.cache/opencfd_jax/weno7-ffi``，可用 ``OPENCFD_JAX_FFI_CACHE`` 改），注册成 FFI target，
  再用 :func:`jax.ffi.ffi_call` 包一层给 :func:`faces`。

开关在 :func:`opencfd_jax.src.config.set_weno7_ffi`；关着的时候整条链都是 JAX。
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import subprocess
import threading
from pathlib import Path

import jax
import jax.numpy as jnp
from jax import ffi as jffi

from .fields import LAP

TARGET = "weno7_f64_pm"          # 注册给 XLA 的 target 名
FUNCTION = "k_weno7_f64_pm"      # cubin 里的核函数名
FPT = 4                          # 每个线程算几个相邻面
BLOCK = 128                      # 启动的 block 尺寸
# 乘加由核里的 __fma_rn 显式给出，编译器自己不再收缩（--fmad=false）；除法和开方保持 IEEE 精度。
NVRTC_OPTIONS = ("--fmad=false", "--prec-div=true", "--prec-sqrt=true", "--ftz=false")
HANDLER_SOURCE = Path(__file__).with_name("weno7_ffi_handler.c")

KERNEL_SOURCE = f"""
#define LAP {LAP}
#define FPT {FPT}

/* 一个面的 WENO7 重构：s0..s6 是模板上的七个分裂通量。
 * 乘加全部写成显式的 __fma_rn（编译时另加 --fmad=false，编译器不再自己收缩）：这样每一份展开的
 * 循环走的是同一串操作，常数行上各面的结果逐位相同。让编译器自己收缩时它给各份选的 FMA 结合
 * 不一样，同一行里会差 1 ulp，对称算例上会被放大成可见的展向不对称。 */
__device__ __forceinline__ double lin4(double c0, double a0, double c1, double a1,
                                       double c2, double a2, double c3, double a3) {{
    return __fma_rn(c0, a0, __fma_rn(c1, a1, __fma_rn(c2, a2, __dmul_rn(c3, a3))));
}}

__device__ __forceinline__ double smooth(double ta, double tb, double tc) {{
    return __fma_rn(80.0, __dmul_rn(ta, tc),
                    __fma_rn(1043.0, __dmul_rn(tc, tc),
                             __fma_rn(1040.0, __dmul_rn(tb, tb),
                                      __dmul_rn(960.0, __dmul_rn(ta, ta)))));
}}

__device__ __forceinline__ double weno7_face(double s0, double s1, double s2, double s3,
                                            double s4, double s5, double s6, double eps) {{
    double S0 = smooth(lin4(-2.0, s0, 9.0, s1, -18.0, s2, 11.0, s3),
                       lin4(-6.0, s0, 24.0, s1, -30.0, s2, 12.0, s3),
                       lin4(-6.0, s0, 18.0, s1, -18.0, s2, 6.0, s3));
    double S1 = smooth(lin4(1.0, s1, -6.0, s2, 3.0, s3, 2.0, s4),
                       lin4(6.0, s2, -12.0, s3, 6.0, s4, 0.0, s4),
                       lin4(-6.0, s1, 18.0, s2, -18.0, s3, 6.0, s4));
    double S2 = smooth(lin4(-2.0, s2, -3.0, s3, 6.0, s4, -1.0, s5),
                       lin4(6.0, s3, -12.0, s4, 6.0, s5, 0.0, s5),
                       lin4(-6.0, s2, 18.0, s3, -18.0, s4, 6.0, s5));
    double S3 = smooth(lin4(-11.0, s3, 18.0, s4, -9.0, s5, 2.0, s6),
                       lin4(12.0, s3, -30.0, s4, 24.0, s5, -6.0, s6),
                       lin4(-6.0, s3, 18.0, s4, -18.0, s5, 6.0, s6));
    double b0 = __dadd_rn(eps, S0); double b1 = __dadd_rn(eps, S1);
    double b2 = __dadd_rn(eps, S2); double b3 = __dadd_rn(eps, S3);
    double a0 = b1 * b1 * b2 * b2 * b3 * b3;
    double a1 = 12.0 * b0 * b0 * b2 * b2 * b3 * b3;
    double a2 = 18.0 * b0 * b0 * b1 * b1 * b3 * b3;
    double a3 = 4.0 * b0 * b0 * b1 * b1 * b2 * b2;
    double am = __dadd_rn(__dadd_rn(a0, a1), __dadd_rn(a2, a3));
    double q0 = lin4(-3.0, s0, 13.0, s1, -23.0, s2, 25.0, s3);
    double q1 = lin4(1.0, s1, -5.0, s2, 13.0, s3, 3.0, s4);
    double q2 = lin4(-1.0, s2, 7.0, s3, 7.0, s4, -1.0, s5);
    double q3 = lin4(3.0, s3, 13.0, s4, -5.0, s5, 1.0, s6);
    double p = lin4(1.0, __dmul_rn(q0, a0), 1.0, __dmul_rn(q1, a1),
                    1.0, __dmul_rn(q2, a2), 1.0, __dmul_rn(q3, a3));
    return __ddiv_rn(p, __dmul_rn(12.0, am));
}}

/* g 正、负两组分裂通量都是 (rows, nx+2*LAP) 行主序；out 是各自的 (rows, nx+1) 面通量。
 * 面 j 的正模板是 g[j .. j+6]，负模板是同一段的逆序 g[j+7 .. j+1]，所以一个线程把
 * FPT+7 个值读进寄存器就够两组用。 */
extern "C" __global__ void {FUNCTION}(const double* __restrict__ gp,
                                      const double* __restrict__ gm,
                                      double* __restrict__ op,
                                      double* __restrict__ om,
                                      double eps, int rows, int nx) {{
    const int faces = nx + 1;
    const int groups = (faces + FPT - 1) / FPT;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * groups) return;
    const int row = idx / groups;
    const int j0 = (idx % groups) * FPT;
    const long base = (long)row * (nx + 2 * LAP) + j0;
    /* 最后一个组会读到行尾以外，夹到行内最后一个元素（多出来的值用不到） */
    const int lim = nx + 2 * LAP - 1 - j0;
    double sp[FPT + 7];
    double sm[FPT + 7];
#pragma unroll
    for (int i = 0; i < FPT + 7; ++i) {{
        const int o = i < lim ? i : lim;
        sp[i] = gp[base + o];
        sm[i] = gm[base + o];
    }}
#pragma unroll
    for (int f = 0; f < FPT; ++f) {{
        const int j = j0 + f;
        /* 四个面都算，只跳过越界的写入。weno7_face 里是显式 __fma_rn，展开的各份走同一串操作，
         * 所以同一行里相同模板的面值逐位相同（让编译器自己收缩时各份选的 FMA 结合不同，会差
         * 1 ulp，对称算例上会被放大成可见的展向不对称）。 */
        const double vp =
            weno7_face(sp[f], sp[f + 1], sp[f + 2], sp[f + 3], sp[f + 4], sp[f + 5], sp[f + 6], eps);
        const double vm =
            weno7_face(sm[f + 7], sm[f + 6], sm[f + 5], sm[f + 4], sm[f + 3], sm[f + 2], sm[f + 1], eps);
        if (j < faces) {{
            op[(long)row * faces + j] = vp;
            om[(long)row * faces + j] = vm;
        }}
    }}
}}
"""

_REGISTERED = False
_LIB = None                 # 显式持有 CDLL：注册给 XLA 的函数指针在库里，库不能被回收
_LOCK = threading.Lock()


def _cache_dir() -> Path:
    root = os.environ.get("OPENCFD_JAX_FFI_CACHE")
    path = Path(root) if root else Path.home() / ".cache" / "opencfd_jax" / "weno7-ffi"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _nvrtc_version(cucomp, cupy) -> str:
    """编 cubin 的 NVRTC 版本；取不到就退回 CuPy 的版本号（wheel 里带着 NVRTC）。"""
    try:
        return str(cucomp._get_nvrtc_version())
    except Exception:                       # noqa: BLE001
        return cupy.__version__


def _cubin_path() -> Path:
    """NVRTC 编出当前 GPU 架构的 cubin；同一份源码、选项、架构和 NVRTC 版本只编一次。"""
    import cupy
    from cupy.cuda import compiler as cucomp

    cc = cupy.cuda.Device().compute_capability
    key = hashlib.sha256(
        (KERNEL_SOURCE + "|".join(NVRTC_OPTIONS)
         + f"|{cc}|{_nvrtc_version(cucomp, cupy)}").encode("utf-8")).hexdigest()[:16]
    path = _cache_dir() / f"{FUNCTION}_{cc}_{key}.cubin"
    if not path.exists():
        cubin, _ = cucomp.compile_using_nvrtc(KERNEL_SOURCE, options=NVRTC_OPTIONS, arch=cc)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(cubin)
        os.replace(tmp, path)
    return path


def _handler_path() -> Path:
    """gcc 把 handler 编成 .so；头文件用 jaxlib 自带的那份，ABI 改动在编译期就报。

    缓存键里算的是头文件的内容和 jaxlib 的版本，不是头文件目录——原地升级 jaxlib 以后不会
    复用旧的 .so。
    """
    import jaxlib

    include = jffi.include_dir()
    header = Path(include) / "xla" / "ffi" / "api" / "c_api.h"
    key = hashlib.sha256(
        HANDLER_SOURCE.read_bytes() + header.read_bytes()
        + f"|{jaxlib.__version__}|{FPT}|{BLOCK}|{LAP}".encode("utf-8")).hexdigest()[:16]
    path = _cache_dir() / f"libweno7_ffi_{key}.so"
    if not path.exists():
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", f"-I{include}",
                        f"-DWENO7_FFI_FPT={FPT}", f"-DWENO7_FFI_BLOCK={BLOCK}",
                        f"-DWENO7_FFI_LAP={LAP}",
                        "-o", str(tmp), str(HANDLER_SOURCE), "-ldl", "-lpthread", "-lm"],
                       check=True)
        os.replace(tmp, path)
    return path


def _register() -> None:
    """注册 FFI target（只做一次）。平台写 ``"gpu"``：这个 jaxlib 只认 ``gpu``→``CUDA``，
    写 ``"cuda"`` 的 target 永远找不到。"""
    global _REGISTERED, _LIB
    if _REGISTERED:
        return
    with _LOCK:                              # 两个线程同时第一次 trace 时只注册一次
        if _REGISTERED:
            return
        if jax.default_backend() != "gpu":
            raise RuntimeError("weno7_ffi: 手写核只在 GPU 后端上用（config.set_weno7_ffi 打开了，"
                               "但当前不是 GPU）")
        lib = ctypes.CDLL(str(_handler_path()))
        lib.weno7_ffi_set_kernel.restype = ctypes.c_int
        lib.weno7_ffi_set_kernel.argtypes = (ctypes.c_char_p, ctypes.c_char_p)
        rc = lib.weno7_ffi_set_kernel(str(_cubin_path()).encode("utf-8"), FUNCTION.encode("utf-8"))
        if rc:
            raise RuntimeError(f"weno7_ffi: 配核失败（rc={rc}）")
        jffi.register_ffi_target(TARGET, jffi.pycapsule(lib.weno7_ffi_handler),
                                 platform="gpu", api_version=1)
        _LIB = lib
        _REGISTERED = True


def faces(fp, fm, eps):
    """正、负分裂通量的 WENO7 面重构。

    ``fp``、``fm`` 的末轴是求解轴（含 2*LAP 层鬼胞），两个都要是 float64、形状一样；返回的面
    通量 ``(Fp, Fm)`` 末轴长 ``nx+1``，其余轴和输入一样。``eps`` 是该方向通量单位下的 epsilon，
    必须是有限正数。不合这些条件直接报错——核按 double 读四个缓冲区，形状或 dtype 不对会越界。
    """
    if fp.dtype != jnp.float64 or fm.dtype != jnp.float64:
        raise ValueError(f"weno7_ffi.faces: 输入要 float64，给的是 {fp.dtype} 和 {fm.dtype}")
    if fp.shape != fm.shape:
        raise ValueError(f"weno7_ffi.faces: 两个输入形状要一样，给的是 {fp.shape} 和 {fm.shape}")
    if fp.ndim < 1 or fp.size < 1:
        raise ValueError(f"weno7_ffi.faces: 输入不能是空数组（形状 {fp.shape}）")
    nx = fp.shape[-1] - 2 * LAP
    if nx < 1:
        raise ValueError(f"weno7_ffi.faces: 末轴至少要有 {2 * LAP + 1} 个点，"
                         f"给的是 {fp.shape[-1]}")
    rows = 1
    for dim in fp.shape[:-1]:
        rows *= int(dim)
    eps = float(eps)
    if not (math.isfinite(eps) and eps > 0.0):
        raise ValueError(f"weno7_ffi.faces: eps 要有限正数，给的是 {eps!r}")
    groups = (nx + 1 + FPT - 1) // FPT
    if nx + 2 * LAP > 2 ** 31 - 1 or rows * groups > 2 ** 31 - 1:
        raise ValueError(f"weno7_ffi.faces: rows={rows}、nx={nx} 超出核里 int 索引的范围")
    lead = tuple(fp.shape[:-1])
    _register()                      # 校验都过了才注册：坏输入不该先触发编译或缺依赖的报错
    out = jax.ShapeDtypeStruct(lead + (nx + 1,), fp.dtype)
    call = jffi.ffi_call(TARGET, (out, out), custom_call_api_version=4)
    return call(fp, fm, rows=rows, nx=nx, eps=eps)
