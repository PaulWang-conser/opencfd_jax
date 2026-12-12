"""Step 8 精度专项的试验一：WENO7 的分段精度矩阵（不动生产路径）。

做法（照 Astra 第 37 轮的建议）：周期域上取正分裂通量 ``g(x) = mean + amp·sin(x)``、负分裂通量
零，直接把半离散空间算子的结果和解析导数 ``-(g' + 0)`` 比，**排除 RK 的时间误差**。同一份 FP64
输入上每次只把一段降到 FP32：

    in    输入先转 FP32 再升回 FP64（分裂通量进模板以前丢了多少）
    w     权重段（S_k、b_k、a_k、Σa）在 FP32 里算（W32P64）
    p     候选多项式在 FP32 里算
    mix   加权求和与除法在 FP32 里算
    fd    面求和、差分和 /h 在 FP32 里算
    base  全域中心化：先减全域均值再重构（基值在差分里解析地消掉）
    local 逐面中心化：每个面先减本模板的中心值 s3（减法在 FP64 里做），后面各段都在
          O(h) 的偏差上算；权重对常数平移不变，面通量 = s3 + 偏差的重构值
    du32  右端项算完再舍到 FP32（生产口径里右端项最后那一步）

另外三行整体对照：fp64（生产公式）、fp64-stable（FP64 下用稳定权重公式）、fp32（各段全 FP32 +
稳定权重，等价于现在的 FP32 档）。**全部开关关掉时本文件的重构与 ``schemes._weno7_face_P``
逐位相同**，脚本开头自检。

用法（CPU 就够，不占显卡）：
    JAX_PLATFORMS=cpu ~/venv-jax/bin/python experiment/step8_weno_precision_matrix.py
    可选：--sizes 32,64,128,256  --mean 1.0  --amp 0.2  --eps 3.456e-4
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # 仓库的上一级：opencfd_jax 是个包

from opencfd_jax.src import config                                # noqa: E402

config.enable_x64()

import jax                                                        # noqa: E402
import jax.numpy as jnp                                           # noqa: E402

from opencfd_jax.src import schemes                               # noqa: E402
from opencfd_jax.src.fields import LAP                            # noqa: E402

F32 = jnp.float32
F64 = jnp.float64


def periodic(g, lap=LAP):
    """内区两端各补 lap 层周期鬼胞：g (..., nx) → (..., nx + 2·lap)。"""
    return jnp.concatenate([g[..., -lap:], g, g[..., :lap]], axis=-1)


def weno7_face_segmented(g, eps, *, in32=False, w32=False, p32=False, mix32=False,
                         stable=False, base=None):
    """生产公式的分段版本：每一段可以单独降到 FP32。

    g: (..., nx + 2·LAP)，含鬼胞。返回紧凑面数组 (..., nx + 1)，与
    ``schemes._weno7_face_P`` 同一下标约定。段与段之间升回 FP64 只是为了表达清楚，
    FP32 → FP64 → FP32 不丢位，所以"全开"和整条链都在 FP32 里算是同一批数。
    """
    if in32:
        g = g.astype(F32).astype(F64)
    if base is not None and not isinstance(base, str):
        g = g - base                                   # 全域中心化：先减公共基值
    s0, s1, s2, s3, s4, s5, s6 = schemes._slice8(g, -3)[:7]
    ref = None
    if base == "local":
        # 逐面中心化：每个面先减掉本模板的中心值 s3。减法在 FP64 里做（偏差量级 O(h)），
        # 后面各段都在偏差上算；S_k 对常数平移不变（权重不受影响），q_k 的常数部分
        # （系数和 = 12）正好还原成 ref，所以面通量 = ref + 偏差的重构值。
        ref = s3
        s0, s1, s2, s3, s4, s5, s6 = (s - ref for s in (s0, s1, s2, s3, s4, s5, s6))

    # ---- 权重段：S_k、b_k、a_k、Σa ----
    wd = F32 if w32 else F64
    w0, w1, w2, w3, w4, w5, w6 = (s.astype(wd) for s in (s0, s1, s2, s3, s4, s5, s6))
    t0 = -2.0 * w0 + 9.0 * w1 - 18.0 * w2 + 11.0 * w3
    t1 = -6.0 * w0 + 24.0 * w1 - 30.0 * w2 + 12.0 * w3
    t2 = -6.0 * w0 + 18.0 * (w1 - w2) + 6.0 * w3
    S0 = 960.0 * t0 ** 2 + 1040.0 * t1 ** 2 + 1043.0 * t2 ** 2 + 80.0 * t0 * t2
    t0 = w1 - 6.0 * w2 + 3.0 * w3 + 2.0 * w4
    t1 = 6.0 * w2 - 12.0 * w3 + 6.0 * w4
    t2 = -6.0 * w1 + 18.0 * (w2 - w3) + 6.0 * w4
    S1 = 960.0 * t0 ** 2 + 1040.0 * t1 ** 2 + 1043.0 * t2 ** 2 + 80.0 * t0 * t2
    t0 = -2.0 * w2 - 3.0 * w3 + 6.0 * w4 - w5
    t1 = 6.0 * w3 - 12.0 * w4 + 6.0 * w5
    t2 = -6.0 * w2 + 18.0 * (w3 - w4) + 6.0 * w5
    S2 = 960.0 * t0 ** 2 + 1040.0 * t1 ** 2 + 1043.0 * t2 ** 2 + 80.0 * t0 * t2
    t0 = -11.0 * w3 + 18.0 * w4 - 9.0 * w5 + 2.0 * w6
    t1 = 12.0 * w3 - 30.0 * w4 + 24.0 * w5 - 6.0 * w6
    t2 = -6.0 * w3 + 18.0 * (w4 - w5) + 6.0 * w6
    S3 = 960.0 * t0 ** 2 + 1040.0 * t1 ** 2 + 1043.0 * t2 ** 2 + 80.0 * t0 * t2
    e = eps
    b0, b1, b2, b3 = e + S0, e + S1, e + S2, e + S3
    if stable:
        m = jnp.minimum(jnp.minimum(b0, b1), jnp.minimum(b2, b3))
        a0 = (m / b0) ** 2
        a1 = 12.0 * (m / b1) ** 2
        a2 = 18.0 * (m / b2) ** 2
        a3 = 4.0 * (m / b3) ** 2
    else:
        a0 = b1 * b1 * b2 * b2 * b3 * b3
        a1 = 12.0 * b0 * b0 * b2 * b2 * b3 * b3
        a2 = 18.0 * b0 * b0 * b1 * b1 * b3 * b3
        a3 = 4.0 * b0 * b0 * b1 * b1 * b2 * b2
    am = a0 + a1 + a2 + a3

    # ---- 候选段：四个候选多项式 ----
    pd = F32 if p32 else F64
    c0, c1, c2, c3, c4, c5, c6 = (s.astype(pd) for s in (s0, s1, s2, s3, s4, s5, s6))
    q0 = -3.0 * c0 + 13.0 * c1 - 23.0 * c2 + 25.0 * c3
    q1 = c1 - 5.0 * c2 + 13.0 * c3 + 3.0 * c4
    q2 = -c2 + 7.0 * c3 + 7.0 * c4 - c5
    q3 = 3.0 * c3 + 13.0 * c4 - 5.0 * c5 + c6

    # ---- 混合段：Σ q_k·a_k / (12·Σa) ----
    md = F32 if mix32 else F64
    a0m, a1m, a2m, a3m, amm = (x.astype(md) for x in (a0, a1, a2, a3, am))
    q0m, q1m, q2m, q3m = (x.astype(md) for x in (q0, q1, q2, q3))
    p = q0m * a0m + q1m * a1m + q2m * a2m + q3m * a3m
    out = (p / (12.0 * amm)).astype(F64)
    return out if ref is None else ref + out


def du_from_faces(face, h, *, fd32=False):
    """面通量差分：du[c] = -(F[c+1] - F[c]) / h，与 ``schemes._du_from_faces`` 同口径。"""
    if fd32:
        f = face.astype(F32)
        return (-(f[..., 1:] - f[..., :-1]) / F32(h)).astype(F64)
    return -(face[..., 1:] - face[..., :-1]) / h


VARIANTS = [
    # 名字, 开关
    ("fp64",            dict()),
    ("fp64-stable",     dict(stable=True)),
    ("fp32",            dict(in32=True, w32=True, p32=True, mix32=True, fd32=True, stable=True)),
    ("in32",            dict(in32=True)),
    ("w32",             dict(w32=True)),
    ("p32",             dict(p32=True)),
    ("mix32",           dict(mix32=True)),
    ("fd32",            dict(fd32=True)),
    ("w32+stable",      dict(w32=True, stable=True)),
    ("p32+mix32+fd32",  dict(p32=True, mix32=True, fd32=True)),
    ("fp32+base",       dict(in32=True, w32=True, p32=True, mix32=True, fd32=True, stable=True,
                             base="mean")),
    ("fp64+base",       dict(base="mean")),
    # 逐面中心化（base="local"）：输入不降到 FP32，中心化在 FP64 里做，偏差量级 O(h)；
    # du32 是生产口径里「右端项最后舍到 FP32」那一步。
    ("fp32+local",      dict(w32=True, p32=True, mix32=True, stable=True, base="local")),
    ("fp32+local+du32", dict(w32=True, p32=True, mix32=True, stable=True, base="local",
                             du32=True)),
    ("fp64+local",      dict(base="local")),
]


def field(n, mean, amp):
    x = 2.0 * jnp.pi * jnp.arange(n, dtype=F64) / n
    return x, mean + amp * jnp.sin(x)


def reference_face(n, mean, amp, eps, base_mode):
    """同一份场、同一套基值处理下的 FP64 生产通量，作为"通量丢几位"的参考。"""
    _, g = field(n, mean, amp)
    base = jnp.mean(g) if base_mode == "mean" else None
    return weno7_face_segmented(periodic(g), eps, base=base)


def run_variant(name, options, sizes, mean, amp, eps):
    """返回 ({n: du 的 RMS 误差}, {n: 面通量相对 FP64 生产通量的 RMS 偏差})。

    注意：面通量**不是**面点值。这个格式的通量和点值差一个光滑的 -(h²/24)g'' 量级的项
    （实测：N=32 时 RMS 2.24e-4、N=256 时 3.54e-6，∝ h²，最大值在 g'' 的极值处），它在
    相邻面作差时和中心差分的截断误差正好抵消，所以 du 才是 6 阶。拿面点值当参考会把这一
    项算成"误差"，所以这里比的是相对 FP64 通量的偏差。
    """
    options = dict(options)
    base_mode = options.pop("base", None)
    fd32 = options.pop("fd32", False)               # 面差分那一段归 du_from_faces
    du32 = options.pop("du32", False)               # 右端项最后舍到 FP32（生产口径）
    out, out_face = {}, {}
    for n in sizes:
        h = 2.0 * math.pi / n
        x, g = field(n, mean, amp)
        ghosts = periodic(g)
        base = jnp.mean(g) if base_mode == "mean" else base_mode
        face = weno7_face_segmented(ghosts, eps, base=base, **options)
        du = du_from_faces(face, h, fd32=fd32)
        if du32:
            du = du.astype(F32).astype(F64)
        exact = -amp * jnp.cos(x)
        out[n] = float(jnp.sqrt(jnp.mean((du - exact) ** 2)))
        ref = reference_face(n, mean, amp, eps, base_mode)
        out_face[n] = float(jnp.sqrt(jnp.mean((face - ref) ** 2)))
    return out, out_face


def self_check(eps):
    """全部开关关掉时必须和生产的 ``_weno7_face_P`` 逐位相同；组合起来的 du 也要和
    ``SOLVE_SCHEMES['WENO7']`` 逐位相同。"""
    n = 64
    h = 2.0 * math.pi / n
    x = 2.0 * jnp.pi * jnp.arange(n, dtype=F64) / n
    g = 1.0 + 0.2 * jnp.sin(x)
    ghosts = periodic(g)
    for stable in (False, True):
        mine = weno7_face_segmented(ghosts, eps, stable=stable)
        theirs = schemes._weno7_face_P(ghosts, eps=eps, stable=stable)
        assert np.array_equal(np.asarray(mine), np.asarray(theirs)), (stable, "face")
    zeros = jnp.zeros_like(ghosts)
    mine = du_from_faces(weno7_face_segmented(ghosts, eps), h)
    theirs = schemes.SOLVE_SCHEMES["WENO7"](ghosts, zeros, h)
    assert np.array_equal(np.asarray(mine), np.asarray(theirs)), "du"
    return True


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="WENO7 分段精度矩阵（半离散空间算子，CPU）")
    p.add_argument("--sizes", default="32,64,128,256")
    p.add_argument("--mean", type=float, default=1.0, help="分裂通量的均值（大均值、小波动）")
    p.add_argument("--amp", type=float, default=0.2, help="正弦的振幅")
    p.add_argument("--eps", type=float, default=schemes._WENO7_EPS, help="主模板 epsilon")
    args = p.parse_args(argv)
    sizes = [int(item) for item in args.sizes.split(",") if item]

    self_check(args.eps)
    print(f"自检通过：分段版本与 schemes._weno7_face_P、SOLVE_SCHEMES['WENO7'] 逐位相同"
          f"（eps={args.eps:g}）")
    print(f"场：g(x) = {args.mean:g} + {args.amp:g}·sin(x)，周期域；误差是半离散 du 对 -g'(x) 的 RMS")
    print()
    head = f"{'变体':<16}" + "".join(f"{('N=' + str(n)):>12}" for n in sizes) + "   阶（相邻两档）"
    print("半离散 du 对 -g'(x) 的 RMS 误差")
    print(head)
    print("-" * len(head))
    face_errors = {}
    for name, options in VARIANTS:
        errors, faces = run_variant(name, options, sizes, args.mean, args.amp, args.eps)
        face_errors[name] = faces
        orders = []
        for a, b in zip(sizes, sizes[1:]):
            if errors[a] > 0 and errors[b] > 0:
                orders.append(f"{math.log2(errors[a] / errors[b]):.2f}")
            else:
                orders.append("-")
        row = f"{name:<16}" + "".join(f"{errors[n]:>12.3e}" for n in sizes) + "   " + "  ".join(orders)
        print(row)
    print()
    print("面通量相对 FP64 生产通量的 RMS 偏差（不含差分的 1/h 放大；fp64 那两行恒为 0）")
    print(f"{'变体':<16}" + "".join(f"{('N=' + str(n)):>12}" for n in sizes))
    print("-" * (16 + 12 * len(sizes)))
    for name, _ in VARIANTS:
        print(f"{name:<16}" + "".join(f"{face_errors[name][n]:>12.3e}" for n in sizes))
    print()
    print("说明：fp64 是生产公式；fp32 各段全在 FP32 里（等价于现在的 FP32 档）；in/w/p/mix/fd 每次只降一段；")
    print("      base 是先减全域均值再重构（基值在差分里解析地消掉）；local 是逐面减本模板中心值 s3，")
    print("      各段都在 O(h) 的偏差上算；du32 是右端项算完再舍到 FP32（生产口径）。")
    print("      面通量不是面点值（见 run_variant 的说明），所以比的是相对 FP64 通量的偏差。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
