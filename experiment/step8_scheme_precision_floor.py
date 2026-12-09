"""Step 8 精度专项的试验三：各差分格式在 FP64 / FP32 下的精度底（不动生产路径）。

试验一（``step8_weno_precision_matrix.py``）把 WENO7 拆成五段逐段降精度，结论是"哪一段降都
一样，du 的误差底 ≈ 通量偏差 / h"。这里把它推广到 jisen 要求覆盖的其余格式（OMP 系列不做）：

    无粘：UP7、NND2、WENO5、WENO7（``src/runtime_config.py`` 的 ``SCHEMES`` 里去掉 OMP6 系列）
    黏性：CD6、CD8（``src/viscous.py`` 的 ``cd_along_axis``）

做法：周期域上取 ``g(x) = mean + amp·sin(x)``，正/负分裂通量取 ``0.6g`` 和 ``0.4g``（两边都非零，
``fp + fm = g``），直接比半离散算子对解析导数 ``-g'`` 的 RMS 误差——排除 RK 的时间误差。同一份场
分别在 FP64（生产路径，``stable=False``）和 FP32（场舍到 FP32，``stable=True``，即现在 FP32 档的
走法）下跑。

用法（CPU 就够，不占显卡）：
    JAX_PLATFORMS=cpu ~/venv-jax/bin/python experiment/step8_scheme_precision_floor.py
    可选：--sizes 32,64,128,256  --mean 1.0  --amp 0.2
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from opencfd_jax.src import config                                # noqa: E402

config.enable_x64()

import jax.numpy as jnp                                           # noqa: E402

from opencfd_jax.src import schemes, viscous                      # noqa: E402
from opencfd_jax.src.fields import LAP                            # noqa: E402

F32 = jnp.float32
F64 = jnp.float64

INVISCID = ("UP7", "NND2", "WENO5", "WENO7")                      # OMP6 系列按 jisen 2026-12-09 不做
VISCOUS = ("CD6", "CD8")


def periodic(g, lap=LAP):
    return jnp.concatenate([g[..., -lap:], g, g[..., :lap]], axis=-1)


def field(n, mean, amp):
    x = 2.0 * jnp.pi * jnp.arange(n, dtype=F64) / n
    return x, mean + amp * jnp.sin(x)


def inviscid_du(name, g, h, dtype):
    """无粘格式的半离散 du。dtype=F32 时场舍到 FP32 并按现在 FP32 档的走法传 stable=True。"""
    stable = dtype == F32
    fp = (0.6 * g).astype(dtype)
    fm = (0.4 * g).astype(dtype)
    if name == "UP7":
        return schemes.up7_rhs_along_last_axis(fp, fm, h, bound=None, band_eps=None,
                                               stable=stable, nonref=(False, False))
    return schemes.SOLVE_SCHEMES[name](fp, fm, h, bound=None, stable=stable,
                                       nonref=(False, False))


def viscous_du(name, g, h, dtype):
    """黏性中心差分的导数（cd_along_axis 的输出就是导数，不带负号）。"""
    order = 6 if name == "CD6" else 8
    return viscous.cd_along_axis(g.astype(dtype), -1, h, order=order, bound=(0, 0))


def measure(kind, name, sizes, mean, amp):
    """返回 ({n: FP64 误差}, {n: FP32 误差})。"""
    out64, out32 = {}, {}
    for n in sizes:
        h = 2.0 * math.pi / n
        x, g = field(n, mean, amp)
        ghosts = periodic(g)
        exact = -amp * jnp.cos(x) if kind == "inviscid" else amp * jnp.cos(x)
        for dtype, store in ((F64, out64), (F32, out32)):
            if kind == "inviscid":
                du = inviscid_du(name, ghosts, h, dtype)   # 输出已经是内区（n 个点）
            else:
                du = viscous_du(name, ghosts, h, dtype)[..., LAP:-LAP]   # 两端是 edge pad，只看内区
            store[n] = float(jnp.sqrt(jnp.mean((du - exact) ** 2)))
    return out64, out32


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="各差分格式在 FP64 / FP32 下的精度底（CPU）")
    p.add_argument("--sizes", default="32,64,128,256")
    p.add_argument("--mean", type=float, default=1.0)
    p.add_argument("--amp", type=float, default=0.2)
    args = p.parse_args(argv)
    sizes = [int(item) for item in args.sizes.split(",") if item]

    print(f"场：g(x) = {args.mean:g} + {args.amp:g}·sin(x)，周期域；无粘取 fp=0.6g、fm=0.4g")
    print("误差是半离散算子对解析导数的 RMS；括号里是 FP32 相对 FP64 的倍数")
    print()
    head = f"{'格式':<8}" + "".join(f"{('N=' + str(n)):>26}" for n in sizes)
    print(head)
    print("-" * len(head))
    for kind, names in (("inviscid", INVISCID), ("viscous", VISCOUS)):
        for name in names:
            e64, e32 = measure(kind, name, sizes, args.mean, args.amp)
            cells = []
            for n in sizes:
                ratio = e32[n] / e64[n] if e64[n] > 0 else float("inf")
                cells.append(f"{e64[n]:.2e} / {e32[n]:.2e} ({ratio:.0f}x)")
            print(f"{name:<8}" + "".join(f"{cell:>26}" for cell in cells))
    print()
    print("读法：每一格是 FP64 误差 / FP32 误差（倍数）。FP32 的底由 |g| 和 h 决定（≈ 6e-8·|g|/h），")
    print("      和格式无关；所以要看的是各格式自己的离散误差（FP64 那一列）比 FP32 的底高多少。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
