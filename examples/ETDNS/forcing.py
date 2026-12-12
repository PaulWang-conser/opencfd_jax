#!/usr/bin/env python3
"""强迫项 Z0：把平均流沿流向的发展折成只依赖壁法向坐标的源项，加进时间发展盒子的右端项。

文章附录 (A11)：∂U/∂t = ∂F/∂x + ∂G/∂y + ∂H/∂z + Z0 + Z1。(A12)：Z0 = ∂F̄/∂ξ，F̄ 是平均的流向通量
向量，ξ 是慢变量（就是 x）。空间发展的边界层里，平均量沿 x 的发展靠 ∂F̄/∂x 和别的项平衡；在流向
周期的盒子里平均量的 ∂/∂x 是零，把 Z0 作为只依赖 y 的源项加回右端项，这一站的平衡关系在盒子里
照样成立，平均流就是定常的。程序的右端项是 −∂(通量)/∂x，所以交给 ``source=`` 的是 S = −∂F̄/∂x。

F̄ 取层流、二维的，略去 O(1/Re) 的 x 向黏性、导热项和 (A13) 的 Zm。程序的记号（通量不带负号）：
    F̄ = [ρ̄ū；ρ̄ū²（∂p̄/∂x = 0，τ̄xx 略）；ρ̄ūv̄ − τ̄xy；0；ū(Ē + p̄)]
    Ḡ = [ρ̄v̄；ρ̄ūv̄ − τ̄xy；v̄(Ē + p̄) − ūτ̄xy − k∂T̄/∂y]
其中 τ̄xy = (μ̄/Re)·∂ū/∂y，Ē = p̄/(γ−1) + ½ρ̄(ū² + v̄²)，k∂T̄/∂y = (μ̄/(Re·Pr))·cp·∂T̄/∂y。
层流边界层的定常关系是 ∂F̄/∂x + ∂Ḡ/∂y = 0，所以 S = ∂Ḡ/∂y，本程序用这一条核对符号和约定。

层流阶段 F̄ 取自层流解：用 clbl.py 的推进走到目标站（缺省是 Re_δ1=10⁴ 的那一站，文章转捩开始的
状态），连同它前面的两站，ξ 导数用文章 (A8) 的二阶后向差分（等距时就是 (3F₃ − 4F₂ + F₁)/(2Δx)）。
湍流发展起来以后，F̄ 要换成湍流的统计平均并按文章的逐站推进更新，这一步还没做。

用法（在本目录下）：
    python forcing.py                  # 写 forcing_lam.npz：键 profile 是 (5, nj)，按网格沿 j 的点
    python run_etdns.py --forcing forcing_lam.npz
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from opencfd_jax.src.utils import clbl  # noqa: E402

GAMMA = 1.4


def sutherland(temp, suth):
    """μ/μ∞ = T^{3/2}(1+S)/(T+S)，和 clbl.March.viscosity 同一个式子。"""
    temp = np.asarray(temp, dtype=float)
    return temp ** 1.5 * (1.0 + suth) / (temp + suth)


def laminar_station(re_d1, mach, tw, re, pr, suth, t_inf, xf, nx, ny, dy):
    """推进层流解到 Re_δ1 第一次达到 ``re_d1`` 的站，连同它前面的两站一起返回。

    返回 (stations, x)：``stations`` 是三站的 (ρ, u, v, T)（都在网格点上，y 均匀、间距 dy），
    从旧到新，第三站是目标站；``x`` 是目标站的位置。
    """
    dx = xf / (nx - 1)
    state = clbl.March(mach, tw, re, pr, suth, t_inf, nx, ny, dx, dy)
    saved = deque(maxlen=3)

    def snapshot():
        # v 用连续方程积分的（v_by_continuity），不用递推的 v0：递推的 v 在自由来流里被 Fortran
        # 那句"逐位相等就置零"砍成了零和孤立的尖峰，会把它带进强迫项
        return (state.rho.copy(), state.u0.copy(), state.v_by_continuity(), state.xm1 * state.h0)

    saved.append(snapshot())                           # 前缘
    for n in range(1, nx):
        state.station()
        saved.append(snapshot())
        if len(saved) == 3 and state.displacement()[1] >= re_d1:
            return list(saved), n * dx
    raise SystemExit(f"Re_delta1 never reaches {re_d1:g} before x={xf:g}; give a longer --xf")


def x_flux(station, y, re, suth, mach):
    """一站的平均流向通量 F̄，形状 (5, ny)。"""
    rho, u, v, temp = station
    tau_xy = sutherland(temp, suth) * np.gradient(u, y) / re
    p = np.full_like(rho, 1.0 / (GAMMA * mach ** 2))    # p̄ 是常数
    energy = p / (GAMMA - 1.0) + 0.5 * rho * (u * u + v * v)
    return np.stack([rho * u, rho * u * u, rho * u * v - tau_xy, np.zeros_like(rho),
                     u * (energy + p)])


def y_flux(station, y, re, suth, mach, pr):
    """一站的平均壁法向通量 Ḡ 的连续、x 动量、能量三个分量，形状 (3, ny)。"""
    rho, u, v, temp = station
    mu = sutherland(temp, suth)
    tau_xy = mu * np.gradient(u, y) / re
    p = np.full_like(rho, 1.0 / (GAMMA * mach ** 2))
    energy = p / (GAMMA - 1.0) + 0.5 * rho * (u * u + v * v)
    cp = 1.0 / ((GAMMA - 1.0) * mach ** 2)              # cp，无量纲（程序的 Cp）
    conduction = -(mu / (re * pr)) * cp * np.gradient(temp, y)      # −k ∂T̄/∂y
    return np.stack([rho * v, rho * u * v - tau_xy, v * (energy + p) - u * tau_xy + conduction])


def source_from_fluxes(first, second, third, dx):
    """S = −∂F̄/∂x，二阶后向差分 (A8)（等距）：∂F̄/∂x = (3F₃ − 4F₂ + F₁)/(2Δx)。"""
    return -(3.0 * third - 4.0 * second + first) / (2.0 * dx)


def balance(source, station, y, re, suth, mach, pr, limit=3.0):
    """核对 S = ∂Ḡ/∂y。返回 (mismatch, scale)：连续、x 动量、能量三个分量在 y<limit 里的
    最大偏差和 ∂Ḡ/∂y 的最大值，都是 (3,)。"""
    d_gdy = np.gradient(y_flux(station, y, re, suth, mach, pr), y, axis=1)
    # 壁面那两点只能用到单侧差分，不比；从第三个点起四位有效数字一致
    inside = (y >= 2.0 * (y[1] - y[0])) & (y < limit)
    mismatch = np.abs(source[[0, 1, 4]][:, inside] - d_gdy[:, inside]).max(axis=1)
    return mismatch, np.abs(d_gdy[:, inside]).max(axis=1)


def build(args):
    """算目标站的强迫项，插到网格沿 j 的点上。返回 (profile, facts)。"""
    stations, x = laminar_station(args.re_d1, args.mach, args.tw, args.re, args.pr, args.suth,
                                  args.t_inf, args.xf, args.nx, args.ny, args.dy)
    dx = args.xf / (args.nx - 1)
    y = np.arange(args.ny) * args.dy
    s = args.suth / args.t_inf                              # Sutherland 的 S = 110.4K/T∞（程序的 Tsb）
    fluxes = [x_flux(station, y, args.re, s, args.mach) for station in stations]
    source = source_from_fluxes(*fluxes, dx)
    # 核对用的 v 和 S₁ 是同一个导数（连续方程积分出来的），这样连续那一行必然相抵，
    # 动量和能量两行才是真正的检验：符号、黏性项和导热项的约定错了都会在这里露出来
    rho, u, _, temp = stations[2]
    v = clbl.entrainment([station[0] * station[1] for station in stations], dx, y, rho)
    mismatch, scale = balance(source, (rho, u, v, temp), y, args.re, s, args.mach, args.pr)
    ys = clbl.mesh_ys(args.mesh, args.zone)
    if ys[0] != 0.0 or np.any(np.diff(ys) <= 0):
        raise SystemExit("the mesh points along j must start at 0 (the wall) and increase")
    profile = np.stack([np.interp(ys, y, row) for row in source])
    facts = {"x": x, "dx": dx, "y": y, "source": source, "mismatch": mismatch, "scale": scale}
    return profile, facts


def build_parser():
    p = argparse.ArgumentParser(description="forcing term Z0 of the ETDNS case from the laminar "
                                            "solution: the streamwise derivative of the mean "
                                            "streamwise flux, written as a (5, nj) profile for "
                                            "run_etdns.py --forcing")
    p.add_argument("--mesh", default=str(HERE / "MaederM3.cgns"),
                   help="CGNS mesh whose j line gives the y stations of the profile")
    p.add_argument("--zone", default=None, help="zone of the CGNS mesh to read")
    p.add_argument("--out", default=str(HERE / "forcing_lam.npz"), help="where to write the profile")
    p.add_argument("--re-d1", type=float, default=1.0e4,
                   help="station where the laminar displacement-thickness Reynolds number first "
                        "reaches this value")
    p.add_argument("--mach", type=float, default=3.0, help="free-stream Mach number")
    p.add_argument("--tw", type=float, default=2.5, help="wall temperature over T_inf")
    p.add_argument("--re", type=float, default=1.0e4, help="Reynolds number per mesh unit (physics.Re)")
    p.add_argument("--pr", type=float, default=0.7, help="Prandtl number")
    p.add_argument("--suth", type=float, default=110.4, help="Sutherland constant in K")
    p.add_argument("--t-inf", type=float, default=288.15,
                   help="free-stream temperature in K, only sets Suth/T_inf")
    p.add_argument("--xf", type=float, default=600.0, help="march the laminar solution at least up to here")
    p.add_argument("--nx", type=int, default=4001, help="number of stations along x")
    p.add_argument("--ny", type=int, default=10001, help="number of points along y of the march")
    p.add_argument("--dy", type=float, default=1.0e-3, help="spacing along y of the march")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    profile, facts = build(args)
    np.savez(args.out, profile=profile, x=facts["x"])
    print(f"station x={facts['x']:.6g} (Re_delta1={args.re_d1:g}), dx={facts['dx']:.4g}")
    for name, row in zip(("mass", "x-momentum", "y-momentum", "z-momentum", "energy"), profile):
        print(f"  {name:11s} max |S| = {np.abs(row).max():.4e}")
    for name, bad, size in zip(("mass", "x-momentum", "energy"), facts["mismatch"], facts["scale"]):
        print(f"  balance {name:11s}: max |S - dG/dy| = {bad:.3e}, max |dG/dy| = {size:.3e}, "
              f"ratio {bad / size:.3g}")
    print(f"wrote {args.out}: profile {profile.shape}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))     # 仓库根目录，没安装时也能 import oj
    sys.exit(main())
