#!/usr/bin/env python3
"""造初始场：层流剖面加三维随机扰动，写成程序的检查点（第 0 步），input.json 用 time.restart 从它起算。

层流剖面来自 clbl.py 写的 flow1d-inlet.dat（Re_δ1=10⁴ 的平板层流边界层，也就是文章里转捩开始
时的状态），每一行对应网格沿 j 的一个点。扰动是随机的三维噪声：流向和展向的速度由 (i, k) 平面上
的流函数取旋度得到，在这个平面上无散；壁法向速度用另一份噪声。噪声在两个周期方向都带限（波数
指数超过 ``--kmax`` 的去掉），在壁法向乘一个包络：壁面上为零，在 ``--height``·δ₉₉ 处最大，再往外
衰减。``--amplitude`` 是包络峰值处流向速度脉动的平面均方根（来流速度的分数），另两个分量再乘
``--vmode``。密度和温度不加扰动。文章没有给扰动的幅值，这几个数是可调的。

用法（在本目录下）：
    python -m opencfd_jax.src.utils.clbl --mesh MaederM3.cgns --out flow1d-inlet.dat   # 先出层流剖面
    python make_initial_field.py      # 读 input.json 和 flow1d-inlet.dat，写 initial.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read_profile(path):
    """读 clbl.py 写的剖面：表头一行，其后每行 y rho u v T。"""
    data = np.loadtxt(path, skiprows=1, ndmin=2)
    if data.shape[1] < 5:
        raise SystemExit(f"{path} needs 5 columns (y rho u v T), got {data.shape[1]}")
    return {"y": data[:, 0], "rho": data[:, 1], "u": data[:, 2], "v": data[:, 3], "T": data[:, 4]}


def load_config(path):
    """读 input.json 成字典，给 oj.load 用：相对路径按配置文件所在的目录变成绝对路径，去掉
    time.restart（initial.npz 这时还不存在）。"""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    base = Path(path).resolve().parent
    for section, key in (("mesh", "file"), ("output", "dir")):
        if config.get(section, {}).get(key):
            config[section][key] = str((base / config[section][key]).resolve())
    config.get("time", {}).pop("restart", None)
    return config


def band_limited(shape, kmax, rng):
    """带限的白噪声，形状 (nk, nj, ni)：周期方向 (k, i) 上波数指数的绝对值在 kmax/2 以内保留，
    kmax/2 到 kmax 之间用余弦压到零，超过 kmax 的去掉。"""
    noise = rng.standard_normal(shape)
    orders_k = np.fft.fftfreq(shape[0]) * shape[0]          # 整数波数指数，可正可负
    orders_i = np.fft.rfftfreq(shape[2]) * shape[2]

    def window(orders):
        half = np.abs(orders)
        weight = np.ones_like(half, dtype=float)
        ramp = (half > 0.5 * kmax) & (half < kmax)
        weight[ramp] = 0.5 * (1.0 + np.cos(np.pi * (half[ramp] - 0.5 * kmax) / (0.5 * kmax)))
        weight[half >= kmax] = 0.0
        return weight

    # 先沿 i 做实数变换（输入是实数），再沿 k 做复数变换；反过来 rfft 碰到复数输入会报错
    spectrum = np.fft.fft(np.fft.rfft(noise, axis=2), axis=0)
    spectrum *= window(orders_k)[:, None, None] * window(orders_i)[None, None, :]
    return np.fft.irfft(np.fft.ifft(spectrum, axis=0), n=shape[2], axis=2)


def unit_rms(field):
    """把 (nk, nj, ni) 的场在每一层 y 上的平面均方根归一成 1。"""
    return field / np.sqrt((field ** 2).mean(axis=(0, 2)))[None, :, None]


def envelope(y, height):
    """壁法向的包络：壁面上为 0，y=height 处为 1，往外按 exp(−(y/height)²/2) 衰减。"""
    z = y / height
    return z * np.exp(0.5 * (1.0 - z * z))


def disturbances(coords, kmax, height, amplitude, vmode, seed):
    """三维扰动 (du, dv, dw)，形状 (nk, nj, ni)。流向和展向由流函数取旋度得到，在 (i, k) 平面上无散：
    两个分量用同一个比例因子归一，否则各自归一会破坏 ∂u/∂x + ∂w/∂z = 0。"""
    x, y, z = coords["x"][0, 0, :], coords["y"][0, :, 0], coords["z"][:, 0, 0]
    length_x, length_z = x.size * (x[1] - x[0]), z.size * (z[1] - z[0])   # 周期长度 = 顶点数 × 间距
    shape = (z.size, y.size, x.size)
    rng = np.random.default_rng(seed)
    wave_k = 2j * np.pi * np.fft.fftfreq(shape[0]) * shape[0] / length_z
    wave_i = 2j * np.pi * np.fft.rfftfreq(shape[2]) * shape[2] / length_x
    spectrum = np.fft.fft(np.fft.rfft(band_limited(shape, kmax, rng), axis=2), axis=0)
    d_dz = np.fft.irfft(np.fft.ifft(spectrum * wave_k[:, None, None], axis=0), n=shape[2], axis=2)
    d_dx = np.fft.irfft(np.fft.ifft(spectrum * wave_i[None, None, :], axis=0), n=shape[2], axis=2)
    du, dw = d_dz, -d_dx                                     # ∂u/∂x + ∂w/∂z = 0
    scale = np.sqrt(((du ** 2 + dw ** 2).mean(axis=(0, 2))))[None, :, None]   # 逐层的公共因子
    du, dw = du / scale, dw / scale
    weight = envelope(y, height)[None, :, None]
    du, dw = du * weight, dw * weight
    factor = amplitude / np.sqrt((du ** 2).mean(axis=(0, 2)))[int(np.argmin(np.abs(y - height)))]
    du, dw = du * factor, dw * factor                         # 包络峰值处流向扰动的平面均方根 = amplitude
    dv = unit_rms(band_limited(shape, kmax, rng)) * weight * amplitude * vmode
    return du, dv, dw


def build(case, profile, kmax, height, amplitude, vmode, seed):
    """初始场 (5, nk, nj, ni) 的原始变量：ρ、u、v、w、T。"""
    info = case.info
    y = np.asarray(info.coords["y"][0, :, 0])
    if profile["y"].size != y.size or not np.allclose(profile["y"], y, rtol=0, atol=1e-9 * max(1.0, y[-1])):
        raise SystemExit("the profile rows do not match the mesh points along j one for one: "
                         f"the profile has {profile['y'].size}, the mesh has {y.size}; "
                         "run clbl.py with this mesh first")
    reached = np.nonzero(profile["u"] > 0.99)[0]              # δ99：剖面的速度第一次超过 0.99u∞
    if not reached.size:
        raise SystemExit("the profile never reaches 0.99 of the free-stream velocity inside the mesh "
                         f"(max {profile['u'].max():.4g}); delta99 is needed to place the disturbances")
    edge = y[reached[0]]
    height = height * edge
    du, dv, dw = disturbances(info.coords, kmax, height, amplitude, vmode, seed)
    field = np.empty((5, info.nk, info.nj, info.ni))
    field[0] = profile["rho"][None, :, None]
    field[1] = profile["u"][None, :, None] + du
    field[2] = profile["v"][None, :, None] + dv
    field[3] = dw
    field[4] = profile["T"][None, :, None]
    field[1:4, :, 0, :] = 0.0                               # 壁面无滑移
    rms = np.sqrt((du ** 2).mean(axis=(0, 2)))               # 流向扰动的平面均方根，逐层
    peak = int(np.argmin(np.abs(y - height)))
    facts = {"delta99": float(edge), "height": float(height),
             "rms_at_peak": float(rms[peak]), "max": float(np.abs(du).max()),
             "energy": float(np.trapezoid(profile["rho"] * (rms ** 2), y))}
    return field, facts


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="initial field of the ETDNS case: the laminar profile from "
                                            "clbl.py plus random three-dimensional disturbances, "
                                            "written as a step-0 checkpoint")
    p.add_argument("--config", default=str(HERE / "input.json"), help="run config (mesh, physics); "
                                                                      "time.restart is ignored here")
    p.add_argument("--profile", default=str(HERE / "flow1d-inlet.dat"),
                   help="laminar profile from clbl.py (y rho u v T, one row per j point)")
    p.add_argument("--out", default=str(HERE / "initial.npz"), help="checkpoint to write")
    p.add_argument("--amplitude", type=float, default=0.05,
                   help="plane r.m.s. of the streamwise velocity disturbance where the envelope "
                        "peaks, as a fraction of the free-stream velocity")
    p.add_argument("--vmode", type=float, default=0.7,
                   help="wall-normal and spanwise disturbances relative to --amplitude")
    p.add_argument("--kmax", type=int, default=8,
                   help="largest wavenumber index of the disturbances in the periodic directions")
    p.add_argument("--height", type=float, default=0.5,
                   help="where the envelope peaks, as a fraction of delta99 of the laminar profile")
    p.add_argument("--seed", type=int, default=1, help="random seed")
    args = p.parse_args(argv)

    import oj
    from opencfd_jax.src import io, main
    case = oj.load(load_config(args.config))
    field, facts = build(case, read_profile(args.profile), args.kmax, args.height,
                         args.amplitude, args.vmode, args.seed)
    state = case.state
    grid, params = state.desc.grid, state.case["params"]
    viscous = bool(state.args.viscous or state.case.get("needs_viscous", False))
    io.save_checkpoint(args.out, {"b0": field},
                       meta=io.checkpoint_meta(state.args, params, 0.0, 0, state.args.dt, viscous=viscous,
                                               mesh=main._mesh_meta(state.args, grid), ni=grid.ni))
    print(f"wrote {args.out}: field {field.shape}, laminar delta99={facts['delta99']:.4f}, "
          f"envelope peak at y={facts['height']:.4f}")
    print(f"streamwise disturbance: plane r.m.s. at the peak {facts['rms_at_peak']:.4g} "
          f"(asked {args.amplitude:g}), max |du| {facts['max']:.4g}; "
          f"disturbance energy {facts['energy']:.4g}; vmode={args.vmode:g}, kmax={args.kmax}, "
          f"seed={args.seed}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))     # 仓库根目录，没安装时也能 import oj
    sys.exit(main())
