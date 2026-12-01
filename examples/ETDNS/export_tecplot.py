#!/usr/bin/env python3
"""把 ETDNS 的检查点导成 Tecplot 能读的 ASCII 文件（.dat），拿来看场。

导两个文件，变量都是 x、y、z、ρ、u、v、w、T、p、当地马赫数和相对平面平均的脉动 u′、v′、w′、T′：

    <out>_field.dat    全场（每隔 ``--stride`` 个点取一个）加四个全分辨率切片：z 的中面（x-y），
                       y≈0.5、1.0、1.5 的三个 x-z 面
    <out>_profile.dat  沿 y 的平面平均剖面，和层流剖面并排，另带各脉动分量的平面均方根

用法（在本目录下）：
    python export_tecplot.py                              # 导 output/ 里步数最大的检查点
    python export_tecplot.py --checkpoint output/MaederM3-istep-00010000.npz --stride 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GAMMA, MACH = 1.4, 3.0        # 与 input.json 的 Ama 一致；p = ρT/(γM∞²)（Maeder (2.9)），当地声速 √T/M∞


def latest_checkpoint(folder):
    """输出目录里步数最大的检查点。"""
    files = sorted(folder.glob("*-istep-*.npz"))
    if not files:
        raise SystemExit(f"no checkpoint *-istep-*.npz under {folder}")
    return files[-1]


def load_coords(config_path):
    """网格坐标 (nk, nj, ni) 的 x、y、z，读法和 run_etdns.py 一样走 oj.load。"""
    import make_initial_field
    import oj
    coords = oj.load(make_initial_field.load_config(config_path)).info.coords
    return np.asarray(coords["x"]), np.asarray(coords["y"]), np.asarray(coords["z"])


def columns(x, y, z, field, mean):
    """一个区域的 (点数, 14) 数据表，列的次序就是 VARIABLES。Tecplot 要求 i 变化最快，
    数组 (nk, nj, ni) 按行展平正好如此。``mean`` 是五个平面平均，已铺成和 ``field`` 同形状。"""
    rho, u, v, w, temp = field
    speed = np.sqrt(u * u + v * v + w * w)
    fluct = np.stack([field[i] - mean[i] for i in range(1, 5)])
    table = np.stack([x, y, z, rho, u, v, w, temp, rho * temp / (GAMMA * MACH ** 2),
                      speed * MACH / np.sqrt(temp)])
    return np.concatenate([table, fluct]).reshape(14, -1).T


def spread(mean, shape, j=None):
    """沿 y 的平面平均 (nj,) 铺成区域的三维形状 (nk, nj, ni)。``j`` 给出时区域只有一层 y，
    是它在全场里的下标。"""
    if j is None:
        return tuple(np.broadcast_to(m[None, :, None], shape) for m in mean)
    return tuple(np.broadcast_to(m[j], shape) for m in mean)


VARIABLES = ("x", "y", "z", "rho", "u", "v", "w", "T", "p", "Mach",
             "u_fluct", "v_fluct", "w_fluct", "T_fluct")


def write_field(path, title, zones):
    """写多区域文件。``zones`` 是 (名字, (nk, nj, ni), 数据表) 的列表。"""
    with open(path, "w", newline="\n") as handle:
        handle.write(f'TITLE = "{title}"\n')
        handle.write("VARIABLES = " + " ".join(f'"{name}"' for name in VARIABLES) + "\n")
        for name, shape, table in zones:
            nk, nj, ni = shape
            handle.write(f'ZONE T="{name}", I={ni}, J={nj}, K={nk}, DATAPACKING=POINT\n')
            np.savetxt(handle, table, fmt="%.7g", delimiter=" ")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="export an ETDNS checkpoint to Tecplot ASCII files")
    p.add_argument("--checkpoint", default=None,
                   help="checkpoint to export (default: the latest under --output)")
    p.add_argument("--output", default=str(HERE / "output"), help="folder searched for checkpoints")
    p.add_argument("--config", default=str(HERE / "input.json"), help="run config (for the mesh)")
    p.add_argument("--profile", default=str(HERE / "flow1d-inlet.dat"),
                   help="laminar profile from clbl.py, put next to the plane mean")
    p.add_argument("--out", default=str(HERE / "tecplot" / "MaederM3"), help="prefix of the two files")
    p.add_argument("--stride", type=int, default=2, help="take every n-th point of the volume")
    p.add_argument("--slices", type=float, nargs="*", default=(0.5, 1.0, 1.5),
                   help="y of the full-resolution x-z slices")
    args = p.parse_args(argv)

    checkpoint = Path(args.checkpoint) if args.checkpoint else latest_checkpoint(Path(args.output))
    with np.load(checkpoint) as data:
        field = np.array(data["b0"])                                     # (5, nk, nj, ni)
        step = json.loads(data["_meta"].tobytes().decode())["step"]
    x, y, z = load_coords(args.config)
    rho, u, v, w, temp = field
    mean = tuple(part.mean(axis=(0, 2)) for part in field)               # 平面平均，沿 y
    zones = []

    def zone(name, pick, j=None):
        """``pick`` 是对 (nk, nj, ni) 各轴的切片，平面平均跟着 j 方向一起抽样；``j`` 见 spread。"""
        part = field[(slice(None),) + pick]
        every = pick[1].step or 1
        part_mean = mean if every == 1 else tuple(m[::every] for m in mean)
        zones.append((name, part.shape[1:],
                      columns(x[pick], y[pick], z[pick], part, spread(part_mean, part.shape[1:], j))))

    take = slice(None, None, args.stride)
    zone(f"volume stride {args.stride}", (take, take, take))
    k_mid = u.shape[0] // 2
    zone(f"slice k={k_mid} (x-y)", (slice(k_mid, k_mid + 1), slice(None), slice(None)))
    for height in args.slices:
        j = int(np.abs(y[0, :, 0] - height).argmin())
        zone(f"slice y={y[0, j, 0]:.4g} (x-z)", (slice(None), slice(j, j + 1), slice(None)), j)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    field_path, profile_path = out.with_name(out.name + "_field.dat"), out.with_name(out.name + "_profile.dat")
    write_field(field_path, f"ETDNS MaederM3 step {step}", zones)

    laminar = np.loadtxt(args.profile, skiprows=1, ndmin=2)             # y rho u v T
    rms = np.sqrt(np.maximum(np.stack([(part ** 2).mean(axis=(0, 2)) for part in field])
                             - np.square(np.stack(mean)), 0.0))
    profile = np.column_stack([y[0, :, 0]] + [part for part in mean] + [laminar[:, 1], laminar[:, 2], laminar[:, 4]]
                              + [rms[1], rms[2], rms[3], rms[4]])
    names = ("y", "rho_mean", "u_mean", "v_mean", "w_mean", "T_mean", "rho_laminar", "u_laminar",
             "T_laminar", "u_rms", "v_rms", "w_rms", "T_rms")
    with open(profile_path, "w", newline="\n") as handle:
        handle.write(f'TITLE = "ETDNS MaederM3 step {step}: plane mean and laminar profile"\n')
        handle.write("VARIABLES = " + " ".join(f'"{name}"' for name in names) + "\n")
        handle.write(f"ZONE T=\"profile\", I={profile.shape[0]}, DATAPACKING=POINT\n")
        for row in profile:
            handle.write(" ".join(f"{value:.8g}" for value in row) + "\n")

    print(f"exported step {step} of {checkpoint.name}")
    for name, shape, table in zones:
        print(f"  {name:28s} (nk, nj, ni) = {shape}, {table.shape[0]} points")
    print(f"wrote {field_path} ({field_path.stat().st_size / 1e6:.0f} MB)")
    print(f"wrote {profile_path} ({profile.shape[0]} rows)")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent.parent))       # 仓库根目录，没安装时也能 import oj
    sys.exit(main())
