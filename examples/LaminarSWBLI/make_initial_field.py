#!/usr/bin/env python3
"""初始场：CLBL 的层流剖面沿流向铺满，每一站用该 x 的剖面，写成第 0 步的检查点 initial.npz，
input.json 用 time.restart 从它起算。

不用它的话初始场是均匀来流，壁面第一层只有 8e-5 厚，壁面上 u=0、旁边一层 u=1，黏性项一上来就是
巨大值，几百步就发散。网格、Ma、Re、Pr、壁温、dt 都从 input.json 读。

用法（在本目录下）：python make_initial_field.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))        # 仓库根目录，没安装时也能 import oj

from opencfd_jax.src.utils import clbl  # noqa: E402


def load_config(path):
    """读 input.json 成字典：相对路径按配置文件所在的目录变成绝对路径，去掉 time.restart。"""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    base = Path(path).resolve().parent
    for section, key in (("mesh", "file"), ("output", "dir")):
        if config.get(section, {}).get(key):
            config[section][key] = str((base / config[section][key]).resolve())
    config.get("time", {}).pop("restart", None)
    return config


def laminar_stations(xs, ys, mach, tw, re, pr, suth, t_inf, dx, dy):
    """CLBL 从前缘推进到 xs 的最大值，在 xs 的每个 x 所在的站存剖面，插到 ys 上。
    返回 (5, len(xs), len(ys))：ρ、u、v、0、T。"""
    nx = int(round(xs.max() / dx)) + 1
    ny = int(np.ceil(ys.max() / dy)) + 1
    state = clbl.March(mach, tw, re, pr, suth, t_inf, nx, ny, dx, dy)
    wanted = {int(round(x / dx)): k for k, x in enumerate(xs)}
    fields = np.empty((4, xs.size, ys.size))
    y_grid = np.arange(ny) * dy
    for n in range(1, nx):
        state.station()
        k = wanted.get(n)
        if k is not None:
            for comp, f in enumerate((state.rho, state.u, state.v_by_continuity(), state.xm1 * state.h)):
                fields[comp, k] = np.interp(ys, y_grid, f)
    return fields


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="initial field of the laminar shock/boundary-layer "
                                            "interaction case: the CLBL laminar profile at every "
                                            "streamwise station, written as a step-0 checkpoint")
    p.add_argument("--config", default=str(HERE / "input.json"), help="run config (time.restart is ignored)")
    p.add_argument("--out", default=str(HERE / "initial.npz"), help="checkpoint to write")
    p.add_argument("--dx", type=float, default=1.0e-4, help="station spacing of the march, in X_sh")
    p.add_argument("--dy", type=float, default=1.0e-4, help="spacing along y of the march, in X_sh")
    p.add_argument("--suth", type=float, default=110.4, help="Sutherland constant in K")
    args = p.parse_args(argv)

    import oj
    from opencfd_jax.src import io, main
    config = load_config(args.config)
    case = oj.load(config)
    state = case.state
    grid, params = state.desc.grid, state.case["params"]
    x = np.asarray(case.info.coords["x"])[0, 0, :]
    y = np.asarray(case.info.coords["y"])[0, :, 0]
    stations = laminar_stations(x, y, config["physics"]["Ama"], config["boundary"]["wall_temperature"],
                                config["physics"]["Re"], config["physics"]["pr"], args.suth,
                                config["physics"]["ref_t"], args.dx, args.dy)
    field = np.empty((5, grid.nk, grid.nj, grid.ni))
    for comp, value in enumerate((stations[0], stations[1], stations[2], None, stations[3])):
        if value is not None:                                # ρ、u、v、T 来自 CLBL，w 是 0
            field[comp] = value.T[None, :, :]                # 展向广播
    field[3] = 0.0
    field[1:4, :, 0, :] = 0.0                               # 壁面无滑移
    viscous = bool(state.args.viscous or state.case.get("needs_viscous", False))
    io.save_checkpoint(args.out, {"b0": field},
                       meta=io.checkpoint_meta(state.args, params, 0.0, 0, state.args.dt, viscous=viscous,
                                               mesh=main._mesh_meta(state.args, grid), ni=grid.ni))
    edge = np.nonzero(stations[1, -1] > 0.99)[0][0]
    print(f"wrote {args.out}: field {field.shape}; laminar at the outlet station x={x[-1]:.4f}: "
          f"delta99={y[edge]:.4f}, Cf~{0.664 / np.sqrt(config['physics']['Re'] * x[-1]):.5f} (incompressible "
          f"estimate); wall T={field[4, 0, 0, 0]:.4f}, free stream rho,u,T={field[0, 0, -1, -1]:.3f},"
          f"{field[1, 0, -1, -1]:.3f},{field[4, 0, -1, -1]:.3f}, v={field[2, 0, -1, -1]:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
