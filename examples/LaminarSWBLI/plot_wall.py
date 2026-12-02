#!/usr/bin/env python3
"""对比图：本程序的壁面压力 p/p0 和摩擦系数 Cf 沿 x/X_sh，叠上文章图 3 的数据。

读 wall.csv（run_swbli.py 跑完写的）和 boin2006_fig3.csv（文章的数据），出两张图 wall_compare.png。
加 --history 时，把 output/ 里各检查点的壁面曲线也画成细线，看有没有到定常。

用法（在本目录下）：python plot_wall.py [--history]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))        # 仓库根目录，没安装时也能 import oj

import run_swbli  # noqa: E402

WALL_CSV = HERE / "wall.csv"
REFERENCE = HERE / "boin2006_fig3.csv"
OUTPUT_PNG = HERE / "wall_compare.png"


def read_wall_csv(path):
    data = np.genfromtxt(path, delimiter=",", skip_header=1)
    return data[:, 0], data[:, 1], data[:, 2]


def history_curves(config):
    """output/ 里每个检查点的壁面曲线：[(步号, x, p/p0, Cf)]。只读网格坐标和检查点，不算。"""
    from opencfd_jax.src import io, mesh_cgns
    from opencfd_jax.src.viscous import PhysParams

    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    base = Path(config).resolve().parent
    zone = mesh_cgns.read_cgns_zone(str(base / cfg["mesh"]["file"]))
    coords = {"x": np.asarray(zone.coords["Axx"]), "y": np.asarray(zone.coords["Ayy"])}
    params = PhysParams(gamma=1.4, Ama=cfg["physics"]["Ama"], Re=cfg["physics"]["Re"],
                        Ref_T=cfg["physics"]["ref_t"], Pr=cfg["physics"]["pr"])
    rows = []
    for path in sorted((base / cfg["output"]["dir"]).glob("*-istep-*.npz")):
        meta, _, fields = io.load_checkpoint(str(path))
        x, p, cf = run_swbli.wall_curves(fields[0], coords, params)
        rows.append((int(meta["step"]), x, p, cf))
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="wall pressure and skin friction of this run against "
                                            "Boin et al. (2006) fig. 3")
    p.add_argument("--config", default=str(HERE / "input.json"), help="run config (for --history)")
    p.add_argument("--history", action="store_true", help="also draw every checkpoint in output/")
    args = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, p_ratio, cf = read_wall_csv(WALL_CSV)
    ref = np.genfromtxt(REFERENCE, delimiter=",", skip_header=1, usecols=(0, 1, 2, 3))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    labels = (False, False)
    if args.history:
        for k, (step, xh, ph, cfh) in enumerate(history_curves(args.config)):
            style = dict(color="tab:blue", lw=0.6, alpha=0.15 + 0.6 * k / 15)
            ax1.plot(xh, ph, **style); ax2.plot(xh, cfh * 1e3, **style)
        ax1.plot([], [], color="tab:blue", lw=0.8, alpha=0.6, label="checkpoints in output/ (fainter = earlier)")
    ax1.plot(x, p_ratio, color="tab:blue", lw=1.8, label="this run (wall.csv)")
    ax2.plot(x, cf * 1e3, color="tab:blue", lw=1.8, label="this run (wall.csv)")
    ax1.plot(ref[:, 0], ref[:, 1], "s", ms=4, color="tab:red", label="Boin et al. (2006) fig. 3a")
    ax2.plot(ref[:, 2], ref[:, 3] * 1e3, "s", ms=4, color="tab:red", label="Boin et al. (2006) fig. 3b")
    ax1.set_xlabel("x / Xsh"); ax1.set_ylabel("p / p0"); ax1.set_ylim(0.9, 1.6)
    ax2.set_xlabel("x / Xsh"); ax2.set_ylabel("Cf x 1e3"); ax2.set_ylim(-1.3, 2.4)
    ax2.axhline(0.0, color="gray", lw=0.6)
    for ax in (ax1, ax2):
        ax.set_xlim(0.2, 2.2); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("laminar shock / boundary layer interaction (Degrez test case): wall pressure and skin friction")
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=140)
    print(f"wrote {OUTPUT_PNG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
