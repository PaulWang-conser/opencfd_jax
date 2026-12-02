#!/usr/bin/env python3
"""Step 0 的启动程序：层流激波-边界层干扰（Degrez 算例，对比 Boin 等 2006 图 3）。

读 input.json，把顶部远场面（j+）的边界函数交给库，跑到 end_time，最后把壁面的压力 p/p0 和
摩擦系数 Cf 沿 x/X_sh 写到 wall.csv。网格、工况、步长、存盘、续算都在 input.json 里。

边界函数：顶部上 x 大于入射点 x_top 的边界点和它外面的四层鬼胞给激波后的状态（Rankine–Hugoniot，
激波角 30.8°），激波在域里斜向下正好落在 x = 1。

用法（在本目录下）：python run_swbli.py
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))        # 仓库根目录，没安装时也能 import oj

BETA_DEG = 30.8      # 入射激波与水平的夹角
X_SHOCK = 1.0        # 无粘激波入射点，X_sh 单位（前缘在 x = 0）
GAMMA = 1.4
P0_WINDOW = (0.4, 0.6)   # p0 取这段里壁面压力的最小值（文章：交互区上游的最小压力）
WALL_CSV = HERE / "wall.csv"


def shock_state(mach, beta_deg, gamma=GAMMA):
    """斜激波后的状态，来流 ρ∞ = u∞ = T∞ = 1。Ma 2.15、β 30.8° 时波后气流偏转 3.8°，
    和文章的激波发生器 3.75° 对得上。"""
    beta = math.radians(beta_deg)
    mn1 = mach * math.sin(beta)
    p_ratio = 1.0 + 2.0 * gamma / (gamma + 1.0) * (mn1 ** 2 - 1.0)
    rho_ratio = (gamma + 1.0) * mn1 ** 2 / ((gamma - 1.0) * mn1 ** 2 + 2.0)
    vt, vn2 = math.cos(beta), math.sin(beta) / rho_ratio
    u = vt * math.cos(beta) + vn2 * math.sin(beta)
    v = -vt * math.sin(beta) + vn2 * math.cos(beta)        # 负：朝壁面
    return {"rho": rho_ratio, "u": u, "v": v, "T": p_ratio / rho_ratio}


def make_boundary(params, x_top):
    """顶部远场面（j+）的边界函数。常数在工厂里算好，函数本身只做数组的运算（被编译进右端项）。"""
    import jax.numpy as jnp
    s = shock_state(params.Ama, BETA_DEG, params.gamma)
    after = np.array([s["rho"], s["rho"] * s["u"], s["rho"] * s["v"], 0.0,
                      s["rho"] * (params.Cv * s["T"] + 0.5 * (s["u"] ** 2 + s["v"] ** 2))])

    def incident_shock(q, info):
        if info.faces.get("j+") != "farfield":
            return q
        # 远场那层边界点的 x，(nk, ni)；外面四层鬼胞和边界点的 x 相同，用同一个掩码
        mask = (info.coords["x"][:, info.nj - 1, :] > x_top)[None, :, None, :]
        state = jnp.asarray(after, dtype=q.dtype)[:, None, None, None]
        edge = (slice(None), *info.edge("j+"))
        q = q.at[edge].set(jnp.where(mask, state, q[edge]))
        ghosts = (slice(None), *info.ghosts("j+"))
        return q.at[ghosts].set(jnp.where(mask, state, q[ghosts]))
    return incident_shock


def shock_entry(coords):
    """激波进入顶部边界的 x：从 (x_top, y_top) 以 β 角斜向下到 y = 0 时正好在 x = X_SHOCK。
    x_top 取在顶部相邻两个格点之间。"""
    x_row = np.asarray(coords["x"])[0, -1, :]
    y_top = float(np.asarray(coords["y"])[0, -1, 0])
    target = X_SHOCK - y_top / math.tan(math.radians(BETA_DEG))
    left = np.nonzero(x_row < target)[0]
    if left.size == 0 or left[-1] + 1 >= x_row.size:
        raise SystemExit(f"the top boundary must contain x = {target:.4f} (shock entry): "
                         f"it spans {x_row[0]:.4f} .. {x_row[-1]:.4f}")
    return 0.5 * (x_row[left[-1]] + x_row[left[-1] + 1]), y_top


def wall_curves(field, coords, params):
    """壁面压力 p/p0 和摩擦系数 Cf 沿 x（壁面点 j = 0，沿展向平均）。
    Cf = τw / (½ρ∞u∞²) = 2τw，τw = μ(Tw)/Re · ∂u/∂y，壁面导数用三点单侧。"""
    x = np.asarray(coords["x"])[0, 0, :]
    y = np.asarray(coords["y"])[0, :, 0]
    rho_w, t_w = field[0, :, 0, :].mean(axis=0), field[4, :, 0, :].mean(axis=0)
    u1, u2 = field[1, :, 1, :].mean(axis=0), field[1, :, 2, :].mean(axis=0)
    h1, h2 = y[1] - y[0], y[2] - y[1]
    dudy = (h1 + h2) / (h1 * h2) * u1 - h1 / (h2 * (h1 + h2)) * u2
    mu_w = t_w ** 1.5 * (1.0 + params.Tsb) / (t_w + params.Tsb)
    p_w = rho_w * t_w / (params.gamma * params.Ama ** 2)
    p0 = p_w[(x >= P0_WINDOW[0]) & (x <= P0_WINDOW[1])].min()
    return x, p_w / p0, 2.0 * mu_w * dudy / params.Re


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="run the laminar shock/boundary-layer interaction case "
                                            "(Degrez test case) and write the wall pressure and "
                                            "skin friction")
    p.add_argument("--config", default=str(HERE / "input.json"), help="run config")
    args = p.parse_args(argv)

    import oj
    from opencfd_jax.src.cases import physical_params

    case = oj.load(args.config)
    params = physical_params(case.args)
    x_top, y_top = shock_entry(case.info.coords)
    s = shock_state(params.Ama, BETA_DEG, params.gamma)
    print(f"shock angle {BETA_DEG} deg: downstream state rho={s['rho']:.4f} u={s['u']:.4f} "
          f"v={s['v']:.4f} T={s['T']:.4f}; enters the top boundary (y={y_top:.4f}) at x/Xsh={x_top:.4f}, "
          f"reaches the wall at x/Xsh={X_SHOCK}")

    field = oj.run(case, boundary=make_boundary(params, x_top))
    x, p_ratio, cf = wall_curves(field, case.info.coords, params)
    with open(WALL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x_over_Xsh", "p_over_p0", "Cf"])
        writer.writerows(zip(x, p_ratio, cf))
    sign_changes = np.nonzero(np.sign(cf[:-1]) != np.sign(cf[1:]))[0]
    crossings = [float(x[k] - cf[k] * (x[k + 1] - x[k]) / (cf[k + 1] - cf[k])) for k in sign_changes]
    k = int(np.argmin(cf))
    print(f"wrote {WALL_CSV}: Cf zero crossings at x/Xsh = {crossings}, "
          f"Cf min {cf[k]:.5f} at x/Xsh = {x[k]:.4f}, "
          f"p/p0 mean over 1.0..1.3 = {p_ratio[(x >= 1.0) & (x <= 1.3)].mean():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
