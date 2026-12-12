"""Step 8 精度专项 M2：周期光滑熵波 / Euler 涡旋，WENO7 无粘，Ama=2，固定 CFL≈0.2。

第 38 轮（sol）定的 M2 工况：周期光滑熵波和 Euler 涡旋，``64³`` 或 ``128³``，WENO7 无粘，
固定 ``CFL≈0.2``（CFL 只用来生成基准 ``dt``，运行中不自适应）。短跑至少 1000 步或 2 个对流
时间，取较大者；检查点放在起步后、25%、50%、75% 和终点。

每一档跑三趟：FP64 基线、FP64 重复（量噪声）、flux-fp32 候选（``numerics.precision_plan``）。
误差按第 38 轮的暂定阈值出表（压力 ``p/p∞`` 短跑 2e-4；``ρ、u、v、w、T`` 相对 FP64 基线
1e-4；内能 ``|e_mp − e_FP64| / max(|e_FP64|, 1e-3·e∞)`` 2e-4；周期质量/动量/能量收支相对
总量 1e-8）。阈值若比 FP64 重复误差还紧，就放宽到测量噪声之上——脚本会把噪声一并打出来。

不动生产路径：初场、装配和推进都走 ``init.state_of`` + ``runner.start`` + ``runner.advance``
（和 ``experiment/test_taylor_green.py`` 同一套正式入口）。仓库里原来没有熵波和 Euler 涡旋的
初场，这里按 M2 的口径现造。

用法（WSL，仓库根目录）：
    ~/venv-jax/bin/python experiment/step8_precision_m2.py --variant both --n 64
    ~/venv-jax/bin/python experiment/step8_precision_m2.py --variant vortex --n 64 --cfl 0.2

结果（每个检查点的误差表）写成 JSON 放进 ``--out``，缺省是
``archive/opencfd_jax_step8_precision_2026-12-09/m2/``。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _path in (str(REPO.parent), str(REPO)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import importlib                                    # noqa: E402

import numpy as np                                   # noqa: E402

from opencfd_jax.src import init, runner             # noqa: E402
from opencfd_jax.src.cases import CaseSpec, physical_params   # noqa: E402
from opencfd_jax.src.fields import PERIODIC, Grid    # noqa: E402

# 本文件下面还有一个叫 ``main`` 的命令行入口，模块对象换个名字免得被它盖住。
main_mod = importlib.import_module("opencfd_jax.src.main")

GAMMA = 1.4
NAMES = ("rho", "u", "v", "w", "T")

# 第 38 轮的暂定阈值（短跑）
THRESH = {
    "p": 2e-4,          # p/p∞
    "field": 1e-4,      # ρ、u、v、w、T 相对 FP64 基线的最大误差
    "e": 2e-4,          # |e_mp − e_FP64| / max(|e_FP64|, 1e-3·e∞)
    "budget": 1e-8,     # 周期质量/动量/能量收支差异，相对总量
}


# ---------------------------------------------------------------------------
# 初场（M2 口径）
# ---------------------------------------------------------------------------

def cell_centres(n, length):
    """内区格心坐标（周期域 [0, length)）。"""
    dx = length / n
    return (np.arange(n) + 0.5) * dx, dx


def initial_entropy_wave(grid, params, length=1.0, eps=0.1):
    """周期光滑熵波：压力均匀、密度带一个正弦模态、速度均匀（精确解是纯平移）。

    无量纲口径 ρ∞ = U∞ = T∞ = 1、``p = ρ·T/(γ·Ama²)``：压力取 ``p∞`` 时 ``T = 1/ρ``。
    """
    x, dx = cell_centres(grid.ni, length)
    rho = 1.0 + eps * np.sin(2.0 * np.pi * x / length)
    rho = np.broadcast_to(rho[None, None, :], (grid.nk, grid.nj, grid.ni))
    u = np.ones_like(rho)
    v = np.zeros_like(rho)
    w = np.zeros_like(rho)
    temp = 1.0 / rho                                    # p = p∞ 均匀
    return _conservative(grid, params, rho, u, v, w, temp), (dx, dx, dx)


def initial_euler_vortex(grid, params, length=10.0, beta=2.5, t_far=1.0, mach=2.0):
    """Euler 涡旋（等熵，二维、展向均匀），**按这套代码的状态方程推出的精确解**。

    在随来流平移的坐标系里，径向平衡 ``∫dp/ρ = ∫v_θ²/r dr`` 给出

        ``ρ^{γ−1} = 1 − (γ−1)·Ama²·β²/(8π²·T∞)·exp(1−r²)``，再由 ``p = ρ·T/(γ·Ama²)`` 得
        ``T = T∞·ρ^{γ−1}``

    速度扰动来自流函数 ``ψ = (β/2π)·exp(½(1−r²))``（``du = −∂ψ/∂y``、``dv = ∂ψ/∂x``），与来流速度无关
    （伽利略不变）；来流 ``U∞ = Mach·√T∞/Ama``（声速 ``c∞ = √T∞/Ama``）。精确解就是初场沿 x 平移 ``U∞·t``。

    系数里的 ``Ama²`` 是关键：经典写法 ``T_c = 1 − (γ−1)β²/(8γπ²)·exp(1−r²)`` 对应的是 ``p = ρ^γ``
    （也就是 ``T∞ = γ·Ama²``）。按计划的口径（``T∞ = 1``、``p∞ = 1/(γ·Ama²)``）必须用带 ``Ama²`` 的系数。
    2026-12-09 踩过两次：``T = T_c``（系数差 ``Ama²`` 倍）和 ``T = Ama²·T_c``（差一个 ``γ``）都不是精确解，
    数值解 100 步就离解析解 10%，而且加密到 128³ 也不变——不是离散误差，是初场本身不对。

    ``β`` 要满足 ``(γ−1)·Ama²·β²/(8π²·T∞)·e < 1``（温度不能为负）：``T∞ = 1``、``Ama = 2`` 时 ``β < 4.26``，
    这里取 2.5（``ρ_min ≈ 0.35``）。
    """
    x, dx = cell_centres(grid.ni, length)
    y, dy = cell_centres(grid.nj, length)
    x0 = y0 = length / 2.0
    xx = x[None, :] - x0
    yy = y[:, None] - y0
    r2 = xx ** 2 + yy ** 2
    g = np.exp(0.5 * (1.0 - r2))
    u_inf = mach * math.sqrt(t_far) / params.Ama
    u = u_inf - (beta / (2.0 * np.pi)) * g * yy
    v = (beta / (2.0 * np.pi)) * g * xx
    coef = (GAMMA - 1.0) * params.Ama ** 2 * beta ** 2 / (8.0 * np.pi ** 2 * t_far)
    s = 1.0 - coef * np.exp(1.0 - r2)              # = ρ^{γ−1} = T/T∞
    rho = s ** (1.0 / (GAMMA - 1.0))
    temp = t_far * s
    shape = (grid.nk, grid.nj, grid.ni)
    rho = np.broadcast_to(rho[None], shape)
    u = np.broadcast_to(u[None], shape)
    v = np.broadcast_to(v[None], shape)
    w = np.zeros(shape)
    temp = np.broadcast_to(temp[None], shape)
    return _conservative(grid, params, rho, u, v, w, temp), (dx, dy, dx)


def _conservative(grid, params, rho, u, v, w, temp):
    """原始变量 → 含鬼胞的守恒量（``E = Cv·T + ½V²``，和 ``cases.make_initial_tg`` 同一口径）。"""
    import jax.numpy as jnp

    cons = grid.alloc()
    inner = grid.inner()
    rhoE = rho * (params.Cv * temp + 0.5 * (u * u + v * v + w * w))
    for index, field in enumerate((rho, rho * u, rho * v, rho * w, rhoE)):
        cons = cons.at[(index,) + inner[1:]].set(jnp.asarray(field))
    return cons


VARIANTS = {
    "entwave": {"builder": initial_entropy_wave, "length": 1.0, "label": "周期光滑熵波",
                "far": {"rho": 1.0, "u": 1.0, "T": 1.0}},
    # 涡旋按计划的口径：T∞ = 1、p∞ = 1/(γ·Ama²)、Mach 2（U∞ = Mach·√T∞/Ama = 1），β = 2.5。
    "vortex": {"builder": initial_euler_vortex, "length": 10.0, "label": "Euler 涡旋（等熵，Mach 2）",
               "far": {"rho": 1.0, "u": 1.0, "T": 1.0}},
}


# ---------------------------------------------------------------------------
# 一次运行
# ---------------------------------------------------------------------------

def fixed_dt(cons_inner, params, dxs, cfl):
    """按初场的对流 CFL 定基准 ``dt``（固定步长，运行中不自适应）。"""
    rho, rhou, rhov, rhow, rhoE = cons_inner
    u = rhou / rho
    v = rhov / rho
    w = rhow / rho
    temp = (rhoE / rho - 0.5 * (u * u + v * v + w * w)) / params.Cv
    sound = np.sqrt(np.maximum(temp, 0.0)) / params.Ama           # c² = γp/ρ = T/Ama²
    speed = np.sqrt(u * u + v * v + w * w) + sound
    return cfl * min(dxs) / float(speed.max())


def run_once(variant, plan, n, cfl, steps_override, out_root):
    """跑一趟，返回 ``{"captures": {步号: 原始量数组}, "meta": {...}}``。"""
    import jax.numpy as jnp

    spec = VARIANTS[variant]
    builder, length, label = spec["builder"], spec["length"], spec["label"]
    args = main_mod.build_parser().parse_args([
        "--case", "tg", "--ni", str(n), "--nj", str(n), "--nk", str(n),
        "--scheme", "WENO7", "--Ama", "2", "--Re", "1000",
        "--kstep-show", "1000000000", "--kstep-save", "1000000000",
        "--out-dir", str(out_root / f"{variant}-n{n}-{plan}"),
    ])
    args.out_prefix = f"m2_{variant}_{plan.replace('-', '_')}"
    args.precision_plan = plan if plan in ("flux-fp32", "state-fp32-compensated") else "fp64"
    init.configure_runtime(args)                    # 精度、混合精度开关、缓存：必须在建数组以前

    grid = Grid(ni=n, nj=n, nk=n)
    params = physical_params(args)
    far = spec["far"]
    far_t = params.Ama ** 2 if far["T"] == "ama" else float(far["T"])
    u_inf = float(far["u"])
    cons0, dxs = builder(grid, params)
    inner0 = np.array(cons0[grid.inner()])
    dt = fixed_dt(inner0, params, dxs, cfl)
    # ≥1000 步或 2 个对流时间（对流时间 = L / U∞），取较大者
    steps = steps_override or max(1000, math.ceil(2.0 * length / u_inf / dt))
    args.dt = dt
    args.end_time = steps * dt
    (out_root / f"{variant}-n{n}-{plan}").mkdir(parents=True, exist_ok=True)

    case = CaseSpec(grid=grid, cons0=cons0, bcs=(PERIODIC,) * 3, dxs=dxs, axes=(0, 1, 2),
                    params=params)
    state = init.state_of(case, args)
    started = runner.start(runner.Case(args=args, state=state, info=None))

    wanted = {max(1, round(steps * fraction)) for fraction in (0.25, 0.5, 0.75, 1.0)}
    captures = {}
    started_at = time.time()
    for step, t, cons in runner.advance(started):
        if step in wanted:
            captures[step] = np.array(cons["b0"][grid.inner()])       # 拷走：下一步会捐掉缓冲
    return {
        "label": label,
        "plan": plan,
        "grid": [n, n, n],
        "length": length,
        "dt": dt,
        "steps": steps,
        "cfl": cfl,
        "wall_seconds": time.time() - started_at,
        "captures": captures,
        "initial": inner0,
        "params": {"gamma": params.gamma, "Ama": params.Ama, "Cv": params.Cv,
                   "p_inf": far["rho"] * far_t / (params.gamma * params.Ama ** 2),
                   "e_inf": params.Cv * far_t, "u_inf": u_inf, "T_far": far_t,
                   "mach": u_inf / (math.sqrt(far_t) / params.Ama)},
    }


# ---------------------------------------------------------------------------
# 误差
# ---------------------------------------------------------------------------

def primitive(cons, params):
    """守恒量 → (ρ, u, v, w, T, p, e)，走生产的恢复链（``u = ρu/ρ``、``T = E_int/Cv``）。"""
    rho, rhou, rhov, rhow, rhoE = cons
    u = rhou / rho
    v = rhov / rho
    w = rhow / rho
    e_int = rhoE / rho - 0.5 * (u * u + v * v + w * w)
    temp = e_int / params["Cv"]
    p = rho * temp / (params["gamma"] * params["Ama"] ** 2)
    return rho, u, v, w, temp, p, params["Cv"] * temp


def errors(candidate, baseline, params):
    """候选对基线的四类误差（定义写在模块 docstring 里）。

    ``p_inf`` / ``e_inf`` 用**这一档算例自己的远场值**（熵波 ``T∞ = 1``，涡旋 ``T∞ = Ama²``），
    不再一律按 ``1/(γ·Ama²)``——涡旋那一档的远场压力是 ``1/γ``。
    """
    p_inf = params["p_inf"]
    e_inf = params["e_inf"]
    rc, uc, vc, wc, tc, pc, ec = primitive(candidate, params)
    rb, ub, vb, wb, tb, pb, eb = primitive(baseline, params)
    out = {"p": float(np.max(np.abs(pc - pb)) / p_inf)}
    for name, c, b in zip(NAMES, (rc, uc, vc, wc, tc), (rb, ub, vb, wb, tb)):
        diff = float(np.max(np.abs(c - b)))
        scale = float(np.max(np.abs(b)))
        # 基线在这一路恒为零（熵波的 v、w）时相对误差没有意义，退回绝对误差。
        out[name] = diff / scale if scale > 0.0 else diff
    out["e"] = float(np.max(np.abs(ec - eb) / np.maximum(np.abs(eb), 1e-3 * e_inf)))
    budget = {}
    for name, index in (("mass", 0), ("mom_x", 1), ("mom_y", 2), ("mom_z", 3), ("energy", 4)):
        total_c = float(np.sum(candidate[index]))
        total_b = float(np.sum(baseline[index]))
        # 收支按「相对总量」算；总量本身接近零（涡旋的 ρv、ρw 反对称）时退回 L1 范数做尺度，
        # 否则除以一个接近零的数会把舍入放大成天文数字。
        scale = max(abs(total_b), float(np.sum(np.abs(baseline[index]))), 1e-300)
        budget[name] = abs(total_c - total_b) / scale
    out["budget"] = budget
    out["finite"] = bool(np.isfinite(candidate).all())
    out["p_positive"] = bool((pc > 0).all())
    return out


def drift(captures, initial, index):
    """这一趟自己相对起点的总量漂移（周期守恒的内部一致性）。"""
    first = float(np.sum(initial[index]))
    return {step: abs(float(np.sum(field[index])) - first) / max(abs(first), 1e-300)
            for step, field in sorted(captures.items())}


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Step 8 精度专项 M2：熵波 / Euler 涡旋的三趟对照")
    parser.add_argument("--variant", default="both", choices=("entwave", "vortex", "both"))
    parser.add_argument("--n", type=int, default=64, help="每个方向的网格数（64 或 128）")
    parser.add_argument("--cfl", type=float, default=0.2)
    parser.add_argument("--steps", type=int, default=None, help="给了就覆盖自动步数")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    out_root = Path(args.out) if args.out else (
        REPO.parent / "archive" / "opencfd_jax_step8_precision_2026-12-09" / "m2")
    out_root.mkdir(parents=True, exist_ok=True)
    variants = ("entwave", "vortex") if args.variant == "both" else (args.variant,)

    report = {"thresholds": THRESH, "runs": {}}
    for variant in variants:
        print(f"\n===== M2 / {VARIANTS[variant]['label']}（{args.n}³，WENO7 无粘，Ama=2，CFL≈{args.cfl}）=====")
        runs = {}
        for plan in ("fp64", "fp64-repeat", "flux-fp32"):
            started = time.time()
            runs[plan] = run_once(variant, plan, args.n, args.cfl, args.steps, out_root)
            print(f"-- {plan}: dt={runs[plan]['dt']:.6g} steps={runs[plan]['steps']} "
                  f"墙钟 {time.time() - started:.1f}s")
        base, repeat, cand = runs["fp64"], runs["fp64-repeat"], runs["flux-fp32"]
        params = base["params"]
        print(f"远场：U∞={params['u_inf']:g} T∞={params['T_far']:g} p∞={params['p_inf']:.6g} "
              f"e∞={params['e_inf']:.6g} Mach={params['mach']:.4g}")

        print(f"\n{'步号':>8} {'量':>8} {'FP64 重复(噪声)':>16} {'flux-fp32':>14} {'阈值':>10} {'结论':>6}")
        for step in sorted(base["captures"]):
            noise = errors(repeat["captures"][step], base["captures"][step], params)
            got = errors(cand["captures"][step], base["captures"][step], params)
            rows = [("p", noise["p"], got["p"], THRESH["p"])]
            rows += [(name, noise[name], got[name], THRESH["field"]) for name in NAMES]
            rows += [("e", noise["e"], got["e"], THRESH["e"])]
            rows += [(f"budget:{k}", noise["budget"][k], got["budget"][k], THRESH["budget"])
                     for k in got["budget"]]
            for name, n_value, c_value, limit in rows:
                verdict = "OK" if c_value <= limit else "超阈值"
                print(f"{step:>8} {name:>8} {n_value:>16.3e} {c_value:>14.3e} {limit:>10.1e} {verdict:>6}")
            if not (got["finite"] and got["p_positive"]):
                print(f"{step:>8} {'检查':>8} 出现非有限值或非正压力")

        report["runs"][variant] = {
            "label": base["label"],
            "grid": base["grid"],
            "length": base["length"],
            "dt": base["dt"],
            "steps": base["steps"],
            "cfl": base["cfl"],
            "wall_seconds": {plan: runs[plan]["wall_seconds"] for plan in runs},
            "own_drift": {plan: {name: drift(runs[plan]["captures"], runs[plan]["initial"], index)
                                 for name, index in (("mass", 0), ("mom_x", 1), ("mom_y", 2),
                                                     ("mom_z", 3), ("energy", 4))}
                          for plan in runs},
            "noise": {str(step): errors(repeat["captures"][step], base["captures"][step], params)
                      for step in sorted(base["captures"])},
            "candidate": {str(step): errors(cand["captures"][step], base["captures"][step], params)
                          for step in sorted(base["captures"])},
        }

    path = out_root / f"m2-{args.variant}-n{args.n}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果写进 {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
