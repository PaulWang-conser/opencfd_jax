"""Step 8 精度专项：M2 的网格加密误差、候选的 dt 敏感性和阈值建议。

第 38 轮（sol）的口径：暂定阈值正式固定以前要跑 **FP64 重复**、**FP64 网格加密** 和 **候选的三种 dt**；
阈值若比 FP64 重复误差还紧就放宽到测量噪声之上；基线漂移或网格加密误差高于暂定值时，改用
``max(10×基线重复误差, 0.1×网格离散误差, floor)``。本脚本把这三件事量出来并给出建议值，
**不写进计划文件**——阈值要 jisen 确认后才写死。

两个工况的精确解都是「初场沿 x 以 U∞ = 1 平移」，所以网格离散误差直接和解析解比：
    周期光滑熵波：``ρ = 1 + ε·sin(2π(x − t)/L)``、``u = 1``、``p = p∞``（``T = 1/ρ``）
    Euler 涡旋：初场的 ``x`` 换成 ``x − t``（周期），其余不变

用法（WSL，仓库根目录）：
    # 只读已有检查点：网格离散误差 + 阈值建议（纯 NumPy，不占显卡）
    ~/venv-jax/bin/python experiment/step8_precision_thresholds.py --variant vortex --grids 64 128

    # 另外补候选的 dt 敏感性（要显卡；等别的 GPU 任务跑完再跑）
    ~/venv-jax/bin/python experiment/step8_precision_thresholds.py --variant vortex --grids 64 \
        --dt-study 0.2 0.1 0.05
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ARCHIVE = REPO.parent / "archive" / "opencfd_jax_step8_precision_2026-12-09" / "m2"
GAMMA = 1.4
NAMES = ("rho", "u", "v", "w", "T")

# 第 38 轮的暂定阈值（短跑），当 floor 用
FLOOR = {"p": 2e-4, "field": 1e-4, "e": 2e-4, "budget": 1e-8}
LENGTH = {"entwave": 1.0, "vortex": 10.0}
EPS = 0.1
# 涡旋的强度 β：T∞ = 1、Ama = 2 时要 (γ−1)·Ama²·β²/(8π²)·e < 1，即 β < 4.26，取 2.5。
BETA = {"vortex": 2.5}
# 远场（和 step8_precision_m2.VARIANTS 保持一致）：两档都是 ρ∞ = U∞ = T∞ = 1，Mach 2。
FAR = {"entwave": {"rho": 1.0, "u": 1.0, "T": 1.0},
       "vortex": {"rho": 1.0, "u": 1.0, "T": 1.0}}


def far_field(variant, gamma, ama):
    """这一档算例的远场 ``p∞``、``e∞``、``U∞``（误差归一化用）。"""
    far = FAR[variant]
    t_far = ama ** 2 if far["T"] == "ama" else float(far["T"])
    cv = 1.0 / (gamma * (gamma - 1.0) * ama * ama)
    return {"p_inf": far["rho"] * t_far / (gamma * ama * ama), "e_inf": cv * t_far,
            "u_inf": float(far["u"]), "T_far": t_far}


# ---------------------------------------------------------------------------
# 精确解（周期平移）
# ---------------------------------------------------------------------------

def exact_primitive(variant, size, t, ama=2.0):
    """``(5, nk, nj, ni)`` 的精确原始量 ρ、u、v、w、T；``size`` 是 ``(ni, nj, nk)``。

    两个工况的精确解都是「初场沿 x 以 ``U∞`` 平移」：``x − U∞·t`` 要先折回周期域 ``[0, L)``
    （熵波的正弦本身周期可以省这一步，涡旋的 ``r²`` 不周期）。

    涡旋用**这套代码状态方程下的精确解**（推导见 ``step8_precision_m2.initial_euler_vortex``）：
    ``ρ^{γ−1} = 1 − (γ−1)·Ama²·β²/(8π²·T∞)·exp(1−r²)``、``T = T∞·ρ^{γ−1}``，速度扰动来自
    ``ψ = (β/2π)·exp(½(1−r²))``。经典写法（``p = ρ^γ``、``T∞ = γ·Ama²``）在这里不适用。
    """
    ni, nj, nk = size
    length = LENGTH[variant]
    u_inf = FAR[variant]["u"]
    t_far = far_field(variant, GAMMA, ama)["T_far"]
    x = np.mod((np.arange(ni) + 0.5) * (length / ni) - u_inf * t, length)
    y = (np.arange(nj) + 0.5) * (length / nj)
    shape = (nk, nj, ni)
    if variant == "entwave":
        rho = np.broadcast_to((1.0 + EPS * np.sin(2.0 * np.pi * x / length))[None, None, :], shape)
        u = np.ones(shape)
        v = np.zeros(shape)
        w = np.zeros(shape)
        temp = 1.0 / rho
    elif variant == "vortex":
        beta = BETA["vortex"]
        x0 = y0 = length / 2.0
        xx = x[None, :] - x0
        yy = y[:, None] - y0
        r2 = xx ** 2 + yy ** 2
        g = np.exp(0.5 * (1.0 - r2))
        u = np.broadcast_to((u_inf - (beta / (2.0 * np.pi)) * g * yy)[None], shape)
        v = np.broadcast_to(((beta / (2.0 * np.pi)) * g * xx)[None], shape)
        w = np.zeros(shape)
        coef = (GAMMA - 1.0) * ama ** 2 * beta ** 2 / (8.0 * np.pi ** 2 * t_far)
        s = 1.0 - coef * np.exp(1.0 - r2)
        temp = np.broadcast_to((t_far * s)[None], shape)
        rho = np.broadcast_to((s ** (1.0 / (GAMMA - 1.0)))[None], shape)
    else:
        raise ValueError(variant)
    return np.stack([np.array(rho, dtype=np.float64), np.array(u, dtype=np.float64),
                     np.array(v, dtype=np.float64), np.array(w, dtype=np.float64),
                     np.array(temp, dtype=np.float64)])


# ---------------------------------------------------------------------------
# 读检查点、换算、误差
# ---------------------------------------------------------------------------

def load_checkpoint(path):
    """读末步检查点：返回 ``(原始量 (5,nk,nj,ni), meta)``。"""
    data = np.load(path, allow_pickle=False)
    meta = json.loads(bytes(data["_meta"]).decode("utf-8"))
    return np.array(data["b0"]), meta


def find_checkpoint(variant, n, plan):
    """在归档目录里找末步检查点；新旧两套目录名都认，但**只认网格尺寸对得上**的那一份。

    同一个目录里可能留着旧初场的检查点（步号还可能更大），所以按**修改时间**取最新的一份，
    不按步号排序。
    """
    name = f"m2_{variant}_{plan.replace('-', '_')}"
    hits = []
    for folder in (f"{variant}-n{n}-{plan}", f"{variant}-{plan}"):
        directory = ARCHIVE / folder
        if not directory.is_dir():
            continue
        for path in directory.glob(f"{name}-istep-*.npz"):
            meta = json.loads(bytes(np.load(path, allow_pickle=False)["_meta"]).decode("utf-8"))
            if list(meta["mesh"]["size"]) == [n, n, n]:
                hits.append(path)
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def primitive_from_cons(cons, cv):
    """守恒量 → 原始量，走生产的恢复链（``u = ρu/ρ``、``T = E_int/Cv``）。"""
    rho, rhou, rhov, rhow, rho_e = cons
    u = rhou / rho
    v = rhov / rho
    w = rhow / rho
    temp = (rho_e / rho - 0.5 * (u * u + v * v + w * w)) / cv
    return np.stack([rho, u, v, w, temp])


def metrics(candidate, baseline, gamma, ama, p_inf=None, e_inf=None):
    """四类误差（定义同 ``step8_precision_m2.errors``，这里两边都已经是原始量）。

    ``p_inf`` / ``e_inf`` 缺省按 ``1/(γ·Ama²)``、``1/(γ(γ−1)Ama²)`` 算；给了就用远场值（涡旋那一档
    远场温度是 ``Ama²``，压力是 ``1/γ``）。
    """
    cv = 1.0 / (gamma * (gamma - 1.0) * ama * ama)
    if p_inf is None:
        p_inf = 1.0 / (gamma * ama * ama)
    if e_inf is None:
        e_inf = 1.0 / (gamma * (gamma - 1.0) * ama * ama)

    def pressure(field):
        return field[0] * field[4] / (gamma * ama * ama)

    def energy(field):
        return cv * field[4]

    def conservative(field):
        rho, u, v, w, temp = field
        return np.stack([rho, rho * u, rho * v, rho * w,
                         rho * (cv * temp + 0.5 * (u * u + v * v + w * w))])

    out = {"p": float(np.max(np.abs(pressure(candidate) - pressure(baseline))) / p_inf)}
    for name, index in zip(NAMES, range(5)):
        diff = float(np.max(np.abs(candidate[index] - baseline[index])))
        scale = float(np.max(np.abs(baseline[index])))
        out[name] = diff / scale if scale > 0.0 else diff
    out["e"] = float(np.max(np.abs(energy(candidate) - energy(baseline))
                            / np.maximum(np.abs(energy(baseline)), 1e-3 * e_inf)))
    cons_c, cons_b = conservative(candidate), conservative(baseline)
    budget = {}
    for name, index in (("mass", 0), ("mom_x", 1), ("mom_y", 2), ("mom_z", 3), ("energy", 4)):
        total_c = float(np.sum(cons_c[index]))
        total_b = float(np.sum(cons_b[index]))
        scale = max(abs(total_b), float(np.sum(np.abs(cons_b[index]))), 1e-300)
        budget[name] = abs(total_c - total_b) / scale
    out["budget"] = budget
    return out


def worst(metric, key):
    """一个指标里最坏的那个数（``field`` 取五个场里最大的，``budget`` 取五项里最大的）。"""
    if key == "field":
        return max(metric[name] for name in NAMES)
    if key == "budget":
        return max(metric["budget"].values())
    return metric[key]


def propose(noise, disc, key):
    """``max(10×基线重复误差, 0.1×网格离散误差, floor)``。"""
    return max(10.0 * noise, 0.1 * disc, FLOOR[key])


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def report(variant, n, plans=("fp64", "fp64-repeat", "flux-fp32")):
    """一组（算例、网格）的三趟对照：噪声、网格离散误差、候选误差、阈值建议。"""
    fields, metas = {}, {}
    for plan in plans:
        path = find_checkpoint(variant, n, plan)
        if path is None:
            print(f"!! 缺 {variant} n={n} {plan} 的检查点，跳过")
            return None
        fields[plan], metas[plan] = load_checkpoint(path)
    meta = metas["fp64"]
    gamma, ama = meta["gamma"], meta["Ama"]
    size = tuple(meta["mesh"]["size"])
    far = far_field(variant, gamma, ama)
    exact = exact_primitive(variant, size, meta["t"], ama)

    noise = metrics(fields["fp64-repeat"], fields["fp64"], gamma, ama, far["p_inf"], far["e_inf"])
    disc = metrics(fields["fp64"], exact, gamma, ama, far["p_inf"], far["e_inf"])
    cand_vs_base = metrics(fields["flux-fp32"], fields["fp64"], gamma, ama, far["p_inf"], far["e_inf"])
    cand_vs_exact = metrics(fields["flux-fp32"], exact, gamma, ama, far["p_inf"], far["e_inf"])

    print(f"\n===== {variant} n={n}（t={meta['t']:.6g}，step={meta['step']}，dt={meta['dt']:.6g}，"
          f"U∞={far['u_inf']:g} T∞={far['T_far']:g} p∞={far['p_inf']:.6g} e∞={far['e_inf']:.6g}）=====")
    for label, field in (("解析解", exact), ("FP64", fields["fp64"]), ("候选", fields["flux-fp32"])):
        print(f"  {label:>6}: ρ∈[{field[0].min():.6f}, {field[0].max():.6f}] "
              f"T∈[{field[4].min():.6f}, {field[4].max():.6f}] "
              f"u∈[{field[1].min():.6f}, {field[1].max():.6f}]")
    print(f"{'量':>8} {'FP64重复':>12} {'FP64-解析解':>14} {'候选-FP64':>12} {'候选-解析解':>14} "
          f"{'floor':>10} {'建议阈值':>12} {'结论':>8}")
    rows = {}
    for key, label in (("p", "p"), ("field", "field"), ("e", "e"), ("budget", "budget")):
        n_value, d_value = worst(noise, key), worst(disc, key)
        c_value, ce_value = worst(cand_vs_base, key), worst(cand_vs_exact, key)
        limit = propose(n_value, d_value, key)
        verdict = "OK" if c_value <= limit else "超建议"
        rows[key] = {"noise": n_value, "fp64_vs_exact": d_value, "cand_vs_fp64": c_value,
                     "cand_vs_exact": ce_value, "floor": FLOOR[key], "proposed": limit,
                     "pass": c_value <= limit}
        print(f"{label:>8} {n_value:>12.3e} {d_value:>14.3e} {c_value:>12.3e} {ce_value:>14.3e} "
              f"{FLOOR[key]:>10.1e} {limit:>12.3e} {verdict:>8}")
    return {"size": list(size), "t": meta["t"], "step": meta["step"], "dt": meta["dt"],
            "gamma": gamma, "Ama": ama, "rows": rows,
            "detail": {"noise": noise, "fp64_vs_exact": disc, "cand_vs_fp64": cand_vs_base,
                       "cand_vs_exact": cand_vs_exact}}


def dt_study(variant, n, cfls):
    """固定网格扫 ``dt``：每个 CFL 跑 FP64 和候选，比较候选对 FP64 的误差随 dt 怎么变。"""
    sys.path.insert(0, str(REPO / "experiment"))
    from step8_precision_m2 import run_once                      # noqa: E402  需要显卡

    out = {}
    for cfl in cfls:
        runs = {}
        for plan in ("fp64", "flux-fp32"):
            runs[plan] = run_once(variant, plan, n, cfl, None, ARCHIVE / "dt-study")
        params = runs["fp64"]["params"]
        step = max(runs["fp64"]["captures"])
        base = primitive_from_cons(runs["fp64"]["captures"][step], params["Cv"])
        cand = primitive_from_cons(runs["flux-fp32"]["captures"][step], params["Cv"])
        got = metrics(cand, base, params["gamma"], params["Ama"],
                      params["p_inf"], params["e_inf"])
        out[str(cfl)] = {"dt": runs["fp64"]["dt"], "steps": runs["fp64"]["steps"],
                         "p": got["p"], "field": worst(got, "field"), "e": got["e"],
                         "budget": worst(got, "budget")}
        print(f"  CFL={cfl:<6} dt={runs['fp64']['dt']:.6g} steps={runs['fp64']['steps']:>6} "
              f"p={got['p']:.3e} field={worst(got, 'field'):.3e} e={got['e']:.3e} "
              f"budget={worst(got, 'budget'):.3e}")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="M2 的网格加密误差、dt 敏感性和阈值建议")
    parser.add_argument("--variant", default="vortex", choices=("entwave", "vortex"))
    parser.add_argument("--grids", type=int, nargs="+", default=[64])
    parser.add_argument("--dt-study", type=float, nargs="*", default=None,
                        help="给了就跑候选的 dt 敏感性（例如 0.2 0.1 0.05），要显卡")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    result = {"floor": FLOOR, "variant": args.variant, "grids": {}, "dt_study": None}
    for n in args.grids:
        got = report(args.variant, n)
        if got is not None:
            result["grids"][str(n)] = got
    if args.dt_study:
        print(f"\n----- {args.variant} n={args.grids[0]} 的 dt 敏感性 -----")
        result["dt_study"] = dt_study(args.variant, args.grids[0], args.dt_study)

    path = Path(args.out) if args.out else ARCHIVE / f"thresholds-{args.variant}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果写进 {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
