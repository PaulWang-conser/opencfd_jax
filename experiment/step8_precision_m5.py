"""Step 8 精度专项 M5：平板 CGNS（近壁拉伸），WENO7 + CD6/CD8，固定 CFL≈0.15。

第 38 轮（sol）定的 M5 工况：Sod／激波 + 现有平板 CGNS（近壁拉伸），WENO7、CD6、CD8，
固定 ``CFL≈0.15``。Sod 只能做激波捕捉检查（``cases.make_initial_sod`` 用标准约定
``E = p/(γ−1)``，和这套代码的 Ama 缩放不一致），所以这个脚本只跑平板那一路。

来流按 ``cases.free_stream``：ρ∞ = |u∞| = T∞ = 1，所以 **Ama 就是来流 Mach 数**
（声速 ``c∞ = √T∞/Ama``）。``--ama 5`` 就是 Mach 5。

三趟对照：FP64 基线、FP64 重复（量噪声）、flux-fp32 候选（``numerics.precision_plan``）。
阈值按第 38 轮的暂定值（短跑）：压力 ``p/p∞`` 2e-4；``ρ、u、v、w、T`` 相对 FP64 基线 1e-4；
内能 ``|e_mp − e_FP64| / max(|e_FP64|, 1e-3·e∞)`` 2e-4；壁压 ``p∞`` 5e-4；壁面摩擦系数
``max(max|Cf_FP64|, 1e-8)`` 5e-3。周期收支那一项对平板不适用（不是周期算例），不出。

壁压和壁面摩擦系数用 ``src/ana.py`` 里新加的两个诊断：``wall_pressure`` 直接读壁面点那一行
（通用 WALL 的壁面点在 ``j = LAP``：动量清零、``ρE = ρ·Cv·Tw``，见 ``boundary._write_wall_point``），
``skin_friction`` 的法向间距按坐标差算（拉伸网格给 ``(nk, ni)`` 数组）。

用法（WSL，仓库根目录）：
    ~/venv-jax/bin/python experiment/step8_precision_m5.py --ama 5 --vis-order CD8
    ~/venv-jax/bin/python experiment/step8_precision_m5.py --ama 5 --vis-order CD6
    ~/venv-jax/bin/python experiment/step8_precision_m5.py --ama 10 --cfl 0.1   # M10 的平板
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _path in (str(REPO.parent), str(REPO), str(REPO / "experiment")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np                                     # noqa: E402

from opencfd_jax.src import ana, config, io, library, multiblock, runner, solver   # noqa: E402
from opencfd_jax.src.boundary import LAP                # noqa: E402
from opencfd_jax.src.cases import physical_params       # noqa: E402

MESH = REPO / "Grid" / "testcgnstest_ystr.cgns"
PROFILE = REPO / "Grid" / "testcgnstest-inlet-const.dat"
FLUX_SCALE = [1521, 3861, 3861]                        # 100×40×40 的参考尺度（∏(N−1)）
NAMES = ("rho", "u", "v", "w", "T")

THRESH = {"p": 2e-4, "field": 1e-4, "e": 2e-4, "wall_p": 5e-4, "cf": 5e-3}


def mesh_flux_scale(mesh):
    """按网格自己的顶点数算参考尺度（换网格就不能再用 100×40×40 的那组数）。"""
    from opencfd_jax.src import mesh_cgns
    from opencfd_jax.src.solver import scales_from_sizes
    sizes = mesh_cgns.zone_metadata(str(mesh))[0].vertex_size
    return [float(value) for value in scales_from_sizes(tuple(sizes))]


def build_config(ama, scheme, vis_order, plan, out_dir, dt, end_time, pr=0.72,
                 mesh=MESH, profile=PROFILE, flux_scale=None, farfield_band=False):
    """交给 ``library.load`` 的配置字典（路径写绝对）。

    ``farfield_band=True`` 打开远场单侧差分带（``boundary.farfield_band``）；缺省关带，
    与归档里 2026-12-09 那批结果的边界设置相同。
    """
    return {
        "case": {"name": "external_flow"},
        "mesh": {"format": "cgns", "file": str(mesh)},
        "boundary": {"aoa": 0.0, "aoss": 0.0, "wall_temperature": 1.0,
                     "inflow_profile": str(profile), "farfield_band": bool(farfield_band)},
        "physics": {"Re": 1000.0, "Ama": ama, "ref_t": 288.15, "pr": pr},
        "numerics": {"scheme": scheme, "vis_order": vis_order, "viscous": True,
                     "flux_scale": list(flux_scale or FLUX_SCALE), "precision_plan": plan},
        "time": {"dt": dt, "end_time": end_time},
        "output": {"dir": str(out_dir), "kstep_show": 1000000000, "kstep_save": 1000000000},
    }


def wall_spacing(block, side="j-"):
    """壁面点到第一个离壁点的法向距离 ``(nk, ni)``：按坐标差算（拉伸网格不能给标量）。"""
    y = np.asarray(block.coords["Ayy"])
    j_wall = LAP if side == "j-" else LAP + block.grid.nj - 1
    j_next = j_wall + 1 if side == "j-" else j_wall - 1
    k_slice, i_slice = slice(LAP, LAP + block.grid.nk), slice(LAP, LAP + block.grid.ni)
    return y[k_slice, j_next, i_slice] - y[k_slice, j_wall, i_slice]


def run_once(plan, ama, scheme, vis_order, cfl, steps_override, out_root, tag=None,
             mesh=MESH, profile=PROFILE, suffix="", farfield_band=False):
    """跑一趟，返回 ``{"captures": {步号: 含鬼胞的守恒量}, "params": {...}}``。

    ``tag`` 只改输出目录名（多跑一趟同配置的对照时用，免得覆盖基线的检查点）；
    ``suffix`` 加在算例标签上（换网格时用，免得和粗网格的结果混在一起）；
    ``farfield_band`` 打开远场单侧差分带（见 ``build_config``）。
    """
    label = f"{scheme}-{vis_order}-ama{ama:g}{suffix}"
    out_dir = out_root / f"{label}-{tag or plan}"
    out_dir.mkdir(parents=True, exist_ok=True)
    # 「FP64 重复」那一趟配置上就是 fp64；其余按名字给（fp64 / flux-fp32 / state-fp32-compensated）
    config_plan = plan if plan in ("flux-fp32", "state-fp32-compensated") else "fp64"
    # dt 先给占位：真正的 dt 要按初场的对流 CFL 定，而初场要等 build_blocks 才有
    case = library.load(build_config(ama, scheme, vis_order, config_plan, out_dir, 1.0, 1.0,
                                     mesh=mesh, profile=profile,
                                     flux_scale=mesh_flux_scale(mesh),
                                     farfield_band=farfield_band))
    with library._precision_for(case.args):
        built = multiblock.build_blocks(case.setup.topology, case.args)
        block = built.blocks[0]
        params = physical_params(case.args)
        cfl_at_one = solver.convective_cfl(block.cons0, block.grid, params, block.metrics,
                                           block.dxs, 1.0)
        dt = cfl / max(cfl_at_one)
        inner = block.grid.inner()[1:]
        x = np.asarray(block.coords["Axx"])[inner]
        length = float(x.max() - x.min())
        u_inf = 1.0                                   # free_stream：|u∞| = 1
        # 短跑：≥1000 步或 2 个对流时间（L/U∞），取较大者
        steps = steps_override or max(1000, math.ceil(2.0 * length / u_inf / dt))
        case.args.dt = dt
        case.args.end_time = steps * dt

        started = runner.start(case)
        spacing = wall_spacing(started.blocks[0])
        name = started.blocks[0].name          # CGNS 的块名是 zone 名，不一定是 "b0"
        wanted = {max(1, round(steps * fraction)) for fraction in (0.25, 0.5, 0.75, 1.0)}
        captures = {}
        started_at = time.time()
        for step, t, cons in runner.advance(started):
            if step in wanted:
                captures[step] = np.array(cons[name])           # 含鬼胞：壁面诊断要读 j = LAP
        return {
            "label": label, "plan": plan, "dt": dt, "steps": steps, "cfl": cfl,
            "length": length, "wall_seconds": time.time() - started_at,
            "captures": captures, "spacing": spacing,
            "grid": started.blocks[0].grid,
            "params": {"gamma": params.gamma, "Ama": params.Ama, "Cv": params.Cv,
                       "p_inf": 1.0 / (params.gamma * params.Ama ** 2), "e_inf": params.Cv,
                       "u_inf": u_inf, "mach": u_inf * params.Ama},
        }


def errors(candidate, baseline, grid, params, spacing):
    """候选对基线的误差：压力、五个场量、内能、壁压、壁面摩擦系数。"""
    p_inf, e_inf = params["p_inf"], params["e_inf"]
    gamma, ama, cv = params["gamma"], params["Ama"], params["Cv"]
    # 换算一律在 FP64 里做：这个函数在算例的精度作用域以外调用，混合精度的开关已经还回调用者
    # （``library._precision_for``），state-fp32 的捕获数组不能按 FP32 恢复压力、温度和内能；
    # 调用者把 x64 关着时 JAX 收 FP64 数组也会截成 FP32，所以换算那一段显式开 x64。
    candidate = np.asarray(candidate, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    with _x64():
        cand = io.primitive_of(candidate[grid.inner()], _Phys(params))
        base = io.primitive_of(baseline[grid.inner()], _Phys(params))
    out = {}
    pc, pb = cand[0] * cand[4] / (gamma * ama ** 2), base[0] * base[4] / (gamma * ama ** 2)
    out["p"] = float(np.max(np.abs(pc - pb)) / p_inf)
    for name, index in zip(NAMES, range(5)):
        diff = float(np.max(np.abs(cand[index] - base[index])))
        # 相对 FP64 基线的最大误差；基线本身可忽略时（平板的展向 w 只有 1e-16 量级）按内能那一行
        # 的同一约定取 max(|基线|, 1e-3·参考值)，参考值是无量纲来流（ρ∞ = u∞ = T∞ = 1）。
        scale = max(float(np.max(np.abs(base[index]))), 1e-3)
        out[name] = diff / scale
    ec, eb = cv * cand[4], cv * base[4]
    out["e"] = float(np.max(np.abs(ec - eb) / np.maximum(np.abs(eb), 1e-3 * e_inf)))
    with _x64():
        phys = _Phys(params)
        pwc = np.asarray(ana.wall_pressure(candidate, grid, phys, side="j-"))
        pwb = np.asarray(ana.wall_pressure(baseline, grid, phys, side="j-"))
        cfc = ana.skin_friction(candidate, grid, phys, spacing, side="j-")
        cfb = ana.skin_friction(baseline, grid, phys, spacing, side="j-")
    out["wall_p"] = float(np.max(np.abs(pwc - pwb)) / p_inf)
    scale = max(float(np.max(np.abs(cfb[0]))), float(np.max(np.abs(cfb[1]))), 1e-8)
    out["cf"] = float(max(np.max(np.abs(cfc[0] - cfb[0])), np.max(np.abs(cfc[1] - cfb[1]))) / scale)
    out["finite"] = bool(np.isfinite(candidate).all())
    return out


@contextmanager
def _x64():
    """换算那一段显式开 x64，退出时把调用者的设置还回去。"""
    before = config.precision_name()
    config.enable_x64()
    try:
        yield
    finally:
        if before != "float64":
            config.disable_x64()


class _Phys:
    """``errors`` 用到的物性（从 params 字典还原成 ``ana`` 认的属性）。"""

    def __init__(self, params):
        from opencfd_jax.src.viscous import PhysParams
        self._inner = PhysParams(gamma=params["gamma"], Ama=params["Ama"])
        for name in ("gamma", "Ama", "Cv", "amu_C0", "Tsb"):
            setattr(self, name, getattr(self._inner, name))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Step 8 精度专项 M5：平板 CGNS 的三趟对照")
    parser.add_argument("--ama", type=float, default=5.0, help="Ama 就是来流 Mach（ρ∞=u∞=T∞=1）")
    parser.add_argument("--scheme", default="WENO7")
    parser.add_argument("--vis-order", default="CD8", choices=("CD6", "CD8"))
    parser.add_argument("--cfl", type=float, default=0.15)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--plans", nargs="+", default=["fp64", "fp64-repeat", "flux-fp32"],
                        help="跑哪几趟；只跑 fp64 就是给别的网格造参考解")
    parser.add_argument("--mesh", default=str(MESH), help="换网格（细网格参考解用）")
    parser.add_argument("--profile", default=str(PROFILE), help="入口剖面，行数要等于网格的 nj")
    parser.add_argument("--suffix", default="", help="加在算例标签上（换网格时用）")
    parser.add_argument("--eps-scale", type=float, default=None,
                        help="给了就多跑一趟 FP64 + 把 WENO7 的 ε 乘这个倍率："
                             "看这个算例对「格式扰动」放大到多大（和 M2 涡旋同一手法）")
    parser.add_argument("--out", default=None)
    parser.add_argument("--farfield-band", action="store_true",
                        help="打开远场单侧差分带（boundary.farfield_band）；缺省关带，与 "
                             "2026-12-09 那批归档的边界设置相同")
    args = parser.parse_args(argv)

    out_root = Path(args.out) if args.out else (
        REPO.parent / "archive" / "opencfd_jax_step8_precision_2026-12-09" / "m5")
    out_root.mkdir(parents=True, exist_ok=True)
    mesh, profile = Path(args.mesh), Path(args.profile)

    print(f"\n===== M5 / 平板 CGNS（近壁拉伸），{args.scheme} + {args.vis_order}，"
          f"Ama={args.ama:g}（Mach {args.ama:g}），CFL≈{args.cfl} =====")
    print(f"网格 {mesh}；剖面 {profile}；参考尺度 {mesh_flux_scale(mesh)}")
    runs = {}
    for plan in args.plans:
        started = time.time()
        runs[plan] = run_once(plan, args.ama, args.scheme, args.vis_order, args.cfl,
                              args.steps, out_root, mesh=mesh, profile=profile,
                              suffix=args.suffix, farfield_band=args.farfield_band)
        print(f"-- {plan}: dt={runs[plan]['dt']:.6g} steps={runs[plan]['steps']} "
              f"墙钟 {time.time() - started:.1f}s")
    if args.eps_scale:
        # ε 有两处绑定：WENO7 面通量在 flux_scale = 1 时读 schemes._WENO7_EPS，
        # 平板这种 CGNS 算例由 solver 按 _WENO7_EPS / s² 显式传进去（solver import 时
        # 自己绑了一份），两处都要改才生效。
        from opencfd_jax.src import schemes, solver as solver_module
        originals = (schemes._WENO7_EPS, solver_module._WENO7_EPS)
        schemes._WENO7_EPS = originals[0] * args.eps_scale
        solver_module._WENO7_EPS = originals[1] * args.eps_scale
        try:
            started = time.time()
            runs["eps-scaled"] = run_once("fp64", args.ama, args.scheme, args.vis_order,
                                          args.cfl, args.steps, out_root,
                                          tag=f"eps{args.eps_scale:g}", mesh=mesh,
                                          profile=profile, suffix=args.suffix,
                                          farfield_band=args.farfield_band)
            print(f"-- eps×{args.eps_scale:g}（FP64）: 墙钟 {time.time() - started:.1f}s")
        finally:
            schemes._WENO7_EPS, solver_module._WENO7_EPS = originals
    if not {"fp64", "fp64-repeat", "flux-fp32"} <= set(runs):
        print("\n只跑了部分趟，不出对照表（末步检查点在输出目录里）。")
        return 0
    base, repeat, cand = runs["fp64"], runs["fp64-repeat"], runs["flux-fp32"]
    params, grid, spacing = base["params"], base["grid"], base["spacing"]
    print(f"来流：U∞={params['u_inf']:g} Mach={params['mach']:.4g} p∞={params['p_inf']:.6g} "
          f"e∞={params['e_inf']:.6g}；壁面法向间距 {float(np.min(spacing)):.6g}～"
          f"{float(np.max(spacing)):.6g}")
    # 末步基线各场的量级：说明哪些场是「相对基线」、哪些是「相对 1e-3 参考值」
    last = base["captures"][max(base["captures"])]
    base_prim = io.primitive_of(last[grid.inner()], _Phys(params))
    print("末步 FP64 各场 max|值|：" + "  ".join(
        f"{name}={float(np.max(np.abs(base_prim[index]))):.4e}"
        for name, index in zip(NAMES, range(5))))

    print(f"\n{'步号':>8} {'量':>8} {'FP64 重复(噪声)':>16} {'flux-fp32':>14} {'阈值':>10} {'结论':>6}")
    report = {"thresholds": THRESH, "runs": {}}
    for step in sorted(base["captures"]):
        noise = errors(repeat["captures"][step], base["captures"][step], grid, params, spacing)
        got = errors(cand["captures"][step], base["captures"][step], grid, params, spacing)
        rows = [("p", noise["p"], got["p"], THRESH["p"])]
        rows += [(name, noise[name], got[name], THRESH["field"]) for name in NAMES]
        rows += [("e", noise["e"], got["e"], THRESH["e"]),
                 ("wall_p", noise["wall_p"], got["wall_p"], THRESH["wall_p"]),
                 ("cf", noise["cf"], got["cf"], THRESH["cf"])]
        for name, n_value, c_value, limit in rows:
            verdict = "OK" if c_value <= limit else "超阈值"
            print(f"{step:>8} {name:>8} {n_value:>16.3e} {c_value:>14.3e} {limit:>10.1e} {verdict:>6}")
        if not got["finite"]:
            print(f"{step:>8} {'检查':>8} 出现非有限值")

    report["runs"][base["label"]] = {
        "dt": base["dt"], "steps": base["steps"], "cfl": base["cfl"], "length": base["length"],
        "params": params,
        "wall_seconds": {plan: runs[plan]["wall_seconds"] for plan in runs},
        "noise": {str(step): errors(repeat["captures"][step], base["captures"][step], grid,
                                    params, spacing) for step in sorted(base["captures"])},
        "candidate": {str(step): errors(cand["captures"][step], base["captures"][step], grid,
                                        params, spacing) for step in sorted(base["captures"])},
    }
    if "eps-scaled" in runs:
        print(f"\n对照：FP64 + WENO7 的 ε×{args.eps_scale:g}（纯 FP64，不改精度）相对 FP64 基线")
        print(f"{'步号':>8} {'量':>8} {'ε×倍率':>14} {'阈值':>10}")
        scaled = {}
        for step in sorted(base["captures"]):
            got = errors(runs["eps-scaled"]["captures"][step], base["captures"][step],
                         grid, params, spacing)
            scaled[str(step)] = got
            rows = [("p", got["p"], THRESH["p"])]
            rows += [(name, got[name], THRESH["field"]) for name in NAMES]
            rows += [("e", got["e"], THRESH["e"]), ("wall_p", got["wall_p"], THRESH["wall_p"]),
                     ("cf", got["cf"], THRESH["cf"])]
            for name, value, limit in rows:
                print(f"{step:>8} {name:>8} {value:>14.3e} {limit:>10.1e}")
        report["runs"][base["label"]]["eps_scaled"] = scaled
        report["runs"][base["label"]]["eps_scale"] = args.eps_scale
    path = out_root / f"m5-{base['label']}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果写进 {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
