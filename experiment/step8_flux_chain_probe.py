"""Step 8 精度专项：定位 FP32 通量链里哪一段带来 M2 涡旋上的系统偏差。

背景（2026-12-09 的 M2 结果）：``precision_plan = "flux-fp32"``（FP64 状态 + FP32 通量链）在 Euler 涡旋上
候选对 FP64 的误差是 1e-2 量级，**不随网格加密下降**（64³ → 128³：2.33e-2 → 2.72e-2），**也不随 dt 累积**
（CFL 0.2 → 0.05、步数 ×4：2.33e-2 → 2.34e-2 → 1.59e-2）。两条合起来说明误差是**空间主导的系统偏差**，
不是每步舍入的随机累积。本脚本把通量链拆成几段，逐段降到 FP32，看哪一段的右端项偏差和
FP64 自己的截断误差同量级。

分段（按数据流）：
    1. split  ：``schemes.steger_warming``（状态 → 正/负分裂通量）
    2. S      ：WENO7 的光滑指示子（输入的分裂通量先舍到这一段的精度）
    3. W      ：``b_i = ε + S_i`` 与权重 ``a_i``（WENO-Z；FP32 下生产代码走 ``stable=True`` 的归一化写法）
    4. F      ：四个候选模板的线性组合与最后的除法
    5. du     ：把整份右端项舍到 FP32（生产代码 ``inviscid_rhs`` 末尾那一步）

每一段都**在自己的精度里算完再显式转成下一段的精度**，否则 jnp 会自动提升、测不出是哪一段。
WENO7 面通量这里按 ``schemes._weno7_face_P`` 抄了一份分段副本；脚本会核对这份副本在
「全 FP64」和「全 FP32 + stable」两种配置下与生产路径**逐位相同**，再拿它做分段。

参照量：涡旋的精确解是初场沿 x 以 U∞ 平移，所以精确右端项 ``du_exact = −U∞·∂_x(守恒量初场)``，
用解析初场的四阶中心差分（δ=1e-3）算。FP64 的 ``max|du_FP64 − du_exact|`` 就是这份网格上右端项的
**截断误差**，分段偏差要和它比。

用法（WSL，仓库根目录）：
    ~/venv-jax/bin/python experiment/step8_flux_chain_probe.py --n 64
    ~/venv-jax/bin/python experiment/step8_flux_chain_probe.py --n 64 --state final
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _path in (str(REPO.parent), str(REPO), str(REPO / "experiment")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import jax                                            # noqa: E402
import jax.numpy as jnp                                # noqa: E402
import numpy as np                                     # noqa: E402

from opencfd_jax.src import config, init, io, runner, schemes, solver   # noqa: E402
from opencfd_jax.src.boundary import NVARS, PERIODIC, fill_halos_i, fill_halos_j, fill_halos_k  # noqa: E402
from opencfd_jax.src.cases import CaseSpec, physical_params          # noqa: E402
from opencfd_jax.src.fields import Grid, array_axis                 # noqa: E402
from opencfd_jax.src.solver import _inner_slice_moved                # noqa: E402
from opencfd_jax.src.viscous import dif_bound_for_axis               # noqa: E402

# 本文件也有一个叫 ``main`` 的入口，模块对象换个名字免得被盖住。
main_mod = importlib.import_module("opencfd_jax.src.main")

import step8_precision_m2 as m2                        # noqa: E402  初场、远场、dt
import step8_precision_thresholds as th                # noqa: E402  读归档检查点

GAMMA = 1.4
F64, F32 = jnp.float64, jnp.float32
VARS = ("rho", "rhou", "rhov", "rhow", "rhoE")


# ---------------------------------------------------------------------------
# 分段精度的 WENO7 面通量（按 schemes._weno7_face_P 抄，段间显式转换）
# ---------------------------------------------------------------------------

def weno7_face(g, eps, stable, s_dtype, w_dtype, f_dtype):
    """七点、四候选模板、WENO-Z 权重的正通量界面值，分三段精度。

    s_dtype：光滑指示子 S0..S3（含输入分裂通量的舍入）；w_dtype：``b_i = ε + S_i`` 与权重 ``a_i``；
    f_dtype：四个候选模板的线性组合与最后的除法。
    """
    s0, s1, s2, s3, s4, s5, s6 = schemes._slice8(g.astype(s_dtype), -3)[:7]
    t0 = -2.0 * s0 + 9.0 * s1 - 18.0 * s2 + 11.0 * s3
    t1 = -6.0 * s0 + 24.0 * s1 - 30.0 * s2 + 12.0 * s3
    t2 = -6.0 * s0 + 18.0 * (s1 - s2) + 6.0 * s3
    S0 = 960.0 * t0 ** 2 + 1040.0 * t1 ** 2 + 1043.0 * t2 ** 2 + 80.0 * t0 * t2
    t0 = s1 - 6.0 * s2 + 3.0 * s3 + 2.0 * s4
    t1 = 6.0 * s2 - 12.0 * s3 + 6.0 * s4
    t2 = -6.0 * s1 + 18.0 * (s2 - s3) + 6.0 * s4
    S1 = 960.0 * t0 ** 2 + 1040.0 * t1 ** 2 + 1043.0 * t2 ** 2 + 80.0 * t0 * t2
    t0 = -2.0 * s2 - 3.0 * s3 + 6.0 * s4 - s5
    t1 = 6.0 * s3 - 12.0 * s4 + 6.0 * s5
    t2 = -6.0 * s2 + 18.0 * (s3 - s4) + 6.0 * s5
    S2 = 960.0 * t0 ** 2 + 1040.0 * t1 ** 2 + 1043.0 * t2 ** 2 + 80.0 * t0 * t2
    t0 = -11.0 * s3 + 18.0 * s4 - 9.0 * s5 + 2.0 * s6
    t1 = 12.0 * s3 - 30.0 * s4 + 24.0 * s5 - 6.0 * s6
    t2 = -6.0 * s3 + 18.0 * (s4 - s5) + 6.0 * s6
    S3 = 960.0 * t0 ** 2 + 1040.0 * t1 ** 2 + 1043.0 * t2 ** 2 + 80.0 * t0 * t2

    e = jnp.asarray(eps, dtype=w_dtype)
    b0, b1, b2, b3 = (e + S.astype(w_dtype) for S in (S0, S1, S2, S3))
    if stable:
        m = jnp.minimum(jnp.minimum(b0, b1), jnp.minimum(b2, b3))
        a0 = (m / b0) ** 2
        a1 = 12.0 * (m / b1) ** 2
        a2 = 18.0 * (m / b2) ** 2
        a3 = 4.0 * (m / b3) ** 2
    else:
        a0 = b1 * b1 * b2 * b2 * b3 * b3
        a1 = 12.0 * b0 * b0 * b2 * b2 * b3 * b3
        a2 = 18.0 * b0 * b0 * b1 * b1 * b3 * b3
        a3 = 4.0 * b0 * b0 * b1 * b1 * b2 * b2
    am = a0 + a1 + a2 + a3

    f0, f1, f2, f3, f4, f5, f6 = schemes._slice8(g.astype(f_dtype), -3)[:7]
    a0, a1, a2, a3, am = (value.astype(f_dtype) for value in (a0, a1, a2, a3, am))
    p = ((-3.0 * f0 + 13.0 * f1 - 23.0 * f2 + 25.0 * f3) * a0
         + (f1 - 5.0 * f2 + 13.0 * f3 + 3.0 * f4) * a1
         + (-f2 + 7.0 * f3 + 7.0 * f4 - f5) * a2
         + (3.0 * f3 + 13.0 * f4 - 5.0 * f5 + f6) * a3)
    return p / (12.0 * am)


def rhs_replica(cons, grid, gamma, dxs, *, split_dtype=F64, s_dtype=F64, w_dtype=F64,
                f_dtype=F64, stable=False, cast_du=None, eps=None, band=None,
                dif_axis_map=(0, 1, 2)):
    """``solver.inviscid_rhs`` 的分段精度副本（直角网格、周期边界、无边界带）。"""
    eps = schemes._WENO7_EPS if eps is None else eps
    du = jnp.zeros(grid.shape, dtype=F64)
    sl = grid.inner()
    for axis in (0, 1, 2):
        moved = jnp.moveaxis(cons.astype(split_dtype), 1 + array_axis(axis), -1)
        fp, fm = schemes.steger_warming(moved, gamma, 0.0, axis)
        fp, fm = fp.astype(s_dtype), fm.astype(s_dtype)
        bound = dif_bound_for_axis(band, axis, dif_axis_map) if band else None
        if bound is not None and (bound[0] or bound[1]):
            raise NotImplementedError("本探针只覆盖周期算例（没有边界带）")
        du_vars = []
        for var in range(NVARS):
            face_p = weno7_face(fp[var], eps, stable, s_dtype, w_dtype, f_dtype)
            face_m = jnp.flip(weno7_face(jnp.flip(fm[var], axis=-1), eps, stable,
                                         s_dtype, w_dtype, f_dtype), axis=-1)
            du_vars.append(schemes._nonref_or_sum(face_p, face_m, dxs[axis], (False, False)))
        du_moved = jnp.stack(du_vars)
        inner_spatial = _inner_slice_moved(axis, grid)[1:-1]
        du_inner = du_moved[(slice(None),) + inner_spatial + (slice(None),)]
        du = du.at[sl].add(jnp.moveaxis(du_inner, -1, 1 + array_axis(axis)).astype(F64))
    return du.astype(cast_du) if cast_du is not None else du


def production_du(cons, grid, gamma, dxs, plan, band=None, dif_axis_map=(0, 1, 2)):
    """走生产函数 ``solver.inviscid_rhs``（直角网格、周期、fill_state_halos=True）。"""
    config.set_flux_fp32(plan == "flux-fp32")
    return solver.inviscid_rhs(cons, grid, gamma=gamma, bcs=(PERIODIC,) * 3, axes=(0, 1, 2),
                               dx=dxs, scheme="WENO7", metrics=None, dif_bound=band,
                               zero_state_ghosts=False, dif_axis_map=dif_axis_map,
                               farfield=None, faces=None, fill_state_halos=True,
                               flux_scale=None)


# ---------------------------------------------------------------------------
# 精确右端项（涡旋 = 初场沿 x 以 U∞ 平移）
# ---------------------------------------------------------------------------

def vortex_cons0(x, y, params, length, beta, t_far, mach):
    """解析初场的守恒量，``x``、``y`` 同形状数组（不做周期折回）。"""
    u_inf = mach * math.sqrt(t_far) / params.Ama
    x0 = y0 = length / 2.0
    xs = x - x0
    yy = y - y0
    r2 = xs ** 2 + yy ** 2
    g = np.exp(0.5 * (1.0 - r2))
    u = u_inf - (beta / (2.0 * np.pi)) * g * yy
    v = (beta / (2.0 * np.pi)) * g * xs
    w = np.zeros_like(u)
    coef = (GAMMA - 1.0) * params.Ama ** 2 * beta ** 2 / (8.0 * np.pi ** 2 * t_far)
    s = 1.0 - coef * np.exp(1.0 - r2)
    rho = s ** (1.0 / (GAMMA - 1.0))
    temp = t_far * s
    rho_e = rho * (params.Cv * temp + 0.5 * (u * u + v * v + w * w))
    return np.stack([rho, rho * u, rho * v, rho * w, rho_e])


def exact_rhs(grid, params, length, beta, t_far, mach, t, delta=1.0e-3):
    """``du_exact = −U∞·∂_x cons0``，在 ``x − U∞·t`` 折回周期域后的位置上取。

    导数在折回之后的坐标里做（``cons0`` 本身不折回），避开折回点的跳变。
    """
    u_inf = mach * math.sqrt(t_far) / params.Ama
    x = m2.cell_centres(grid.ni, length)[0]
    y = m2.cell_centres(grid.nj, length)[0]
    shape = (grid.nk, grid.nj, grid.ni)
    xs = np.broadcast_to(np.mod(x - u_inf * t, length)[None, None, :], shape)
    ys = np.broadcast_to(y[None, :, None], shape)

    def at(shift):
        return vortex_cons0(xs + shift, ys, params, length, beta, t_far, mach)

    d_dx = (at(-2.0 * delta) - 8.0 * at(-delta) + 8.0 * at(delta) - at(2.0 * delta)) / (12.0 * delta)
    return -u_inf * d_dx


# ---------------------------------------------------------------------------
# 装配
# ---------------------------------------------------------------------------

def build_state(variant, n):
    """和 ``step8_precision_m2.run_once`` 同一套装配，返回 ``(args, state, grid, params, dxs, cons0)``。"""
    spec = m2.VARIANTS[variant]
    args = main_mod.build_parser().parse_args([
        "--case", "tg", "--ni", str(n), "--nj", str(n), "--nk", str(n),
        "--scheme", "WENO7", "--Ama", "2", "--Re", "1000",
        "--kstep-show", "1000000000", "--kstep-save", "1000000000",
    ])
    args.precision_plan = "fp64"
    init.configure_runtime(args)
    grid = Grid(ni=n, nj=n, nk=n)
    params = physical_params(args)
    cons0, dxs = spec["builder"](grid, params)
    dt = m2.fixed_dt(np.array(cons0[grid.inner()]), params, dxs, 0.2)
    args.dt = dt
    args.end_time = dt
    case = CaseSpec(grid=grid, cons0=cons0, bcs=(PERIODIC,) * 3, dxs=dxs, axes=(0, 1, 2),
                    params=params)
    state = init.state_of(case, args)
    return args, state, grid, params, dxs, cons0


def fill_periodic(cons, grid):
    """周期鬼胞填充（和 ``solver._rhs_along_axis`` 里 fill_state_halos 的顺序一致）。"""
    f = fill_halos_i(cons, PERIODIC, grid.ni)
    f = fill_halos_j(f, PERIODIC, grid.nj)
    return fill_halos_k(f, PERIODIC, grid.nk)


CONFIGS = [
    # 名称, split, S, W, F, stable, cast_du, eps 倍率
    ("fp64（基线）", F64, F64, F64, F64, False, None, 1.0),
    ("full-fp32（生产候选）", F32, F32, F32, F32, True, F32, 1.0),
    ("full-fp32-nostable", F32, F32, F32, F32, False, F32, 1.0),
    ("split-fp32", F32, F64, F64, F64, False, None, 1.0),
    ("S-fp32（指示子）", F64, F32, F64, F64, False, None, 1.0),
    ("W-fp32（权重）", F64, F64, F32, F64, False, None, 1.0),
    ("F-fp32（线性组合）", F64, F64, F64, F32, False, None, 1.0),
    ("W-fp32-stable", F64, F64, F32, F64, True, None, 1.0),
    ("du-cast-fp32", F64, F64, F64, F64, False, F32, 1.0),
    ("stable-fp64（等价性）", F64, F64, F64, F64, True, None, 1.0),
    ("eps×1.001（FP64）", F64, F64, F64, F64, False, None, 1.001),
    ("eps×1.01（FP64）", F64, F64, F64, F64, False, None, 1.01),
    ("eps×0.1（FP64）", F64, F64, F64, F64, False, None, 0.1),
]

# 整趟模式只跑有信息量的几档（每档 1194 步 × 3 个 RK 子步）。
RUN_CONFIGS = [row for row in CONFIGS
               if row[0] not in ("W-fp32-stable", "stable-fp64（等价性）",
                                 "eps×1.001（FP64）", "eps×0.1（FP64）")]


def run_chain(grid, params, dxs, cons0, dt, steps, band, **cfg):
    """用分段副本的右端项跑整趟 SSP-RK3（组合式同 ``solver.rk3_q1/q2/q3``），返回末步内区守恒量。"""
    gamma = params.gamma

    def rhs(q):
        return rhs_replica(fill_periodic(q, grid), grid, gamma, dxs, band=band, **cfg)

    @jax.jit
    def step(q, dt_value):
        du1 = rhs(q)
        q1 = q + dt_value * du1
        du2 = rhs(q1)
        q2 = 0.75 * q + 0.25 * (q1 + dt_value * du2)
        du3 = rhs(q2)
        return q / 3.0 + (2.0 / 3.0) * (q2 + dt_value * du3)

    q = cons0
    for _ in range(steps):
        q = step(q, dt)
    return np.array(q[grid.inner()])


def run_mode(args, grid, params, dxs, cons0, band, length, far):
    """整趟模式：每一段单独降精度跑完 M2 涡旋，看末步相对 FP64 基线的误差。"""
    inner0 = np.array(cons0[grid.inner()])
    dt = m2.fixed_dt(inner0, params, dxs, args.cfl)
    steps = args.steps or max(1000, math.ceil(2.0 * length / float(far["u"]) / dt))
    far_field = th.far_field(args.variant, params.gamma, params.Ama)
    print(f"整趟：dt={dt:.6g} steps={steps} t={steps * dt:.6g} "
          f"p∞={far_field['p_inf']:.6g} e∞={far_field['e_inf']:.6g}")

    finals, walls = {}, {}
    for name, split, s_dtype, w_dtype, f_dtype, stable, cast, eps_scale in RUN_CONFIGS:
        started = time.time()
        cons = run_chain(grid, params, dxs, cons0, dt, steps, band,
                         split_dtype=split, s_dtype=s_dtype, w_dtype=w_dtype,
                         f_dtype=f_dtype, stable=stable, cast_du=cast,
                         eps=schemes._WENO7_EPS * eps_scale)
        finals[name] = np.array(io.primitive_of(cons, params))
        walls[name] = time.time() - started
        print(f"-- {name}: 墙钟 {walls[name]:.1f}s")

    base = finals["fp64（基线）"]
    # 与归档里生产路径的末步检查点对一下（原始变量），确认这套副本跑的整趟和正式入口一致。
    for label, plan, key in (("FP64", "fp64", "fp64（基线）"),
                             ("flux-fp32", "flux-fp32", "full-fp32（生产候选）")):
        path = th.find_checkpoint(args.variant, args.n, plan)
        if path is None:
            continue
        field, meta = th.load_checkpoint(path)
        diff = float(np.max(np.abs(field - finals[key])))
        print(f"核对 副本整趟 vs 归档 {label}（step={meta['step']}）：max|Δ| = {diff:.3e}")

    print(f"\n{'配置':>24} {'压力':>12} {'场量':>12} {'内能':>12} {'收支':>12}")
    rows = {}
    for name, *_ in RUN_CONFIGS:
        got = th.metrics(finals[name], base, params.gamma, params.Ama,
                         far_field["p_inf"], far_field["e_inf"])
        rows[name] = {"p": got["p"], "field": th.worst(got, "field"), "e": got["e"],
                      "budget": th.worst(got, "budget"), "wall_seconds": walls[name]}
        print(f"{name:>24} {got['p']:>12.3e} {th.worst(got, 'field'):>12.3e} "
              f"{got['e']:>12.3e} {th.worst(got, 'budget'):>12.3e}")

    path = Path(args.out) if args.out else (
        REPO.parent / "archive" / "opencfd_jax_step8_precision_2026-12-09" / "m2"
        / f"flux-chain-run-{args.variant}-n{args.n}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "variant": args.variant, "n": args.n, "dt": dt, "steps": steps,
        "length": length, "eps": schemes._WENO7_EPS, "band": band,
        "far": far_field, "rows": rows,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果写进 {path}")
    return 0


def shift_field(field, delta_cells):
    """沿 x（末轴）按周期做傅里叶平移：返回 ``field(x + delta_cells·dx)``。"""
    n = field.shape[-1]
    k = np.fft.rfftfreq(n) * n
    phase = np.exp(2j * np.pi * k * delta_cells / n)
    return np.fft.irfft(np.fft.rfft(field, axis=-1) * phase, n=n, axis=-1)


def best_shift(reference, moving, span=2.0, coarse=0.05, fine=0.001):
    """找 ``delta``（单位：格）使 ``moving(x + delta)`` 最接近 ``reference``。

    先粗扫再在最优点附近细扫；残差只用密度场（第一个变量）的 L2 范数——涡旋的位置由密度
    最低点定，密度场也最干净。返回 ``(delta, 最优残差, 未平移时的残差)``。
    """
    rho_ref, rho_mov = reference[0], moving[0]
    scale = max(float(np.max(np.abs(rho_ref))), 1e-300)

    def residual(delta):
        diff = (shift_field(rho_mov, delta) - rho_ref) / scale
        return float(np.sqrt(np.mean(diff ** 2)))

    deltas = np.arange(-span, span + 0.5 * coarse, coarse)
    values = [residual(delta) for delta in deltas]
    best = deltas[int(np.argmin(values))]
    fine_deltas = np.arange(best - coarse, best + coarse + 0.5 * fine, fine)
    fine_values = [residual(delta) for delta in fine_deltas]
    index = int(np.argmin(fine_values))
    return float(fine_deltas[index]), float(fine_values[index]), residual(0.0)


def shift_mode(args, length):
    """相位诊断：候选对 FP64、FP64 对解析解的差别有多少是「整体沿 x 偏了一点」。"""
    far_field = th.far_field(args.variant, GAMMA, 2.0)
    print(f"{'对照':>18} {'网格':>6} {'平移(格)':>10} {'平移/L':>11} "
          f"{'场量 max|Δ|':>12} {'去平移后':>12} {'占比':>8}")
    rows = {}
    for n in args.grids:
        fields, meta = {}, None
        for plan in ("fp64", "flux-fp32"):
            path = th.find_checkpoint(args.variant, n, plan)
            if path is None:
                print(f"!! 缺 {args.variant} n={n} {plan} 的检查点，跳过")
                fields = {}
                break
            fields[plan], meta = th.load_checkpoint(path)
        if not fields:
            continue
        exact = th.exact_primitive(args.variant, tuple(meta["mesh"]["size"]), meta["t"], meta["Ama"])
        pairs = (("候选 − FP64", fields["flux-fp32"], fields["fp64"]),
                 ("FP64 − 解析解", fields["fp64"], exact),
                 ("候选 − 解析解", fields["flux-fp32"], exact))
        for label, moving, reference in pairs:
            delta, after, before = best_shift(reference, moving)
            raw = th.metrics(moving, reference, meta["gamma"], meta["Ama"],
                             far_field["p_inf"], far_field["e_inf"])
            shifted = th.metrics(shift_field(moving, delta), reference, meta["gamma"], meta["Ama"],
                                 far_field["p_inf"], far_field["e_inf"])
            rows[f"{label} n={n}"] = {
                "shift_cells": delta, "shift_over_length": delta * length / n,
                "field_before": th.worst(raw, "field"), "field_after": th.worst(shifted, "field"),
                "p_before": raw["p"], "p_after": shifted["p"], "l2_before": before, "l2_after": after}
            print(f"{label:>18} {n:>6} {delta:>10.4f} {delta * length / n:>11.3e} "
                  f"{th.worst(raw, 'field'):>12.3e} {th.worst(shifted, 'field'):>12.3e} "
                  f"{th.worst(shifted, 'field') / th.worst(raw, 'field'):>8.2f}")

    path = Path(args.out) if args.out else (
        REPO.parent / "archive" / "opencfd_jax_step8_precision_2026-12-09" / "m2"
        / f"phase-shift-{args.variant}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"variant": args.variant, "length": length, "rows": rows},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果写进 {path}")
    return 0


def structure_mode(args, length):
    """误差的空间结构：差值集中在哪（梯度强弱）、是低波数的格式差异还是高波数的舍入噪声。"""
    far_field = th.far_field(args.variant, GAMMA, 2.0)
    rows = {}
    for n in args.grids:
        fields, meta = {}, None
        for plan in ("fp64", "flux-fp32"):
            path = th.find_checkpoint(args.variant, n, plan)
            if path is None:
                print(f"!! 缺 {args.variant} n={n} {plan} 的检查点，跳过")
                fields = {}
                break
            fields[plan], meta = th.load_checkpoint(path)
        if not fields:
            continue
        size = tuple(meta["mesh"]["size"])
        exact = th.exact_primitive(args.variant, size, meta["t"], meta["Ama"])
        base = fields["fp64"]
        # FP64 密度梯度的尺度：差值最大点落在多强的梯度上
        grad = np.sqrt(sum(np.gradient(base[0], axis=axis) ** 2 for axis in range(3)))
        grad_max = float(grad.max())

        def high_fraction(diff):
            """差值里 |k| > n/4 的能量占比（各方向都按波数算）。"""
            spec = np.abs(np.fft.fftn(diff)) ** 2
            axes = [np.fft.fftfreq(m) * m for m in diff.shape]
            radius = np.sqrt(sum(a ** 2 for a in np.meshgrid(*axes, indexing="ij")))
            total = float(spec.sum())
            return float(spec[radius > diff.shape[-1] / 4.0].sum() / total) if total > 0 else 0.0

        print(f"\n===== {args.variant} n={n}（t={meta['t']:.6g}，step={meta['step']}）=====")
        print(f"{'对照':>16} {'量':>6} {'max|Δ|':>11} {'L2':>11} {'高波数占比':>10} "
              f"{'max 点梯度/最大梯度':>20}")
        for label, moving in (("候选 − FP64", fields["flux-fp32"]), ("FP64 − 解析解", exact)):
            for index, name in enumerate(th.NAMES):
                diff = moving[index] - base[index]
                flat = int(np.argmax(np.abs(diff)))
                location = np.unravel_index(flat, diff.shape)
                rows[f"{label} n={n} {name}"] = {
                    "max": float(np.max(np.abs(diff))), "l2": float(np.sqrt(np.mean(diff ** 2))),
                    "high_fraction": high_fraction(diff),
                    "grad_at_max": float(grad[location] / grad_max)}
                print(f"{label:>16} {name:>6} {rows[f'{label} n={n} {name}']['max']:>11.3e} "
                      f"{rows[f'{label} n={n} {name}']['l2']:>11.3e} "
                      f"{rows[f'{label} n={n} {name}']['high_fraction']:>10.3f} "
                      f"{rows[f'{label} n={n} {name}']['grad_at_max']:>20.3f}")

    path = Path(args.out) if args.out else (
        REPO.parent / "archive" / "opencfd_jax_step8_precision_2026-12-09" / "m2"
        / f"error-structure-{args.variant}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"variant": args.variant, "length": length, "rows": rows},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果写进 {path}")
    return 0


def amplify_mode(args, grid, params, dxs, cons0, band, length, far):
    """扰动放大试验：FP64 通量链 + 微小初场扰动，看末步相对无扰动 FP64 的误差长到多大。

    候选的误差在归档里是指数增长后饱和（298 步 5e-5 → 597 步 1.9e-3 → 896 步 2.3e-2 → 1194 步 2.3e-2），
    这更像涡旋剪切的扰动放大、而不是舍入的随机累积。这里给初场加网格尺度的随机相对扰动
    （量级 1e-6～1e-12），如果各种量级都长到同一个水平，就说明饱和值由流场和截断误差决定，
    与扰动大小无关——那 M2 涡旋的阈值就不能按「0.1×网格离散误差」来定。
    """
    inner0 = np.array(cons0[grid.inner()])
    dt = m2.fixed_dt(inner0, params, dxs, args.cfl)
    steps = args.steps or max(1000, math.ceil(2.0 * length / float(far["u"]) / dt))
    far_field = th.far_field(args.variant, params.gamma, params.Ama)
    cfg = dict(split_dtype=F64, s_dtype=F64, w_dtype=F64, f_dtype=F64, stable=False,
               cast_du=None, eps=schemes._WENO7_EPS)
    base = np.array(io.primitive_of(run_chain(grid, params, dxs, cons0, dt, steps, band, **cfg),
                                    params))
    print(f"放大试验：dt={dt:.6g} steps={steps}；基准 = 无扰动 FP64")
    print(f"{'初场扰动':>12} {'压力':>12} {'场量':>12} {'内能':>12} {'收支':>12}")
    rows = {}
    for eps in args.perturb:
        rng = np.random.default_rng(20261209)
        noise = jnp.asarray(rng.uniform(-1.0, 1.0, size=cons0.shape) * eps)
        cons_p = cons0 * (1.0 + noise)
        prim = np.array(io.primitive_of(
            run_chain(grid, params, dxs, cons_p, dt, steps, band, **cfg), params))
        got = th.metrics(prim, base, params.gamma, params.Ama,
                         far_field["p_inf"], far_field["e_inf"])
        rows[str(eps)] = {"p": got["p"], "field": th.worst(got, "field"), "e": got["e"],
                          "budget": th.worst(got, "budget")}
        print(f"{eps:>12.0e} {got['p']:>12.3e} {th.worst(got, 'field'):>12.3e} "
              f"{got['e']:>12.3e} {th.worst(got, 'budget'):>12.3e}")

    path = Path(args.out) if args.out else (
        REPO.parent / "archive" / "opencfd_jax_step8_precision_2026-12-09" / "m2"
        / f"amplify-{args.variant}-n{args.n}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"variant": args.variant, "n": args.n, "dt": dt, "steps": steps,
                               "far": far_field, "rows": rows}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print(f"\n结果写进 {path}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="定位 FP32 通量链里哪一段带来 M2 涡旋上的系统偏差")
    parser.add_argument("--variant", default="vortex", choices=("vortex",),
                        help="只覆盖涡旋（精确右端项用的是涡旋的解析初场）")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--mode", default="rhs",
                        choices=("rhs", "run", "shift", "structure", "amplify"),
                        help="rhs：同一状态上比右端项；run：每一段单独降精度跑整趟；"
                             "shift：差别有多少是整体相位漂移；structure：差值的空间结构；"
                             "amplify：FP64 + 微小初场扰动能长到多大")
    parser.add_argument("--state", default="initial", choices=("initial", "final"),
                        help="rhs 模式用：initial 初场；final 归档里 FP64 那一趟的末步检查点")
    parser.add_argument("--cfl", type=float, default=0.2, help="run / amplify 模式定 dt 用")
    parser.add_argument("--steps", type=int, default=None, help="run / amplify 模式覆盖自动步数")
    parser.add_argument("--grids", type=int, nargs="+", default=[64, 128],
                        help="shift / structure 模式用")
    parser.add_argument("--perturb", type=float, nargs="+",
                        default=[1e-6, 1e-8, 1e-10, 1e-12], help="amplify 模式的初场相对扰动量级")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    spec = m2.VARIANTS[args.variant]
    length = spec["length"]
    far = spec["far"]
    if args.mode == "shift":
        return shift_mode(args, length)
    if args.mode == "structure":
        return structure_mode(args, length)
    _, state, grid, params, dxs, cons0 = build_state(args.variant, args.n)
    band = state.execution.band
    print(f"variant={args.variant} n={args.n} length={length} band={band} "
          f"eps={schemes._WENO7_EPS:g} dxs={dxs}")
    if args.mode == "run":
        return run_mode(args, grid, params, dxs, cons0, band, length, far)
    if args.mode == "amplify":
        return amplify_mode(args, grid, params, dxs, cons0, band, length, far)

    if args.state == "initial":
        t = 0.0
        cons = cons0
    else:
        path = th.find_checkpoint(args.variant, args.n, "fp64")
        if path is None:
            print(f"!! 归档里没有 {args.variant} n={args.n} fp64 的检查点")
            return 1
        field, meta = th.load_checkpoint(path)
        t = float(meta["t"])
        # 检查点里存的是**原始变量** (ρ, u, v, w, T)，不是守恒量（io.primitive_field）；
        # 读回来要按同一份物性换回守恒量（io.conservative_of）再喂给右端项。
        cons = grid.alloc().at[grid.inner()].set(jnp.asarray(io.conservative_of(field, params)))
        print(f"检查点：{path.name} t={t:.6g} step={meta['step']}（原始变量已换回守恒量）")

    ready = fill_periodic(cons, grid)
    beta = th.BETA.get(args.variant, 2.5)
    mach = 2.0
    t_far = float(far["T"])
    exact = exact_rhs(grid, params, length, beta, t_far, mach, t)

    # 生产路径的两趟 + 副本自检
    du_prod64 = np.array(production_du(ready, grid, params.gamma, dxs, "fp64", band))
    du_prod32 = np.array(production_du(ready, grid, params.gamma, dxs, "flux-fp32", band))
    base = np.array(rhs_replica(ready, grid, params.gamma, dxs, band=band))
    full32 = np.array(rhs_replica(ready, grid, params.gamma, dxs, split_dtype=F32, s_dtype=F32,
                                  w_dtype=F32, f_dtype=F32, stable=True, cast_du=F32, band=band))
    inner = grid.inner()
    check = {
        "副本 vs 生产（FP64）": float(np.max(np.abs(base - du_prod64))),
        "副本 vs 生产（flux-fp32）": float(np.max(np.abs(full32 - du_prod32))),
        "生产 FP64 vs flux-fp32": float(np.max(np.abs(du_prod64 - du_prod32))),
    }
    for name, value in check.items():
        print(f"自检 {name}: max|Δ| = {value:.3e}")

    base_inner = base[inner]
    exact_inner = exact
    scale = np.max(np.abs(base_inner), axis=(1, 2, 3))
    trunc = np.max(np.abs(base_inner - exact_inner), axis=(1, 2, 3))
    print(f"\n右端项尺度 max|du_FP64|： " + "  ".join(
        f"{name}={value:.4e}" for name, value in zip(VARS, scale)))
    print(f"截断误差 max|du_FP64 − du_exact|： " + "  ".join(
        f"{name}={value:.4e}" for name, value in zip(VARS, trunc)))
    print(f"截断误差 / 尺度： " + "  ".join(
        f"{name}={value:.3e}" for name, value in zip(VARS, trunc / scale)))

    print(f"\n{'配置':>24} {'max|Δdu|':>12} {'/max|du|':>10} {'/截断误差':>10} "
          f"{'ρ':>10} {'ρu':>10} {'ρv':>10} {'ρw':>10} {'ρE':>10}")
    rows = {}
    for name, split, s_dtype, w_dtype, f_dtype, stable, cast, eps_scale in CONFIGS:
        got = np.array(rhs_replica(ready, grid, params.gamma, dxs, split_dtype=split,
                                   s_dtype=s_dtype, w_dtype=w_dtype, f_dtype=f_dtype,
                                   stable=stable, cast_du=cast,
                                   eps=schemes._WENO7_EPS * eps_scale, band=band))
        delta = np.max(np.abs(got[inner] - base_inner), axis=(1, 2, 3))
        worst = float(delta.max())
        rows[name] = {"delta": [float(value) for value in delta],
                      "rel_to_du": worst / float(scale.max()),
                      "rel_to_trunc": worst / float(trunc.max())}
        print(f"{name:>24} {worst:>12.3e} {worst / float(scale.max()):>10.3e} "
              f"{worst / float(trunc.max()):>10.3e} " + " ".join(f"{value:>10.3e}" for value in delta))

    path = Path(args.out) if args.out else (
        REPO.parent / "archive" / "opencfd_jax_step8_precision_2026-12-09" / "m2"
        / f"flux-chain-probe-{args.variant}-n{args.n}-{args.state}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "variant": args.variant, "n": args.n, "state": args.state, "t": t,
        "length": length, "beta": beta, "mach": mach, "T_far": t_far,
        "eps": schemes._WENO7_EPS, "band": band,
        "self_check": check,
        "scale": [float(value) for value in scale],
        "truncation": [float(value) for value in trunc],
        "configs": rows,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果写进 {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
