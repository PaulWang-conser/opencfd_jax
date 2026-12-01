#!/usr/bin/env python3
"""推进时间发展的边界层算例，沿途做统计平均，带发散判断。

读 input.json（它的 time.restart 指向 make_initial_field.py 写的 initial.npz），用 oj.steps 一步一步
算。每一步查流场：全是有限数、ρ 和 T 为正；不满足就停下，把上一步的好场、出问题的那一步和已有
的统计存下来，退出码 1。

统计分两段，由下面的 T_COLL、N_MEAN、N_RMS 设定：从 T_COLL 起用 N_MEAN 步求平均（雷诺平均和
法夫平均）；接着的 N_RMS 步相对这个平均累加脉动的乘积（雷诺应力 ⟨ρu″u″⟩、雷诺热流 ⟨ρv″T″⟩ 等）。
两段里都是每隔 EVERY 步取一个样本。两段都完成就停，把平均剖面和积分量存成 STATS。

``--until`` 让它走了这么多步以后停下（试跑用；已有的统计照样保存）；程序自己的检查点照
input.json 的 output 那一组写。``--forcing`` 是加强迫项用的（文章的 ETDNS 做法）：一个 npz，键
``profile`` 是 (5, nj) 的剖面，交给 oj.steps 的 source=，每个 RK 阶段沿流向、展向铺开加进右端项。

用法（在本目录下）：
    python run_etdns.py                    # 按 T_COLL、N_MEAN、N_RMS 算完两段统计
    python run_etdns.py --until 1500       # 试跑：约一个通流时间
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stats  # noqa: E402

# ---- 统计平均的设置：在这里改 ----
# 时间用来流单位（δ*/u∞）。dt=8.4e-4 时，一个通流时间（盒子长度 1.2869）约 1530 步。
T_COLL = 26.0         # 从这个时间开始取平均（约 17 个通流时间以后；要等转捩过了、统计定常了再取）
N_MEAN = 15000        # 这么多步计入平均（约 10 个通流时间）
N_RMS = 15000         # 接着这么多步计算脉动的均方根，相对上面求出的平均
EVERY = 5             # 每隔几步取一个样本
LOG_EVERY = 20        # 每几个样本打印一次积分量
# ---------------------------------

LOG = HERE / "run.csv"            # 积分量：step、t、phase、Cf、uτ、δ₀、δ₁、δ₂、Reθ、H₁₂
STATS = HERE / "stats.npz"        # 两段的平均剖面和积分量
DIVERGED = HERE / "diverged.npz"  # 发散时的好场和坏场
COLUMNS = ("step", "t", "phase", "samples", "cf", "u_tau", "delta0", "delta995", "delta1",
           "delta2", "re_theta", "h12")


def problem(field):
    """流场有问题时返回一句说明，没有问题时返回 None。"""
    f = np.asarray(field)
    if not np.isfinite(f).all():
        return "the field is not finite"
    if f[0].min() <= 0.0:
        return f"rho <= 0 (min {f[0].min():.6g})"
    if f[4].min() <= 0.0:
        return f"T <= 0 (min {f[4].min():.6g})"
    return None


def profile_source(profile):
    """把 (5, nj) 的剖面铺成 source(q, info) 返回的整块增量：沿流向、展向铺开，鬼胞补零。"""
    import jax.numpy as jnp
    profile = np.asarray(profile, dtype=np.float64)

    def source(q, info):
        lap = info.lap
        inner = jnp.asarray(profile, dtype=q.dtype)[:, None, :, None]
        inner = jnp.broadcast_to(inner, (5, info.nk, info.nj, info.ni))
        return jnp.pad(inner, ((0, 0), (lap, lap), (lap, lap), (lap, lap)))
    return source


def load_config(path):
    """读 input.json 成字典，给 oj.load 用：相对路径按配置文件所在的目录变成绝对路径。"""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    base = Path(path).resolve().parent
    for section, key in (("mesh", "file"), ("output", "dir")):
        if config.get(section, {}).get(key):
            config[section][key] = str((base / config[section][key]).resolve())
    if config.get("time", {}).get("restart"):
        config["time"]["restart"] = str((base / config["time"]["restart"]).resolve())
    return config


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="advance the ETDNS case with oj.steps, accumulate the mean "
                                            "and then the fluctuation statistics, stop on divergence")
    p.add_argument("--config", default=str(HERE / "input.json"), help="run config")
    p.add_argument("--until", type=int, default=None,
                   help="stop after this many steps (for trial runs); the statistics so far are saved")
    p.add_argument("--forcing", default=None,
                   help="npz with a (5, nj) array under the key 'profile', added to the right-hand side "
                        "through oj.steps(source=...)")
    args = p.parse_args(argv)

    import oj
    case = oj.load(load_config(args.config))
    params = case.state.case["params"]
    re, suth = params.Re, params.Tsb                     # Sutherland 的 S = 110.4K/T∞
    y = np.asarray(case.info.coords["y"])[0, :, 0]
    mean, moments = stats.Mean(y), None
    source = None
    if args.forcing:
        with np.load(args.forcing, allow_pickle=False) as data:
            source = profile_source(data["profile"])

    handle = LOG.open("w", encoding="utf-8", newline="")
    writer = csv.DictWriter(handle, fieldnames=COLUMNS)
    writer.writeheader()

    def report(step, t, phase, samples, quantities):
        row = {"step": step, "t": f"{t:.6g}", "phase": phase, "samples": samples,
               **{key: f"{quantities[key]:.6g}" for key in COLUMNS[4:]}}
        print("  ".join(f"{key}={row[key]}" for key in COLUMNS), flush=True)
        writer.writerow(row)
        handle.flush()

    def integrals_of(result):
        return stats.integrals(result, re, suth)

    last, clock, code = None, time.time(), 0
    phase, begin = "spin-up", 0                        # spin-up → mean → rms
    mean_result = None
    try:
        for step, t, field in oj.steps(case, source=source):
            issue = problem(field)
            if issue:
                print(f"stopped at step {step}: {issue}", flush=True)
                np.savez(DIVERGED, bad_step=step, bad_t=t, bad_field=np.asarray(field),
                         **({"good_step": last[0], "good_t": last[1], "good_field": np.asarray(last[2])}
                            if last else {}))
                code = 1
                break
            last = (step, t, field)
            if phase == "spin-up" and t >= T_COLL:
                phase, begin = "mean", step
                print(f"collecting the mean from step {step} (t={t:.6g}) for {N_MEAN} steps", flush=True)
            elif phase == "mean" and step - begin >= N_MEAN:
                mean_result = mean.result()
                report(step, t, "mean done", mean.count, integrals_of(mean_result))
                moments = stats.Moments(mean_result)
                phase, begin = "rms", step
                print(f"collecting the fluctuations from step {step} (t={t:.6g}) for {N_RMS} steps",
                      flush=True)
            elif phase == "rms" and step - begin >= N_RMS:
                print(f"statistics complete at step {step} (t={t:.6g})", flush=True)
                break
            if phase != "spin-up" and (step - begin) % EVERY == 0:
                (mean if phase == "mean" else moments).sample(field, t)
                if phase == "mean" and mean.count % LOG_EVERY == 0:
                    report(step, t, "mean", mean.count, integrals_of(mean.result()))
            if step % 100 == 0 or step == 1:
                # 脉动水平：流向速度的平面均方根在各层里的最大值（推进阶段用它看扰动是在长还是衰减）
                u = np.asarray(field[1], dtype=float)
                fluctuation = np.sqrt(np.maximum((u * u).mean(axis=(0, 2)) - u.mean(axis=(0, 2)) ** 2, 0.0))
                print(f"step {step} t={t:.6g} phase={phase} wall {time.time() - clock:.0f}s "
                      f"u-fluctuation max {fluctuation.max():.4g} at y={y[fluctuation.argmax()]:.3g}",
                      flush=True)
            if args.until is not None and step >= args.until:
                break
    except KeyboardInterrupt:
        print("interrupted; saving what has been accumulated", flush=True)
        code = 130
    finally:
        mean_result = mean.result()
        if mean_result is not None:
            quantities = integrals_of(mean_result)
            moments_result = moments.result() if moments is not None else None
            combined = stats.combine(mean_result, moments_result)
            stats.save(STATS, combined, quantities)
            report(last[0], last[1], "final", mean.count, quantities)
            text = f"wrote {STATS}: mean from {mean.count} samples"
            if moments_result is None:
                text += ", no fluctuations yet"
            else:
                text += (f", fluctuations from {moments_result['samples']} samples, "
                         f"max Mt {np.max(stats.turbulent_mach(combined, params.Ama)):.4g}")
            print(text, flush=True)
        else:
            print(f"no samples were taken before t={T_COLL}; nothing to save", flush=True)
        handle.close()
    return code


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))     # 仓库根目录，没安装时也能 import oj
    sys.exit(main())
