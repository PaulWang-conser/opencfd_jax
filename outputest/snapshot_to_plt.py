#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三维快照 (.npz: 原始变量 rho,u,v,w,T) -> Tecplot 二进制 .plt（v112）

离线转换：把存下来的检查点转成 Tecplot 能读的文件。编码器（写 v112 和读回自检）在
opencfd_jax/src/tecplot.py，和运行中的滚动输出（output.rolling_plt）是同一份；本脚本只管读快照、
找坐标和命令行。脚本要从仓库里跑，或者在装了 opencfd_jax 的环境里跑（它要导入项目包）。不依赖 Tecplot 程序（不用 preplot / tecplot.exe）。

第八步起的检查点每块一个数组 b{块号}，第一根轴依次是 rho, u, v, w, T，数组形状
(nz, ny, nx)，x 变化最快。多块的检查点不转（只导出一块会丢掉其余的，也没有各块的坐标），报错。
旧的 cons_0..4（守恒量）也认，按 _meta 里的 gamma、Ama 换成原始量，_meta 里没有这两项时用下面
GAMMA、M_R 的缺省值。
派生量：
    p     = rho*T / (gamma*Mr²)
    Ma    = Mr * |V| / sqrt(T)
坐标：优先读 OCFD3d-Mesh.dat（record = int32 标记 + nx*ny 个值 + int32 标记，x 最快），
      找不到时按 case iiA 解析网格重建（Lx=4π, Lz=4π/3, tanh 拉伸 β=1.7）。

用法：
    python snapshot_to_plt.py channel_case_iiA\\jax_from_initial_60000\\channel_step038000.npz
    python snapshot_to_plt.py xxx.npz --report-only        # 只看统计，不写文件
    python snapshot_to_plt.py xxx.npz --precision float32  # 体积减半
"""

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

for path in (Path(__file__).resolve().parents[1].parent,):      # 工作区根（opencfd_jax 包）
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from opencfd_jax.src.tecplot import read_plt, write_plt  # noqa: E402

GAMMA = 1.40
M_R = 0.0955
PRANDTL = 0.70
RE_TAU = 190.7
TW = 1.0
BETA = 1.7
LY = 2.0


# ------------------------------------------------------------------ 快照/网格
def load_snapshot(path):
    """返回 (原始变量 (5, nz, ny, nx), meta)；第一根轴依次是 rho, u, v, w, T。"""
    z = np.load(path, allow_pickle=True)
    meta = {}
    if "_meta" in z.files:
        try:
            meta = json.loads(z["_meta"].tobytes().decode("utf-8"))
        except Exception:
            pass
    blocks = sorted((k for k in z.files if re.fullmatch(r"b\d+", k)), key=lambda k: int(k[1:]))
    if len(blocks) > 1:
        # 只导出第 0 块会悄悄丢掉其余的；本脚本也没有各块的坐标，拼不回等价单块
        raise ValueError("这是多块的检查点（%d 块），本脚本只转单块的；"
                         "要转多块，请先用 opencfd_jax.src.io.assemble 拼回等价单块" % len(blocks))
    if blocks:
        return np.asarray(z[blocks[0]]), meta
    keys = sorted(k for k in z.files if re.fullmatch(r"cons_\d", k))
    if len(keys) != 5:
        raise ValueError("期望 b{块号} 或 cons_0..4，实际 %s" % z.files)
    cons = np.stack([z[k] for k in keys], axis=0)          # (5, nz, ny, nx)
    gamma = float(meta.get("gamma", GAMMA))
    mr = float(meta.get("Ama", M_R))
    cv = 1.0 / (gamma * (gamma - 1.0) * mr * mr)
    rho = cons[0]
    u, v, w = cons[1] / rho, cons[2] / rho, cons[3] / rho
    T = (cons[4] / rho - 0.5 * (u * u + v * v + w * w)) / cv
    return np.stack([rho, u, v, w, T], axis=0), meta


def read_mesh_records(path, nx, ny, nz):
    """OCFD3d-Mesh.dat -> (x,y,z)，每个 (nz,ny,nx)，x 变化最快"""
    n = nx * ny
    size = os.path.getsize(path)
    dsz = 8 if size == 3 * nz * (8 + 8 * n) else 4
    if size != 3 * nz * (8 + dsz * n):
        raise ValueError("mesh 大小与 %d×%d×%d 不符：%d 字节（推断 dsz=%d）"
                         % (nx, ny, nz, size, dsz))
    dt = "<f8" if dsz == 8 else "<f4"
    rec = 8 + dsz * n
    out = np.empty((3, nz, ny, nx), dtype=np.float64)
    with open(path, "rb") as fh:
        for f in range(3):
            fh.seek(f * nz * rec)
            for k in range(nz):
                fh.seek(4, 1)
                out[f, k] = np.frombuffer(fh.read(dsz * n), dtype=dt, count=n).reshape(ny, nx)
                fh.seek(4, 1)
    return out[0], out[1], out[2]


def analytic_mesh(nx, ny, nz, lx=4 * math.pi, lz=4 * math.pi / 3):
    xi = np.linspace(0.0, 1.0, ny)
    ys = (LY / 2.0) * (1.0 - np.tanh(BETA * (1.0 - 2.0 * xi)) / math.tanh(BETA)) - 1.0
    xs = np.arange(nx) * (lx / nx)
    zs = np.arange(nz) * (lz / nz)
    shape = (nz, ny, nx)
    return (np.broadcast_to(xs[None, None, :], shape).copy(),
            np.broadcast_to(ys[None, :, None], shape).copy(),
            np.broadcast_to(zs[:, None, None], shape).copy())


def find_mesh(snap, meta):
    cand = os.path.join(os.path.dirname(snap), "OCFD3d-Mesh.dat")
    if os.path.exists(cand) and os.path.getsize(cand) > 1000:
        return cand
    if meta.get("source"):
        run_root = os.path.dirname(os.path.dirname(snap))
        cand = os.path.join(run_root, os.path.dirname(meta["source"]), "OCFD3d-Mesh.dat")
        if os.path.exists(cand) and os.path.getsize(cand) > 1000:
            return cand
    return None


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser(description="三维快照 .npz -> Tecplot 二进制 .plt")
    ap.add_argument("snapshot")
    ap.add_argument("--mesh", default=None, help="OCFD3d-Mesh.dat（缺省自动查找）")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--precision", choices=["float32", "float64"], default="float64")
    ap.add_argument("--title", default=None)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    snap = os.path.abspath(args.snapshot)
    t0 = time.time()
    prim, meta = load_snapshot(snap)
    nz, ny, nx = prim.shape[1:]
    step = int(meta.get("step", 0))
    npts = nx * ny * nz

    print("快照      : %s" % os.path.basename(snap))
    print("  网格    : nx=%d ny=%d nz=%d  点数=%d（源数据 float64）" % (nx, ny, nz, npts))
    print("  meta    : step=%s  t=%s  dt=%s  scheme=%s  source=%s"
          % (meta.get("step"), meta.get("t"), meta.get("dt"),
             meta.get("scheme"), meta.get("source")))
    print("  读入    : %.1f s, %.1f MB" % (time.time() - t0, prim.nbytes / 1e6))

    mesh = args.mesh or find_mesh(snap, meta)
    if mesh:
        x, y, z = read_mesh_records(mesh, nx, ny, nz)
        print("坐标      : %s" % mesh)
    else:
        x, y, z = analytic_mesh(nx, ny, nz)
        print("坐标      : 解析网格（Lx=4π, Lz=4π/3, tanh β=1.7）")
    print("          x∈[%.4f, %.4f]  y∈[%.4f, %.4f]  z∈[%.4f, %.4f]"
          % (x.min(), x.max(), y.min(), y.max(), z.min(), z.max()))

    # 派生量
    rho, u, v, w, T = prim
    gamma = float(meta.get("gamma", GAMMA))
    mr = float(meta.get("Ama", M_R))
    q2 = u * u + v * v + w * w
    p = rho * T / (gamma * mr * mr)
    Ma = mr * np.sqrt(q2) / np.sqrt(T)

    print("\n派生量范围（可与 run.log 对照）:")
    for nm, a in (("rho", rho), ("u", u), ("v", v), ("w", w), ("T", T), ("p", p), ("Ma", Ma)):
        print("  %-4s min=% .8e  max=% .8e" % (nm, a.min(), a.max()))

    if args.report_only:
        print("\n(--report-only: 未写文件)")
        return

    variables = ["x", "y", "z", "rho", "u", "v", "w", "T", "p", "Ma"]
    arrays = [x, y, z, rho, u, v, w, T, p, Ma]
    data = np.concatenate([np.asarray(a, dtype=np.float64).ravel(order="C") for a in arrays])

    title = args.title or ("OCFD-JAX Case iiA  Istep=%d" % step)
    aux = [("Re_tau", "%.1f" % RE_TAU), ("M_r", "%.4f" % M_R),
           ("gamma", "%.2f" % GAMMA), ("Pr", "%.2f" % PRANDTL),
           ("Tw", "%.1f" % TW), ("bodyforce", "rho*1.0"),
           ("note", "Case iiA, Lusher & Coleman 2023"),
           ("time", "%g" % meta.get("t", 0.0)),
           ("scheme", str(meta.get("scheme", "") or "-")),
           ("source", "jax_from_initial_60000")]
    zones = [{"name": "Istep %d" % step, "i": nx, "j": ny, "k": nz,
              "solution_time": float(step), "strand": -1, "aux": aux, "data": data}]

    dst = os.path.abspath(args.output) if args.output else os.path.splitext(snap)[0] + ".plt"
    wp = write_plt(title, variables, zones, dst, args.precision)
    print("\n写出      : %s (%.1f MB, %s, %.1f s)"
          % (dst, wp["bytes"] / 1e6, wp["precision"], wp["seconds"]))
    print("            数据 %d 变量 × %d 点 × %d 字节 = %.1f MB"
          % (len(variables), npts, 4 if wp["precision"] == "float32" else 8,
             len(variables) * npts * (4 if wp["precision"] == "float32" else 8) / 1e6))

    res = read_plt(dst)
    z0 = res["zones"][0]
    ok = (z0["i"] == nx and z0["j"] == ny and z0["k"] == nz and z0["name"] == "Istep %d" % step
          and res["variables"] == variables and res["trailing"] == 0)
    same = np.array_equal(z0["data"],
                          np.array(data, dtype=z0["data"].dtype).reshape(len(variables), npts))
    print("读回自检  : 结构=%s  尾随字节=%d  数据逐位一致=%s  |Δ|max=%.3e"
          % ("OK" if ok else "FAIL", res["trailing"], same,
             np.abs(z0["data"].astype(np.float64) - data.reshape(len(variables), npts)).max()))
    print("总耗时    : %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
