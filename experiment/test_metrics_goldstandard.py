"""度量-粘性算子的黄金标准回归（2026-11-23 诊断的固化）。

背景：CLBL 超声速层流对照暴露剖面偏厚；排查撤销了"Ajac 口径"与"单位"
两个误判后，用小振幅 sin(y) 解析场定位真凶——`pad_coords` 非周期轴的
**边缘复制**使鬼胞坐标恒定、近壁 ∂y/∂j=0，度量在壁面带崩坏
（handoff 第五轮"Ajac(wall) 差 2 倍"同源）。改线性外推后：
内区（距边 >4 点）du_rhou 比值精确 1.0000。

锁四件事：
  1. 内区深处：du_rhou / (-μk²A sin(ky)) 逐点 = 1（带度量，拉伸网格）；
  2. 修复前后对比的行为边界：j>=8 全部精确（边界带内 4 点走单侧公式，
     由 BC 支配，不在本测试断言范围）；
  3. pad_coords 非周期轴是线性外推（鬼胞坐标不恒定）；
  4. compute_metrics_from_coords 算一个、取回一个（Step 8 二阶段 C）和改动以前的
     算法逐位相同（正交/非正交、边界带开关、FP64/FP32）。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

import jax.numpy as jnp  # noqa: E402

from opencfd_jax.src import mesh  # noqa: E402
from opencfd_jax.src.viscous import PhysParams, viscous_rhs  # noqa: E402

MESH = Path(__file__).resolve().parents[1] / "Grid" / "testcgnstest.cgns"

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402


def test_pad_coords_nonperiodic_extrapolates():
    arr = np.arange(1.0, 13.0).reshape(1, 12, 1)
    out = mesh.pad_coords(arr, periodic=(False, False, False))
    # 数组轴 1（periodic[1]）非周期：真·等差延拓 [-3,-2,-1,0 | 1..12 | 13..16]
    np.testing.assert_allclose(out[0, :8, 0], [-3, -2, -1, 0, 1, 2, 3, 4])
    np.testing.assert_allclose(out[0, -8:, 0], [9, 10, 11, 12, 13, 14, 15, 16])
    # 轴 1 周期（periodic[1]=True）：取对侧内区
    per = mesh.pad_coords(arr, periodic=(False, True, False))
    assert per[0, 0, 0] == pytest.approx(9.0)


@pytest.mark.skipif(not MESH.exists(), reason="testcgnstest.cgns missing")
def test_viscous_sin_goldstandard_interior_exact():
    """u=0.1·sin(y)（T=1 恒定）过粘性算子：内区精确等于 −μk²A·sin(ky)。"""
    state = support.single_state(support.external_flow_args(MESH))
    grid, metrics, y = state.desc.grid, state.desc.metrics, state.desc.coords["Ayy"]
    params = PhysParams(gamma=1.4, Ama=2.0, Re=1000.0, Ref_T=288.15, Pr=0.72)
    Cv = 1.0 / (1.4 * 0.4 * 4.0)
    A, k = 0.1, 1.0
    u = A * np.sin(k * y)
    pad = lambda a: np.pad(a, 4, mode="edge")
    E = Cv + 0.5 * u ** 2
    cons = jnp.asarray(np.stack([pad(np.ones_like(y)), pad(u),
                                 pad(0 * u), pad(0 * u), pad(E)]))
    du = np.asarray(viscous_rhs(cons, grid, params,
                                ("periodic", "outflow", "periodic"),
                                axes=(1,), dx=(1.0, 1.0, 1.0), order=8,
                                metrics=metrics, dif_axis_map=(0, 1, 2)))
    exact = -(1.0 / 1000.0) * k ** 2 * u
    got = du[1][tuple(grid.inner()[1:])]
    # 内区深处（距每侧边界 >7 点，避开单侧公式带）
    sl = (slice(None), slice(8, -8), slice(8, -8))
    r = got[sl] / exact[sl]
    np.testing.assert_allclose(r, np.ones_like(r), rtol=2e-3, atol=0)
    # 修复的行为边界：j>=8 起也应精确（近壁带外第一点）
    kc, ic = y.shape[0] // 2, y.shape[2] // 2
    assert got[kc, 8, ic - 4] == pytest.approx(exact[kc, 8, ic], rel=2e-3)


# ---- Step 8 二阶段 C：算一个、取回一个，和改动以前的算法逐位相同 ----

def _old_style_metrics(coords, dxs, order=6, jac_bound=(1, 1, 1), side_flags=None):
    """改动以前（Step 8 二阶段 C 以前）的算法原样，作逐位的参照。

    九个导数先都算出来，十个度量先都算出来，最后一起补鬼胞、一起取回主机。
    ``compute_metrics_from_coords`` 改成算一个、取回一个、放掉一个以后，运算和顺序
    没动，两边应当逐位相同。
    """
    from opencfd_jax.src.viscous import cd_along_axis
    shape = np.broadcast_shapes(*(np.shape(v) for v in coords.values()))
    Axx, Ayy, Azz = (jnp.broadcast_to(jnp.asarray(coords[k]), shape)
                     for k in ("Axx", "Ayy", "Azz"))
    combos = ((2, 0, 0), (1, 1, 1), (0, 2, 2))

    def deriv(f, axis, hidx, jbidx):
        if side_flags is not None:
            bound = (int(side_flags[jbidx][0]), int(side_flags[jbidx][1]))
        else:
            b = int(jac_bound[jbidx]) if jac_bound else 0
            bound = (b, b)
        return cd_along_axis(f, axis, dxs[hidx], order, bound=bound)

    xi, xj, xk = (deriv(Axx, *c) for c in combos)
    yi, yj, yk = (deriv(Ayy, *c) for c in combos)
    zi, zj, zk = (deriv(Azz, *c) for c in combos)
    J = (xi * yj * zk + yi * zj * xk + zi * xj * yk
         - zi * yj * xk - yi * xj * zk - xi * zj * yk)
    metrics = {
        "Ajac": 1.0 / J,
        "Akx": yj * zk - zj * yk,
        "Aky": zj * xk - xj * zk,
        "Akz": xj * yk - yj * xk,
        "Aix": yk * zi - zk * yi,
        "Aiy": zk * xi - xk * zi,
        "Aiz": xk * yi - yk * xi,
        "Asx": yi * zj - zi * yj,
        "Asy": zi * xj - xi * zj,
        "Asz": xi * yj - yi * xj,
    }
    return {key: np.array(mesh._edge_ghosts(value)) for key, value in metrics.items()}


def test_compute_metrics_matches_the_old_evaluation_bitwise():
    """算一个、取回一个、放掉一个（Step 8 二阶段 C）和改动以前逐位相同：正交和非正交
    坐标、边界带开和关（jac_bound 与 side_flags 两种给法），FP64 和 FP32 各一遍。"""
    nk, nj, ni = 9, 10, 11                    # 内区；坐标场带 LAP=4 鬼胞，和 pad_coords 出的一样
    k = np.arange(nk + 8, dtype=np.float64).reshape(-1, 1, 1)   # 数组轴序 (k, j, i)
    j = np.arange(nj + 8, dtype=np.float64).reshape(1, -1, 1)
    i = np.arange(ni + 8, dtype=np.float64).reshape(1, 1, -1)

    def coords(kind, dtype):
        if kind == "orthogonal":            # 各坐标只沿一根轴变（直角网格）
            return {"Axx": (1.0 + 0.1 * i + 0.0 * j + 0.0 * k).astype(dtype),
                    "Ayy": (1.0 + 0.2 * j + 0.0 * k).astype(dtype),
                    "Azz": (1.0 + 0.3 * k).astype(dtype)}
        # 非正交：三个坐标各自在三个方向上都变（相位移开，九个导数全不为零）
        phases = ((0.7, 0.9, 1.1), (1.3, 0.5, 0.8), (0.4, 1.7, 0.6))
        return {name: (1.0 + 0.07 * (np.sin(a * k) * np.cos(b * j) * np.sin(c * i)
                                     + 0.5 * np.cos(b * i) * np.sin(c * k))).astype(dtype)
                for name, (a, b, c) in zip(("Axx", "Ayy", "Azz"), phases)}

    cases = (
        ("orthogonal, jac_bound=(1,1,1)", "orthogonal", {"jac_bound": (1, 1, 1)}),
        ("orthogonal, jac_bound=(0,0,0)", "orthogonal", {"jac_bound": (0, 0, 0)}),
        ("nonorthogonal, jac_bound=(1,1,1)", "sheared", {"jac_bound": (1, 1, 1)}),
        ("nonorthogonal, side_flags mixed", "sheared",
         {"side_flags": ((1, 0), (0, 1), (1, 1))}),
        ("nonorthogonal, side_flags all 0", "sheared",
         {"side_flags": ((0, 0), (0, 0), (0, 0))}),
    )
    for label, kind, kwargs in cases:
        for mode, dtype in (("FP64", np.float64), ("FP32", np.float32)):
            fields = coords(kind, dtype)
            try:
                if mode == "FP32":
                    config.disable_x64()          # 正式的 FP32 运行在全局关掉 x64 的态下算
                want = _old_style_metrics(fields, (1.0, 1.0, 1.0), **kwargs)
                got = mesh.compute_metrics_from_coords(fields, (1.0, 1.0, 1.0), **kwargs)
            finally:
                config.enable_x64()
            for key in want:
                support.same_bits(got[key], want[key], f"{label}, {mode}: {key}")
