"""壁面射流的边界函数（``src/utils/wall_jets.py``，V1.0 计划 Step 2）。

锁四件事：
  1. 压力入口的状态由总压比、总温比、马赫数和方向按等熵关系算出来；
  2. 两个函数把区域里的壁面点和它外面的四层鬼胞写成公式给的状态，别处一个不动；
  3. ``jets(...)`` 合成的边界函数里，几个射流各写各的区域；
  4. 同一个函数交给整块和沿 x 切开的两块（x2），每一步的末态在全域、接口邻域、物理边界带里都在阈值内。
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

import jax.numpy as jnp  # noqa: E402

from opencfd_jax.src import io, multiblock  # noqa: E402
from opencfd_jax.src.boundary import LAP  # noqa: E402
from opencfd_jax.src.utils import wall_jets  # noqa: E402
from opencfd_jax.src.viscous import PhysParams  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import oj  # noqa: E402
import step6_support as support  # noqa: E402
import step7_support as step7  # noqa: E402

HOLE = (3.5, 1.5, 0.8)                        # 圆孔：圆心 x、z，直径；离 x2 的切口（x ≈ 5.05）远
PRESSURE = {"p0_ratio": 1.05, "mach": 0.3, "direction": (0.0, 1.0, 0.0)}
SINE = {"a": 0.05, "xb": 6.0, "xe": 7.0, "zb": 1.0, "ze": 2.0, "kx": math.pi, "kz": math.pi}
FORMS = {
    "pressure": lambda case: wall_jets.pressure_jet(case, wall_jets.circle(*HOLE), **PRESSURE),
    "sine": lambda case: wall_jets.sine_jet(case, **SINE),
}
DT, STEPS = 1e-4, 2
needs_mesh = pytest.mark.skipif(not support.SOURCE.exists(), reason="reference mesh missing")


def _config(out, mesh, restart=None, viscous=False, scale=None):
    """external_flow 的一份配置（字典）：常数剖面、WENO7，走 ``STEPS`` 步。参考尺度：多块由
    ``scale`` 给，单块按自己的尺寸算。"""
    time = {"dt": DT, "end_time": STEPS * DT}
    if restart is not None:
        time["restart"] = str(restart)
    return {"case": {"name": "external_flow"},
            "mesh": {"format": "cgns", "file": str(mesh)},
            "boundary": {"aoa": 0.0, "aoss": 0.0, "wall_temperature": 1.0,
                         "inflow_profile": str(support.CONST_PROFILE)},
            "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
            "numerics": {"scheme": "WENO7", "viscous": viscous, "vis_order": "CD8",
                         "precision_plan": "fp64",     # 多块和整块按 support.compare 的 FP64 阈值比
                         **({"flux_scale": list(scale)} if scale
                            else {"flux_scale": list(support.scale_of(mesh))})},
            "time": time,
            "output": {"dir": str(out), "kstep_show": STEPS, "kstep_save": STEPS}}


def _region(form, x, z):
    """一种射流在壁面上的区域 (nk, ni) 的布尔掩码。"""
    if form == "pressure":
        return wall_jets.circle(*HOLE)(x, z)
    return wall_jets.rectangle(SINE["xb"], SINE["xe"], SINE["zb"], SINE["ze"])(x, z)


def _expected(form, x, z, **overrides):
    """公式给的守恒量 (5, nk, ni)：压力入口是常数状态，速度入口是正弦分布的法向速度。"""
    if form == "pressure":
        rho, u, v, w, temp = wall_jets.total_state(PhysParams(gamma=1.4, Ama=0.1), **{**PRESSURE, **overrides})
        state = np.array([rho, u, v, w, temp])[:, None, None] * np.ones((5,) + x.shape)
    else:
        kw = {**SINE, **overrides}
        v = (kw["a"] * np.sin(kw["kx"] * (x - kw["xb"]) / (kw["xe"] - kw["xb"]))
             * np.sin(kw["kz"] * (z - kw["zb"]) / (kw["ze"] - kw["zb"])))
        state = np.stack([np.ones_like(x), np.zeros_like(x), v, np.zeros_like(x), np.ones_like(x)])
    rho, u, v, w, temp = state
    cv = PhysParams(gamma=1.4, Ama=0.1).Cv
    return np.stack([rho, rho * u, rho * v, rho * w,
                     rho * (cv * temp + 0.5 * (u * u + v * v + w * w))])


def _zeros(case):
    """全是 7 的守恒量（带鬼胞）、壁面那层边界点的 x、z。"""
    info = case.info
    q = jnp.full((5, info.nk + 2 * LAP, info.nj + 2 * LAP, info.ni + 2 * LAP), 7.0)
    x, z = (np.asarray(info.coords[name])[:, 0, :] for name in "xz")
    return q, x, z


def _check_written(after, regions, wanted):
    """``regions`` 里每个区域的壁面点和四层鬼胞是 ``wanted`` 里对应的守恒量，别处一个位都不动。"""
    touched = np.zeros(after.shape[1:], dtype=bool)
    wall = after[(slice(None), slice(LAP, LAP + after.shape[1] - 2 * LAP), slice(0, LAP + 1),
                  slice(LAP, LAP + after.shape[3] - 2 * LAP))]          # (5, nk, 5, ni)
    for on, want in zip(regions, wanted):
        touched[LAP:LAP + on.shape[0], :LAP + 1, LAP:LAP + on.shape[1]] |= on[:, None, :]
        for layer in range(LAP + 1):
            np.testing.assert_allclose(wall[:, :, layer, :][:, on], want[:, on], rtol=1e-14, atol=1e-13)
    np.testing.assert_array_equal(after[:, ~touched], 7.0)


def test_total_state_follows_the_isentropic_relations():
    """总压比 0.3、总温比 1.2、马赫数 1、方向竖直：静温、静压、速度和等熵关系对得上，方向只取单位矢量。
    马赫数换成 0.6 再核一次速度：马赫数不是 1 才看得出速度里漏没漏乘它。"""
    gamma, mach = 1.4, 2.0
    params = PhysParams(gamma=gamma, Ama=mach)
    rho, u, v, w, temp = wall_jets.total_state(params, p0_ratio=0.3, mach=1.0,
                                               direction=(0.0, 2.0, 0.0), t0_ratio=1.2)
    heat_inf, heat = 1.0 + 0.2 * mach * mach, 1.2                 # 来流和射流的 T0/T
    p_inf = 1.0 / (gamma * mach * mach)                           # ρ∞ = T∞ = 1 时的来流静压
    assert temp == pytest.approx(1.2 * heat_inf / heat)
    assert rho * temp / (gamma * mach * mach) == pytest.approx(0.3 * p_inf * heat_inf ** 3.5 / heat ** 3.5)
    assert math.sqrt(u * u + v * v + w * w) == pytest.approx(math.sqrt(temp) / mach)    # 马赫数 1
    assert u == 0.0 and w == 0.0 and v > 0.0
    rho, u, v, w, temp = wall_jets.total_state(params, p0_ratio=0.3, mach=0.6,
                                               direction=(0.0, 2.0, 0.0), t0_ratio=1.2)
    assert temp == pytest.approx(1.2 * heat_inf / (1.0 + 0.2 * 0.36))
    assert v == pytest.approx(0.6 * math.sqrt(temp) / mach) and u == 0.0 and w == 0.0
    # 总温比的缺省是 1
    assert wall_jets.total_state(params, 0.3, 0.6, (0.0, 1.0, 0.0))[4] == pytest.approx(heat_inf / (1.0 + 0.2 * 0.36))


def test_bad_arguments_are_refused():
    """方向是零矢量、方向数组不是三个数、总压比不是正数、圆孔直径不是正数、速度射流的温度不是正数、
    矩形区的两头写反：构造时报 ValueError，说清是哪个参数。"""
    params = PhysParams(gamma=1.4, Ama=0.1)
    good = {"p0_ratio": 1.0, "mach": 1.0, "direction": (0.0, 1.0, 0.0)}
    for bad in ({"direction": (0.0, 0.0, 0.0)}, {"direction": (1.0, 0.0)}, {"direction": ((1.0, 0.0, 0.0),)},
                {"direction": (float("nan"), 0.0, 1.0)}, {"p0_ratio": 0.0}, {"mach": -1.0}, {"t0_ratio": 0.0}):
        with pytest.raises(ValueError):
            wall_jets.total_state(params, **{**good, **bad})
    for diameter in (0.0, -0.8):
        with pytest.raises(ValueError, match="diameter"):
            wall_jets.circle(3.5, 1.5, diameter)
    for a, xb, xe, zb, ze, temperature in ((0.1, 2.0, 1.0, 0.0, 1.0, 1.0), (0.1, 1.0, 2.0, 1.0, 0.0, 1.0),
                                           (0.1, 1.0, 2.0, 0.0, 1.0, 0.0), (0.1, 1.0, 2.0, 0.0, 1.0, -1.0)):
        with pytest.raises(ValueError):
            wall_jets.sine_jet(SimpleNamespace(args=None), a, xb, xe, zb, ze, math.pi, math.pi, temperature)


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    return oj.load(_config(tmp_path_factory.mktemp("wall-jet"), support.SOURCE))


@needs_mesh
@pytest.mark.parametrize("form", sorted(FORMS))
def test_the_region_gets_the_formula_and_nothing_else_moves(case, form):
    """区域里的壁面点和四层鬼胞是公式给的状态，别处一个位都不动；没有壁面的块原样交回。"""
    q, x, z = _zeros(case)
    on = _region(form, x, z)
    assert on.any() and not on.all()
    after = np.asarray(FORMS[form](case)(q, case.info))
    _check_written(after, [on], [_expected(form, x, z)])
    assert FORMS[form](case)(q, SimpleNamespace(faces={"j-": "interface"})) is q


@needs_mesh
def test_a_region_that_is_not_an_array_is_named(case):
    """区域函数返回单个 True（不是数组）：第一次调用就报 ValueError，说清要的是和 x 同形状的布尔数组。"""
    q, _, _ = _zeros(case)
    with pytest.raises(ValueError, match="boolean array with the shape of x"):
        wall_jets.pressure_jet(case, lambda x, z: True, 1.0, 0.3, (0.0, 1.0, 0.0))(q, case.info)


@needs_mesh
def test_several_jets_in_one_function_each_write_their_own_region(case):
    """jets(...) 合成的边界函数：两个圆孔各是自己的总压比和方向，加一块速度入口的矩形；三处之外一个位都不动。"""
    q, x, z = _zeros(case)
    holes = [(wall_jets.circle(2.0, 1.0, 0.8), {"p0_ratio": 1.05, "mach": 0.3, "direction": (0.0, 1.0, 0.0)}),
             (wall_jets.circle(4.5, 2.2, 0.8), {"p0_ratio": 0.9, "mach": 0.5, "direction": (0.6, 0.8, 0.0)})]
    rectangle = (6.0, 7.0, 0.5, 1.5)
    sine = {"a": 0.1, "xb": 6.0, "xe": 7.0, "zb": 0.5, "ze": 1.5, "kx": 2.0 * math.pi, "kz": math.pi}
    function = wall_jets.jets(*(wall_jets.pressure_jet(case, region, **kw) for region, kw in holes),
                              wall_jets.sine_jet(case, **sine))
    regions = [region(x, z) for region, _ in holes] + [wall_jets.rectangle(*rectangle)(x, z)]
    for i, first in enumerate(regions):
        assert first.any() and not any((first & other).any() for other in regions[i + 1:])
    after = np.asarray(function(q, case.info))
    _check_written(after, regions, [_expected("pressure", x, z, **kw) for _, kw in holes]
                   + [_expected("sine", x, z, **sine)])


def _start(tmp_path):
    """第 0 步的两份检查点（整块、x2 两块），出自同一份光滑扰动场。"""
    state = support.reference()
    params, grid = state.case["params"], state.desc.grid
    built, note = support.blocks("x2"), support.sidecar("x2")
    field = support.acceptance_state(state.desc.coords, params)     # 内区的守恒量
    assert field[0].min() < 0.95 and field[0].max() > 1.05           # 确实是扰动的
    cons = np.zeros(grid.shape)
    cons[grid.inner()] = field
    pieces = support.split_field(built, note, field)
    single, multi = tmp_path / "start-single.npz", tmp_path / "start-multi.npz"
    support.single_checkpoint(single, state.args, state, cons, 0, 0.0, DT)
    io.save_checkpoint(
        str(multi), {f"b{index}": io.primitive_field(pieces[block.name], block.grid, params)
                     for index, block in enumerate(built.blocks)},
        meta=io.checkpoint_meta(state.args, params, 0.0, 0, DT, False,
                                {"format": "cgns", "file": str(support.mesh_path("x2"))},
                                identity=io.mesh_identity(support.topology("x2").zones)),
        blocks=multiblock._block_list(built.blocks, note))
    return SimpleNamespace(single=single, multi=multi, built=built, note=note)


@needs_mesh
@pytest.mark.parametrize("viscous", [False, True], ids=["无粘", "黏性 CD8"])
@pytest.mark.parametrize("form", sorted(FORMS) + ["both"])
def test_multiblock_matches_the_whole_block(tmp_path, form, viscous):
    """同一个边界函数交给整块和切开的两块（配置写成字典、走库），从同一张第 0 步的检查点各走两步：
    每一步的末态拼回整块，全域、接口邻域、物理边界带里都在阈值内。"""
    start = _start(tmp_path)

    def boundary_of(case):
        made = [make(case) for name, make in FORMS.items() if form in (name, "both")]
        return made[0] if len(made) == 1 else wall_jets.jets(*made)

    whole_case = oj.load(_config(tmp_path / "single", support.SOURCE, start.single, viscous))
    multi_case = oj.load(_config(tmp_path / "multi", support.mesh_path("x2"), start.multi, viscous,
                                 support.FLUX_SCALE))
    whole = list(oj.steps(whole_case, boundary=boundary_of(whole_case)))
    pieces = list(oj.steps(multi_case, boundary=boundary_of(multi_case)))
    assert [step for step, _, _ in whole] == [step for step, _, _ in pieces] == list(range(1, STEPS + 1))
    masks = [("全域", None), ("接口邻域", step7.near_interfaces(start.built, start.note, layers=LAP)),
             ("物理边界带", step7.physical_band(start.built, start.note))]
    for (step, _, single), (_, _, blocks) in zip(whole, pieces):
        assert list(single) == ["iblk0"] and list(blocks) == ["iblk0", "iblk1"]     # 按块的顺序
        field = single["iblk0"]
        assert np.all(np.isfinite(field))
        back = support.reassemble(start.note, support.by_zone(start.note, blocks))
        for name, mask in masks:
            support.compare(field, back, f"{form} {'黏性' if viscous else '无粘'} 第 {step} 步的末态 {name}",
                            mask=mask)
