"""出口状态鬼层开关（boundary.outlet_ghost: keep | copy）的行为测试。

背景：plate-CGNS 的出口状态鬼层缺省"保持原值"（原码口径，初始为零），
超声速层流对照中出口附近偏差很大。为判别它是不是出口零鬼层造成的，
加了可切换的零梯度延拓（copy）。开关只允许改出口的**状态**鬼层：
黏性通量 Ev 的出口鬼层、出口边界带、出口点的演化方式都必须不变；
缺省行为必须逐位不变（它是 Step 4.9 与原码逐位对齐的基础）。

锁四件事：
  1. 缺省 keep：出口鬼层原值保留；
  2. copy：每次 prepare 之后，出口四层鬼层等于边界点那一层，且幂等；
  3. copy 下 Ev 的出口鬼层仍清零；除出口鬼层外，状态与缺省逐位相同；
  4. 非法取值、非 plate 算例给出该字段时在运行前报错；CLI 可覆盖 JSON。
"""

import json
from pathlib import Path

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

import jax.numpy as jnp  # noqa: E402

from opencfd_jax.src import boundary, init, main, runtime_config  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CFG = REPO / "experiment" / "cases" / "plate_cgns_step49.json"
MESH = REPO / "Grid" / "testcgnstest.cgns"
pytestmark = pytest.mark.skipif(not MESH.exists(), reason="testcgnstest.cgns missing")


def _resolve(cfg, extra_cli=()):
    return runtime_config.resolve_args(
        dict(extra_cli), cfg, main.build_parser().parse_args([]))


def _load_text(text):
    """把配置文本放回原配置目录解析，保证网格的相对路径不变。"""
    tmp = CFG.with_name("_tmp_outlet_ghost_test.json")
    try:
        tmp.write_text(text, encoding="utf-8")
        return runtime_config.load_config(str(tmp))
    finally:
        tmp.unlink(missing_ok=True)


def _state(outlet_ghost=None, extra_cli=()):
    cfg = runtime_config.load_config(str(CFG))
    if outlet_ghost is not None:
        cfg.values["boundary_outlet_ghost"] = outlet_ghost
        cfg.sources["boundary_outlet_ghost"] = "test"
    return init.prepare(_resolve(cfg, extra_cli))


def _col(q):
    """取出口附近一条流向列（k、j 都在内区中部），便于逐层比较。"""
    return q[:, 10, 10, :]


def _ghost(q, grid, layer, value):
    """写出口侧第 layer 层鬼层（1..4）；最后一个内点的下标是 4+ni-1。"""
    return q.at[:, 10, 10, 4 + grid.ni - 1 + layer].set(value)


def _layer(col, grid, layer):
    """读出口侧第 layer 层（0 为最后一个内点，1..4 为鬼层）。"""
    return col[:, 4 + grid.ni - 1 + layer]


def test_default_keeps_outlet_ghosts():
    state = _state()
    grid = state.case["grid"]
    outlet = state.execution.faces[1]
    assert outlet.kind == "outflow" and "halo" not in outlet.params
    q = jnp.asarray(state.case["cons0"])
    for layer in range(1, 5):
        q = _ghost(q, grid, layer, 7.0 + layer)
    out = _col(np.asarray(state.execution.prepare(q)))
    for layer in range(1, 5):
        np.testing.assert_array_equal(
            _layer(out, grid, layer), np.full(5, 7.0 + layer),
            err_msg="缺省应保留出口鬼层原值")


def test_copy_mirrors_boundary_point_each_prepare():
    state = _state("copy")
    grid = state.case["grid"]
    assert state.execution.faces[1].params["halo"] == "copy"
    q = jnp.asarray(state.case["cons0"])
    for layer in range(1, 5):
        q = _ghost(q, grid, layer, 7.0 + layer)       # 故意放错值
    out = _col(np.asarray(state.execution.prepare(q)))
    last = _layer(out, grid, 0)
    assert not np.any(last == 7.0 + 1), "边界点本身不应被鬼层的错值污染"
    for layer in range(1, 5):
        np.testing.assert_array_equal(_layer(out, grid, layer), last)
    full = np.asarray(state.execution.prepare(jnp.asarray(state.case["cons0"])))
    again = np.asarray(state.execution.prepare(jnp.asarray(full)))
    np.testing.assert_array_equal(again, full)       # 连续两次 prepare 幂等


def test_copy_changes_only_outlet_state_ghosts():
    keep, copy = _state(), _state("copy")
    grid = keep.case["grid"]
    q = jnp.asarray(keep.case["cons0"]).at[:, 10, 10, 4 + grid.ni + 1].set(7.0)
    a = np.asarray(keep.execution.prepare(q))
    b = np.asarray(copy.execution.prepare(q))
    changed = (a != b).any(axis=0)              # (nk, nj, ni) 含鬼胞
    assert changed[:, :, 4 + grid.ni:].any(), "copy 应改变出口鬼层"
    assert not changed[:, :, :4 + grid.ni].any(), "内区与其它面的鬼层不得改变"
    # Ev 鬼层：两种设置下出口都清零（与原版参考口径一致）
    for st in (keep, copy):
        ev = np.asarray(boundary.fill_ev_faces(
            jnp.full(grid.shape, 7.0), st.execution.faces, grid))
        assert np.all(ev[..., 4 + grid.ni:] == 0.0)
        assert np.all(ev[:, 10, 10, 4 + grid.ni - 1] == 7.0)   # 末个内点不被触碰
    assert keep.execution.band == copy.execution.band   # 出口边界带不变


def test_invalid_value_and_scope_are_rejected():
    original = CFG.read_text(encoding="utf-8")
    marker = '"wall_temperature": 1.0'
    assert original.count(marker) == 1
    bad = original.replace(marker, marker + ', "outlet_ghost": "zero"')
    with pytest.raises(runtime_config.ConfigError, match="boundary.outlet_ghost"):
        _load_text(bad)
    other = json.dumps({"case": {"name": "tg"},
                        "boundary": {"outlet_ghost": "copy"}})
    with pytest.raises(runtime_config.ConfigError, match="boundary.outlet_ghost"):
        _resolve(_load_text(other))


def test_cli_overrides_json():
    state = _state("keep", extra_cli={"boundary_outlet_ghost": "copy"})
    assert state.execution.faces[1].params["halo"] == "copy"
    state = _state("copy", extra_cli={"boundary_outlet_ghost": "keep"})
    assert "halo" not in state.execution.faces[1].params


def test_pure_cli_scope_is_rejected():
    """纯 CLI 给 sod 算例 --outlet-ghost 必须报错（此前只校验 JSON 路径）。"""
    defaults = main.build_parser().parse_args([])
    explicit_parser = main.build_parser(explicit_only=True)
    _, explicit = main.resolve_cli(
        vars(explicit_parser.parse_args(["--case", "sod", "--outlet-ghost", "copy"])))
    with pytest.raises(runtime_config.ConfigError, match="outlet_ghost"):
        runtime_config.resolve_args(explicit, None, defaults)


def test_builtin_plate_with_outlet_ghost_is_rejected():
    """该开关只有 CGNS 装配分支消费：内置网格的 plate 显式给出必须报错。

    纯 CLI、JSON、JSON+CLI 合并三个入口都要拦住（Astra 第十一轮：此前
    `--case plate --outlet-ghost copy` 解析成 plate/builtin/copy 并跑完一步）。
    """
    defaults = main.build_parser().parse_args([])
    explicit_parser = main.build_parser(explicit_only=True)
    with pytest.raises(runtime_config.ConfigError, match="outlet_ghost"):
        _, explicit = main.resolve_cli(
            vars(explicit_parser.parse_args(["--case", "plate", "--outlet-ghost", "copy"])))
        runtime_config.resolve_args(explicit, None, defaults)
    builtin = {"case": {"name": "plate"}}
    for cfg_json in (dict(builtin, boundary={"outlet_ghost": "copy"}),
                     dict(builtin, mesh={"format": "builtin"},
                          boundary={"outlet_ghost": "keep"})):
        with pytest.raises(runtime_config.ConfigError, match="outlet_ghost"):
            _resolve(_load_text(json.dumps(cfg_json)))
    with pytest.raises(runtime_config.ConfigError, match="outlet_ghost"):
        _resolve(_load_text(json.dumps(builtin)), {"boundary_outlet_ghost": "copy"})
    # 对照：不显式给出时内置 plate 照常解析
    args = _resolve(_load_text(json.dumps(builtin)))
    assert args.mesh_format == "builtin" and args.case == "plate"
# ---- 多块（MO1，计划 2026-11-28-001）----

import argparse  # noqa: E402
import sys  # noqa: E402

import step6_support as support  # noqa: E402
from opencfd_jax.src import multiblock  # noqa: E402
from opencfd_jax.src.boundary import LAP  # noqa: E402

for _p in (str(REPO), str(REPO / "experiment")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DT = 1e-4


def _multi_state(preset, outlet_ghost, viscous, vis_order):
    """装配多块网格并编好求解函数，返回 (built, kernels, 各块的初始场)。"""
    args = support.run_args(preset, boundary_outlet_ghost=outlet_ghost,
                            viscous=viscous, vis_order=vis_order)
    built = multiblock.build_blocks(
        support.topology(preset), args, support.sidecar(preset)["global_vertices"])
    kernels = multiblock.compile_blocks(
        built, support.FLUX_SCALE,
        multiblock.CD_ORDER[vis_order] if viscous else None)
    return built, kernels, {block.name: block.cons0 for block in built.blocks}


def _single_state(outlet_ghost, viscous, vis_order):
    """等价整块（源网格）的单块状态。"""
    from opencfd_jax.src import init

    base = support.external_flow_args(support.SOURCE)
    return init.prepare(argparse.Namespace(
        **{**vars(base), "boundary_outlet_ghost": outlet_ghost,
           "viscous": viscous, "vis_order": vis_order}))


@pytest.mark.parametrize("outlet_ghost, viscous, order",
                         [("copy", False, "CD8"), ("keep", False, "CD8"),
                          ("copy", True, "CD8"), ("keep", True, "CD8")],
                         ids=["copy无粘", "keep无粘", "copy粘性", "keep粘性"])
def test_multiblock_copy_fills_each_segment_and_keeps_interface_slots(outlet_ghost, viscous, order):
    """t3：出口是 blk-rlo、blk-rhi 的整个 i+ 面，两块各有的一面是 j 向切口。copy 和 keep
    各走一步，每个阶段（共四份准备好的状态）逐样查：

    - copy：两段出口面内的四层鬼层（切向的 j 在内区，k 整维）等于各自的边界点——延拓。
      keep：同样的四层保持原值（rk 组合把鬼层原样带过、prepare 不动出口鬼层、交换不写
      出口槽，所以一直等于初始场的零）。
    - j 向切口的接收槽等于供体块对应的内点：交换照常，和出口延拓互不覆盖。
    - 交棱（出口鬼层 × 切口的鬼层）是延拓写的，不是交换写的：延拓在准备里、交换在准备
      以后，所以这里取到的是准备时切口鬼层的旧值——右端项不写鬼胞，各阶段都是零。交换
      随后只写接口槽（切向在内区），不碰这片；内区的差分不读这片，由和整块的对照守着。
    - 粘性打开时，三个 RK 阶段各自交换以后的 Ev，出口的四层鬼层仍是零：出口开关只动
      状态的鬼层。

    Ev 的出口鬼层清零本身由单块的同一份实现守着，这里查的是多块的交换以后没有被带坏。"""
    names = ("blk-rlo", "blk-rhi")
    built, kernels, cons = _multi_state("t3", outlet_ghost, viscous, order)
    trace = multiblock.solve_step(kernels, cons, DT, audit=True)
    assert len(trace.prepared) == 4
    for prepared in trace.prepared:
        for name in names:
            grid = built[name].grid
            n, nj, nk = grid.ni, grid.nj, grid.nk
            q = np.asarray(prepared[name])
            ghosts = q[:, :, :, LAP + n:]
            face = slice(LAP, LAP + nj)              # 面内：j 在内区，k 整维
            if outlet_ghost == "copy":
                point = q[:, :, :, LAP + n - 1:LAP + n]
                np.testing.assert_array_equal(
                    ghosts[:, :, face, :],
                    np.broadcast_to(point[:, :, face, :], ghosts[:, :, face, :].shape))
            else:                                    # keep：保持原值（初始是零）
                np.testing.assert_array_equal(ghosts[:, :, face, :], 0.0)
            cut = slice(LAP + nj, LAP + nj + LAP) if name == "blk-rlo" else slice(0, LAP)
            np.testing.assert_array_equal(ghosts[:, LAP:LAP + nk, cut, :], 0.0)
        for table in built.tables:                   # 接收槽 = 供体块对应的内点
            it = table.interface
            np.testing.assert_array_equal(
                np.asarray(prepared[it.zone])[(slice(None),) + tuple(table.slots)],
                np.asarray(prepared[it.donor_zone])[(slice(None),) + tuple(table.sources)])
    if viscous:
        assert len(trace.flux) == 3                  # Ev 只在三个 RK 阶段算
        for fluxes in trace.flux:
            for name in names:
                ev = np.asarray(fluxes[name])
                n = built[name].grid.ni
                np.testing.assert_array_equal(ev[:, :, :, LAP + n:], 0.0)


@pytest.mark.parametrize("viscous, vis_order",
                         [(False, "CD8"), (True, "CD6"), (True, "CD8")],
                         ids=["无粘", "CD6", "CD8"])
def test_multiblock_outlet_copy_matches_the_single_block(tmp_path, viscous, vis_order):
    """多块出口 copy（和 keep）各走两步，每一步的末态和等价整块（同参数的 copy）
    在阈值内一致（第六步验收的阈值），四层分别查：全域、接口邻域、物理边界带、其余。"""
    import step7_support as step7

    for outlet_ghost in ("copy", "keep"):
        built, kernels, cons = _multi_state("x2", outlet_ghost, viscous, vis_order)
        state = _single_state(outlet_ghost, viscous, vis_order)
        grid = state.desc.grid
        inner = grid.inner()
        multi = {block.name: block.cons0 for block in built.blocks}
        note = support.sidecar("x2")
        near = step7.near_interfaces(built, note, layers=LAP)
        band = step7.physical_band(built, note)
        layers = (("全域", None), ("接口邻域", near), ("物理边界带", band), ("其余", ~(near | band)))
        for step in (1, 2):
            multi = multiblock.solve_step(kernels, multi, DT).final
            single = support.formal_step(state, state.cons0 if step == 1 else single, DT)
            inner_multi = support.interiors(built, multi)
            whole = support.reassemble(
                support.sidecar("x2"), inner_multi)
            for name, mask in layers:
                support.compare(np.asarray(single)[inner], whole,
                                f"{vis_order} outlet_ghost={outlet_ghost} 第 {step} 步 {name}",
                                mask=mask)



def _t3_with_boundary(tmp_path, order=None):
    """t3 装配并挂上库的边界函数：k- 周期面边界点层的密度守恒量改成 2——这层整条
    (j, i) 都在窗口里，含和切口相交的共享顶点。``order`` 给出时按它枚举交换表。
    返回 (built, kernels, trace)。"""
    built, _, cons = _multi_state("t3", "keep", False, "CD8")
    built = multiblock.attach_boundaries(
        multiblock.BlockSet(blocks=built.blocks, tables=built.tables, gamma=built.gamma),
        support.topology("t3"),
        lambda q, info: q.at[(0, *info.edge("k-"))].set(2.0))
    kernels = multiblock.compile_blocks(built, support.FLUX_SCALE, None)
    trace = multiblock.solve_step(kernels, cons, DT, order=order)
    return built, kernels, trace


def test_shared_vertices_of_crossing_cuts_have_one_source():
    """三向切口相交的共享顶点（sol 第 4 轮复审必须改 2）：t3 的 (i=50, j=20) 是 i 向
    切口两段的分界点、也在 j 向切口（rlo 的 j+ ↔ rhi 的 j-）上，三块各存一份副本。
    回调把 k- 周期面边界点层（数组 k=4 的整条 (j, i)，含这个点）的密度守恒量改成 2：
    只有 blk-left 的窗口含它（rlo、rhi 的切口层被裁；left 的 j- 壁面层不含它——壁面在
    j=0），同步把它从 blk-left 传给另外两块。四个阶段的准备里三份副本逐位相同且都是
    2；换交换表的枚举顺序（6 张表完整逆序），结果一致。"""
    built, _, trace = _t3_with_boundary(None)
    copies = {"blk-left": (4, 24, 54), "blk-rlo": (4, 24, 4), "blk-rhi": (4, 4, 4)}
    for prepared in trace.prepared:                # 四个阶段（三个 RK 加整步末尾）
        for name, at in copies.items():
            values = np.asarray(prepared[name])[(0, *at)]
            np.testing.assert_array_equal(values, 2.0)
    reordered = _t3_with_boundary(None, order=[5, 4, 3, 2, 1, 0])[2]   # 6 张表完整逆序
    for name, at in copies.items():
        support.same_bits(np.asarray(reordered.final[name]), np.asarray(trace.final[name]))


def test_the_sync_source_has_the_write_right(tmp_path):
    """三审必须改 1：T 形的另一种朝向（t3v：下半沿 i=50 分两块、上块全宽）。顶点
    (i=60, j=20, k=0) 在 j 向切口上，两份副本：blk-lhi 的窗口起点 (50,0,0)，k- 周期面
    边界点层含它、j+ 接口不裁——有写权；blk-top 的窗口起点 (0,20,0) 更靠前，但 j-
    切口层被裁——没写权。同步的源要选有写权的 blk-lhi：回调把 k- 边界点层写成 2，
    四个阶段两份副本都应是 2。按窗口起点选源的话，blk-top 的快照（1）会盖掉
    blk-lhi 写的值，这条回归会挂。"""
    built, _, cons = _multi_state("t3v", "keep", False, "CD8")
    built = multiblock.attach_boundaries(
        multiblock.BlockSet(blocks=built.blocks, tables=built.tables, gamma=built.gamma),
        support.topology("t3v"),
        lambda q, info: q.at[(0, *info.edge("k-"))].set(2.0))
    kernels = multiblock.compile_blocks(built, support.FLUX_SCALE, None)
    trace = multiblock.solve_step(kernels, cons, DT)
    copies = {"blk-lhi": (4, 24, 14), "blk-top": (4, 4, 64)}
    for prepared in trace.prepared:
        for name, at in copies.items():
            np.testing.assert_array_equal(np.asarray(prepared[name])[(0, *at)], 2.0)
    # 同一条 j 向切口上、离开周期边界点层的内点 (i=60, j=20, k=10)：两份副本都在回调
    # 窗口外，谁也改不了，但同步照做——源按约定的窗口顺序是 blk-top（起点 (0,20,0)），
    # 不是文件顺序靠前的 blk-lhi（四审必须改）。
    top, low = ("blk-top", (14, 4, 64)), ("blk-lhi", (14, 24, 14))   # (块名, (k, j, i))
    arrows = [((src, tuple(int(v) for v in s)), (dst, tuple(int(v) for v in d)))
              for src, dst, s_idx, d_idx in built.sync_tables      # 挂了回调、交给推进的表
              for s, d in zip(s_idx.T, d_idx.T)]
    assert [(a, b) for a, b in arrows if {a, b} == {top, low}] == [(top, low)]
