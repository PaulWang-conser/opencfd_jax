"""jisen 的多块网格：读、装配、算，以及多块对整块（新计划 W4，Covers AE1、AE3）。

网格是 ``Grid/Multi/Multiblock.cgns``，不入库；不在时整个文件跳过。它旁边没有旁记，所以
先由拼整块的工具（``Grid/assemble_single.py``）在一个工作目录里拼出 300×50×50 的整块，
同时给多块网格配一份副本和旁记。

锁四件事：
  1. 读得了、装配得了；无粘和粘性各从自由来流起步跑一步，跑完，结果都是有限值，启动信息
     里有对流 CFL 数。
  2. 多块和整块从同一份光滑扰动场起步，各走两个整步：每一步的末态在四层里（全域、接口
     邻域、物理边界带、其余）都在第六步验收的阈值内。无粘、粘性 CD6、粘性 CD8 各验一遍。
     整块走单块路径，参考尺度由程序自己算；多块走多块路径，参考尺度手填同一组数。
  3. 拼回整块以前，先比切口两侧各有一份的共享点：两份在阈值内一致。和薄块（``blk-6-split-2``）
     相接的三道切口上两份不逐位相同，差在 1e-16 量级，是舍入：块形状不同，向量化的尾部不同。
  4. 边界函数两条（jisen 2026-11-29 定），都走库、配置写成字典：远场上一段按 x 坐标改成
     激波后的状态（入射激波的路），壁面上一段按全局 i 下标给法向速度（射流的路）。同一个
     函数交给整块和五块，每一步的末态在四层里一致。故意写错的两种（只在一块上生效、拿本块
     下标当全局下标）都被抓到。
"""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

import jax.numpy as jnp  # noqa: E402

from opencfd_jax.src import init, io, main, mesh_cgns, multiblock, runtime_config  # noqa: E402
from opencfd_jax.src.boundary import LAP  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import oj  # noqa: E402
import step6_support as support  # noqa: E402
import step7_support as step7  # noqa: E402
import test_step6_acceptance as acceptance  # noqa: E402
from Grid.assemble_single import write_assembled  # noqa: E402

JISEN = REPO / "Grid" / "Multi" / "Multiblock.cgns"
pytestmark = pytest.mark.skipif(not JISEN.exists(), reason="jisen's multi-block mesh is not present")
ZONES = [("blk-4", (76, 50, 50)), ("blk-5", (104, 50, 50)), ("blk-7", (32, 50, 50)),
         ("blk-6-split-1", (91, 43, 50)), ("blk-6-split-2", (91, 8, 50))]    # 文件里的顺序
SIZE = (300, 50, 50)                       # 等价整块的顶点数 (Ni, Nj, Nk)
SCALE = (2401.0, 14651.0, 14651.0)         # 它的参考尺度：其余两轴 (N-1) 的乘积
DT = 1e-5
STEPS = 2
RUNS = [(False, "CD8"), (True, "CD8"), (True, "CD6")]
RUN_NAMES = ["无粘", "粘性 CD8", "粘性 CD6"]


def _args(tmp_path, mesh, name, **changes):
    """external_flow 的一份配置解析成的参数：粘性关、走一步、每步存盘。``changes`` 按点路径改。

    精度策略显式钉 ``fp64``：多块和等价整块按 ``support.compare`` 的 FP64 阈值（1e-11 / 1e-13）比。"""
    cfg = {"case": {"name": "external_flow"},
           "mesh": {"format": "cgns", "file": str(mesh)},
           "boundary": {"aoa": 0.0, "aoss": 0.0, "wall_temperature": 1.0},
           "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
           "numerics": {"scheme": "WENO7", "viscous": False, "vis_order": "CD8",
                        "precision_plan": "fp64",
                        "flux_scale": list(SCALE)},        # Step 3.5 起单 zone 也要给；多块的是同一组数
           "time": {"dt": DT, "end_time": DT},
           "output": {"dir": str(tmp_path / name), "kstep_show": 1, "kstep_save": 1}}
    for dotted, value in changes.items():
        section, key = dotted.split(".")
        cfg[section][key] = value
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    parser = main.build_parser(explicit_only=True)
    _, explicit = main.resolve_cli(vars(parser.parse_args([])))
    args = runtime_config.resolve_args(explicit, runtime_config.load_config(str(path)),
                                       main.build_parser().parse_args([]))
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    return args


@pytest.fixture(scope="module")
def assembled(tmp_path_factory):
    """拼整块工具的输出：``copy`` 是配了旁记的多块副本，``single`` 是整块，``sidecar`` 是旁记。"""
    return write_assembled(JISEN, tmp_path_factory.mktemp("work"))


# ---- 1. 读、装配、从头跑一步 ----

def test_the_mesh_is_read_and_assembled(tmp_path, assembled, capsys):
    zones = mesh_cgns.read_cgns_zones(JISEN)
    assert [(zone.name, zone.vertex_size) for zone in zones] == ZONES
    topology = multiblock.build_topology(zones)
    assert len(topology.interfaces) == 6
    assert all(pair.kind == multiblock.CUT and pair.max_gap == 0.0 for pair in topology.interfaces)
    args = _args(tmp_path, assembled.copy, "none", **{"numerics.flux_scale": list(SCALE)})
    built = multiblock.build_blocks(multiblock.enter(args).topology, args, SIZE)
    assert [(block.name, (block.grid.ni, block.grid.nj, block.grid.nk)) for block in built.blocks] == ZONES
    assert "6 interface pair(s)" in capsys.readouterr().out


@pytest.mark.parametrize("viscous, order", RUNS[:2], ids=RUN_NAMES[:2])
def test_one_step_from_the_free_stream(tmp_path, assembled, capsys, viscous, order):
    args = _args(tmp_path, assembled.copy, "run", **{
        "numerics.viscous": viscous, "numerics.vis_order": order,
        "numerics.flux_scale": list(SCALE)})
    main.run(args)
    out = capsys.readouterr().out
    [line] = [line for line in out.splitlines() if line.startswith("cfl_convective:")]
    report = re.fullmatch(r"cfl_convective: i=(\S+) j=(\S+) k=(\S+) max=(\S+)", line)
    assert report and float(report[4]) == max(float(value) for value in report.groups()[:3])
    meta, listing, fields = io.load_checkpoint(
        str(tmp_path / "run" / io.checkpoint_name("Multiblock", 1)))
    assert meta["step"] == 1 and [entry["name"] for entry in listing["blocks"]] == [n for n, _ in ZONES]
    assert [list(field.shape[1:]) for field in fields] == [
        [nk, nj, ni] for _, (ni, nj, nk) in ZONES]
    assert all(np.all(np.isfinite(field)) for field in fields)


# ---- 2、3. 多块对整块 ----

def _start(tmp_path, single, multi, sidecar, viscous):
    """第 0 步的两份检查点，出自同一份光滑扰动场。

    两份都带按文件顺序的块清单和各块的数组。
    """
    state = support.single_state(single)
    grid, params = state.desc.grid, state.case["params"]
    assert (grid.ni, grid.nj, grid.nk) == SIZE
    extent = tuple(float(np.asarray(value).max()) for value in state.desc.coords.values())
    field = support.acceptance_state(state.desc.coords, params, extent)   # desc.coords 是内区的
    assert field[0].min() < 0.95 and field[0].max() > 1.05            # 确实是扰动的，不是均匀来流
    cons = np.zeros(grid.shape)
    cons[grid.inner()] = field
    single_file = tmp_path / "start-single.npz"
    support.single_checkpoint(single_file, single, state, cons, 0, 0.0, DT, viscous)
    topology = multiblock.enter(multi).topology
    built = multiblock.build_blocks(topology, multi, SIZE)
    note = json.loads(sidecar.read_text(encoding="utf-8"))
    pieces = support.split_field(built, note, field)
    multi_file = tmp_path / "start-multi.npz"
    io.save_checkpoint(
        str(multi_file),
        {f"b{index}": io.primitive_field(pieces[block.name], block.grid, params)
         for index, block in enumerate(built.blocks)},
        meta=io.checkpoint_meta(multi, params, 0.0, 0, DT, viscous,
                                {"format": "cgns", "file": multi.mesh},
                                identity=io.mesh_identity(topology.zones)),
        blocks=multiblock._block_list(built.blocks, note))
    return SimpleNamespace(single=single_file, multi=multi_file, built=built, note=note,
                           topology=topology, params=params)


@pytest.mark.parametrize("viscous, order", RUNS, ids=RUN_NAMES)
def test_multiblock_matches_the_single_block(tmp_path, assembled, viscous, order):
    numerics = {"numerics.viscous": viscous, "numerics.vis_order": order, "time.end_time": STEPS * DT}
    single = _args(tmp_path, assembled.single, "single", **numerics)
    multi = _args(tmp_path, assembled.copy, "multi", **numerics,
                  **{"numerics.flux_scale": list(SCALE)})
    start = _start(tmp_path, single, multi, assembled.sidecar, viscous)
    single.restart, multi.restart = str(start.single), str(start.multi)
    main.run(single)
    main.run(multi)

    near = step7.near_interfaces(start.built, start.note, layers=LAP)
    band = step7.physical_band(start.built, start.note)
    for step in range(1, STEPS + 1):
        _, listing, fields = io.load_checkpoint(str(tmp_path / "multi" / io.checkpoint_name("Multiblock", step)))
        assert [entry["name"] for entry in listing["blocks"]] == [name for name, _ in ZONES]
        index_of = {entry["name"]: number for number, entry in enumerate(listing["blocks"])}
        for pair in start.topology.interfaces:          # 共享点：切口两侧各一份，在阈值内一致
            one = fields[index_of[pair.zone]][(slice(None),) + acceptance._grid(pair.point_range, (0, 0, 0))]
            other = fields[index_of[pair.donor_zone]][
                (slice(None),) + acceptance._grid(pair.point_range_donor, (0, 0, 0))]
            support.compare(one, other, f"第 {step} 步 {pair.names[0]} 的共享点")
        back = io.assemble(listing, {
            entry["name"]: np.asarray(io.conservative_of(field, start.params))
            for entry, field in zip(listing["blocks"], fields)})
        [field] = io.load_checkpoint(
            str(tmp_path / "single" / io.checkpoint_name("Multiblock-single", step)))[2]
        whole = np.asarray(io.conservative_of(field, start.params))
        for name, mask in (("全域", None), ("接口邻域", near), ("物理边界带", band),
                           ("其余", ~(near | band))):
            support.compare(whole, back, f"{order} 第 {step} 步的末态 {name}", mask=mask)


# ---- 4. 边界函数：远场一条、壁面一条，多块对整块 ----

I_JET = (20, 45)          # 壁面上给法向速度的那一段：全局 i 下标，左闭右开；跨过 i=31/32 的切口
V_JET = 0.05              # 法向速度（往计算域里吹）
FREE_STREAM = (1.0, 1.0, 0.0, 0.0, 1.0)   # 两个角都是 0 时的自由来流：ρ、u、v、w、T
CALLBACKS = [("farfield", False, "CD8"), ("farfield", True, "CD8"),
             ("wall", False, "CD8"), ("wall", True, "CD8")]
CALLBACK_NAMES = ["远场 无粘", "远场 粘性 CD8", "壁面 无粘", "壁面 粘性 CD8"]


def _farfield_shock(cv, x_shock, only_at=None):
    """入射激波的路：远场面（j+）上 x 大于落点的边界点改写成激波后的状态（ρ=1.2、u=0.9、
    T=1.1），其余保持。按物理坐标分区，不用知道自己在哪一块。

    ``only_at`` 给一个全局 i 起点时只在这一块上生效：故意写错的变体，给判别力用。
    """

    def boundary(q, info):
        if info.faces.get("j+") != "farfield":
            return q
        if only_at is not None and (info.position is None or info.position[2][0] != only_at):
            return q
        edge = info.edge("j+")
        after = np.array([1.2, 1.2 * 0.9, 0.0, 0.0, 1.2 * (cv * 1.1 + 0.5 * 0.9 ** 2)])
        x = info.coords["x"][:, info.nj - 1, :]          # 远场那层边界点的 x，(nk, ni)
        return q.at[(slice(None),) + edge].set(jnp.where(
            (x > x_shock)[None, :, None, :], after[:, None, None, None],
            q[(slice(None),) + edge]))

    return boundary


def _wall_jet(v_jet, i_jet, by_position=True):
    """射流的路：壁面（j-）上全局 i 下标落在 ``i_jet`` 里的边界点，法向速度给成 ``v_jet``，
    其余保持。全局下标由本块在整块里的位置 ``info.position`` 换算；整块上 ``position`` 是空。

    ``by_position=False`` 是拿本块下标当全局下标：故意写错的变体，给判别力用。
    """

    def boundary(q, info):
        if info.faces.get("j-") != "wall":
            return q
        first = info.position[2][0] if by_position and info.position is not None else 0
        whole = np.arange(first, first + info.ni)        # 这层边界点的全局 i 下标
        edge = info.edge("j-")
        on = ((whole >= i_jet[0]) & (whole < i_jet[1]))[None, :]
        return q.at[(2,) + edge].set(jnp.where(on, v_jet * q[0][edge], q[2][edge]))

    return boundary


def _library(mesh, out, restart, viscous, order, scale=None):
    """库的算例，配置写成字典：从第 0 步的检查点起走 ``STEPS`` 步。参考尺度整块和多块都要给。

    精度策略显式钉 ``fp64``：整块和五块按 ``support.compare`` 的 FP64 阈值比，边界函数写进去的值
    也比到 1e-12。"""
    numerics = {"scheme": "WENO7", "viscous": viscous, "vis_order": order,
                "precision_plan": "fp64"}
    return oj.load({
        "case": {"name": "external_flow"},
        "mesh": {"format": "cgns", "file": str(mesh)},
        "boundary": {"aoa": 0.0, "aoss": 0.0, "wall_temperature": 1.0},
        "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
        "numerics": {**numerics, **({"flux_scale": list(scale)} if scale else {})},
        "time": {"dt": DT, "end_time": STEPS * DT, "restart": str(restart)},
        "output": {"dir": str(out), "kstep_show": STEPS, "kstep_save": STEPS}})


def _masks(built, note):
    """四层的掩码：全域、接口邻域、物理边界带、其余。"""
    near = step7.near_interfaces(built, note, layers=LAP)
    band = step7.physical_band(built, note)
    return [("全域", None), ("接口邻域", near), ("物理边界带", band), ("其余", ~(near | band))]


def _over(reference, got):
    """逐点看有没有超出验收阈值（算法同 ``support.compare``）。"""
    biggest = float(np.max(np.abs(reference)))
    tol = support.RTOL * np.max(np.abs(reference), axis=(1, 2, 3)) + support.ATOL * biggest
    return np.abs(got - reference) > tol[:, None, None, None]


def _caught_at(reference, got, layer):
    """错误变体和整块比：超出阈值的点出现在 ``layer`` 这层边界点上，而且全场的最大差就在
    这一层、比别处大一个量级以上。形状不对、出现非有限值不算"抓到"——那是测试自己坏了，
    直接断言失败（sol 第 5 轮）。"""
    assert got.shape == reference.shape and np.all(np.isfinite(got))
    assert _over(reference, got)[:, layer].any()
    gap = np.abs(got - reference)
    return gap[:, layer].max() > 10 * gap[:, ~layer].max()


def _assert_written(which, field, blocks, built, note, x, x_shock):
    """边界函数确实写进去了：整块和每一块带着那个面的，末态的边界点上是函数给的值。

    末态是整步结束以后又做过一次准备的，边界点上留的就是那一次写进去的值。
    """

    def far(top, x_top, whole=False):
        """``top`` 是远场那层边界点上的流场 (5, nk, ni)，``x_top`` 是它们的 x。整块上落点
        两侧都有边界点；一块可以整块都在一侧。"""
        after = x_top > x_shock
        if whole:
            assert after.any() and not after.all()
        np.testing.assert_allclose(top[0][after], 1.2, rtol=0, atol=1e-12)
        np.testing.assert_allclose(top[1][after], 0.9, rtol=0, atol=1e-12)
        np.testing.assert_allclose(top[4][after], 1.1, rtol=0, atol=1e-10)
        if not after.all():                    # 落点上游的边界点是常规远场写的自由来流
            for v, value in enumerate(FREE_STREAM):
                np.testing.assert_allclose(top[v][~after], value, rtol=0, atol=1e-12)

    def wall(v, first, touches):
        """``v`` 是壁面那层边界点上的法向速度 (nk, ni)，全局 i 下标从 ``first`` 起。
        ``touches`` 说这一块的 i 范围挨不挨得着那一段。"""
        whole = first + np.arange(v.shape[1])
        on = (whole >= I_JET[0]) & (whole < I_JET[1])
        assert bool(on.any()) == touches and not on.all()
        np.testing.assert_allclose(v[:, on], V_JET, rtol=0, atol=1e-12)
        np.testing.assert_allclose(v[:, ~on], 0.0, rtol=0, atol=1e-12)

    if which == "farfield":
        far(field[:, :, -1, :], x[:, -1, :], whole=True)
        for entry in note["blocks"]:
            block = built[entry["name"]]
            if any(face.side == "j+" and face.kind == "farfield" for face in block.faces):
                far(blocks[block.name][:, :, -1, :],
                    np.asarray(block.coords["Axx"])[block.grid.inner()[1:]][:, -1, :])
    else:
        wall(field[2, :, 0, :], 0, True)
        for entry in note["blocks"]:
            block = built[entry["name"]]
            if any(face.side == "j-" and face.kind == "wall" for face in block.faces):
                touches = entry["stop"][0] > I_JET[0] and entry["start"][0] < I_JET[1]
                wall(blocks[block.name][2, :, 0, :], entry["start"][0], touches)


@pytest.mark.parametrize("which, viscous, order", CALLBACKS, ids=CALLBACK_NAMES)
def test_a_boundary_function_gives_the_same_result_as_the_whole_block(
        tmp_path, assembled, which, viscous, order):
    """同一个边界函数交给整块和五块（配置写成字典、走库），从同一份检查点起步各走两步：
    每一步的末态拼回整块，四层里都在阈值内。"""
    numerics = {"numerics.viscous": viscous, "numerics.vis_order": order, "time.end_time": STEPS * DT}
    start = _start(tmp_path, _args(tmp_path, assembled.single, "start-single", **numerics),
                   _args(tmp_path, assembled.copy, "start-multi", **numerics,
                         **{"numerics.flux_scale": list(SCALE)}), assembled.sidecar, viscous)
    x = np.asarray(mesh_cgns.one_zone(assembled.single).coords["Axx"])
    x_shock = 0.5 * (x[0, 0, 100] + x[0, 0, 101])      # 取在两个格点之间，离哪条切口都远
    if which == "farfield":
        boundary = _farfield_shock(start.params.Cv, x_shock)
    else:
        boundary = _wall_jet(V_JET, I_JET)
    whole = list(oj.steps(_library(assembled.single, tmp_path / "single", start.single,
                                   viscous, order, SCALE), boundary=boundary))
    multi = _library(assembled.copy, tmp_path / "multi", start.multi, viscous, order, SCALE)
    pieces = list(oj.steps(multi, boundary=boundary))
    assert [step for step, _, _ in whole] == [step for step, _, _ in pieces] == list(range(1, STEPS + 1))
    assert [t for _, t, _ in whole] == [t for _, t, _ in pieces]
    masks = _masks(start.built, start.note)
    for (step, _, single), (_, _, blocks) in zip(whole, pieces):
        field, zones = single["iblk0"], support.by_zone(start.note, blocks)   # 库按块的顺序交 iblk0、iblk1…
        _assert_written(which, field, zones, start.built, start.note, x, x_shock)
        back = support.reassemble(start.note, zones)
        for name, mask in masks:
            support.compare(field, back, f"{which} {order} 第 {step} 步的末态 {name}", mask=mask)

    if not viscous:                                   # 判别力：故意写错的变体要被抓到
        wrong = (_farfield_shock(start.params.Cv, x_shock, only_at=121) if which == "farfield"
                 else _wall_jet(V_JET, I_JET, by_position=False))
        last = list(oj.steps(multi, boundary=wrong))[-1][2]
        back = support.reassemble(start.note, support.by_zone(start.note, last))
        layer = np.zeros(back.shape[1:], dtype=bool)  # 远场在最上面一层，壁面在最下面一层
        layer[:, -1 if which == "farfield" else 0, :] = True
        assert _caught_at(whole[-1][2]["iblk0"], back, layer), f"{which} 写错的变体"
