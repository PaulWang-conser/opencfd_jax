"""拼整块的工具 ``Grid/assemble_single.py``（新计划 W3，Covers AE2）。

锁四件事：
  1. jisen 的网格拼出的整块是 300×50×50，每个顶点和原网格里对应点的坐标逐位相同；
     旁记的范围从 0 开始、左闭右开，顺序和 zone 在文件里的顺序一致，各块的范围和手算
     的一样；多块副本配着这份旁记，求解器读得出等价整块的顶点数。网格不在时跳过。
  2. 第六步的验收网格 x2、t3 拼出来的整块，和切之前的源网格逐点相同，六个面的边条
     也相同。接口的范围两边都倒着写，拼出来的也一样。
  3. 布局不对时报错：有跨块的周期接缝、块之间不相连、拼出来有缺口、共享点的两份坐标
     不逐位相同。
  4. 输出只去指定的工作目录：网格原来的目录里不多出文件；工作目录指到网格自己所在的
     目录时报错。
"""

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import mesh_cgns, multiblock  # noqa: E402
from opencfd_jax.src.mesh import COORD_KEYS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402
from Grid.assemble_single import assemble, main, write_assembled  # noqa: E402
from Grid.make_cgns_fixture import ConnSpec, ZoneSpec, build_multizone  # noqa: E402
from Grid.split_cgns import DEFAULT_SRC, _periodic_axes, preset_blocks, split_zone  # noqa: E402

JISEN = REPO / "Grid" / "Multi" / "Multiblock.cgns"
needs_mesh = pytest.mark.skipif(not JISEN.exists(), reason="jisen 的多块网格不在")
OUTPUTS = ["Multiblock-single.cgns", "Multiblock.cgns", "Multiblock.json"]
# 手算的各块范围，按 zone 在文件里的顺序：i 向依次是 32、91、104、76 个顶点，三道切口
# 各共用一层，32 + 91 + 104 + 76 − 3 = 300；中间一环在 j=42 切开，共用的那一层是 j=42
JISEN_BOXES = {"blk-4": ((224, 0, 0), (300, 50, 50)),
               "blk-5": ((121, 0, 0), (225, 50, 50)),
               "blk-7": ((0, 0, 0), (32, 50, 50)),
               "blk-6-split-1": ((31, 0, 0), (122, 43, 50)),
               "blk-6-split-2": ((31, 42, 0), (122, 50, 50))}
JISEN_FACES = [("i-", "farfield"), ("i+", "outflow"), ("j-", "wall"), ("j+", "farfield"),
               ("k-", "periodic"), ("k+", "periodic")]
SIDES = ("i-", "i+", "j-", "j+", "k-", "k+")


def _faces(zone):
    return [(face.side, face.kind) for face in mesh_cgns.to_block_mesh(zone).faces]


# ---- 1. jisen 的网格 ----

@needs_mesh
def test_jisen_mesh_assembles_into_the_equivalent_single_block(tmp_path, capsys):
    work = tmp_path / "work"
    main(["--mesh", str(JISEN), "--out-dir", str(work)])
    assert "2401 14651 14651" in capsys.readouterr().out      # 多块运行要填的参考尺度
    assert sorted(p.name for p in work.iterdir()) == OUTPUTS
    zones = mesh_cgns.read_cgns_zones(JISEN)
    note = json.loads((work / "Multiblock.json").read_text(encoding="utf-8"))
    assert note["global_vertices"] == [300, 50, 50]
    assert [[entry["name"], entry["start"], entry["stop"]]
            for entry in note["blocks"]] == [
        [name, list(start), list(stop)] for name, (start, stop) in JISEN_BOXES.items()]
    whole = mesh_cgns.read_cgns_zone(work / "Multiblock-single.cgns", validate=True)
    assert whole.vertex_size == (300, 50, 50) and _faces(whole) == JISEN_FACES
    for zone in zones:
        (i0, j0, k0), (i1, j1, k1) = JISEN_BOXES[zone.name]
        for key in COORD_KEYS:
            np.testing.assert_array_equal(whole.coords[key][k0:k1, j0:j1, i0:i1],
                                          zone.coords[key])
    # 求解器读多块副本旁边的旁记：等价整块的顶点数、各块的位置都读得出来
    copy = work / "Multiblock.cgns"
    assert multiblock._global_sizes(copy) == (300, 50, 50)
    listed = multiblock._block_list(
        [SimpleNamespace(name=zone.name,
                         grid=SimpleNamespace(ni=zone.ni, nj=zone.nj, nk=zone.nk))
         for zone in zones], note)
    assert listed == {
        "global_vertices": [300, 50, 50],
        "blocks": [dict(name=name, start=list(start), stop=list(stop),
                        size=[b - a for a, b in zip(start, stop)])
                   for name, (start, stop) in JISEN_BOXES.items()]}


# ---- 2. 验收网格拼回去等于源网格 ----

@pytest.mark.parametrize("preset", ["x2", "t3"])
def test_assembling_an_acceptance_mesh_gives_back_the_source_mesh(tmp_path, preset):
    done = write_assembled(support.mesh_path(preset), tmp_path / "work")
    whole, source = (mesh_cgns.read_cgns_zone(path) for path in (done.single, DEFAULT_SRC))
    assert whole.vertex_size == source.vertex_size == (100, 40, 40)
    assert _faces(whole) == _faces(source)
    for key in COORD_KEYS:
        np.testing.assert_array_equal(whole.coords[key], source.coords[key])
    assert done.scale == (1521, 3861, 3861)        # 与第六步验收里多块运行填的一样


def test_ranges_written_backwards_on_both_sides_still_line_up(tmp_path):
    zone = mesh_cgns.read_cgns_zone(DEFAULT_SRC, validate=False)
    specs = split_zone(zone, preset_blocks("x2", zone.vertex_size), _periodic_axes(zone))
    backwards = [replace(spec, connections=tuple(
        replace(conn, point_range=(conn.point_range[1], conn.point_range[0]),
                point_range_donor=(conn.point_range_donor[1], conn.point_range_donor[0]))
        for conn in spec.connections)) for spec in specs]
    mesh = tmp_path / "backwards.cgns"
    build_multizone(mesh, backwards)
    done = write_assembled(mesh, tmp_path / "work")
    whole = mesh_cgns.read_cgns_zone(done.single)
    for key in COORD_KEYS:
        np.testing.assert_array_equal(whole.coords[key], zone.coords[key])


# ---- 3. 布局不对 ----

def test_cross_block_periodic_seams_cannot_be_assembled():
    with pytest.raises(ValueError, match="周期接缝"):
        assemble(mesh_cgns.read_cgns_zones(support.mesh_path("per3")))


def _slab(i0, i1, j0, j1):
    """一块直角网格的坐标，形状 (8, j1-j0, i1-i0)：三个坐标都是 0.1 乘各自的下标。"""
    k, j, i = np.meshgrid(*(np.arange(n) for n in (8, j1 - j0, i1 - i0)), indexing="ij")
    return {"Axx": 0.1 * (i + i0), "Ayy": 0.1 * (j + j0), "Azz": 0.1 * k}


def _spec(name, coords, bcs, connections=()):
    """一个 8×8×8 的块；``bcs`` 是 (面, 1-based 闭区间) 的列表，都写成 BCFarfield。"""
    return ZoneSpec(name=name, coords=coords, connections=tuple(connections),
                    bcs=tuple((side, "BCFarfield", span) for side, span in bcs))


I_MINUS, I_PLUS = ((1, 1, 1), (1, 8, 8)), ((8, 1, 1), (8, 8, 8))
J_MINUS, J_PLUS = ((1, 1, 1), (8, 1, 8)), ((1, 8, 1), (8, 8, 8))
K_MINUS, K_PLUS = ((1, 1, 1), (8, 8, 1)), ((1, 1, 8), (8, 8, 8))


I_MINUS, I_PLUS = ((1, 1, 1), (1, 8, 8)), ((8, 1, 1), (8, 8, 8))
J_MINUS, J_PLUS = ((1, 1, 1), (8, 1, 8)), ((1, 8, 1), (8, 8, 8))
K_MINUS, K_PLUS = ((1, 1, 1), (8, 8, 1)), ((1, 1, 8), (8, 8, 8))
EVERYWHERE = list(zip(SIDES, (I_MINUS, I_PLUS, J_MINUS, J_PLUS, K_MINUS, K_PLUS)))


def test_blocks_that_do_not_touch_cannot_be_assembled(tmp_path):
    mesh = tmp_path / "apart.cgns"
    build_multizone(mesh, [_spec("a", _slab(0, 8, 0, 8), EVERYWHERE),
                           _spec("b", _slab(20, 28, 0, 8), EVERYWHERE)])
    with pytest.raises(ValueError, match="没有接口.*'b'"):
        assemble(mesh_cgns.read_cgns_zones(mesh))


def test_a_layout_with_a_hole_cannot_be_assembled(tmp_path):
    """左下、左上、右下各一块（8×8×8，相邻两块共用一层顶点），右上角缺一块：每一块的面
    都是整面，求解器认得；拼不成整块。"""
    cut = ConnSpec("cut", "right", I_PLUS, I_MINUS, transform=(1, 2, 3))        # 左下的 i+ ↔ 右下的 i-
    cut_back = ConnSpec("cut", "left-low", I_MINUS, I_PLUS, transform=(1, 2, 3))
    stack = ConnSpec("stack", "left-high", J_PLUS, J_MINUS, transform=(1, 2, 3))  # 左下的 j+ ↔ 左上的 j-
    stack_back = ConnSpec("stack", "left-low", J_MINUS, J_PLUS, transform=(1, 2, 3))
    mesh = tmp_path / "notched.cgns"
    build_multizone(mesh, [
        _spec("left-low", _slab(0, 8, 0, 8),
              [("i-", I_MINUS), ("j-", J_MINUS), ("k-", K_MINUS), ("k+", K_PLUS)],
              (cut, stack)),
        _spec("left-high", _slab(0, 8, 7, 15),
              [("i-", I_MINUS), ("i+", I_PLUS), ("j+", J_PLUS),
               ("k-", K_MINUS), ("k+", K_PLUS)],
              (stack_back,)),
        _spec("right", _slab(7, 15, 0, 8),
              [("i+", I_PLUS), ("j-", J_MINUS), ("j+", J_PLUS),
               ("k-", K_MINUS), ("k+", K_PLUS)],
              (cut_back,))])
    # 缺的是右上角：i、j 向各 7 个面元，k 向 7 层，共 343 个
    with pytest.raises(ValueError, match="有 343 个面元不属于任何块"):
        assemble(mesh_cgns.read_cgns_zones(mesh))


def test_shared_vertices_with_different_copies_cannot_be_assembled():
    zones = list(mesh_cgns.read_cgns_zones(support.mesh_path("x2")))
    moved = {key: np.array(zones[1].coords[key]) for key in COORD_KEYS}
    moved["Ayy"][..., 0] += 1e-9                # 第二块的第一层与第一块共享：挪一点点
    zones[1] = replace(zones[1], coords=moved)
    with pytest.raises(ValueError, match="逐位相同"):
        assemble(zones)


# ---- 3b. 内部物理面拒绝 ----

def test_internal_physical_faces_are_refused(tmp_path):
    """2×2 四块：去掉一条切口、相贴的两面各设一道挡板（BCWall），其余切口仍连通——
    每个面要么全物理要么全接口，求解器认得；拼整块会丢掉这道内部边界，拒绝。"""
    zone = mesh_cgns.read_cgns_zone(DEFAULT_SRC, validate=False)
    blocks = [("blk-a", (0, 51, 0, 21, 0, 40)), ("blk-b", (50, 100, 0, 21, 0, 40)),
              ("blk-c", (0, 51, 20, 40, 0, 40)), ("blk-d", (50, 100, 20, 40, 0, 40))]
    specs = split_zone(zone, blocks, _periodic_axes(zone))
    out = []
    for spec in specs:
        conns = tuple(c for c in spec.connections if not ({spec.name, c.donor} == {"blk-a", "blk-b"}))
        bcs = list(spec.bcs)
        if spec.name == "blk-a":
            bcs.append(("i+", "BCWall", ((51, 1, 1), (51, 21, 40))))
        if spec.name == "blk-b":
            bcs.append(("i-", "BCWall", ((1, 1, 1), (1, 21, 40))))
        out.append(ZoneSpec(spec.name, spec.coords, tuple(bcs), conns))
    mesh = tmp_path / "baffle.cgns"
    build_multizone(mesh, out)
    with pytest.raises(ValueError, match="在整块的内部，却不是普通切口"):
        assemble(mesh_cgns.read_cgns_zones(mesh))


# ---- 4. 输出只去工作目录 ----

def test_outputs_go_only_to_the_work_directory(tmp_path):
    mine = tmp_path / "mine"
    mine.mkdir()
    mesh = mine / "Multiblock.cgns"
    shutil.copyfile(support.mesh_path("x2"), mesh)
    work = tmp_path / "work"
    write_assembled(mesh, work)
    assert [p.name for p in mine.iterdir()] == ["Multiblock.cgns"]
    assert sorted(p.name for p in work.iterdir()) == OUTPUTS
    assert (work / "Multiblock.cgns").read_bytes() == mesh.read_bytes()      # 副本原样
    with pytest.raises(ValueError, match="不能是网格自己所在的目录"):
        write_assembled(mesh, mine)
    assert [p.name for p in mine.iterdir()] == ["Multiblock.cgns"]
