"""第六步的拓扑校验与接口报告（U8）。

锁五件事，按校验的先后：
  1. 连接：只认同向、低侧接高侧、切向点数分配相同、两条方向记录互逆的连接，两个
     范围各自的书写方向不算；``Transform`` 先于范围的各项报错；自连接只认相对整面；
      1to1 连接带 ``Periodic_t``（跨块的周期接缝；同块自连接带了它也一样）在读取器就拒绝；
  2. 边条：必须是落在某个侧面上的面片，类型在可执行子集内；
  3. 覆盖表：每个面元恰好被一个来源覆盖，带面积的重叠和缺口都报错；
  4. 面的归类：物理面、接口面、块内周期面，混着的报错；
  5. 尺寸：物理面所在的轴至少 7 个顶点，普通切口的供体在法向至少 5 个。
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from opencfd_jax.src import mesh_cgns, multiblock
from opencfd_jax.src.mesh_cgns import CgnsError

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

from Grid.make_cgns_fixture import ConnSpec, build_multizone  # noqa: E402
import step6_support as support  # noqa: E402
from step6_support import (OUTER, WHOLE, block, cut_pair,  # noqa: E402
                           outer_bcs, t_blocks, two_blocks)

CFL3D = REPO / "Grid" / "samples" / "multi_hdf5.cgns"
PERIODIC = {"RotationCenter": (0.0, 0.0, 0.0), "RotationAngle": (0.0, 0.0, 0.0)}


def _topology(tmp_path, zones):
    path = tmp_path / "mesh.cgns"
    build_multizone(path, zones)
    return multiblock.build_topology(mesh_cgns.read_cgns_zones(path))


def _rejected(tmp_path, zones):
    """校验必须报 ``CgnsError``，返回消息。"""
    with pytest.raises(CgnsError) as info:
        _topology(tmp_path, zones)
    return str(info.value)


_with_record = support.with_record

def _without(zones, zone, bcs=(), conns=()):
    """去掉 ``zone`` 里的若干边条和方向记录。"""
    return [replace(spec,
                    bcs=tuple(b for b in spec.bcs if b[0] not in bcs),
                    connections=tuple(c for c in spec.connections
                                      if c.name not in conns))
            if spec.name == zone else spec for spec in zones]


def _with_bcs(zones, zone, *added):
    """给 ``zone`` 加几条边条。"""
    return [replace(spec, bcs=tuple(spec.bcs) + added) if spec.name == zone else spec
            for spec in zones]


# ---- 通过的网格与报告 ----

def test_two_block_cut_passes_and_reports(tmp_path):
    top = _topology(tmp_path, two_blocks())       # 记录不带 Transform 节点
    assert len(top.interfaces) == 1
    it, = top.interfaces
    assert (it.kind, it.zone, it.side, it.donor_zone, it.donor_side) == (
        multiblock.CUT, "Zone 1", "i+", "Zone 2", "i-")
    assert (it.point_range, it.point_range_donor) == (
        ((7, 0, 0), (7, 6, 6)), ((0, 0, 0), (0, 6, 6)))
    assert (it.points, it.max_gap) == (49, 0.0)
    assert it.names == ("Zone 1 / cut", "Zone 2 / cut")
    assert it.tolerance == multiblock.GEOMETRY_RTOL * 18.0     # 两侧坐标最大绝对值是 18
    kinds = [(top.faces[("Zone 1", side)].kind,
              top.faces[("Zone 1", side)].bc_type)
             for side in ("i-", "i+", "j-", "j+", "k-", "k+")]
    assert kinds == [("physical", "BCInflow"), ("interface", None),
                     ("physical", "BCWall"), ("physical", "BCFarfield"),
                     ("periodic", "BCSymmetryPolar"), ("periodic", "BCSymmetryPolar")]
    report = top.report
    for text in ("1 interface pair(s) (all plain cuts)",
                 "Zone 1 / cut <-> Zone 2 / cut",
                 "Zone 1 i+ face <-> Zone 2 i- face",
                 "(7, 0, 0)..(7, 6, 6) <-> (0, 0, 0)..(0, 6, 6)",
                 "49 paired points", "max coordinate gap 0.0e+00",
                 f"geometry tolerance {it.tolerance:.1e}",
                 "in-block periodic: Zone 1 k axis", "in-block periodic: Zone 2 k axis"):
        assert text in report


def test_t_mesh_passes_with_collinear_segments(tmp_path):
    top = _topology(tmp_path, t_blocks())
    assert [(it.names[0], it.side, it.donor_zone, it.donor_side)
            for it in top.interfaces] == [
        ("Zone 1 / cut lo", "i+", "Zone 2", "i-"),
        ("Zone 1 / cut hi", "i+", "Zone 3", "i-"),
        ("Zone 2 / cut mid", "j+", "Zone 3", "j-")]
    assert [(it.points, it.max_gap) for it in top.interfaces] == [
        (49, 0.0), (49, 0.0), (56, 0.0)]
    assert "3 interface pair(s) (all plain cuts)" in top.report
    assert top.faces[("Zone 1", "i+")].interfaces == top.interfaces[:2]


# ---- 连接：Transform ----

def test_transform_other_than_identity_is_unsupported(tmp_path):
    message = _rejected(tmp_path, _with_record(
        two_blocks(), "Zone 1", "cut", transform=(1, -2, 3)))
    assert "Zone 1 / cut" in message and "Transform=[1, -2, 3]" in message
    assert "flips, axis swaps and zero components are not supported" in message


def test_zero_normal_component_of_transform_is_called_unsupported(tmp_path):
    message = _rejected(tmp_path, _with_record(
        two_blocks(), "Zone 1", "cut", transform=(0, 2, 3)))
    assert "flips, axis swaps and zero components are not supported" in message and "格式" not in message


def test_axis_swapped_transform_is_rejected_by_name(tmp_path):
    zones = _with_record(two_blocks(), "Zone 1", "cut", transform=(2, 1, 3),
                         point_range=OUTER,
                         point_range_donor=((1, 1, 1), (7, 1, 7)))
    message = _rejected(tmp_path, zones)
    assert "Zone 1 / cut" in message and "Transform=[2, 1, 3]" in message


def test_transform_is_reported_before_an_out_of_range_point_range(tmp_path):
    """同一条连接的 Transform 和接收范围都有错时，先报 Transform（方案 KTD3）。"""
    zones = _with_record(two_blocks(), "Zone 1", "cut",
                         point_range=((9, 1, 1), (9, 7, 7)), transform=(1, -2, 3))
    message = _rejected(tmp_path, zones)
    assert "Zone 1 / cut" in message and "Transform=[1, -2, 3]" in message


def test_receiving_range_beyond_the_zone_is_rejected(tmp_path):
    zones = _with_record(two_blocks(), "Zone 1", "cut", point_range=((9, 1, 1), (9, 7, 7)))
    message = _rejected(tmp_path, zones)
    assert "Zone 1 / cut" in message and "exceeds the i vertex count 8" in message


def test_transform_is_reported_before_a_non_positive_index(tmp_path):
    """下标非正也属于范围的问题，同样排在 Transform 之后（方案 KTD3）。"""
    zones = _with_record(two_blocks(), "Zone 1", "cut",
                         point_range=((0, 1, 1), (8, 7, 7)), transform=(1, -2, 3))
    message = _rejected(tmp_path, zones)
    assert "Zone 1 / cut" in message and "Transform=[1, -2, 3]" in message


def test_non_positive_index_is_rejected_in_the_multiblock_path(tmp_path):
    zones = _with_record(two_blocks(), "Zone 1", "cut", point_range=((0, 1, 1), (8, 7, 7)))
    message = _rejected(tmp_path, zones)
    assert "Zone 1 / cut" in message and "exceeds the i vertex count 8" in message


@pytest.mark.skipif(not CFL3D.exists(), reason="CFL3D sample missing")
def test_cfl3d_sample_is_rejected_at_its_first_bad_connection():
    with pytest.raises(CgnsError) as info:
        multiblock.build_topology(mesh_cgns.read_cgns_zones(CFL3D))
    message = str(info.value)
    assert "Zone   1 / 1to1InterfaceA   1" in message
    assert "Transform=[1, -2, 3]" in message


# ---- 连接：范围、倒写、互逆 ----

def test_reversed_writing_must_be_on_both_sides(tmp_path):
    zones = two_blocks()
    back = (((8, 7, 7), (8, 1, 1)), ((1, 7, 7), (1, 1, 1)))
    half = (((8, 7, 1), (8, 1, 7)), ((1, 7, 1), (1, 1, 7)))
    both = _with_record(_with_record(
        zones, "Zone 1", "cut", point_range=back[0], point_range_donor=back[1]),
        "Zone 2", "cut", point_range=back[1], point_range_donor=back[0])
    assert len(_topology(tmp_path, both).interfaces) == 1      # 两侧一同倒写
    both_half = _with_record(_with_record(
        zones, "Zone 1", "cut", point_range=half[0], point_range_donor=half[1]),
        "Zone 2", "cut", point_range=half[1], point_range_donor=half[0])
    assert len(_topology(tmp_path, both_half).interfaces) == 1
    one = _with_record(zones, "Zone 1", "cut",
                       point_range=back[0], point_range_donor=WHOLE)
    message = _rejected(tmp_path, one)
    assert "Zone 1 / cut" in message and "reverses only one side" in message


def test_reverse_record_may_also_be_written_backwards_on_its_own(tmp_path):
    """只把反向记录的两个范围一同倒写：它的两个有向增量仍然相等，逐点映射与正向互逆。"""
    zones = _with_record(two_blocks(), "Zone 2", "cut",
                         point_range=((1, 7, 7), (1, 1, 1)),
                         point_range_donor=((8, 7, 7), (8, 1, 1)))
    top = _topology(tmp_path, zones)
    assert [(it.zone, it.side, it.donor_zone, it.donor_side)
            for it in top.interfaces] == [("Zone 1", "i+", "Zone 2", "i-")]
    straight = multiblock.build_exchange_tables(_topology(tmp_path, two_blocks()))
    for mine, theirs in zip(multiblock.build_exchange_tables(top), straight):
        np.testing.assert_array_equal(mine.slots, theirs.slots)
        np.testing.assert_array_equal(mine.sources, theirs.sources)


def test_reported_point_count_ignores_how_the_ranges_are_written(tmp_path):
    back = (((8, 7, 7), (8, 1, 1)), ((1, 7, 7), (1, 1, 1)))      # 三条轴都倒写
    zones = _with_record(_with_record(
        two_blocks(), "Zone 1", "cut", point_range=back[0], point_range_donor=back[1]),
        "Zone 2", "cut", point_range=back[1], point_range_donor=back[0])
    top = _topology(tmp_path, zones)
    assert top.interfaces[0].points == 49 and "49 paired points" in top.report


def test_different_tangential_allocation_is_rejected(tmp_path):
    zones = _with_record(two_blocks(), "Zone 1", "cut",
                         point_range=((8, 1, 1), (8, 4, 7)),
                         point_range_donor=((1, 1, 1), (1, 7, 4)))
    message = _rejected(tmp_path, zones)
    assert "Zone 1 / cut" in message and "point counts of the two tangential axes" in message


def test_same_sense_sides_are_rejected(tmp_path):
    zones = _with_record(two_blocks(), "Zone 2", "cut",
                         point_range=WHOLE, point_range_donor=WHOLE)
    message = _rejected(tmp_path, zones)
    assert "Zone 2 / cut" in message and "connects the i- face of Zone 2 to the i- face of Zone 1" in message


def test_interior_plane_connection_is_rejected(tmp_path):
    zones = _with_record(two_blocks(), "Zone 1", "cut",
                         point_range=((4, 1, 1), (4, 7, 7)))
    message = _rejected(tmp_path, zones)
    assert "Zone 1 / cut" in message and "is not on the surface of Zone 1" in message


def test_donor_range_beyond_donor_size_is_rejected(tmp_path):
    zones = _with_record(two_blocks(), "Zone 1", "cut",
                         point_range_donor=((1, 1, 1), (1, 9, 7)))
    message = _rejected(tmp_path, zones)
    assert "Zone 1 / cut" in message and "exceeds the j vertex count 7" in message


def test_unknown_donor_is_rejected(tmp_path):
    message = _rejected(tmp_path, _with_record(
        two_blocks(), "Zone 1", "cut", donor="Zone 9"))
    assert "Zone 1 / cut" in message and "donor zone 'Zone 9' does not exist" in message


def test_missing_reverse_record_is_rejected(tmp_path):
    message = _rejected(tmp_path, _without(two_blocks(), "Zone 2", conns=["cut"]))
    assert "Zone 1 / cut" in message and "has no inverse directed record" in message
    assert "from the i- face of Zone 2 back to the i+ face of Zone 1" in message


def test_non_reciprocal_reverse_record_is_rejected(tmp_path):
    smaller = (((1, 1, 1), (1, 6, 6)), ((8, 1, 1), (8, 6, 6)))
    zones = _with_record(two_blocks(), "Zone 2", "cut",
                         point_range=smaller[0], point_range_donor=smaller[1])
    message = _rejected(tmp_path, zones)
    assert "Zone 1 / cut" in message and "Zone 2 / cut" in message and "are not inverse to each other" in message


def test_zone_names_that_coincide_after_stripping_are_rejected(tmp_path):
    left, right = two_blocks()
    left = replace(left, connections=(
        replace(left.connections[0], donor="Zone 1 "),))
    right = replace(right, name="Zone 1 ", connections=(
        replace(right.connections[0], donor="Zone 1"),))
    assert "zone name 'Zone 1' occurs more than once" in _rejected(tmp_path, [left, right])


# ---- 自连接与块内周期 ----

def _self_periodic(zones):
    """把各块 k± 的 BCSymmetryPolar 换成相对整面的 1to1 自连接。"""
    out = []
    for spec in zones:
        ni, nj, nk = spec.coords["Axx"].shape[::-1]
        low, high = ((1, 1, 1), (ni, nj, 1)), ((1, 1, nk), (ni, nj, nk))
        out.append(replace(
            spec, bcs=tuple(b for b in spec.bcs if b[1] != "BCSymmetryPolar"),
            connections=spec.connections + (
                ConnSpec("1to1Klo", spec.name, low, high),
                ConnSpec("1to1Khi", spec.name, high, low))))
    return out


def test_whole_face_self_connection_is_in_block_periodic(tmp_path):
    top = _topology(tmp_path, _self_periodic(two_blocks()))
    assert len(top.interfaces) == 1                # 自连接不算接口对
    face = top.faces[("Zone 1", "k-")]
    assert face.kind == "periodic"
    assert face.sources == ("Zone 1 / 1to1Klo", "Zone 1 / 1to1Khi")
    assert top.report.count("in-block periodic: ") == 2    # 表头里那句 "in-block periodic axes" 不带冒号
    assert "Zone 1 / 1to1Klo <-> Zone 1 / 1to1Khi" in top.report


def test_self_connection_on_one_side_or_partial_face_is_rejected(tmp_path):
    left, right = _without(two_blocks(), "Zone 1", bcs=["Klo", "Khi"])
    low, high = ((1, 1, 1), (8, 7, 1)), ((1, 1, 7), (8, 7, 7))
    same = [replace(left, connections=(ConnSpec("self", "Zone 1", low, low),)),
            right]
    message = _rejected(tmp_path, same)
    assert "Zone 1 / self" in message and "connects the k- face of Zone 1 to the k- face of Zone 1" in message
    part_low, part_high = ((1, 1, 1), (8, 4, 1)), ((1, 1, 7), (8, 4, 7))
    partial = [replace(left, connections=(
        ConnSpec("self k-", "Zone 1", part_low, part_high),
        ConnSpec("self k+", "Zone 1", part_high, part_low))), right]
    message = _rejected(tmp_path, partial)
    assert "Zone 1 / self" in message and "does not cover the two opposite whole faces" in message


def test_self_connection_mixed_with_polar_pair_keeps_single_block_error(tmp_path):
    zones = _self_periodic(two_blocks())           # Polar 边条和自连接都留着
    polar = two_blocks()
    zones = [replace(z, bcs=polar[0].bcs) if index == 0 else z
             for index, z in enumerate(zones)]
    message = _rejected(tmp_path, zones)
    assert "Zone 1: the two sides of the k-axis periodicity have different sources" in message
    assert "not mixed with 1to1 self-connections" in message


def test_periodic_connection_is_rejected(tmp_path):
    """1to1 连接带 ``Periodic_t``：两个对应的周期面分属两块的是跨块的周期接缝，求解器
    不支持（jisen 2026-11-29 定）；同块自连接带了它也不收。读取器就拒绝，消息点名
    那条连接。"""
    left, right = _without(two_blocks(), "Zone 1", bcs=["Klo", "Khi"])
    low, high = ((1, 1, 1), (8, 7, 1)), ((1, 1, 7), (8, 7, 7))
    periodic = dict(PERIODIC, Translation=(0.0, 0.0, 21.0))
    with_periodic = [replace(
        left, connections=left.connections + (
            ConnSpec("self k-", "Zone 1", low, high, periodic=periodic),
            ConnSpec("self k+", "Zone 1", high, low, periodic=dict(
                periodic, Translation=(0.0, 0.0, -21.0))))), right]
    message = _rejected(tmp_path, with_periodic)
    assert "Zone 1/self k-" in message and "is a same-block self-connection but carries Periodic_t" in message
    zones = _with_record(two_blocks(), "Zone 1", "cut", periodic=PERIODIC)
    message = _rejected(tmp_path, zones)
    assert "Zone 1/cut" in message and "carries Periodic_t, a periodic seam across blocks" in message
    # 不同块上的成对周期边条：左块 i−、右块 i+ 各写一个 BCSymmetryPolar
    zones = _without(two_blocks(), "Zone 1", bcs=["Ilo"])
    zones = _without(zones, "Zone 2", bcs=["Ihi"])
    zones = _with_bcs(zones, "Zone 1",
                      ("Ilo", "BCSymmetryPolar", ((1, 1, 1), (1, 7, 7))))
    zones = _with_bcs(zones, "Zone 2",
                      ("Ihi", "BCSymmetryPolar", ((8, 1, 1), (8, 7, 7))))
    message = _rejected(tmp_path, zones)
    assert "the i- face of Zone 1 is BCSymmetryPolar" in message
    assert "periodicity must stay in the same block" in message


def test_cut_coordinate_mismatch_is_rejected_with_max_gap(tmp_path):
    zones = two_blocks()
    zones[1] = replace(zones[1], coords=dict(
        zones[1].coords, Axx=zones[1].coords["Axx"] + 0.1))
    message = _rejected(tmp_path, zones)
    assert "Zone 1 / cut" in message and "max coordinate gap 1.000e-01" in message


def test_non_finite_coordinate_on_a_cut_is_rejected(tmp_path):
    zones = two_blocks()
    coords = {key: np.array(value) for key, value in zones[1].coords.items()}
    coords["Ayy"][3, 3, 0] = np.nan                  # Zone 2 的 i- 面（切口）上一个顶点
    zones[1] = replace(zones[1], coords=coords)
    message = _rejected(tmp_path, zones)
    assert "Zone 1 / cut" in message and "contain non-finite values" in message


# ---- 边条、覆盖表、面的归类 ----

def test_area_overlaps_are_rejected(tmp_path):
    zones = _with_bcs(two_blocks(), "Zone 1", ("Ihi", "BCWall", OUTER))
    message = _rejected(tmp_path, zones)
    assert "Zone 1 i+ face: overlapping face cells" in message
    assert "BC patch Ihi (BCWall)" in message and "interface segment Zone 1 / cut" in message
    zones = _with_bcs(two_blocks(), "Zone 1",
                      ("Jlo again", "BCWall", ((1, 1, 1), (4, 1, 7))))
    message = _rejected(tmp_path, zones)
    assert "Zone 1 j- face: overlapping face cells" in message
    assert "BC patch Jlo again (BCWall)" in message and "BC patch Jlo (BCWall)" in message
    zones = two_blocks()
    extra = cut_pair(zones[0], zones[1], OUTER, WHOLE, name="dup")
    zones[1] = replace(zones[1], connections=zones[1].connections + (extra[1],))
    message = _rejected(tmp_path, zones)              # 供体那边把反向记录写了两遍
    assert "Zone 1 / cut has 2 inverse directed records in Zone 2" in message
    zones = two_blocks()
    zones[0] = replace(zones[0], connections=zones[0].connections + (extra[0],))
    message = _rejected(tmp_path, zones)              # 接收这边写了两遍，反向记录只有一条
    assert "Zone 1 / dup and Zone 2 / cut describe the same interface twice" in message
    zones = two_blocks()
    lower = (((8, 1, 1), (8, 5, 7)), ((1, 1, 1), (1, 5, 7)))
    zones = _with_record(zones, "Zone 1", "cut",
                         point_range=lower[0], point_range_donor=lower[1])
    zones = _with_record(zones, "Zone 2", "cut",
                         point_range=lower[1], point_range_donor=lower[0])
    overlap = cut_pair(zones[0], zones[1], ((8, 4, 1), (8, 7, 7)),
                       ((1, 4, 1), (1, 7, 7)), name="overlap")
    zones[0] = replace(zones[0], connections=zones[0].connections + (overlap[0],))
    zones[1] = replace(zones[1], connections=zones[1].connections + (overlap[1],))
    message = _rejected(tmp_path, zones)              # 两段在 j=4 那一带上重叠
    assert "Zone 1 i+ face: overlapping face cells" in message
    assert "interface segment Zone 1 / overlap" in message and "interface segment Zone 1 / cut" in message


def test_gap_is_rejected_naming_face_and_range(tmp_path):
    message = _rejected(tmp_path, _without(two_blocks(), "Zone 1", bcs=["Jhi"]))
    assert "Zone 1 j+ face has a gap" in message
    assert "i=0..7, k=0..6" in message


def test_bc_and_connection_on_one_face_is_rejected_at_classification(tmp_path):
    lower = (((8, 1, 1), (8, 4, 7)), ((1, 1, 1), (1, 4, 7)))
    zones = _with_record(two_blocks(), "Zone 1", "cut",
                         point_range=lower[0], point_range_donor=lower[1])
    zones = _with_record(zones, "Zone 2", "cut",
                         point_range=lower[1], point_range_donor=lower[0])
    zones = _with_bcs(zones, "Zone 1", ("Ihi upper", "BCWall", ((8, 4, 1), (8, 7, 7))))
    zones = _with_bcs(zones, "Zone 2", ("Ilo upper", "BCOutflow", ((1, 4, 1), (1, 7, 7))))
    message = _rejected(tmp_path, zones)
    assert "Zone 1 i+ face: BC patches and interface segments coexist" in message
    assert "Ihi upper" in message and "Zone 1 / cut" in message


def test_split_bc_faces_merge_or_reject(tmp_path):
    zones = _without(two_blocks(), "Zone 1", bcs=["Jlo"])
    zones = _with_bcs(zones, "Zone 1",
                      ("Jlo a", "BCWall", ((1, 1, 1), (4, 1, 7))),
                      ("Jlo b", "BCWall", ((4, 1, 1), (8, 1, 7))))
    face = _topology(tmp_path, zones).faces[("Zone 1", "j-")]
    assert (face.kind, face.bc_type, face.sources) == (
        "physical", "BCWall", ("Jlo a", "Jlo b"))
    zones = _with_bcs(_without(two_blocks(), "Zone 1", bcs=["Jlo"]), "Zone 1",
                      ("Jlo a", "BCWall", ((1, 1, 1), (4, 1, 7))),
                      ("Jlo b", "BCFarfield", ((4, 1, 1), (8, 1, 7))))
    message = _rejected(tmp_path, zones)
    assert "Zone 1 j- face: BC patches of different kinds" in message
    assert "BCWall Jlo a" in message and "BCFarfield Jlo b" in message


@pytest.mark.parametrize("rng", [((1, 1, 1), (3, 3, 3)), ((1, 1, 1), (3, 1, 1)),
                                 ((1, 1, 1), (1, 1, 1))],
                         ids=["体型", "线状", "点状"])
def test_bc_patch_that_is_not_a_face_is_rejected(tmp_path, rng):
    zones = _with_bcs(two_blocks(), "Zone 1", ("odd", "BCWall", rng))
    message = _rejected(tmp_path, zones)
    assert "Zone 1 / odd" in message and "is not a face patch" in message


def test_unsupported_bc_type_is_rejected(tmp_path):
    zones = _with_bcs(two_blocks(), "Zone 1",
                      ("Kmid", "BCSymmetryPlane", ((1, 1, 1), (8, 7, 1))))
    message = _rejected(tmp_path, zones)
    assert "Zone 1 / Kmid" in message and "BCSymmetryPlane" in message and "is not in the supported subset" in message


# ---- 尺寸 ----

def test_short_axis_with_physical_or_periodic_face_is_rejected(tmp_path):
    def box(top_type):
        return replace(block("Zone 1", 8, 7, 6), bcs=(
            ("Ilo", "BCInflow", ((1, 1, 1), (1, 7, 6))),
            ("Ihi", "BCOutflow", ((8, 1, 1), (8, 7, 6))),
            ("Jlo", "BCWall", ((1, 1, 1), (8, 1, 6))),
            ("Jhi", "BCFarfield", ((1, 7, 1), (8, 7, 6))),
            ("Klo", top_type, ((1, 1, 1), (8, 7, 1))),
            ("Khi", top_type, ((1, 1, 6), (8, 7, 6)))))

    message = _rejected(tmp_path, [box("BCFarfield")])
    assert "the k- face of Zone 1 is a physical face, but the k direction has only 6 vertices, at least 7 are needed" in message
    message = _rejected(tmp_path, [box("BCSymmetryPolar")])
    assert "the k- face of Zone 1 is an in-block periodic face, but the k direction has only 6 vertices" in message


def test_cut_with_short_donor_is_rejected(tmp_path):
    small = replace(
        block("Zone 2", 4, 7, 7, origin=(7.0, 0.0, 0.0)),
        bcs=outer_bcs(4, 7, 7, high=("Ihi", "BCOutflow")),
        connections=(ConnSpec("cut", "Zone 1", WHOLE, OUTER),))
    message = _rejected(tmp_path, [two_blocks()[0], small])
    assert "the i+ face of Zone 1 connects to Zone 2 via Zone 1 / cut" in message
    assert "the donor has only 4 vertices along i, at least 5 are needed" in message


# ---- 名字里的连续空格 ----

def test_consecutive_spaces_in_names_survive(tmp_path):
    left, right = two_blocks()
    left = replace(left, name="Zone   1", connections=(
        replace(left.connections[0], name="1to1 cut   1", donor="Zone   2"),))
    right = replace(right, name="Zone   2", connections=(
        replace(right.connections[0], name="1to1 cut   1", donor="Zone   1"),))
    top = _topology(tmp_path, [left, right])
    assert top.interfaces[0].names == ("Zone   1 / 1to1 cut   1",
                                       "Zone   2 / 1to1 cut   1")
    assert "Zone   1 / 1to1 cut   1 <-> Zone   2 / 1to1 cut   1" in top.report
    message = _rejected(tmp_path, _with_record(
        [left, right], "Zone   1", "1to1 cut   1", transform=(1, -2, 3)))
    assert "Zone   1 / 1to1 cut   1" in message
