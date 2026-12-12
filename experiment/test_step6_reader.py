"""第六步的多 zone 读取与写入（U1）。

锁五件事：
  1. 真实文件上按名字选一个 zone 读出来的，和整文件读出来的同一个 zone 逐项相同；
     只有一块的网格用 ``one_zone`` 读，尺寸、坐标轴序、边条和连接都是文件里原样的；
  2. 多 zone 文件按文件顺序返回，名字里的连续空格原样保留；没有 ``Transform`` 节点时
     按 identity；带 ``Periodic_t`` 的连接（跨块的周期接缝，或同块自连接带了它）在
     读取器就拒绝；
  3. ``GridConnectivity_t``、带正厚度的 ``Rind``、多个 Base、非 Structured 的 zone
     各自被拒绝并点名；``zone_metadata`` 不读坐标，也不挑文件结构；
  4. ``Grid/make_cgns_fixture.py`` 的多 zone 写入函数写出的文件读回后，坐标、
     边条和连接与写入的逐位相同；
  5. 显式选一个 zone（V1.0 计划 Step 3.5）：只读名字对得上的那一个，和整文件读出来的逐项
     相同；空名、找不到、重名报错；没选中的 zone 坏了不影响；选中的 zone 带着连接。
"""

import shutil
import sys
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from opencfd_jax.src import mesh_cgns
from opencfd_jax.src.mesh_cgns import CgnsError

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

from functools import partial

from Grid.make_cgns_fixture import _group, build_multizone  # noqa: E402
from step6_support import ConnSpec, block  # noqa: E402

PLATE = REPO / "Grid" / "testcgnstest.cgns"
POISEUILLE = REPO / "Grid" / "fixtures" / "poiseuille_box.cgns"
CFL3D = REPO / "Grid" / "samples" / "multi_hdf5.cgns"


def _two_blocks():
    """左右相邻的两块：左块 6×5×4，右块 5×4×3，中间是一条普通切口。"""
    left = block("Zone 1", 6, 5, 4, bcs=[("Jlo", "BCWall", ((1, 1, 1), (6, 1, 4)))],
                  connections=[ConnSpec("cut", "Zone 2", ((6, 1, 1), (6, 5, 4)),
                                        ((1, 1, 1), (1, 4, 3)))])
    right = block("Zone 2", 5, 4, 3, origin=(5.0, 0.0, 0.0),
                   connections=[ConnSpec("cut", "Zone 1", ((1, 1, 1), (1, 4, 3)),
                                         ((6, 1, 1), (6, 5, 4)))])
    return [left, right]


def _assert_same_zone(a, b):
    assert (a.name, a.vertex_size, a.cell_size) == (b.name, b.vertex_size, b.cell_size)
    assert tuple(a.coords) == tuple(b.coords)
    for key in a.coords:
        assert a.coords[key].dtype == b.coords[key].dtype
        np.testing.assert_array_equal(a.coords[key], b.coords[key])
    assert a.bcs == b.bcs
    assert len(a.connections) == len(b.connections)
    for ca, cb in zip(a.connections, b.connections):
        assert (ca.name, ca.donor_zone, ca.point_range, ca.point_range_donor,
                ca.transform) == (cb.name, cb.donor_zone, cb.point_range,
                                  cb.point_range_donor, cb.transform)


# ---- 1. 单 zone 文件读得一样 ----

@pytest.mark.parametrize("path", [
    pytest.param(PLATE, id="plate"),
    pytest.param(POISEUILLE, id="poiseuille"),
    pytest.param(CFL3D, id="cfl3d",
                 marks=pytest.mark.skipif(not CFL3D.exists(),
                                          reason="CFL3D sample missing")),
])
def test_an_explicit_pick_matches_the_full_read_on_real_files(path):
    """真实文件上（Family 边条、同块自连接、多 zone 的样例），按名字选一个 zone 读出来的，
    和整文件读出来的同一个 zone 逐项相同。"""
    zones = mesh_cgns.read_cgns_zones(path)
    assert zones
    for zone in zones:
        picked = mesh_cgns.read_cgns_zones(path, zone=zone.name)
        assert len(picked) == 1
        _assert_same_zone(picked[0], zone)


# ---- 2. 多 zone 文件的读取 ----

def test_zones_come_in_file_order_with_original_names(tmp_path):
    path = tmp_path / "two.cgns"
    build_multizone(path, [block("Zone  2", 6, 5, 4), block("Zone 1", 5, 4, 3)])
    zones = mesh_cgns.read_cgns_zones(path)
    assert [zone.name for zone in zones] == ["Zone  2", "Zone 1"]
    assert [zone.coords["Axx"].shape for zone in zones] == [(4, 5, 6), (3, 4, 5)]


# ---- 2b. 显式选一个 zone（V1.0 计划 Step 3.5） ----

def test_an_explicit_zone_reads_only_that_zone_and_matches_the_full_read(tmp_path):
    """给 zone 名只读那一个，和整文件读出来的同一个 zone 逐项相同，原名保留；名字归一化：
    两头的空白、名字里的连续空格不算。"""
    path = tmp_path / "two.cgns"
    build_multizone(path, [block("Zone 1", 6, 5, 4), block("Zone  2", 5, 4, 3)])
    whole = mesh_cgns.read_cgns_zones(path)
    for asked, index in (("Zone 1", 0), ("  Zone   1 ", 0), ("Zone 2", 1), ("Zone  2", 1)):
        picked = mesh_cgns.read_cgns_zones(path, zone=asked)
        assert len(picked) == 1
        _assert_same_zone(picked[0], whole[index])
        assert picked[0].name == whole[index].name


def test_an_explicit_zone_must_name_exactly_one_zone(tmp_path):
    """空名、找不到、归一化以后重名都报错，消息里列出文件里的 zone；不选时重名的两个都读。"""
    path = tmp_path / "dup.cgns"
    build_multizone(path, [block("Zone 1", 6, 5, 4), block("Zone  1", 5, 4, 3)])
    assert [zone.name for zone in mesh_cgns.read_cgns_zones(path)] == ["Zone 1", "Zone  1"]
    with pytest.raises(CgnsError, match="the zone name '   ' is empty"):
        mesh_cgns.read_cgns_zones(path, zone="   ")
    with pytest.raises(CgnsError, match="no unique zone 'Zone 9'; the zones are"):
        mesh_cgns.read_cgns_zones(path, zone="Zone 9")
    with pytest.raises(CgnsError, match="no unique zone 'Zone 1'"):      # 归一化后两个都对得上
        mesh_cgns.read_cgns_zones(path, zone="Zone 1")


def test_a_damaged_zone_does_not_block_selecting_another(tmp_path):
    """没选中的 zone 坏了（坐标的形状不对），不影响读选中的那一个；整文件读、或者选中的正是
    坏的那个，都报错。"""
    path, clean = tmp_path / "damaged.cgns", tmp_path / "clean.cgns"
    for target in (path, clean):
        build_multizone(target, [block("Zone 1", 6, 5, 4), block("Zone 2", 5, 4, 3)])
    with h5py.File(path, "r+") as f:
        x = f["Base"]["Zone 2"]["GridCoordinates"]["CoordinateX"]
        del x[" data"]
        x.create_dataset(" data", data=np.zeros((1, 1, 1)))
    with pytest.raises(CgnsError, match="Zone 2"):
        mesh_cgns.read_cgns_zones(path)
    with pytest.raises(CgnsError, match="Zone 2"):
        mesh_cgns.read_cgns_zones(path, zone="Zone 2")
    _assert_same_zone(mesh_cgns.read_cgns_zones(path, zone="Zone 1")[0],
                      mesh_cgns.read_cgns_zones(clean)[0])


def test_the_selected_zone_keeps_its_connections_and_the_topology_names_the_missing_donor(tmp_path):
    """选中的 zone 带着通往别的 zone 的连接：读取器照读，拓扑校验报出缺的供体。只有同块
    自连接（块内周期）的 zone 选出来，拓扑照常过。"""
    from opencfd_jax.src import multiblock
    path = tmp_path / "two.cgns"
    build_multizone(path, _two_blocks())
    [left] = mesh_cgns.read_cgns_zones(path, zone="Zone 1")
    assert [conn.donor_zone for conn in left.connections] == ["Zone 2"]
    with pytest.raises(CgnsError, match=r"donor zone 'Zone 2' does not exist; the zones in the file "
                                         r"are \['Zone 1'\]"):
        multiblock.build_topology((left,))
    [box] = mesh_cgns.read_cgns_zones(POISEUILLE, zone="Zone 1")
    topology = multiblock.build_topology((box,))
    assert len(topology.interfaces) == 0 and box.name == "Zone 1"


CROSS_SEAM = ("Zone 1/cut carries Periodic_t, a periodic seam across blocks; not supported, "
              "periodicity must stay in the same block (BCSymmetryPolar with its + and - faces "
              "paired on the same axis, or a same-block 1to1 self-connection)")
SELF_WITH_PERIODIC = ("Zone 1/self is a same-block self-connection but carries Periodic_t; "
                      "write the in-block periodic directly as a 1to1 self-connection, "
                      "without Periodic_t")
PERIODIC_RANGES = (((6, 1, 1), (6, 4, 3)), ((1, 1, 1), (1, 4, 3)))
TRANSLATION = {"Translation": (0.0, 0.0, 3.0)}


def test_periodic_connection_is_rejected_by_the_reader(tmp_path):
    """带 ``Periodic_t`` 的连接读取器就拒，消息点名那条连接：跨块的说它是周期接缝，
    同块自连接的说块内周期不带它。"""
    path = tmp_path / "cross.cgns"
    build_multizone(path, [
        block("Zone 1", 6, 4, 3, connections=[
            ConnSpec("cut", "Zone 2", *PERIODIC_RANGES, periodic=TRANSLATION)]),
        block("Zone 2", 5, 4, 3)])
    with pytest.raises(CgnsError) as info:
        mesh_cgns.read_cgns_zones(path)
    assert str(info.value) == CROSS_SEAM
    path = tmp_path / "self.cgns"
    build_multizone(path, [
        block("Zone 1", 6, 4, 3, connections=[
            ConnSpec("self", "Zone 1", *PERIODIC_RANGES, periodic=TRANSLATION)])])
    with pytest.raises(CgnsError) as info:
        mesh_cgns.read_cgns_zones(path)
    assert str(info.value) == SELF_WITH_PERIODIC


def test_periodic_node_is_recognized_by_its_label_wherever_it_hangs(tmp_path):
    """节点按 label 认，不按名字：``Periodic_t`` 不在标准位置（直接挂在连接下）、
    名字也不叫 Periodic 的，照样拒。"""
    path = tmp_path / "direct.cgns"
    build_multizone(path, [
        block("Zone 1", 6, 4, 3, connections=[ConnSpec("cut", "Zone 2", *PERIODIC_RANGES)]),
        block("Zone 2", 5, 4, 3)])
    with h5py.File(path, "a") as f:
        node = f["Base/Zone 1/ZoneGridConnectivity/cut"]
        node.create_group("shift").attrs["label"] = np.bytes_("Periodic_t")
    with pytest.raises(CgnsError) as info:
        mesh_cgns.read_cgns_zones(path)
    assert str(info.value) == CROSS_SEAM


def test_containers_are_found_by_type_not_by_name(tmp_path):
    """边条和连接的容器按类型找，不看名字（CGNS 允许 ZoneGridConnectivity_t 不止一个、
    名字不固定）：容器改了名、连接分在两个容器里，照样都读到；藏在改名容器里的周期连接
    照样拒（sol 第 5 轮）。"""
    left, right = _two_blocks()
    self_pair = (ConnSpec("self k-", "Zone 1", ((1, 1, 1), (6, 5, 1)), ((1, 1, 4), (6, 5, 4))),
                 ConnSpec("self k+", "Zone 1", ((1, 1, 4), (6, 5, 4)), ((1, 1, 1), (6, 5, 1))))
    path = tmp_path / "renamed.cgns"
    build_multizone(path, [replace(left, connections=left.connections + self_pair), right])
    with h5py.File(path, "a") as f:
        zone = f["Base/Zone 1"]
        zone.move("ZoneBC", "BCs")                       # 改名，类型标记还在
        zone.move("ZoneGridConnectivity", "Connectivity1")
        second = zone.create_group("Connectivity2")
        second.attrs["label"] = np.bytes_("ZoneGridConnectivity_t")
        zone.move("Connectivity1/self k+", "Connectivity2/self k+")
    zone, _ = mesh_cgns.read_cgns_zones(path)
    assert [bc.name for bc in zone.bcs] == ["Jlo"]
    assert [conn.name for conn in zone.connections] == ["cut", "self k-", "self k+"]

    periodic = [replace(left, connections=(
        replace(left.connections[0], periodic=TRANSLATION),)), right]
    path = tmp_path / "periodic-renamed.cgns"
    build_multizone(path, periodic)
    with h5py.File(path, "a") as f:
        f["Base/Zone 1"].move("ZoneGridConnectivity", "Connectivity1")
    with pytest.raises(CgnsError) as info:
        mesh_cgns.read_cgns_zones(path)
    assert str(info.value) == CROSS_SEAM


def test_connection_without_transform_node_reads_identity(tmp_path):
    ranges = (((6, 1, 1), (6, 4, 3)), ((1, 1, 1), (1, 4, 3)))
    path = tmp_path / "transform.cgns"
    build_multizone(path, [
        block("Zone 1", 6, 4, 3, connections=[
            ConnSpec("bare", "Zone 2", *ranges),
            ConnSpec("identity", "Zone 2", *ranges, transform=(1, 2, 3)),
            ConnSpec("swapped", "Zone 2", *ranges, transform=(2, 1, 3))]),
        block("Zone 2", 5, 4, 3)])
    bare, identity, swapped = mesh_cgns.read_cgns_zones(path)[0].connections
    assert (bare.transform, identity.transform) == ((1, 2, 3), (1, 2, 3))
    assert swapped.transform == (2, 1, 3)


# ---- 3. 拒绝与元数据 ----

_add_node = partial(_group, track_times=False)      # 建组、贴 label，可选写 data


def _zone_groups(f, base="Base"):
    import h5py

    return [obj for obj in f[base].values()
            if isinstance(obj, h5py.Group)
            and obj.attrs.get("label") == b"Zone_t"]


def _damaged(tmp_path, mutate):
    """写一个合法的两块文件，按 ``mutate`` 改坏一处，返回路径。"""
    import h5py

    path = tmp_path / "damaged.cgns"
    build_multizone(path, _two_blocks())
    with h5py.File(path, "r+") as f:
        mutate(f)
    return path


def test_general_connectivity_is_rejected_by_name(tmp_path):
    path = _damaged(tmp_path, lambda f: _add_node(
        f["Base/Zone 1/ZoneGridConnectivity"], "abutting", "GridConnectivity_t"))
    with pytest.raises(CgnsError, match="Zone 1/abutting.*is a general connection"):
        mesh_cgns.read_cgns_zones(path)


def test_positive_rind_is_rejected_by_name(tmp_path):
    def mutate(f):
        _add_node(f["Base/Zone 2/GridCoordinates"], "Rind", "Rind_t",
                  [1, 0, 0, 1, 0, 0])

    path = _damaged(tmp_path, mutate)
    with pytest.raises(CgnsError, match="Zone 2/GridCoordinates.*Rind"):
        mesh_cgns.read_cgns_zones(path)


def test_several_bases_are_rejected_by_name(tmp_path):
    path = _damaged(tmp_path, lambda f: _add_node(
        f, "Base 2", "CGNSBase_t", [3, 3]))
    with pytest.raises(CgnsError, match="2 CGNSBase_t nodes.*Base 2"):
        mesh_cgns.read_cgns_zones(path)



def test_the_readers_raise_only_cgns_errors_on_damaged_files(tmp_path):
    """两个公开读取器（``read_cgns_zones``、``zone_metadata``）只抛 ``CgnsError``。残缺的方式枚举不完，这里列的是实际被找到过
    会漏出裸异常的四种：Base 缺维数数据、根下有悬空链接、标成 Base 的节点是标量
    数据集、zone 名含非 UTF-8 的字节。``read_cgns_zones`` 对四种都报错；``zone_metadata``
    不查 Base 的维数、跳过悬空的链接，所以前两种它不报错，只是不许抛别的异常。"""
    import h5py

    def without_base_data(f):
        del f["Base"][" data"]

    def with_root_link(f):
        f["nowhere"] = h5py.SoftLink("/no/such/node")

    def with_scalar_base(f):
        node = f.create_dataset("Extra", data=3)
        node.attrs["label"] = np.bytes_("CGNSBase_t")

    def with_odd_zone_name(f):
        f["Base"].move("Zone 2", b"zone\xff\xfe")

    for mutate in (without_base_data, with_root_link, with_scalar_base,
                   with_odd_zone_name):
        path = _damaged(tmp_path, mutate)
        with pytest.raises(CgnsError):
            mesh_cgns.read_cgns_zones(path)
        try:
            mesh_cgns.zone_metadata(path)
        except CgnsError:
            pass


def test_unstructured_zone_is_rejected_by_name(tmp_path):
    def mutate(f):
        node = f["Base/Zone 2/ZoneType"]
        del node[" data"]
        node.create_dataset(
            " data", data=np.frombuffer(b"Unstructured", dtype=np.int8))

    path = _damaged(tmp_path, mutate)
    with pytest.raises(CgnsError, match="Zone 2.*Unstructured"):
        mesh_cgns.read_cgns_zones(path)


def test_zone_metadata_skips_coordinates_and_file_structure(tmp_path):
    import h5py

    path = tmp_path / "no_x.cgns"
    shutil.copyfile(PLATE, path)
    with h5py.File(path, "r+") as f:
        del _zone_groups(f)[0]["GridCoordinates/CoordinateX"]
    meta, = mesh_cgns.zone_metadata(path)
    assert (meta.name, meta.zone_type, meta.vertex_size) == ("blk-1", "Structured",
                                                             (100, 40, 40))
    assert meta.cell_size == (99, 39, 39)
    with pytest.raises(CgnsError, match="CoordinateX"):
        mesh_cgns.read_cgns_zones(path)


def test_zone_metadata_reports_every_zone_in_file_order(tmp_path):
    """按文件顺序列出每个 zone。内容有问题的 zone 不报错：原因记进 ``problem``，
    读不出的尺寸是 None；原因与读取器的报错是同一句话。"""
    import h5py

    specs = [block("Zone  2", 6, 5, 4), block("Zone 1", 5, 4, 3), block("Zone 3", 5, 4, 3)]

    def damage(f):
        node = f["Base/Zone 1/ZoneType"]
        del node[" data"]
        node.create_dataset(
            " data", data=np.frombuffer(b"Unstructured", dtype=np.int8))
        third = f["Base/Zone 3"]
        del third[" data"]
        third.create_dataset(" data", data=np.array([[5], [4], [0]], dtype=np.int32))

    path, single_base = tmp_path / "meta.cgns", tmp_path / "one-base.cgns"
    for target in (path, single_base):
        build_multizone(target, specs)
    with h5py.File(path, "r+") as f:
        damage(f)
        _add_node(f, "Base 2", "CGNSBase_t", [3, 3])     # 元数据不挑文件结构，两个 Base 照样列
    with h5py.File(single_base, "r+") as f:
        damage(f)
    good, unstructured, misshapen = mesh_cgns.zone_metadata(path)
    assert (good.name, good.zone_type, good.vertex_size, good.cell_size, good.problem) == (
        "Zone  2", "Structured", (6, 5, 4), (5, 4, 3), None)
    assert (unstructured.name, unstructured.zone_type, unstructured.vertex_size) == (
        "Zone 1", "Unstructured", None)
    assert unstructured.problem == "Zone 1: ZoneType='Unstructured'; only Structured is supported"
    assert (misshapen.name, misshapen.vertex_size, misshapen.problem) == (
        "Zone 3", None, "Zone 3: the Zone_t data needs shape (3,3), got (3, 1)")
    with pytest.raises(CgnsError) as info:        # 读取器对同一个 zone 的报错（读取器只认单个 Base）
        mesh_cgns.read_cgns_zones(single_base, zone="Zone 1")
    assert str(info.value) == unstructured.problem


# ---- 4. 写入器的往返 ----

def _zero_based(rng):
    """把写入时用的 1-based 闭区间换成读取器返回的 0-based 闭区间。"""
    return (tuple(x - 1 for x in rng[0]), tuple(x - 1 for x in rng[1]))


def test_writer_round_trip_is_bitwise(tmp_path):
    conns = [ConnSpec("cut", "Zone 2", ((6, 1, 1), (6, 5, 4)),
                      ((1, 1, 1), (1, 4, 3)))]
    zones = [
        block("Zone 1", 6, 5, 4, bcs=[
            ("Jlo", "BCWall", ((1, 1, 1), (6, 1, 4))),
            ("Ilo", "BCInflow", ((1, 1, 1), (1, 5, 4)))], connections=conns),
        block("Zone 2", 5, 4, 3, origin=(5.0, 0.0, 0.0), bcs=[
            ("Jhi", "BCFarfield", ((1, 4, 1), (5, 4, 3)))]),
    ]
    path = tmp_path / "round.cgns"
    build_multizone(path, zones)
    read = mesh_cgns.read_cgns_zones(path)
    assert [zone.name for zone in read] == ["Zone 1", "Zone 2"]
    assert [(z.vertex_size, z.cell_size) for z in read] == [
        ((6, 5, 4), (5, 4, 3)), ((5, 4, 3), (4, 3, 2))]
    for spec, zone in zip(zones, read):
        for key, value in spec.coords.items():
            assert zone.coords[key].dtype == np.float64
            np.testing.assert_array_equal(zone.coords[key], value)
        assert [(b.name, b.bc_type, b.point_range) for b in zone.bcs] == [
            (name, bc_type, _zero_based(rng)) for name, bc_type, rng in spec.bcs]
        assert [(c.name, c.donor_zone, c.point_range, c.point_range_donor,
                 c.transform) for c in zone.connections] == [
            (c.name, c.donor, _zero_based(c.point_range),
             _zero_based(c.point_range_donor), (1, 2, 3))
            for c in spec.connections]


# ---- 5. 只有一块的网格：one_zone ----

def test_one_zone_reads_the_fixture_as_it_is():
    """顶点尺寸和单元尺寸差 1；坐标是顶点心的 (nk, nj, ni) 序；两条壁面边条、四条同块的
    identity 自连接（原来 Step 4 的单块读取器盯着这几样，V1.0 计划 Step 3.5 并到这里）。"""
    zone = mesh_cgns.one_zone(POISEUILLE)
    assert zone.name == "Zone 1"
    assert zone.vertex_size == (16, 16, 8)
    assert zone.cell_size == (15, 15, 7)
    dx = 2.0 * np.pi / zone.ni
    dz = 2.0 * np.pi / zone.ni
    dy = 1.0 / zone.nj
    assert zone.coords["Axx"].shape == (zone.nk, zone.nj, zone.ni)
    assert zone.coords["Axx"][0, 0, 0] == pytest.approx(0.5 * dx)
    assert zone.coords["Axx"][0, 0, -1] == pytest.approx((zone.ni - 0.5) * dx)
    assert zone.coords["Ayy"][0, 0, 0] == pytest.approx(0.5 * dy)
    assert zone.coords["Azz"][0, 0, 0] == pytest.approx(0.0)
    assert zone.coords["Azz"][-1, 0, 0] == pytest.approx((zone.nk - 1) * dz)
    assert {b.bc_type for b in zone.bcs} == {"BCWall"}
    assert {b.name for b in zone.bcs} == {"Jhi", "Jlo"}
    assert len(zone.connections) == 4
    for conn in zone.connections:
        assert conn.donor_zone == zone.name
        assert conn.transform == (1, 2, 3)


def test_one_zone_picks_by_normalized_name_and_refuses_to_guess(tmp_path):
    """给名字时两头的空白、名字里的连续空格不算，找不到报错；文件里不止一个 zone 又没给
    名字时报错，不悄悄拿第一个。"""
    assert mesh_cgns.one_zone(POISEUILLE, zone="  Zone   1 ").name == "Zone 1"
    with pytest.raises(CgnsError, match="no unique zone"):
        mesh_cgns.one_zone(POISEUILLE, zone="missing")
    path = tmp_path / "two.cgns"
    build_multizone(path, [block("Zone 1", 6, 5, 4), block("Zone 2", 5, 4, 3)])
    with pytest.raises(CgnsError, match=r"has 2 zones: \['Zone 1', 'Zone 2'\]; give the zone name"):
        mesh_cgns.one_zone(path)
    assert mesh_cgns.one_zone(path, zone="Zone 2").name == "Zone 2"


def test_one_zone_reports_a_missing_file_as_a_cgns_error(tmp_path):
    with pytest.raises(CgnsError, match="cannot open"):
        mesh_cgns.one_zone(tmp_path / "missing.cgns")


def test_one_zone_rejects_a_periodic_property_nested_under_a_1to1(tmp_path):
    """GridConnectivityProperty/Periodic 层级不许漏检（曾只查直接子节点）。"""
    path = tmp_path / "neg.cgns"
    shutil.copyfile(POISEUILLE, path)
    with h5py.File(path, "r+") as f:
        node = f["Base/Zone 1/ZoneGridConnectivity/1to1Ilo"]
        prop = node.create_group("GridConnectivityProperty")
        prop.attrs["label"] = np.bytes_("GridConnectivityProperty_t")
        per = prop.create_group("Periodic")
        per.attrs["label"] = np.bytes_("Periodic_t")
    with pytest.raises(CgnsError, match="Periodic_t"):
        mesh_cgns.one_zone(path)


def test_the_fixture_assembles_with_periodic_wall_faces_and_uniform_metrics():
    """fixture 装配出来：六面依次是周期、周期、壁面、壁面、周期、周期；度量里固定内点的
    Ajac 在均匀网格上等于解析值（原来 Step 4 的适配器盯着这两样）。"""
    import step6_support as support
    from opencfd_jax.src.axes import SIDES
    assert support.face_kinds(POISEUILLE) == list(zip(
        SIDES, ("periodic", "periodic", "wall", "wall", "periodic", "periodic")))
    zone = mesh_cgns.one_zone(POISEUILLE)
    state = support.single_state(support.external_flow_args(POISEUILLE))
    grid = state.desc.grid
    assert (grid.ni, grid.nj, grid.nk) == (16, 16, 8)
    dx = 2.0 * np.pi / zone.ni
    dy = 1.0 / zone.nj
    dz = 2.0 * np.pi / zone.ni
    ajar = np.asarray(state.desc.metrics["Ajac"])
    assert ajar.shape == (zone.nk + 8, zone.nj + 8, zone.ni + 8)
    assert ajar[4, 4, 4] == pytest.approx(1.0 / (dx * dy * dz), rel=2e-3)


@pytest.mark.skipif(not CFL3D.exists(), reason="CFL3D sample missing")
def test_the_real_sample_is_read_with_its_bc_types_kept():
    """真实样例的边条类型原样读出（``BCSymmetryPlane`` 不过滤）；能不能算由拓扑校验说了算
    （见 test_step6_topology）。"""
    zone, = mesh_cgns.read_cgns_zones(CFL3D, zone="Zone 1")
    assert zone.vertex_size == (2, 123, 25)
    assert zone.cell_size == (1, 122, 24)
    types = {b.name: b.bc_type for b in zone.bcs}
    assert types["Jlo_Seg   1"] == "BCFarfield"
    assert types["Ilo_Seg   1"] == "BCSymmetryPlane"
    assert any(set(c.point_range_donor) == {(0, 122, 0), (1, 98, 0)}
               for c in zone.connections)
