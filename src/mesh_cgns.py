"""HDF5/CGNS 结构网格的读取。

- ``read_cgns_zones`` 把一个文件的 zone 按文件顺序读成 ``CgnsZone``（坐标、边条、1to1
  连接），只做结构校验；给了 ``zone`` 就只读名字对得上的那一个。连接是否配对、范围和
  坐标是否对得上、边条能不能算，由 ``multiblock.build_topology`` 的拓扑校验负责。V1.0 计划
  Step 3.5 起一个 zone 和多个 zone 的文件都走这一个读取器。
- ``one_zone`` 读只有一块的网格：恰好一个 zone，或者显式选一个。
- ``zone_metadata`` 只读 zone 的名字、类型和尺寸，不读坐标；入口用它选 zone。

只支持三维 Structured zone、顶点坐标（``GridLocation=Vertex``）和 ``GridConnectivity1to1_t``；
``Periodic_t``（jisen 2026-11-29 定：两个对应的周期面分属两块的周期接缝全局不支持，周期
要留在同一个块内）、``CellCenter``、``Rind``、``PointList``、一般的 ``GridConnectivity_t``
在读取器就拒绝。边条类型原样读出；远场来流状态不来自 CGNS 文件（不解析 ``BCDataSet``），
由算例侧提供。
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .axes import AXIS_NAMES, side_axis
from .boundary import (FARFIELD, INFLOW, NONREFLECTING, OUTFLOW, PERIODIC,
                       WALL)
from .boundary import dif_band
from .mesh_data import FaceBoundary

_BC_OUTFLOW = ("BCExtrapolate", "BCOutflow", "BCOutflowSubsonic")
# 项目约定：BCOutflowSupersonic 表示原码 NON_REFLETION 口径的无反射出口。
# SIDS 字面是"全部外推"，与此不同；零梯度出流用 outflow 加 outlet_ghost=copy。
_BC_NONREFLECTING = ("BCOutflowSupersonic",)
_BC_WALL = ("BCWall",)
_BC_SYMMETRY = ("BCSymmetryPolar",)
_BC_INFLOW = ("BCInflow",)
_BC_FARFIELD = ("BCFarfield",)

class CgnsError(ValueError):
    """CGNS 结构、索引或执行子集错误；消息带 zone/patch 名。"""


@dataclass(frozen=True)
class CgnsBC:
    """一个 ``ZoneBC_t`` 下的 ``BC_t`` 原始 patch。"""

    name: str
    bc_type: str
    point_range: tuple[tuple[int, int, int], tuple[int, int, int]]
    family: str | None = None
    original_type: str | None = None


@dataclass(frozen=True)
class CgnsZoneMeta:
    """``Zone_t`` 节点的名字、类型和尺寸；不读坐标。

    入口判定用 ``problem``：zone 不是 ``Structured``、或尺寸读不出来时，它记着原因，
    与读取器的报错是同一句话；这时读不出的那几项是 None。
    """

    name: str
    zone_type: str | None
    vertex_size: tuple[int, int, int] | None
    cell_size: tuple[int, int, int] | None
    problem: str | None = None


@dataclass(frozen=True)
class CgnsConnection:
    """一个 ``GridConnectivity1to1_t``；索引已转为 0-based 闭区间。"""

    name: str
    donor_zone: str
    point_range: tuple[tuple[int, int, int], tuple[int, int, int]]
    point_range_donor: tuple[tuple[int, int, int], tuple[int, int, int]]
    transform: tuple[int, int, int]


@dataclass(frozen=True)
class CgnsZone:
    """一个结构化 CGNS zone 的原始读取结果。

    ``vertex_size`` 保持 CGNS 的 ``(ni,nj,nk)`` 顺序；``coords`` 的数组按
    ``(nk,nj,ni)`` 存放，与仓库现有计算轴序一致。
    """

    name: str
    vertex_size: tuple[int, int, int]
    cell_size: tuple[int, int, int]
    coords: Mapping[str, np.ndarray]
    bcs: tuple[CgnsBC, ...]
    connections: tuple[CgnsConnection, ...]

    @property
    def ni(self) -> int:
        """计算 i 方向离散点数。"""
        return self.vertex_size[0]

    @property
    def nj(self) -> int:
        """计算 j 方向离散点数。"""
        return self.vertex_size[1]

    @property
    def nk(self) -> int:
        """计算 k 方向离散点数。"""
        return self.vertex_size[2]


def _label(obj) -> str:
    """读 h5py 节点的 ``label`` 属性并统一成字符串。"""
    raw = obj.attrs.get("label")
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def _text(group) -> str:
    """读 CGNS 字符串节点（``data`` 可能是 int8/bytes/str）。"""
    data = group[" data"][()]
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace").strip()
    arr = np.asarray(data)
    if arr.dtype.kind in ("S", "U"):
        return str(arr.item() if arr.size == 1 else arr.tobytes()).strip()
    if arr.dtype.kind in ("i", "u"):
        return bytes(arr.astype(np.int8).ravel()).decode(
            "utf-8", errors="replace").strip()
    raise CgnsError(f"cannot decode the data of {group.name} into a string: {data!r}")


def _data(group) -> np.ndarray:
    """读节点下的 `` data`` dataset。"""
    if " data" not in group:
        raise CgnsError(f"{group.name} is missing the ' data' dataset")
    return np.asarray(group[" data"][()])


def _range(value, name: str, positive: bool = True
           ) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """把 SIDS 的 1-based ``IndexRange_t`` 转成 0-based 闭区间。

    ``positive=False`` 时不查下标非正，留给拓扑校验按范围越界报（它要先报
    ``Transform``）；形状不对仍然在这里报。
    """
    arr = np.asarray(value, dtype=np.int64)
    if arr.shape != (2, 3):
        raise CgnsError(f"{name} needs a (2,3) PointRange, got {arr.shape}")
    if positive and np.any(arr < 1):
        raise CgnsError(f"{name}: PointRange contains non-positive indices: {arr.tolist()}")
    lo = tuple(int(v) - 1 for v in arr[0])
    hi = tuple(int(v) - 1 for v in arr[1])
    return lo, hi


def check_extent(lo, hi, vertex, name: str) -> None:
    """确认 PointRange 落在 ``VertexSize`` 内；允许 donor 范围倒序。"""
    for axis, (a, b, n) in enumerate(zip(lo, hi, vertex)):
        amin, amax = min(a, b), max(a, b)
        if amax >= n or amin < 0:
            raise CgnsError(
                f"{name}: PointRange {lo}..{hi} exceeds the {AXIS_NAMES[axis]} vertex count {n}")


def face_axes(lo, hi):
    """有向范围是一个面片时返回 (法向轴, 切向轴, 切向轴)，否则返回 None。

    点状、线状、体型的范围都不是面片。面片可以是整面，也可以是整面的一部分。
    """
    flat = [axis for axis in range(3) if lo[axis] == hi[axis]]
    if len(flat) != 1:
        return None
    tangential = [axis for axis in range(3) if axis != flat[0]]
    return flat[0], tangential[0], tangential[1]


def side_of_face(axis, lo, vertex) -> str | None:
    """面片落在块的哪个侧面（``i-`` 等）；落在内部时返回 None。"""
    if lo[axis] == 0:
        return AXIS_NAMES[axis] + "-"
    if lo[axis] == vertex[axis] - 1:
        return AXIS_NAMES[axis] + "+"
    return None


def face_boundary(side: str, kind: str, detail: str) -> FaceBoundary:
    """按 CGNS 的边界种类造一个整面描述。

    通用边界都由鬼层填充执行，边界带按 kind 派生（壁面和远场开带，其余不开）。
    """
    return FaceBoundary(side=side, axis=side_axis(side), kind=kind,
                        executor="halo", dif_band=dif_band(kind, "halo"),
                        detail=detail)


def _check_location(group, name: str) -> None:
    """拒绝网格/BC 上的 ``CellCenter``、``Rind>0`` 和 ``PointList``。"""
    if "GridLocation" in group:
        loc = _text(group["GridLocation"])
        if loc != "Vertex":
            raise CgnsError(
                f"{name}: GridLocation={loc!r}; only Vertex is accepted")
    if "Rind" in group:
        rind = np.asarray(group["Rind"][" data"][()], dtype=np.int64)
        if np.any(rind > 0):
            raise CgnsError(f"{name}: Rind={rind.tolist()}; ghost cell data is not accepted")
    if "PointList" in group:
        raise CgnsError(f"{name} uses PointList; only PointRange is accepted")


def _check_periodic(node, name: str, same_zone: bool) -> None:
    """拒绝带 ``Periodic_t`` 的 1to1 连接。

    两个对应的周期面分属两块（跨块的周期接缝）求解器不支持，全局拒绝（jisen
    2026-11-29 定）。同块自连接也不带它：块内周期直接写 1to1 自连接。节点按 label
    认：标准位置是 GridConnectivity1to1_t → GridConnectivityProperty_t → Periodic_t，
    直接挂在连接下的同样拒绝；只查直接子节点会漏检（2026-11-23 复审）。
    """
    under = [*node.values(), *(v for prop in node.values()
                               if _label(prop) == "GridConnectivityProperty_t"
                               for v in prop.values())]
    if not any(_label(v) == "Periodic_t" for v in under):
        return
    if same_zone:
        raise CgnsError(
            f"{name} is a same-block self-connection but carries Periodic_t; write the in-block "
            "periodic directly as a 1to1 self-connection, without Periodic_t")
    raise CgnsError(
        f"{name} carries Periodic_t, a periodic seam across blocks; not supported, periodicity "
        f"must stay "
        "in the same block (BCSymmetryPolar with its + and - faces paired on the same axis, or a "
        "same-block 1to1 self-connection)")


def _decode_zone_data(arr: np.ndarray, zone_name: str):
    """解析 ``Zone_t`` 的 ``[VertexSize, CellSize, VertexSizeBoundary]``。"""
    arr = np.asarray(arr, dtype=np.int64)
    if arr.shape != (3, 3):
        raise CgnsError(
            f"{zone_name}: the Zone_t data needs shape (3,3), got {arr.shape}")
    vertex = tuple(int(v) for v in arr[0])
    cell = tuple(int(v) for v in arr[1])
    if any(v <= 1 for v in vertex):
        raise CgnsError(f"{zone_name}: VertexSize={vertex}; only 3D zones are supported")
    if tuple(c + 1 for c in cell) != vertex:
        raise CgnsError(
            f"{zone_name}: CellSize={cell} and VertexSize={vertex} do not differ by +1")
    return vertex, cell


def _under(zone, label: str) -> list:
    """``zone`` 下所有类型为 ``label`` 的容器里的子节点，合在一起。

    容器按节点类型找，不看名字：CGNS 允许 ``ZoneGridConnectivity_t`` 不止一个、名字不固定
    （SIDS 的 Zone_t 把它列为可多个的列表），按名字找会漏掉改了名的容器，里面的连接连
    带着周期标记也查不到（sol 第 5 轮）。
    """
    return [node for container in zone.values() if _label(container) == label
            for node in container.values()]


def _read_bcs(zone, vertex, zone_name: str) -> tuple[CgnsBC, ...]:
    """读取 ``ZoneBC_t`` 下所有 BC 原始 patch。"""
    bcs = []
    for node in _under(zone, "ZoneBC_t"):
        if _label(node) != "BC_t":
            continue
        name = node.name.rsplit("/", 1)[-1]
        _check_location(node, f"{zone_name}/{name}")
        if "PointRange" not in node:
            raise CgnsError(f"{zone_name}/{name} is missing PointRange")
        bc_type = _text(node)
        original_type = bc_type
        family = None
        if bc_type == "FamilySpecified":
            family_nodes = [v for v in node.values() if _label(v) == "FamilyName_t"]
            if len(family_nodes) != 1:
                raise CgnsError(f"{zone_name}/{name}: FamilySpecified needs a unique FamilyName")
            family = _text(family_nodes[0])
            base = zone.parent
            if family not in base or _label(base[family]) != "Family_t":
                raise CgnsError(f"{zone_name}/{name}: Family {family!r} not found")
            family_bcs = [v for v in base[family].values() if _label(v) == "FamilyBC_t"]
            if len(family_bcs) != 1:
                raise CgnsError(f"{zone_name}/{name}: Family {family!r} needs a unique FamilyBC")
            bc_type = _text(family_bcs[0])
        lo, hi = _range(_data(node["PointRange"]), f"{zone_name}/{name}")
        check_extent(lo, hi, vertex, f"{zone_name}/{name}")
        bcs.append(CgnsBC(name=name, bc_type=bc_type, point_range=(lo, hi),
                          family=family, original_type=original_type))
    return tuple(bcs)


def _read_connections(zone, zone_name: str) -> tuple[CgnsConnection, ...]:
    """读取 ``ZoneGridConnectivity_t`` 下所有 1to1 连接。

    范围不在这里验界：供体可以是别的块，它的尺寸这里不知道；接收范围的下标非正、
    越界也留给拓扑校验，让它排在 ``Transform`` 之后报（方案 KTD3）。
    """
    out = []
    for node in _under(zone, "ZoneGridConnectivity_t"):
        if _label(node) == "GridConnectivity_t":
            raise CgnsError(
                f"{zone_name}/{node.name.rsplit('/', 1)[-1]} is a general connection; "
                "only GridConnectivity1to1_t is supported")
        if _label(node) != "GridConnectivity1to1_t":
            continue
        name = node.name.rsplit("/", 1)[-1]
        _check_location(node, f"{zone_name}/{name}")
        if "PointRange" not in node or "PointRangeDonor" not in node:
            raise CgnsError(f"{zone_name}/{name} is missing PointRange/PointRangeDonor")
        donor = _text(node)
        _check_periodic(node, f"{zone_name}/{name}", donor.strip() == zone_name)
        lo, hi = _range(_data(node["PointRange"]), f"{zone_name}/{name}", positive=False)
        dlo, dhi = _range(_data(node["PointRangeDonor"]),
                          f"{zone_name}/{name}/PointRangeDonor", positive=False)
        transform = (1, 2, 3)
        if "Transform" in node:
            raw = np.asarray(node["Transform"][" data"][()], dtype=np.int64)
            if raw.shape != (3,):
                raise CgnsError(
                    f"{zone_name}/{name}: Transform needs 3 integers, got {raw.shape}")
            transform = tuple(int(v) for v in raw)
        out.append(CgnsConnection(
            name=name, donor_zone=donor.strip(), point_range=(lo, hi),
            point_range_donor=(dlo, dhi), transform=transform))
    return tuple(out)


def _read_coords(zone, vertex, zone_name: str) -> Mapping[str, np.ndarray]:
    """读取 ``CoordinateX/Y/Z`` 并转成 ``(nk,nj,ni)``。"""
    if "GridCoordinates" not in zone:
        raise CgnsError(f"{zone_name} is missing GridCoordinates")
    coord = zone["GridCoordinates"]
    _check_location(coord, f"{zone_name}/GridCoordinates")
    arrays = {}
    for key, name in (("Axx", "CoordinateX"), ("Ayy", "CoordinateY"),
                      ("Azz", "CoordinateZ")):
        if name not in coord:
            raise CgnsError(f"{zone_name}/GridCoordinates is missing {name}")
        arr = _data(coord[name])
        expect = (vertex[2], vertex[1], vertex[0])
        if arr.shape != expect:
            raise CgnsError(
                f"{zone_name}/{name} shape={arr.shape}, expected (nk,nj,ni)={expect}")
        arrays[key] = np.asarray(arr, dtype=np.float64)
        arrays[key].setflags(write=False)
    return MappingProxyType(arrays)


def _open(path):
    """以只读方式打开 CGNS/HDF5 文件，由调用方关闭；打不开转成 ``CgnsError``。"""
    import h5py

    try:
        return h5py.File(str(path), "r")
    except (OSError, ValueError) as exc:
        raise CgnsError(f"cannot open the HDF5/CGNS file {path}: {exc}") from exc


def _check_base(base) -> None:
    """确认 ``CGNSBase_t`` 是三维的。"""
    dims = np.asarray(base[" data"][()], dtype=np.int64)
    if dims.shape != (2,) or tuple(int(v) for v in dims) != (3, 3):
        raise CgnsError(
            f"{base.name}: CellDimension/PhysicalDimension={dims.tolist()}; "
            "only 3D is supported")


def _bases(handle, path) -> list:
    """列出 ``CGNSBase_t``，并确认都是三维。"""
    bases = [obj for obj in handle.values() if _label(obj) == "CGNSBase_t"]
    if not bases:
        raise CgnsError(f"{path} is missing CGNSBase_t")
    for base in bases:
        _check_base(base)
    return bases


def _structured_problem(zone_name: str, zone_type: str) -> str:
    """zone 不是 ``Structured`` 时的报错句子；读取器和入口判定共用。"""
    return f"{zone_name}: ZoneType={zone_type!r}; only Structured is supported"


def _zone_header(node) -> CgnsZoneMeta:
    """读 ``Zone_t`` 的名字、尺寸和类型。"""
    name = _zone_name(node)
    vertex, cell = _decode_zone_data(_data(node), name)
    if "ZoneType" not in node:
        raise CgnsError(f"{name} is missing ZoneType")
    return CgnsZoneMeta(name=name, zone_type=_text(node["ZoneType"]),
                        vertex_size=vertex, cell_size=cell)


def _zone_header_or_problem(node) -> CgnsZoneMeta:
    """入口用的宽松版：读不出尺寸或类型、不是 ``Structured`` 时不在这里报错，
    把原因记进 ``problem``，由入口在放行校验以后报。

    节点残缺的方式很多（数据集被删、写成了组、引用了不存在的外部文件），逐种枚举
    异常类型堵不住，所以这里一律接住。严格读取走 :func:`_zone_header`。
    """
    name = _zone_name(node)
    try:
        zone_type = _text(node["ZoneType"]) if "ZoneType" in node else None
        if zone_type is not None and zone_type != "Structured":
            return CgnsZoneMeta(name=name, zone_type=zone_type, vertex_size=None,
                                cell_size=None,
                                problem=_structured_problem(name, zone_type))
        return _zone_header(node)
    except CgnsError as exc:
        reason = str(exc)                        # 读取器的消息里已经带着 zone 名
    except Exception as exc:                     # 其余残缺：带上 zone 名和原异常
        reason = f"{name}: the Zone_t cannot be read: {type(exc).__name__}: {exc}"
    return CgnsZoneMeta(name=name, zone_type=None, vertex_size=None,
                        cell_size=None, problem=reason)


def _read_zone(node) -> CgnsZone:
    """读一个 ``Zone_t``：尺寸、类型、坐标、边条和 1to1 连接；只做结构校验。"""
    header = _zone_header(node)
    if header.zone_type != "Structured":
        raise CgnsError(_structured_problem(header.name, header.zone_type))
    return CgnsZone(
        name=header.name, vertex_size=header.vertex_size,
        cell_size=header.cell_size,
        coords=_read_coords(node, header.vertex_size, header.name),
        bcs=_read_bcs(node, header.vertex_size, header.name),
        connections=_read_connections(node, header.name))


def read_cgns_zones(path, zone: str | None = None) -> tuple[CgnsZone, ...]:
    """读取一个 CGNS 文件的 zone，按文件顺序返回。

    文件只能有一个 ``CGNSBase_t``，所有 zone 都必须是 Structured。只做结构校验：
    供体范围不在这里验界；连接是否配对、范围和坐标是否对得上，由入口的拓扑校验
    （:func:`multiblock.build_topology`）负责。带 ``Periodic_t`` 的连接在这里就拒绝。

    ``zone`` 给出时只读那一个（V1.0 计划 Step 3.5）：名字按归一化以后的原名匹配——两头的
    空白、名字里的连续空格不算——必须恰好一个；空名、找不到、归一化以后重名的都报错。
    挑 zone 只看 ``Base`` 下的节点名，别的 zone 坏不坏不影响选中的。选中 zone 的连接照读，
    供体在不在由拓扑校验负责。

    只抛 ``CgnsError``。节点残缺的方式枚举不完，所以这里出的其他异常都转成
    ``CgnsError``，带上 zone 名（能知道是哪个 zone 时）和原始异常。Base 下打不开的
    链接（悬空的软链接、缺失的外部文件）点名报错，不跳过：一个 zone 自己就是打不开
    的链接时，跳过等于悄悄少算一块。
    """
    try:
        with _open(path) as handle:
            return _zones_under(handle, path, zone)
    except CgnsError:
        raise
    except Exception as exc:       # 列 Base 这一步出的其他异常：Base 不是组、根下有悬空链接
        raise CgnsError(f"{path} cannot be read: {type(exc).__name__}: {exc}") from exc


def _open_node(base, name, path):
    """打开 ``Base`` 下名叫 ``name`` 的节点；打不开就点名报错。"""
    try:
        return base[name]
    except Exception as exc:
        # 悬空的软链接、指向缺失文件的外部链接。不跳过：少读一个 zone 会悄悄
        # 算错，宁可点名让它修文件。
        raise CgnsError(
            f"{path}: link {name!r} under the Base cannot be opened: {type(exc).__name__}: "
            f"{exc}"
        ) from exc


def _select_zone(base, path, zone):
    """按名字在 ``Base`` 下挑 zone，返回它的节点：名字归一化以后必须恰好一个。只看节点名，
    不打开别的 zone。"""
    wanted = _norm_name(zone)
    if not wanted:
        raise CgnsError(f"{path}: the zone name {zone!r} is empty; give the name of one zone of the file")
    hits = [name for name in base if _norm_name(name) == wanted]
    if len(hits) == 1:
        node = _open_node(base, hits[0], path)
        if _label(node) == "Zone_t":
            return node
    names = []
    for name in base:                          # 报错里列出文件里读得出名字的 zone
        try:
            node = base[name]
        except Exception:
            continue
        if _label(node) == "Zone_t":
            names.append(_zone_name(node))
    raise CgnsError(f"{path}: no unique zone {zone!r}; the zones are {names}")


def _zones_under(handle, path, zone=None) -> tuple[CgnsZone, ...]:
    """文件只能有一个 Base；逐个 zone 读取。``zone`` 给出时只读选中的那一个。"""
    bases = _bases(handle, path)
    if len(bases) != 1:
        names = [base.name.rsplit("/", 1)[-1] for base in bases]
        raise CgnsError(
            f"{path} has {len(bases)} CGNSBase_t nodes: {names}; only a single Base is supported")
    nodes = []
    if zone is not None:
        nodes.append(_select_zone(bases[0], path, zone))
    else:
        for name in bases[0]:
            node = _open_node(bases[0], name, path)
            if _label(node) == "Zone_t":
                nodes.append(node)
    zones = []
    for node in nodes:
        try:
            zones.append(_read_zone(node))
        except CgnsError:
            raise                              # 读取器自己的消息里已经带着 zone 名
        except Exception as exc:               # 节点残缺的其余情形：在这里补上 zone 名
            raise CgnsError(
                f"{_zone_name(node)} cannot be read: {type(exc).__name__}: {exc}") from exc
    if not zones:
        raise CgnsError(f"{path} has no Zone_t")
    return tuple(zones)


def _openable(group):
    """``group`` 里能打开的子节点；悬空的链接（指向不存在的节点或文件）跳过。"""
    for name in group:
        try:
            yield group[name]
        except Exception:            # h5py 对悬空的软链接、缺失的外部链接抛 KeyError 或 OSError
            continue


def one_zone(path, zone: str | None = None) -> CgnsZone:
    """读只有一块的网格，交回那一个 zone：文件里恰好一个 zone 时读它；给了 ``zone`` 就只读那一个。

    不止一个 zone 又没给名字时报错，不悄悄拿第一个。以单块网格为输入的工具和测试走这里；
    读取的规矩（单个 Base、只做结构校验、名字归一化）同 :func:`read_cgns_zones`，网格能不能算
    另由拓扑校验（:func:`multiblock.build_topology`）说了算。
    """
    zones = read_cgns_zones(path, zone)
    if zone is None and len(zones) != 1:
        names = [item.name for item in zones]
        raise CgnsError(f"{path} has {len(zones)} zones: {names}; give the zone name explicitly")
    return zones[0]


def zone_metadata(path) -> tuple[CgnsZoneMeta, ...]:
    """只读每个 zone 的原名、类型和尺寸，按文件顺序返回；不读坐标。

    只抛 ``CgnsError``，而且只在打不开文件、没有 Base 或 Zone 时抛。zone 的内容有问题
    （类型不是 ``Structured``、节点残缺、尺寸读不出来）时不在这里报错，原因记在
    :attr:`CgnsZoneMeta.problem` 里，由入口在放行校验以后报（V1.0 计划 Step 3.5 起一个
    zone 和多个 zone 的文件走同一个入口）。悬空的链接当作不存在。不检查 Base 的个数
    和维数。
    """
    try:
        with _open(path) as handle:
            bases = [obj for obj in _openable(handle) if _label(obj) == "CGNSBase_t"]
            if not bases:
                raise CgnsError(f"{path} is missing CGNSBase_t")
            nodes = [node for base in bases for node in _openable(base)
                     if _label(node) == "Zone_t"]
            if not nodes:
                raise CgnsError(f"{path} has no Zone_t")
            return tuple(_zone_header_or_problem(node) for node in nodes)
    except CgnsError:
        raise
    except Exception as exc:       # 其余残缺：标成 Base 的节点不是组、zone 名不是 UTF-8 等
        raise CgnsError(
            f"{path}: the metadata cannot be read: {type(exc).__name__}: {exc}") from exc


def _norm_name(name: str) -> str:
    """把 CGNS 名字中的连续空格归一化，便于用户输入 ``Zone 1`` 匹配。"""
    return " ".join(str(name).split())


def pick_zone(names, zone, path) -> int:
    """在一串 zone 名字里挑名字对得上 ``zone`` 的，返回它的下标：名字归一化以后必须恰好一个。

    空名、找不到、重名抛 ``CgnsError``。入口只用 zone 元数据选 zone 时走这里；读取器里选节点
    （:func:`read_cgns_zones` 的 ``zone``）是同一套规矩。
    """
    wanted = _norm_name(zone)
    if not wanted:
        raise CgnsError(f"{path}: the zone name {zone!r} is empty; give the name of one zone of the file")
    hits = [index for index, name in enumerate(names) if _norm_name(name) == wanted]
    if len(hits) == 1:
        return hits[0]
    raise CgnsError(f"{path}: no unique zone {zone!r}; the zones are {list(names)}")


def _zone_name(node) -> str:
    """去掉 h5py 路径，只保留 zone 名。"""
    return node.name.rsplit("/", 1)[-1].strip()


def bc_kind(bc_type: str) -> str | None:
    """把 SIDS BCType 映射到执行 kind；不支持的返回 None。"""
    if bc_type in _BC_OUTFLOW:
        return OUTFLOW
    if bc_type in _BC_NONREFLECTING:
        return NONREFLECTING
    if bc_type in _BC_WALL:
        return WALL
    if bc_type in _BC_SYMMETRY:
        return PERIODIC
    if bc_type in _BC_FARFIELD:
        return FARFIELD
    if bc_type in _BC_INFLOW:
        return INFLOW
    return None
