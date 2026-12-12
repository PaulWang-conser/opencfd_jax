"""把同向切块的多块 CGNS 网格拼回一个整块，写出旁记和一份多块网格的副本。

用法（任意目录）：
    python Grid/assemble_single.py --mesh Grid/Multi/Multiblock.cgns --out-dir 某个工作目录
    python Grid/assemble_single.py            # 用缺省的网格；工作目录在系统临时目录下

认一种布局：整块被下标面切成几块，块与块之间全是同向的 1to1 普通切口，共享的顶点
两份坐标逐位相同。平板沿 x 接成链、中间一环沿 y 切成两段，是这种布局。跨块的周期
接缝拼不成整块，报错；块之间不相连、拼出来有缺口，也报错。

做法分三步：
  1. 按接口的对应关系把每块放进全局下标里，核对每个面元恰好被一块盖住；
  2. 把各块的坐标填进整块，共享的顶点核对两份坐标逐位相同；
  3. 整块六个面上的边条合并：各块在同一面上的边条要同一种类型，合成一条；各块在周期
     方向上的两个面合成整块的周期面，写成 BCSymmetryPolar。

输出三样，都写进指定的目录，不往网格原来的目录里写：
    <网格名>.cgns          多块网格的副本
    <网格名>.json          旁记：等价整块的顶点数、各块在全局里的起止下标（从 0 开始、
                           左闭右开，顺序和 zone 在文件里的顺序一致），格式同
                           Grid/split_cgns.py 写的
    <网格名>-single.cgns   拼出的整块，zone 名是 single
程序只认网格旁边的同名旁记，所以多块那条路要拿副本跑。最后打印多块运行要填的参考尺度。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for path in (REPO.parent, REPO):        # 工作区根（opencfd_jax 包）和仓库根（Grid 包）
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from Grid.make_cgns_fixture import ZoneSpec, build_multizone  # noqa: E402
from Grid.split_cgns import _replace  # noqa: E402
from opencfd_jax.src import mesh_cgns, multiblock  # noqa: E402
from opencfd_jax.src.axes import SIDES, side_axis  # noqa: E402
from opencfd_jax.src.mesh import COORD_KEYS  # noqa: E402
from opencfd_jax.src.multiblock import PERIODIC_FACE  # noqa: E402
from opencfd_jax.src.solver import scales_from_sizes  # noqa: E402

DEFAULT_MESH = HERE / "Multi" / "Multiblock.cgns"
ZONE = "single"                        # 拼出的整块的 zone 名


@dataclass(frozen=True)
class Assembled:
    """拼出的整块：顶点数 (Ni, Nj, Nk)、坐标（数组形状 (Nk, Nj, Ni)）、按 ``SIDES``
    排列的六个面的 BCType，以及各块在整块里的范围 {块名: (start, stop)}。"""

    size: tuple
    coords: dict
    bcs: tuple
    boxes: dict


def _place(zones, topology):
    """每块在整块里的范围 {块名: (start, stop)}，下标按 (i, j, k)、从 0 开始、左闭右开。

    从文件里的第一个块出发，沿着接口把邻块摆进来：切向的两个下标按接口两侧范围的起点
    对齐（范围的书写方向两侧相同，所以倒着写也对得齐），法向按“低侧的最后一层就是
    高侧的第一层”接上。摆完平移到从 0 开始，再核对每个面元恰好被一块盖住。
    """
    sizes = {zone.name: zone.vertex_size for zone in zones}
    touching = {zone.name: [] for zone in zones}
    for it in topology.interfaces:
        touching[it.zone].append(it)
        touching[it.donor_zone].append(it)
    first = zones[0].name
    boxes = {first: ((0, 0, 0), tuple(sizes[first]))}
    queue = [first]
    while queue:
        name = queue.pop()
        for it in touching[name]:
            ends = ((it.zone, it.side, it.point_range),
                    (it.donor_zone, it.donor_side, it.point_range_donor))
            for (here, side, here_range), (there, _, there_range) in (ends, ends[::-1]):
                if here != name:
                    continue
                start = boxes[here][0]
                axis = side_axis(side)
                other = [start[a] + here_range[0][a] - there_range[0][a] for a in range(3)]
                other[axis] = (start[axis] + sizes[here][axis] - 1 if side.endswith("+")
                               else start[axis] - sizes[there][axis] + 1)
                box = (tuple(other), tuple(other[a] + sizes[there][a] for a in range(3)))
                if there in boxes:
                    if boxes[there] != box:
                        raise ValueError(
                            f"{there}: via interface {it.names[0]} it is placed at {box}, but via "
                            f"other interfaces at "
                            f"{boxes[there]}; the blocks do not line up, cannot be assembled into "
                            f"one block")
                    continue
                boxes[there] = box
                queue.append(there)
    lost = [zone.name for zone in zones if zone.name not in boxes]
    if lost:
        raise ValueError(f"these blocks have no interface to the remaining blocks, cannot be "
                         f"assembled into one block: {lost}")
    low = [min(box[0][a] for box in boxes.values()) for a in range(3)]
    size = tuple(max(box[1][a] for box in boxes.values()) - low[a] for a in range(3))
    boxes = {name: (tuple(s[a] - low[a] for a in range(3)),
                    tuple(e[a] - low[a] for a in range(3)))
             for name, (s, e) in boxes.items()}
    # (nk-1, nj-1, ni-1) 的表，记每个面元属于哪一块
    owner = np.full(tuple(size[a] - 1 for a in (2, 1, 0)), -1, dtype=np.int32)
    for number, zone in enumerate(zones):
        (i0, j0, k0), (i1, j1, k1) = boxes[zone.name]
        cells = owner[k0:k1 - 1, j0:j1 - 1, i0:i1 - 1]
        if np.any(cells >= 0):
            raise ValueError(f"{zone.name} covers the same face cells as another block; cannot be "
                             f"assembled into one block")
        cells[...] = number
    if np.any(owner < 0):
        raise ValueError(
            f"the assembled range has {int((owner < 0).sum())} face cells that belong to no block; "
            "this is not a whole block cut along index planes")
    return size, boxes


def _side_bc(zones, topology, size, boxes, side):
    """整块的 ``side`` 面的 BCType：落在这个面上的各块的面要同一种。"""
    axis = side_axis(side)
    kinds = set()
    for zone in zones:
        start, stop = boxes[zone.name]
        on_face = start[axis] == 0 if side.endswith("-") else stop[axis] == size[axis]
        if not on_face:
            continue
        face = topology.faces[(zone.name, side)]
        kinds.add("BCSymmetryPolar" if face.kind == PERIODIC_FACE else face.bc_type)
    if len(kinds) != 1:
        raise ValueError(f"more than one BC patch kind on the whole block's {side} face: "
                         f"{sorted(kinds)}; a face can only carry one kind of BC patch")
    return kinds.pop()


def _check_no_inner_faces(topology, size, boxes) -> None:
    """整块的内部不允许有物理边条或块内周期面：两块相贴的面只能是普通切口，否则拼出来
    会把这道内部边界悄悄抹掉。"""
    inner = []
    for (name, side), face in topology.faces.items():
        if face.kind == multiblock.INTERFACE:
            continue
        axis = side_axis(side)
        start, stop = boxes[name]
        on_face = start[axis] == 0 if side.endswith("-") else stop[axis] == size[axis]
        if not on_face:
            what = face.bc_type or " / ".join(face.sources)
            inner.append(f"{name} {side} face ({what})")
    if inner:
        raise ValueError(
            "cannot be assembled into one block: these faces are inside the whole block but are "
            "not plain cuts, so this internal boundary would be lost - turn the two touching "
            "faces into one plain cut, or do not assemble this mesh: " + ", ".join(inner))


def assemble(zones) -> Assembled:
    """把读进来的各块（:func:`mesh_cgns.read_cgns_zones` 的结果）拼成整块。"""
    topology = multiblock.build_topology(zones)
    size, boxes = _place(zones, topology)
    _check_no_inner_faces(topology, size, boxes)
    owner = np.zeros((size[2], size[1], size[0]), dtype=np.int32)     # 每个顶点由哪块填（序号加一）
    coords = {key: np.zeros((size[2], size[1], size[0])) for key in COORD_KEYS}
    for number, zone in enumerate(zones):
        (i0, j0, k0), (i1, j1, k1) = boxes[zone.name]
        window = (slice(k0, k1), slice(j0, j1), slice(i0, i1))
        shared = owner[window] > 0
        for key in COORD_KEYS:
            mine = np.asarray(zone.coords[key])
            old = coords[key][window]
            same = (old == mine) | (np.isnan(old) & np.isnan(mine))
            if not (same | ~shared).all():
                bad = shared & ~same
                raise ValueError(
                    f"{zone.name}: {int(bad.sum())} vertices shared with other blocks have two "
                    f"copies of coordinates "
                    f"that are not bitwise identical ({key}, max difference "
                    f"{np.abs(old[bad] - mine[bad]).max():.3e}); "
                    "assembling into one block requires bitwise identical coordinates at shared "
                    "points")
            coords[key][window] = mine
        owner[window] = number + 1
    bcs = tuple(_side_bc(zones, topology, size, boxes, side) for side in SIDES)
    return Assembled(size=size, coords=coords, bcs=bcs, boxes=boxes)


def write_assembled(mesh, out_dir) -> SimpleNamespace:
    """读 ``mesh``，拼整块，把三样输出写进 ``out_dir``，返回它们的路径（``single``、
    ``copy``、``sidecar``）、整块的顶点数 ``size`` 和多块运行的参考尺度 ``scale``。

    工作目录不能是网格自己所在的目录。拼出的整块写完以后按求解器的读法读一遍，
    读得出来才算写好。
    """
    mesh, out_dir = Path(mesh), Path(out_dir)
    if out_dir.resolve() == mesh.resolve().parent:
        raise ValueError(f"the working directory must not be the directory holding the mesh itself "
                         f"({out_dir}); the tool does not write there")
    zones = mesh_cgns.read_cgns_zones(mesh)
    whole = assemble(zones)
    out_dir.mkdir(parents=True, exist_ok=True)
    copy = out_dir / mesh.name
    sidecar, single = copy.with_suffix(".json"), out_dir / f"{mesh.stem}-single.cgns"
    patches = []
    for side, bc_type in zip(SIDES, whole.bcs):
        axis = side_axis(side)
        lo, hi = [1, 1, 1], list(whole.size)
        lo[axis] = hi[axis] = 1 if side.endswith("-") else whole.size[axis]
        patches.append((side, bc_type, (tuple(lo), tuple(hi))))
    _replace(single, lambda path: build_multizone(
        path, [ZoneSpec(name=ZONE, coords=whole.coords, bcs=tuple(patches))]))
    note = {"source": mesh.name, "assembled": single.name,
            "global_vertices": list(whole.size),
            "blocks": [{"name": zone.name, "start": list(whole.boxes[zone.name][0]),
                        "stop": list(whole.boxes[zone.name][1])} for zone in zones]}
    _replace(sidecar, lambda path: path.write_text(
        json.dumps(note, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"))
    _replace(copy, lambda path: shutil.copyfile(mesh, path))
    multiblock.build_topology(mesh_cgns.read_cgns_zones(single))   # 拼完的整块按求解器的标准再校验一遍
    return SimpleNamespace(single=single, copy=copy, sidecar=sidecar,
                           size=whole.size, scale=scales_from_sizes(whole.size))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="assemble a multi-block CGNS mesh cut into aligned "
                                             "blocks back into one block, and write the sidecar "
                                             "and a copy of the multi-block mesh")
    ap.add_argument("--mesh", default=str(DEFAULT_MESH), help="multi-block CGNS mesh")
    ap.add_argument("--out-dir", default=None,
                    help="working directory, all three outputs are written here; when not given, "
                         "opencfd_assembled/<mesh name>/ under the system temp directory is used. "
                         "Must not be the directory holding the mesh itself")
    args = ap.parse_args(argv)
    mesh = Path(args.mesh)
    out_dir = (Path(args.out_dir) if args.out_dir
               else Path(tempfile.gettempdir()) / "opencfd_assembled" / mesh.stem)
    done = write_assembled(mesh, out_dir)
    print(f"whole block: {done.single} ({'x'.join(map(str, done.size))} vertices)")
    print(f"multi-block copy: {done.copy}")
    print(f"sidecar: {done.sidecar}")
    print("reference scale for the multi-block run (JSON numerics.flux_scale, CLI --flux-scale): "
          + " ".join(map(str, done.scale)))


if __name__ == "__main__":
    main()
