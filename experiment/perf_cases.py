"""Step 8 量具的算例生成器（V1.0 计划"Step 8：优化计算速度和显存"）。

按 (ni, nj, nk) 造一个均匀的长方体平板类算例，一次写出两份等价的输入：

  - 本程序的：``bench.cgns``（CGNS 网格）、``inlet.dat``（入口剖面）、``input.json``（配置）；
  - 原码 OpenCFD-SCU 的（放进算例目录下的 ``ocfd/``）：``OCFD3d-Mesh.dat``、``opencfd.dat``、
    ``opencfd-scu.in``。

两边是同一份坐标。换轴照归档的约定：原码的三个方向是 nx = ni（流向）、ny = nk（展向）、
nz = nj（壁面法向），场是 Xo[i,k,j] = X[k,j,i]、Yo[i,k,j] = Z[k,j,i]、Zo[i,k,j] = Y[k,j,i]；
速度 U = u、V = w、W = v。原码的文件是 Fortran 无格式顺序文件，每条记录
``[int32 字节数][数据][int32 字节数]``，小端；一条记录是一个固定的原码 z 面（本程序固定的
一行 j），里面 ny 行、每行 nx 个数、ix 最快——正好是本程序坐标数组的切片 ``X[:, j, :]``
按 C 序展开。这些排法都拿归档算例回读核对过（``--check``）。

盒子的几何：间距三个方向都是 0.1，原点在 (0,0,0)，坐标 x = 0.1·i、y = 0.1·j、z = 0.1·k。
面的类型照 ``Grid/testcgnstest.cgns``：i− 入口（BCInflow）、i+ 出口（BCOutflow）、j− 壁面
（BCWall）、j+ 远场（BCFarfield）、k± 周期（BCSymmetryPolar）。zone 的名字是 ``blk-1``。
初场是均匀的自由来流：ρ=1、u=1、v=w=0、T=1。

命令行（写出以后打印各个文件的路径和大小）::

    python experiment/perf_cases.py --out <目录> --ni 100 --nj 40 --nk 40 --dt 1e-4 --steps 100

``--check <归档算例目录>`` 在写出以前先做回读核对（缺省就是
``archive/opencfd_jax_experiment_step49_2026-12-01/step49_reference_original``，``--no-check``
关掉）：归档的原码网格和场文件用读回函数读回来，和 ``Grid/testcgnstest.cgns`` 逐点比、
用写出器写回去逐字节比；再现造一个 100×40×40 的盒子自核面类型和换轴。量具写出的东西
不落在仓库里：``--out`` 缺省是仓库上一级的 archive 目录。
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from Grid.make_cgns_fixture import ZoneSpec, build_multizone  # noqa: E402
from opencfd_jax.src.mesh_cgns import read_cgns_zones  # noqa: E402
from opencfd_jax.src.solver import scales_from_sizes  # noqa: E402

# 缺省的归档算例：Grid/testcgnstest.cgns（100×40×40）转成原码格式的那一份，只读
DEFAULT_ARCHIVE = (REPO.parents[0] / "archive"
                   / "opencfd_jax_experiment_step49_2026-12-01" / "step49_reference_original")
ARCHIVE_SIZE = (100, 40, 40)                 # 归档算例的原码尺寸 (nx, ny, nz) = (ni, nk, nj)

ZONE_NAME = "blk-1"
SPACING = 0.1                                # 盒子三个方向的间距


def build_coordinates(ni, nj, nk, spacing=SPACING):
    """均匀盒子的坐标；三个数组的形状都是 (nk, nj, ni)，键是 Axx、Ayy、Azz（照 ZoneSpec）。

    原点在 (0,0,0)：x = spacing·i、y = spacing·j、z = spacing·k。
    """
    k, j, i = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    return {"Axx": spacing * i.astype(np.float64),
            "Ayy": spacing * j.astype(np.float64),
            "Azz": spacing * k.astype(np.float64)}


def box_bcs(ni, nj, nk):
    """盒子的六条物理面（1-based 闭区间），类型照 ``Grid/testcgnstest.cgns``：
    i− 入口、i+ 出口、j− 壁面、j+ 远场、k± 周期。"""
    return (
        ("Ilo", "BCInflow", ((1, 1, 1), (1, nj, nk))),
        ("Ihi", "BCOutflow", ((ni, 1, 1), (ni, nj, nk))),
        ("Jlo", "BCWall", ((1, 1, 1), (ni, 1, nk))),
        ("Jhi", "BCFarfield", ((1, nj, 1), (ni, nj, nk))),
        ("Klo", "BCSymmetryPolar", ((1, 1, 1), (ni, nj, 1))),
        ("Khi", "BCSymmetryPolar", ((1, 1, nk), (ni, nj, nk))),
    )


# ---- 原码文件的写出与读回 ----


def to_ocfd_layout(coords):
    """本程序的坐标 → 原码排布的 (X, Y, Z) 三个场，形状 (3, nz, ny, nx) = (3, nj, nk, ni)。

    换轴：Xo[i,k,j] = X[k,j,i]、Yo[i,k,j] = Z[k,j,i]、Zo[i,k,j] = Y[k,j,i]； transpose 以后
    第 j 个平面正好是本程序数组的切片 ``X[:, j, :]``，即原码一条 z 面记录的排法
    （ny 行、每行 nx 个数、ix 最快）。
    """
    ordered = [np.ascontiguousarray(coords[key]) for key in ("Axx", "Azz", "Ayy")]
    return np.stack([field.transpose(1, 0, 2) for field in ordered])


def _fortran_record(handle, payload: bytes) -> None:
    """写一条 Fortran 无格式顺序记录：``[int32 字节数][数据][int32 字节数]``，小端。"""
    handle.write(struct.pack("<i", len(payload)))
    handle.write(payload)
    handle.write(struct.pack("<i", len(payload)))


def _write_mesh_records(path, fields) -> None:
    """原码排布的三个场 (3, nz, ny, nx) 直接写成 ``OCFD3d-Mesh.dat``：每个场 nz 条记录，
    第 k 条是第 k 个面的 nx·ny 个 float64。"""
    with open(path, "wb") as handle:
        for field in fields:
            for plane in field:
                _fortran_record(handle, np.ascontiguousarray(plane, dtype="<f8").tobytes())


def write_ocfd_mesh(path, coords) -> None:
    """写原码的 ``OCFD3d-Mesh.dat``；``coords`` 是本程序排布的坐标（先换轴）。"""
    _write_mesh_records(path, to_ocfd_layout(coords))


def _write_flow_records(path, istep: int, tt: float, fields) -> None:
    """原码排布的五个场 (5, nz, ny, nx) 直接写成 ``opencfd.dat``：第一条记录 12 字节 =
    int32 Istep + float64 tt，然后 ρ、U、V、W、T 五个场各 nz 条记录。"""
    with open(path, "wb") as handle:
        _fortran_record(handle, struct.pack("<id", int(istep), float(tt)))
        for field in fields:
            for plane in field:
                _fortran_record(handle, np.ascontiguousarray(plane, dtype="<f8").tobytes())


def write_ocfd_flow(path, ni, nj, nk, istep=0, tt=0.0,
                    rho=1.0, u=1.0, v=0.0, w=0.0, t=1.0) -> None:
    """写原码的 ``opencfd.dat``。测量用的初场是均匀的自由来流：ρ=1、u=1、v=w=0、T=1；
    原码的速度是 U = u、V = w、W = v。初场是常数，nz 条记录直接写同一个平面。"""
    plane = np.full((nk, ni), 0.0, dtype="<f8")   # 一条 z 面记录的形状 (ny, nx) = (nk, ni)
    with open(path, "wb") as handle:
        _fortran_record(handle, struct.pack("<id", int(istep), float(tt)))
        for value in (rho, u, w, v, t):      # 原码的顺序：ρ、U、V、W、T
            plane.fill(value)
            payload = plane.tobytes()
            for _ in range(nj):
                _fortran_record(handle, payload)


def _decimal(value: float) -> str:
    """小数写法（照归档 ``DT = 0.0001`` 的样子），不出科学计数。"""
    text = repr(float(value))
    if "e" in text or "E" in text:
        text = f"{value:.15f}".rstrip("0")
        if text.endswith("."):
            text += "0"
    return text


_OCFD_INPUT_TEMPLATE = """\
# benchmark case generated by experiment/perf_cases.py
GRID_3D = {nx} {ny} {nz}
PARALLEL_3D = 1 1 1
STREAM = 0
CHARTERIC = 0
TEST = 0

IPERIODIC = 0 1 0
JAC_BOUND = 1 1 1
DIF_BOUND = 0 0 0 0 1 0
NON_REFLETION = 0 0 0 0 0 0

SCHEME_INVIS = WENO7
SCHEME_VIS = CD8

RE = 1000.0
AMA = 0.1
GAMMA = 1.4
PR = 0.7
T_REF = 288.15
EPSL_SW = 0.0

DT = {dt}
END_TIME = {end_time}
KSTEP_SHOW = {kstep_show}
KSTEP_SAVE = {kstep_save}
INIT_STAT = 1

IBC = 124
BC_NPARA = 0 0 0 0 5
BC_RPARA = 0.0 1.0 0.0 0.0 0.0 0.0 0.0
"""


def write_ocfd_input(path, ni, nj, nk, dt, end_time,
                     kstep_show=None, kstep_save=None) -> None:
    """写原码的 ``opencfd-scu.in``。``DT``、``END_TIME`` 照归档的小数写法；
    ``KSTEP_SHOW``、``KSTEP_SAVE`` 是参数，缺省比整个运行的步数大（测量口径：窗口里
    没有诊断行和存盘）。"""
    if kstep_show is None:
        kstep_show = 1000000
    if kstep_save is None:
        kstep_save = 1000000
    text = _OCFD_INPUT_TEMPLATE.format(nx=ni, ny=nk, nz=nj, dt=_decimal(dt),
                                       end_time=_decimal(end_time),
                                       kstep_show=int(kstep_show), kstep_save=int(kstep_save))
    path.write_text(text, encoding="ascii")


_INLET_HEADER = ("variables=y,rho,u,v,T  constant free stream (rho=1, u=1, v=0, T=1); "
                 "y is the inlet column of bench.cgns")


def write_inlet_profile(path, coords, nj) -> None:
    """入口剖面：nj 行、每行 ``y rho u v T``，第一行是表头（照
    ``Grid/testcgnstest-inlet-const.dat`` 的样子）。y 取入口那条线上各行的 y 坐标
    （0.1·j），其余是 ρ=1、u=1、v=0、T=1。行数必须等于 nj（程序不插值）。"""
    y = np.ascontiguousarray(coords["Ayy"])[:, :, 0]      # (nk, nj)：入口线 i=0 的 y，只依赖 j
    lines = [_INLET_HEADER]
    for j in range(nj):
        lines.append(f"{y[0, j]:14.8f}{1.0:16.8f}{1.0:16.8f}{0.0:16.8f}{1.0:16.8f}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def build_input_config(ni, nj, nk, dt, steps, kstep_show, kstep_save) -> dict:
    """本程序的配置字典，键照 ``src/input.json``；路径是相对算例目录的相对路径。"""
    return {
        "case": {"name": "external_flow"},
        "mesh": {"format": "cgns", "file": "bench.cgns"},
        "boundary": {"wall_temperature": 1.0, "inflow": "profile",
                     "inflow_profile": "inlet.dat"},
        "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
        "numerics": {"scheme": "WENO7", "viscous": True, "vis_order": "CD8",
                     "flux_scale": list(scales_from_sizes((ni, nj, nk)))},
        "time": {"dt": dt, "end_time": steps * dt},
        "output": {"dir": "out", "kstep_show": kstep_show, "kstep_save": kstep_save},
        "precision": "fp64",
    }


def build_case(out_dir, ni, nj, nk, dt=1e-4, steps=100,
               kstep_show=None, kstep_save=None, rebuild=False) -> Path:
    """造一个算例目录（bench.cgns、inlet.dat、input.json、ocfd/ 的三份原码文件），
    返回目录的路径。``kstep_show``、``kstep_save`` 缺省 steps+1：整个运行只在末步
    打诊断、存盘（和量具的窗口口径一致；``perf.py`` 会按自己的参数覆盖这两个键）。

    ``rebuild`` 为假时，目录里已经有同样尺寸的算例（``sizes.txt`` 对得上）就复用、
    一个字都不重写——大档一次要写三百多兆，``perf.py`` 反复量的时候不用重来。"""
    if min(ni, nj, nk) < 2:
        raise ValueError(f"ni/nj/nk must all be >= 2, got {(ni, nj, nk)}")
    out = Path(out_dir)
    sizes = f"{ni} {nj} {nk}\n"
    if not rebuild and (out / "sizes.txt").is_file() and (out / "sizes.txt").read_text() == sizes:
        return out                       # 尺寸一样：算例已经在，复用
    if kstep_show is None:
        kstep_show = steps + 1
    if kstep_save is None:
        kstep_save = steps + 1
    coords = build_coordinates(ni, nj, nk)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    build_multizone(out / "bench.cgns",
                    [ZoneSpec(name=ZONE_NAME, coords=coords, bcs=box_bcs(ni, nj, nk))])
    write_inlet_profile(out / "inlet.dat", coords, nj)
    config = build_input_config(ni, nj, nk, dt, steps, kstep_show, kstep_save)
    (out / "input.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    ocfd = out / "ocfd"
    ocfd.mkdir(exist_ok=True)
    write_ocfd_mesh(ocfd / "OCFD3d-Mesh.dat", coords)
    write_ocfd_flow(ocfd / "opencfd.dat", ni, nj, nk)
    write_ocfd_input(ocfd / "opencfd-scu.in", ni, nj, nk, dt, steps * dt,
                     kstep_show, kstep_save)
    (out / "sizes.txt").write_text(sizes, encoding="ascii")
    return out


def _read_records(handle, count, path, what, expect_eof=True):
    """严格读 count 条 Fortran 记录（每条 ``[标记][数据][标记]``），返回数据部分的字节串。

    每条记录前后的字节数标记不相等、或总长度对不上都报错。``expect_eof`` 为真时读完还
    剩字节也报错（整份文件的最后一个场用它；连续多场的文件中间的场不查）。"""
    records = []
    for index in range(count):
        head = handle.read(4)
        if len(head) != 4:
            raise ValueError(f"{path}: {what} record {index} is truncated (no leading mark)")
        head = struct.unpack("<i", head)[0]
        payload = handle.read(head)
        if len(payload) != head:
            raise ValueError(f"{path}: {what} record {index} is truncated: "
                             f"mark says {head} bytes, got {len(payload)}")
        (tail,) = struct.unpack("<i", handle.read(4))
        if tail != head:
            raise ValueError(f"{path}: {what} record {index}: the leading mark is {head} "
                             f"but the trailing mark is {tail}")
        records.append(payload)
    if expect_eof:
        left = handle.read()
        if left:
            raise ValueError(f"{path}: {what}: {len(left)} unexpected trailing bytes after "
                             f"the {count} records")
    return records


def read_ocfd_mesh(path, nx, ny, nz) -> np.ndarray:
    """严格读原码的 ``OCFD3d-Mesh.dat``，返回原码排布的 (3, nz, ny, nx)（X、Y、Z 三个场）。
    参数是路径和原码的 (nx, ny, nz)。"""
    plane_bytes = nx * ny * 8
    data = Path(path).read_bytes()
    expected = 3 * nz * (plane_bytes + 8)
    if len(data) != expected:
        raise ValueError(f"{path}: the file is {len(data)} bytes, "
                         f"expected {expected} (3 fields × {nz} planes of {nx}×{ny} float64)")
    handle = io.BytesIO(data)
    fields = []
    for name in ("X", "Y", "Z"):
        planes = [np.frombuffer(payload, "<f8").reshape(ny, nx)
                  for payload in _read_records(handle, nz, path, f"{name} field",
                                               expect_eof=name == "Z")]
        fields.append(np.stack(planes))
    return np.stack(fields)


def read_ocfd_flow(path, nx, ny, nz):
    """严格读原码的 ``opencfd.dat``，返回 ``(Istep, tt, 五个场 (5, nz, ny, nx))``。
    参数是路径和原码的 (nx, ny, nz)。"""
    plane_bytes = nx * ny * 8
    data = Path(path).read_bytes()
    expected = 20 + 5 * nz * (plane_bytes + 8)
    if len(data) != expected:
        raise ValueError(f"{path}: the file is {len(data)} bytes, expected {expected} "
                         f"(a 12-byte header plus 5 fields × {nz} planes of "
                         f"{nx}×{ny} float64)")
    handle = io.BytesIO(data)
    [head] = _read_records(handle, 1, path, "header", expect_eof=False)
    istep, tt = struct.unpack("<id", head)
    fields = []
    for name in ("rho", "U", "V", "W", "T"):
        planes = [np.frombuffer(payload, "<f8").reshape(ny, nx)
                  for payload in _read_records(handle, nz, path, f"{name} field",
                                               expect_eof=name == "T")]
        fields.append(np.stack(planes))
    return istep, tt, np.stack(fields)


# ---- 回读核对 ----


def _assert_bytes_equal(got: Path, want: Path) -> None:
    """两个文件逐字节比；不同就报错，带各自的长度。"""
    a, b = got.read_bytes(), want.read_bytes()
    if a != b:
        first = (next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
                 if len(a) == len(b) else None)
        raise AssertionError(f"byte-for-byte comparison failed: {got} ({len(a)} bytes) vs "
                             f"{want} ({len(b)} bytes)"
                             + (f", first differing byte at {first}" if first is not None else ""))


def _check_box_faces(zone, ni, nj, nk) -> None:
    """核盒子的六个面：zone 名字是 blk-1，面的类型和位置照
    ``Grid/testcgnstest.cgns``（点范围是读取器交出的 0-based 闭区间）。"""
    expected = {
        ("BCInflow", ((0, 0, 0), (0, nj - 1, nk - 1))),
        ("BCOutflow", ((ni - 1, 0, 0), (ni - 1, nj - 1, nk - 1))),
        ("BCWall", ((0, 0, 0), (ni - 1, 0, nk - 1))),
        ("BCFarfield", ((0, nj - 1, 0), (ni - 1, nj - 1, nk - 1))),
        ("BCSymmetryPolar", ((0, 0, 0), (ni - 1, nj - 1, 0))),
        ("BCSymmetryPolar", ((0, 0, nk - 1), (ni - 1, nj - 1, nk - 1))),
    }
    got = {(bc.bc_type, tuple(tuple(p) for p in bc.point_range)) for bc in zone.bcs}
    if zone.name != ZONE_NAME:
        raise AssertionError(f"the box zone is named {zone.name!r}, expected {ZONE_NAME!r}")
    if got != expected:
        raise AssertionError("the box faces do not match the expected types:\n"
                             f"  got:      {sorted(got)}\n  expected: {sorted(expected)}")


def check_against_archive(archive_dir=DEFAULT_ARCHIVE) -> None:
    """回读核对（``--check`` 的四件事）；任何一件不过就抛 AssertionError，说清差在哪。

      1. 归档的 ``OCFD3d-Mesh.dat``（100、40、40）用读回函数读回来，和
         ``Grid/testcgnstest.cgns`` 按换轴约定逐点比（最大绝对差应该是 0）；
      2. 读回的三个场用写出器写到临时文件，和归档的原文件逐字节比；
      3. 归档的 ``opencfd.dat`` 读回来（表头的 Istep 和 tt 存下来）再写回去，逐字节比；
      4. 现造一个 100×40×40 的盒子：读回 ``bench.cgns`` 核六个面的类型，再读回写出的
         原码网格、按换轴约定和 CGNS 的坐标逐点比（应该是 0）。

    前三件依赖归档目录；目录不在时打印警告跳过（第四件不依赖归档，照做）。
    临时文件放系统临时目录，用完就删。
    """
    archive = Path(archive_dir)
    tmp = Path(tempfile.mkdtemp(prefix="perf_cases_check_"))
    try:
        if archive.is_dir():
            nx, ny, nz = ARCHIVE_SIZE
            mesh = read_ocfd_mesh(archive / "OCFD3d-Mesh.dat", nx, ny, nz)
            [zone] = read_cgns_zones(REPO / "Grid" / "testcgnstest.cgns")
            # 换轴核对：原码 X、Y、Z 的第 j 条记录分别是本程序 X[:, j, :]、Z[:, j, :]、Y[:, j, :]
            worst = 0.0
            for field, key in zip(mesh, ("Axx", "Azz", "Ayy")):
                want = np.ascontiguousarray(zone.coords[key]).transpose(1, 0, 2)
                worst = max(worst, float(np.max(np.abs(field - want))))
            if worst != 0.0:
                raise AssertionError("archive OCFD3d-Mesh.dat vs Grid/testcgnstest.cgns: "
                                     f"max |diff| = {worst!r}, expected 0")
            print(f"check 1/4: archive mesh vs CGNS coords, max |diff| = {worst}")

            tmp_mesh = tmp / "OCFD3d-Mesh.dat"
            _write_mesh_records(tmp_mesh, mesh)
            _assert_bytes_equal(tmp_mesh, archive / "OCFD3d-Mesh.dat")
            print("check 2/4: mesh written back, byte-for-byte identical")

            istep, tt, flow = read_ocfd_flow(archive / "opencfd.dat", nx, ny, nz)
            tmp_flow = tmp / "opencfd.dat"
            _write_flow_records(tmp_flow, istep, tt, flow)
            _assert_bytes_equal(tmp_flow, archive / "opencfd.dat")
            print(f"check 3/4: flow written back, byte-for-byte identical "
                  f"(header Istep={istep} tt={tt})")
        else:
            print(f"warning: the archive case is not here, skip checks 1-3: {archive}")

        box = build_case(tmp / "box-100x40x40", 100, 40, 40)
        [z] = read_cgns_zones(box / "bench.cgns")
        _check_box_faces(z, 100, 40, 40)
        print(f"check 4/4: {z.name} faces match the expected types")
        # 原码网格和从 bench.cgns 读回来的坐标比：核的是“CGNS 写出去、原码写出去，
        # 两份文件读回来是同一份坐标”
        got = read_ocfd_mesh(box / "ocfd" / "OCFD3d-Mesh.dat", 100, 40, 40)
        worst = float(np.max(np.abs(got - to_ocfd_layout(z.coords))))
        if worst != 0.0:
            raise AssertionError("box mesh vs the coords read back from bench.cgns "
                                 f"after the axis swap: max |diff| = {worst!r}, expected 0")
        print("check 4/4: box mesh vs the coords read back from bench.cgns, max |diff| = 0")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---- 命令行 ----


def _default_out(ni, nj, nk) -> Path:
    """缺省的算例目录：仓库上一级的 archive（量具写出的东西不落在仓库里），
    和 ``perf.py`` 的 box 落点一致。"""
    stamp = datetime.date.today().isoformat()
    return (REPO.parents[0] / "archive" / f"opencfd_jax_step8_perf_{stamp}"
            / "cases" / f"box-{ni}x{nj}x{nk}")


def main(argv=None) -> int:
    """命令行入口：先回读核对（--no-check 关掉），再造算例、打印各文件的路径和大小。"""
    parser = argparse.ArgumentParser(
        description="Step 8 量具的算例生成器：按 (ni, nj, nk) 造均匀盒子的平板类算例，"
                    "同时写出本程序的 CGNS 和原码 OpenCFD-SCU 的三份文件")
    parser.add_argument("--out", type=Path, default=None,
                        help="算例目录（缺省 <仓库上一级>/archive/opencfd_jax_step8_perf_<日期>/"
                             "cases/box-<ni>x<nj>x<nk>，按实际尺寸算）")
    parser.add_argument("--ni", type=int, default=100, help="流向点数（缺省 100）")
    parser.add_argument("--nj", type=int, default=40, help="壁面法向点数（缺省 40）")
    parser.add_argument("--nk", type=int, default=40, help="展向点数（缺省 40）")
    parser.add_argument("--dt", type=float, default=1e-4, help="时间步长（缺省 1e-4）")
    parser.add_argument("--steps", type=int, default=100,
                        help="配置里 end_time = steps×dt 的步数（缺省 100）")
    parser.add_argument("--kstep-show", type=int, default=None,
                        help="input.json 和 opencfd-scu.in 的 KSTEP_SHOW（缺省 steps+1）")
    parser.add_argument("--kstep-save", type=int, default=None,
                        help="input.json 和 opencfd-scu.in 的 KSTEP_SAVE（缺省 steps+1）")
    parser.add_argument("--check", type=Path, default=DEFAULT_ARCHIVE,
                        help="回读核对用的归档算例目录（缺省 step49_reference_original 那一份）")
    parser.add_argument("--no-check", action="store_true", help="关掉回读核对")
    args = parser.parse_args(argv)
    if args.out is None:                 # 缺省按实际的尺寸算，不提前定死
        args.out = _default_out(args.ni, args.nj, args.nk)
    if not args.no_check:
        check_against_archive(args.check)
    case = build_case(args.out, args.ni, args.nj, args.nk, dt=args.dt, steps=args.steps,
                      kstep_show=args.kstep_show, kstep_save=args.kstep_save)
    print(f"case written: {case}")
    for path in sorted(case.rglob("*")):
        if path.is_file():
            print(f"  {path}  {path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
