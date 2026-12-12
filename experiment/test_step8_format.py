"""第八步 U1：检查点的新格式、块清单、读回、``_meta`` 和读检查点的脚本。

锁六件事：
  1. 存盘：单块和多块都存原始变量 ρ、u、v、w、T，每块一个数组 ``b{块号}``，形状
     (5, nk, nj, ni)，只有内区，各块自己的形状。多块每个保存步一个文件；``_meta`` 多出
     粘性开关、阶数、精度、网格四项，原有的项不变。
  2. 块清单：照旁记的结构写，另加每块的尺寸；按定义直接对照，不跑求解器。
  3. 读回：新格式和这一步之前的单块检查点读出来是同一个样子；形状不对、不是检查点、
     缺 ``_meta`` 都报错。
  4. 格式版本（2026-12-12 固定）：``_meta`` 记 ``format_version`` 和 ``mesh_identity``；记了
     版本的文件按版本核（版本号、必备项、类型和取值、网格、网格身份、状态的表示与精度策略、
     块清单的块名和尺寸、块数组的键名和 dtype），没记的旧文件照旧读；网格身份只认坐标和 1to1 连接；
     同一份 NPZ 里重名的成员在取值以前就拒；旧式 ``cons_0..4`` 文件自己记的物性是坏值时报带路径的
     ``CheckpointError``，缺项才用这一次的物性（sol 第 53 轮）。
  5. 拼回：``assemble`` 按定义对照，三维的坐标数组也拼得回；块清单没有位置时报错。
  6. 脚本：``outputest/snapshot_to_plt.py`` 认新旧两种格式。
"""

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import cases, io, main, mesh_cgns, multiblock  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402
import step7_support as step7  # noqa: E402

DT = 1e-4
OLD_META = {"t": DT, "step": 1, "dt": DT, "case": "made-up", "N": 8, "scheme": "UP7",
            "gamma": 1.4, "Re": 1000.0, "Ama": 0.1, "Ref_T": 288.15, "Pr": 0.7}
OLD_KEYS = [f"cons_{i}" for i in range(5)]
pytestmark = pytest.mark.skipif(not support.SOURCE.exists(), reason="source mesh missing")


def _inner(grid):
    """这一块内区的形状 (nk, nj, ni)。"""
    return tuple(s.stop - s.start for s in grid.inner()[1:])


def _one_step(base, out):
    """按 base 的配置走正式入口跑一步，输出到 out（pytest 已经建好）。返回 args。"""
    args = argparse.Namespace(**{**vars(base), "out_dir": str(out),
                                 "end_time": 1e-4, "kstep_save": 1, "kstep_show": 1})
    main.run(args)
    return args


def _meta_of(path):
    with np.load(path, allow_pickle=False) as z:
        return json.loads(z["_meta"].tobytes().decode("utf-8"))


def _meta_bytes(meta):
    return np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)


def _params():
    return support.reference().case["params"]


# ---- 1. 存盘：单块 ----

def test_single_block_checkpoint_holds_primitive_variables(tmp_path):
    """文件里恰好 b0、_meta 和一块的块清单；b0 是这一步末态内区的原始变量。"""
    args = _one_step(step7.viscous_args(step7.SOURCE), tmp_path)
    [path] = tmp_path.iterdir()
    assert path.name == io.checkpoint_name(args.out_prefix, 1)
    state = step7.reference()
    with np.load(path, allow_pickle=False) as z:
        assert sorted(z.files) == ["_blocks", "_meta", "b0"]
        assert json.loads(z["_blocks"].tobytes().decode("utf-8")) == {
            "blocks": [{"name": "blk-1", "size": [100, 40, 40]}]}
        support.same_bits(z["b0"], io.primitive_field(
            support.formal_step(state, state.cons0, args.dt),
            state.desc.grid, state.case["params"]))
        assert z["b0"].shape == (5, 40, 40, 100)


def test_a_single_zone_mesh_ignores_a_broken_sidecar(tmp_path):
    """只有一块的 CGNS 网格不读网格旁边的旁记（jisen 2026-12-03 定）：旁边放一份读不出来的旁记，
    照样能跑；清单里只有 zone 的原名和尺寸，没有位置。"""
    folder = tmp_path / "mesh"
    folder.mkdir()
    mesh = folder / "plate.cgns"
    shutil.copyfile(support.SOURCE, mesh)
    mesh.with_suffix(".json").write_text("not json", encoding="utf-8")
    args = _one_step(support.external_flow_args(mesh), tmp_path)
    _, listed, _ = io.load_checkpoint(str(tmp_path / io.checkpoint_name(args.out_prefix, 1)))
    assert listed == {"blocks": [{"name": "blk-1", "size": [100, 40, 40]}]}


def test_meta_lists_the_new_settings_and_keeps_the_old_ones(tmp_path):
    on, plain = tmp_path / "on", tmp_path / "plain"
    on.mkdir()
    plain.mkdir()
    args = _one_step(step7.viscous_args(step7.SOURCE), on)
    _one_step(support.external_flow_args(step7.SOURCE), plain)
    on_meta, off_meta = (_meta_of(part / io.checkpoint_name(args.out_prefix, 1))
                         for part in (on, plain))
    # Covers AE3：粘性打开和关闭，_meta 只差粘性开关一项
    assert on_meta["viscous"] is True and off_meta["viscous"] is False
    assert {key: value for key, value in on_meta.items() if key != "viscous"} == {
        key: value for key, value in off_meta.items() if key != "viscous"}
    assert on_meta["vis_order"] == args.vis_order and on_meta["precision"] == config.precision_name()
    assert on_meta["mesh"] == {"format": "cgns", "file": str(step7.SOURCE)}
    # 原有的项不变；V1.0 计划 Step 3.5 起一块的 CGNS 运行按多块的写法存，不再记 N；
    # Step 8 精度专项起另记精度策略和状态的表示版本（precision_plan、state_representation）；
    # 2026-12-12 起记格式版本和网格身份（format_version、mesh_identity）
    params = step7.reference().case["params"]
    assert set(on_meta) == {"format_version", "t", "step", "dt", "case", "scheme", "gamma", "Re",
                            "Ama", "Ref_T", "Pr", "viscous", "vis_order", "precision",
                            "precision_plan", "state_representation", "mesh", "mesh_identity"}
    assert on_meta["format_version"] == io.CHECKPOINT_FORMAT_VERSION == 1
    assert on_meta["mesh_identity"] == io.mesh_identity(mesh_cgns.read_cgns_zones(step7.SOURCE))
    assert on_meta["precision_plan"] == "fp64"
    assert on_meta["state_representation"] == {"version": 1, "state": "fp64"}
    assert on_meta["step"] == 1 and on_meta["t"] == pytest.approx(DT)
    assert on_meta["dt"] == pytest.approx(DT) and on_meta["case"] == "external_flow"
    assert on_meta["scheme"] == "WENO7"
    assert on_meta["gamma"] == params.gamma and on_meta["Re"] == params.Re
    assert on_meta["Ama"] == params.Ama and on_meta["Ref_T"] == params.Ref_T
    assert on_meta["Pr"] == params.Pr


def test_meta_of_builtin_and_forced_viscous_cases(tmp_path):
    """内置网格：zone 是空、尺寸取网格；强制粘性的算例 viscous 是 true。"""
    def run(case, extra):
        out = tmp_path / case
        out.mkdir()
        args = main.build_parser().parse_args(
            ["--case", case, "--dt", "1e-4", "--end-time", "1e-4", "--kstep-save", "1",
             "--kstep-show", "1", "--out-dir", str(out), "--ni", "32",
             "--nj", "16", "--nk", "4", *extra])
        main.run(args)
        return _meta_of(out / io.checkpoint_name(case, 1)), args

    sod, args = run("sod", [])
    assert sod["viscous"] is False and sod["N"] == 32
    assert sod["mesh"] == {"format": "builtin", "file": "", "zone": "", "size": [32, 16, 4]}
    assert sod["vis_order"] == args.vis_order == "CD6"
    forced, _ = run("poiseuille", [])
    assert forced["viscous"] is True          # 算例声明强制粘性


# ---- 1. 存盘：多块 ----

def test_multiblock_checkpoint_has_one_array_per_block(tmp_path):
    """Covers AE1。"""
    out = tmp_path / "x2"
    out.mkdir()
    args = support.run_args("x2", out_dir=str(out), kstep_save=1)
    main.run(args)
    assert sorted(p.name for p in out.iterdir()) == [
        io.checkpoint_name("x2", step) for step in (1, 2)]
    built = support.blocks("x2")
    inner = [_inner(block.grid) for block in built.blocks]
    meta, blocks, fields = io.load_checkpoint(
        str(out / io.checkpoint_name("x2", 2)), None, inner)
    note = support.sidecar("x2")
    assert "N" not in meta and "zone" not in meta and meta["viscous"] is False
    assert meta["mesh"] == {"format": "cgns", "file": args.mesh}
    assert blocks["global_vertices"] == note["global_vertices"]
    assert blocks["blocks"] == [dict(entry, size=list(size)[::-1])
                                for entry, size in zip(note["blocks"], inner)]
    assert [field.shape for field in fields] == [(5, 40, 40, 51), (5, 40, 40, 50)]
    # 换成守恒量、拼回的末态与等价单块在阈值内一致
    state = support.reference()
    cons = state.cons0
    for _ in range(2):
        cons = support.formal_step(state, cons, DT)
    whole = io.assemble(blocks, {entry["name"]: field for entry, field in zip(blocks["blocks"], fields)})
    back = np.asarray(cases.cons_from_state(
        {"rho": whole[0], "u": whole[1], "v": whole[2], "w": whole[3], "T": whole[4]},
        state.case["params"]))
    support.compare(np.asarray(cons)[state.desc.grid.inner()], back, "存盘读回")


SYNTHETIC = {"stair": (144.0, 144.0, 144.0),      # 13×13×13 的等价单块，各轴 (N-1)²
             "strip": (108.0, 84.0, 252.0)}       # 15×19×7：各轴是另外两轴 (N-1) 的乘积


@pytest.mark.parametrize("name", ["x2", "t3", "stair", "strip"])
def test_each_block_array_is_that_block_s_interior(tmp_path, name):
    """块号是 zone 在网格文件里的序号；各块自己的形状，不补齐。"""
    out = tmp_path / name
    out.mkdir()
    if name in SYNTHETIC:                   # 没有旁记的合成小网格，参考尺度按等价单块给
        step7.synthetic(name)
        args = argparse.Namespace(**{
            **vars(support.external_flow_args(support.MESH_DIR / f"step7-{name}.cgns")),
            "flux_scale": SYNTHETIC[name], "out_dir": str(out),
            "end_time": 1e-4, "kstep_save": 1, "kstep_show": 1})
        built, scale = step7.synthetic(name), SYNTHETIC[name]
    else:
        args = support.run_args(name, out_dir=str(out), end_time=1e-4, kstep_save=1)
        built, scale = support.blocks(name), support.FLUX_SCALE
    main.run(args)
    kernels = multiblock.compile_blocks(built, scale)
    end = multiblock.solve_step(
        kernels, {block.name: block.cons0 for block in built.blocks}, args.dt).final
    [path] = out.iterdir()
    _, _, fields = io.load_checkpoint(str(path))
    assert len(fields) == len(built.blocks)
    params = support.reference().case["params"]
    for index, block in enumerate(built.blocks):
        support.same_bits(fields[index], io.primitive_field(end[block.name], block.grid, params))
        assert fields[index].shape == (5,) + _inner(block.grid)


def test_block_list_has_no_positions_without_a_sidecar(tmp_path):
    """没有旁记的合成网格：块清单里没有全局顶点数和起止下标，读回照常。"""
    out = tmp_path / "out"
    out.mkdir()
    step7.synthetic("stair")
    args = argparse.Namespace(**{
        **vars(support.external_flow_args(support.MESH_DIR / "step7-stair.cgns")),
        "flux_scale": (144.0, 144.0, 144.0),      # 13×13×13 的等价单块，各轴 (N-1)²
        "out_dir": str(out), "end_time": 1e-4, "kstep_save": 1, "kstep_show": 1})
    main.run(args)
    built = step7.synthetic("stair").blocks
    inner = [_inner(block.grid) for block in built]
    meta, blocks, fields = io.load_checkpoint(
        str(out / io.checkpoint_name(args.out_prefix, 1)))
    assert blocks == {"blocks": [{"name": block.name, "size": list(size)[::-1]}
                                 for block, size in zip(built, inner)]}
    assert [field.shape[1:] for field in fields] == inner


def test_block_list_leaves_positions_out_when_the_sidecar_disagrees(tmp_path, capsys):
    """旁记的块名与网格对不上：块清单不记位置，打印一句提示，其余照常。

    用没有入口面的 box27。有入口面的网格要靠旁记取剖面的行，旁记对不上就跑不了
    （见 test_freestream_inlet）。"""
    mesh = tmp_path / "moved.cgns"
    shutil.copyfile(support.mesh_path("box27"), mesh)
    note = support.sidecar("box27")
    note["blocks"][0]["name"] = "not-a-zone"
    mesh.with_suffix(".json").write_text(json.dumps(note), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    args = support.run_args("box27", out_dir=str(out))
    args.mesh = str(mesh)
    main.run(args)
    assert "sidecar" in capsys.readouterr().out
    _, blocks, fields = io.load_checkpoint(str(out / io.checkpoint_name("box27", 2)))
    assert blocks == {"blocks": [
        {"name": block.name, "size": [block.grid.ni, block.grid.nj, block.grid.nk]}
        for block in support.blocks("box27").blocks]}
    assert len(fields) == 27


# ---- 2. 块清单：按定义直接对照，不跑求解器 ----

CUT = {"global_vertices": [10, 4, 4], "blocks": [
    {"name": "a", "start": [0, 0, 0], "stop": [6, 4, 4]},
    {"name": "b", "start": [5, 0, 0], "stop": [10, 4, 4]}]}


def _blocks(*sizes):
    """名义上的块：只有名字和尺寸 (ni, nj, nk)。"""
    return [SimpleNamespace(name=name, grid=SimpleNamespace(ni=ni, nj=nj, nk=nk))
            for name, (ni, nj, nk) in zip(("a", "b"), sizes)]


def test_block_list_takes_positions_from_a_matching_sidecar(capsys):
    """旁记与网格对得上：块清单照旁记的结构写，另加每块的尺寸 (ni, nj, nk)。"""
    listing = multiblock._block_list(_blocks((6, 4, 4), (5, 4, 4)), CUT)
    assert listing == {"global_vertices": [10, 4, 4], "blocks": [
        {"name": "a", "start": [0, 0, 0], "stop": [6, 4, 4], "size": [6, 4, 4]},
        {"name": "b", "start": [5, 0, 0], "stop": [10, 4, 4], "size": [5, 4, 4]}]}
    assert "note:" not in capsys.readouterr().out


def test_block_list_drops_positions_that_do_not_match(capsys):
    """尺寸对不上、缺全局顶点数、没有旁记：只记名字和尺寸，不提示。"""
    plain = {"blocks": [{"name": "a", "size": [6, 4, 4]}, {"name": "b", "size": [5, 4, 4]}]}
    shifted = dict(CUT, blocks=[dict(CUT["blocks"][0], stop=[5, 4, 4]), CUT["blocks"][1]])
    for note in (shifted, {"blocks": CUT["blocks"]}, None, {}):
        assert multiblock._block_list(_blocks((6, 4, 4), (5, 4, 4)), note) == plain
        assert "note:" not in capsys.readouterr().out


def test_block_list_warns_when_the_sidecar_names_other_blocks(capsys):
    """旁记在、块名却对不上：不记位置，另外打印一句提示。"""
    plain = {"blocks": [{"name": "a", "size": [6, 4, 4]}, {"name": "b", "size": [5, 4, 4]}]}
    renamed = dict(CUT, blocks=[dict(CUT["blocks"][0], name="zone-a"), CUT["blocks"][1]])
    assert multiblock._block_list(_blocks((6, 4, 4), (5, 4, 4)), renamed) == plain
    assert "sidecar" in capsys.readouterr().out


# ---- 3. 读回 ----

def test_load_checkpoint_reads_the_previous_layout(tmp_path):
    """Covers AE4。在测试里按这一步之前的格式写一份单块检查点。"""
    cons = np.random.default_rng(3).uniform(0.5, 1.5, (5, 4, 6, 8))
    old = tmp_path / "old.npz"
    io.save_npz(str(old), dict(zip(OLD_KEYS, cons)), OLD_META)
    assert sorted(io.load_npz(str(old))[0]) == OLD_KEYS
    _, blocks, fields = io.load_checkpoint(str(old))
    assert blocks == {} and len(fields) == 1
    support.same_bits(fields[0], io.primitive_of(cons, io.phys_from_meta(OLD_META)))
    support.same_bits(fields[0], io.load_checkpoint(str(old), support.reference().case["params"],
                                                    [(4, 6, 8)])[2][0])


@pytest.mark.parametrize("damage", ["shape", "foreign", "no-meta", "mixed"])
def test_load_checkpoint_rejects_damaged_files(tmp_path, damage):
    """读回时逐项核对形状，不做广播；不是检查点、缺 _meta、新旧键混在一起都报错。"""
    cons = np.random.default_rng(5).uniform(0.5, 1.5, (5, 4, 6, 8))
    path = tmp_path / "c.npz"
    meta_bytes = _meta_bytes(OLD_META)
    if damage == "foreign":
        np.savez(path, x=np.zeros(3), _meta=meta_bytes)
    elif damage == "no-meta":
        np.savez(path, b0=io.primitive_of(cons, io.phys_from_meta(OLD_META)))
    elif damage == "mixed":
        np.savez(path, b0=io.primitive_of(cons, io.phys_from_meta(OLD_META)), cons_0=cons[0], _meta=meta_bytes)
    else:
        io.save_checkpoint(str(path), {"b0": io.primitive_of(cons, io.phys_from_meta(OLD_META))}, OLD_META)
    with pytest.raises(io.CheckpointError):
        if damage == "shape":
            io.load_checkpoint(str(path), None, [(4, 6, 7)])
        else:
            io.load_checkpoint(str(path))


def test_load_checkpoint_rejects_extra_blocks_without_a_block_list(tmp_path):
    """没有块清单却不止一个数组：报错，不让调用方去解包。"""
    prim = np.broadcast_to(np.array([1.0, 1.0, 0.0, 0.0, 1.0])[:, None, None, None],
                           (5, 4, 6, 8))
    path = tmp_path / "c.npz"
    io.save_checkpoint(str(path), {"b0": prim, "b1": prim}, OLD_META)
    with pytest.raises(io.CheckpointError, match="b1"):
        io.load_checkpoint(str(path))


# ---- 4. 格式版本（2026-12-12 固定） ----

def _flow(shape=(5, 4, 6, 8)):
    return np.broadcast_to(np.array([1.0, 1.0, 0.0, 0.0, 1.0])[:, None, None, None], shape)


def _version1_meta(**changes):
    """版本 1 单块检查点（内置网格 8×6×4）的 ``_meta``。``changes`` 改各项，给 None 就是删掉那一项。"""
    meta = io.checkpoint_meta(
        SimpleNamespace(case="made-up", scheme="UP7", vis_order="CD8"),
        _params(), DT, 1, DT, viscous=False,
        mesh={"format": "builtin", "file": "", "zone": "", "size": [8, 6, 4]}, ni=8)
    for key, value in changes.items():
        if value is None:
            meta.pop(key, None)
        else:
            meta[key] = value
    return meta


def _version1(path, prim, blocks=True, **changes):
    """一张版本 1 的单块检查点。``changes`` 改 ``_meta`` 的项，给 None 就是删掉那一项。"""
    io.save_checkpoint(str(path), {"b0": prim}, _version1_meta(**changes),
                       blocks={"blocks": [{"name": "b0", "size": [8, 6, 4]}]} if blocks else None)
    return path


def _raw_version1(path, key="b0", prim=None, meta=None, listing=None,
                  meta_dtype=np.uint8, blocks_dtype=np.uint8):
    """绕过写入口、按版本 1 的布局直接写一个文件：块数组的键名、``_meta`` 和 ``_blocks`` 的 dtype、
    块清单都可以改坏（写入口不查这些）。"""
    prim = _flow() if prim is None else prim
    meta = _version1_meta() if meta is None else meta
    listing = {"blocks": [{"name": "b0", "size": [8, 6, 4]}]} if listing is None else listing
    np.savez(path, **{key: prim},
             _meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=meta_dtype),
             _blocks=np.frombuffer(json.dumps(listing).encode("utf-8"), dtype=blocks_dtype))
    return path


def test_a_checkpoint_write_that_fails_halfway_keeps_the_old_file(tmp_path, monkeypatch):
    """主检查点先写同目录的临时文件、写完才替换（2026-12-12 起）：首次写到一半失败，不留正式名字的
    文件；覆盖写到一半失败，旧文件原样留着。两种都不留临时文件。"""
    from opencfd_jax.src.errors import RuntimeExecutionError

    out = tmp_path / "out"
    out.mkdir()

    def run():
        main.run(main.build_parser().parse_args(
            ["--case", "sod", "--dt", "1e-4", "--end-time", "1e-4", "--kstep-save", "1",
             "--kstep-show", "1", "--out-dir", str(out), "--ni", "16", "--nj", "8", "--nk", "4"]))

    real = np.savez

    def half(target, *args, **kwargs):          # 原子写是写进文件句柄的：写出 4 个字节就满
        if not hasattr(target, "write"):
            return real(target, *args, **kwargs)
        target.write(b"PK\x03\x04")
        raise OSError("No space left on device")

    monkeypatch.setattr(io.np, "savez", half)
    with pytest.raises(RuntimeExecutionError, match="No space left on device"):
        run()
    assert not list(out.iterdir())
    monkeypatch.setattr(io.np, "savez", real)
    run()
    [first] = out.iterdir()
    before = first.read_bytes()
    monkeypatch.setattr(io.np, "savez", half)
    with pytest.raises(RuntimeExecutionError, match="No space left on device"):
        run()
    assert [p.name for p in out.iterdir()] == [first.name]
    assert first.read_bytes() == before


def test_a_checkpoint_replace_that_fails_keeps_the_old_file(tmp_path, monkeypatch):
    """替换那一步失败（os.replace 报错）：旧文件原样留着，临时文件清掉，不留正式名字的坏文件。"""
    from opencfd_jax.src.errors import RuntimeExecutionError

    out = tmp_path / "out"
    out.mkdir()

    def run():
        main.run(main.build_parser().parse_args(
            ["--case", "sod", "--dt", "1e-4", "--end-time", "1e-4", "--kstep-save", "1",
             "--kstep-show", "1", "--out-dir", str(out), "--ni", "16", "--nj", "8", "--nk", "4"]))

    run()
    [first] = out.iterdir()
    before = first.read_bytes()

    def refuse(source, target):
        raise OSError("the file is locked by another process")

    monkeypatch.setattr(io.os, "replace", refuse)
    with pytest.raises(RuntimeExecutionError, match="the file is locked"):
        run()
    assert [p.name for p in out.iterdir()] == [first.name]
    assert first.read_bytes() == before


def test_a_checkpoint_whose_temporary_file_cannot_be_created_writes_nothing(tmp_path, monkeypatch):
    """首次创建临时文件就失败（目录只读之类）：什么都不写，报运行期错误。"""
    from opencfd_jax.src.errors import RuntimeExecutionError

    out = tmp_path / "out"
    out.mkdir()

    def refuse(*args, **kwargs):
        raise OSError("Permission denied")

    monkeypatch.setattr(io.tempfile, "mkstemp", refuse)
    with pytest.raises(RuntimeExecutionError, match="Permission denied"):
        main.run(main.build_parser().parse_args(
            ["--case", "sod", "--dt", "1e-4", "--end-time", "1e-4", "--kstep-save", "1",
             "--kstep-show", "1", "--out-dir", str(out), "--ni", "16", "--nj", "8", "--nk", "4"]))
    assert not list(out.iterdir())


def test_a_full_fp32_run_records_state_fp32(tmp_path):
    """整条链 FP32 的运行（``--fp32``，策略退回 fp64）：状态的表示记 ``fp32``，不再自相矛盾地记 ``fp64``。"""
    out = tmp_path / "out"
    out.mkdir()
    args = main.build_parser().parse_args(
        ["--case", "sod", "--dt", "1e-4", "--end-time", "1e-4", "--kstep-save", "1",
         "--kstep-show", "1", "--out-dir", str(out), "--ni", "32", "--nj", "4", "--nk", "4",
         "--fp32"])
    try:
        main.run(args)
        meta = _meta_of(out / io.checkpoint_name("sod", 1))
    finally:
        config.enable_x64()
    assert meta["precision"] == "float32" and meta["precision_plan"] == "fp64"
    assert meta["state_representation"] == {"version": 1, "state": "fp32"}


def test_a_version_1_checkpoint_reads_back(tmp_path):
    """基准：按版本 1 的写法存的文件读得回来。"""
    meta, listed, fields = io.load_checkpoint(str(_version1(tmp_path / "c.npz", _flow())))
    assert meta["format_version"] == 1 and meta["mesh_identity"] is None
    assert listed == {"blocks": [{"name": "b0", "size": [8, 6, 4]}]} and len(fields) == 1


@pytest.mark.parametrize("change, words", [
    ({"format_version": 2}, "format version 2"),
    ({"format_version": "1"}, "format version '1'"),
    ({"step": None}, "is missing"),
    ({"Re": "1000"}, "_meta.Re"),
    ({"viscous": 1}, "_meta.viscous"),
    ({"mesh_identity": 7}, "_meta.mesh_identity"),
])
def test_a_recorded_format_version_is_checked(tmp_path, change, words):
    """记了格式版本的文件：版本不是这一版读的、缺必备项、类型不对，都当坏文件。"""
    path = _version1(tmp_path / "c.npz", _flow(), **change)
    with pytest.raises(io.CheckpointError, match=words):
        io.load_checkpoint(str(path))


def test_a_version_1_checkpoint_needs_a_block_list(tmp_path):
    path = _version1(tmp_path / "c.npz", _flow(), blocks=False)
    with pytest.raises(io.CheckpointError, match="no block list"):
        io.load_checkpoint(str(path))


@pytest.mark.parametrize("change, words", [
    ({"mesh": {}}, "_meta.mesh"),
    ({"mesh": {"format": "builtin"}}, "_meta.mesh"),
    ({"mesh": {"format": "cgns"}}, "_meta.mesh"),
    ({"mesh": {"format": "structured", "file": "", "zone": "", "size": [8, 6, 4]}}, "_meta.mesh"),
    ({"dt": -1.0}, "_meta.dt"),
    ({"dt": 0.0}, "_meta.dt"),
    ({"Re": 0.0}, "_meta.Re"),
    ({"Ama": -0.1}, "_meta.Ama"),
    ({"t": float("nan")}, "_meta.t"),
    ({"step": -1}, "_meta.step"),
    ({"step": 1.0}, "_meta.step"),
    ({"state_representation": {}}, "_meta.state_representation"),
    ({"state_representation": {"version": 1, "state": "fp16"}}, "_meta.state_representation"),
    ({"state_representation": {"version": "1", "state": "fp64"}}, "_meta.state_representation"),
    ({"precision": "float64", "precision_plan": "fp64",
      "state_representation": {"version": 1, "state": "fp32+comp-fp32"}}, "_meta.state_representation"),
    ({"precision": "float64", "precision_plan": "fp64",
      "state_representation": {"version": 1, "state": "fp32"}}, "_meta.state_representation"),
], ids=["空网格", "内置网格缺项", "CGNS 网格缺文件", "网格格式不认识", "负步长", "零步长",
        "零雷诺数", "负马赫数", "时间不是有限数", "负步号", "步号不是整数", "空的表示",
        "表示名不认识", "表示版本不是整数", "补偿档配 fp64 策略", "FP32 状态配 FP64 精度"])
def test_a_version_1_checkpoint_is_checked_item_by_item(tmp_path, change, words):
    """版本 1 的每一项都核（2026-12-12 收紧）：网格的格式和字段、有限的正数、步号、状态的表示，
    以及表示与精度、策略对得上。文件绕过写入口直接写，读不回来。"""
    path = _raw_version1(tmp_path / "c.npz", meta=_version1_meta(**change))
    with pytest.raises(io.CheckpointError, match=words):
        io.load_checkpoint(str(path))


@pytest.mark.parametrize("triple", [
    {"precision": "float64", "precision_plan": "fp64",
     "state_representation": {"version": 1, "state": "fp64"}},
    {"precision": "float64", "precision_plan": "flux-fp32",
     "state_representation": {"version": 1, "state": "fp64"}},
    {"precision": "float64", "precision_plan": "state-fp32-compensated",
     "state_representation": {"version": 1, "state": "fp32+comp-fp32"}},
    {"precision": "float32", "precision_plan": "fp64",
     "state_representation": {"version": 1, "state": "fp32"}},
], ids=["fp64", "通量 FP32", "补偿档", "整条链 FP32"])
def test_the_recorded_state_representation_may_be_any_consistent_one(tmp_path, triple):
    """对照：表示与精度、策略对得上的四种写法都读得回来，不只当前这一次运行的那一种。"""
    path = _raw_version1(tmp_path / "c.npz", meta=_version1_meta(**triple))
    meta = io.load_checkpoint(str(path))[0]
    assert meta["state_representation"] == triple["state_representation"]
    assert (meta["precision"], meta["precision_plan"]) == (triple["precision"], triple["precision_plan"])


@pytest.mark.parametrize("key, words", [("b00", "leading zeros"), ("b1", "without gaps"),
                                        ("B0", "not a checkpoint")],
                         ids=["重复的块号", "缺 b0", "大写"])
def test_the_block_arrays_are_numbered_b0_b1(tmp_path, key, words):
    """块数组的键名必须是 ``b0``、``b1``……：``b00`` 是重复的块号，``b1`` 缺了 ``b0``，
    大写的 ``B0`` 根本不是块数组。"""
    path = _raw_version1(tmp_path / "c.npz", key=key)
    with pytest.raises(io.CheckpointError, match=words):
        io.load_checkpoint(str(path))


@pytest.mark.parametrize("which", ["_meta", "_blocks"])
def test_meta_and_block_list_are_one_dimensional_uint8(tmp_path, which):
    """``_meta`` 和 ``_blocks`` 都是一维的 uint8 数组：字节相同、dtype 不同的不算。"""
    path = _raw_version1(tmp_path / "c.npz", **{f"{which.strip('_')}_dtype": np.int8})
    with pytest.raises(io.CheckpointError, match="one-dimensional uint8"):
        io.load_checkpoint(str(path))


def test_a_two_dimensional_meta_is_refused(tmp_path):
    path = tmp_path / "c.npz"
    np.savez(path, b0=_flow(), _meta=_meta_bytes(_version1_meta()).reshape(-1, 1),
             _blocks=_meta_bytes({"blocks": [{"name": "b0", "size": [8, 6, 4]}]}))
    with pytest.raises(io.CheckpointError, match="one-dimensional uint8"):
        io.load_checkpoint(str(path))


@pytest.mark.parametrize("listing, words", [
    ({"blocks": [{"size": [8, 6, 4]}]}, "without a name"),
    ({"blocks": [{"name": "", "size": [8, 6, 4]}]}, "without a name"),
    ({"blocks": [{"name": "b0"}]}, "three positive integers"),
    ({"blocks": [{"name": "b0", "size": [8, 6]}]}, "three positive integers"),
    ({"blocks": [{"name": "b0", "size": [8, 6, 0]}]}, "three positive integers"),
    ({"blocks": [{"name": "b0", "size": [8, 6, 4.0]}]}, "three positive integers"),
    ({"blocks": [{"name": "b0", "size": [8, 6, 4]}, {"name": "b0", "size": [8, 6, 4]}]},
     "not unique"),
    ({"blocks": [{"name": "b0", "size": [8, 6, 4]}], "global_vertices": [8, 6, 0]}, "global_vertices"),
], ids=["缺块名", "块名是空的", "缺尺寸", "尺寸只有两个", "尺寸不是正数", "尺寸不是整数",
        "块名重复", "全局顶点数不是正数"])
def test_the_block_list_is_checked_item_by_item(tmp_path, listing, words):
    """块清单的每一项都核（2026-12-12 收紧）：每块有非空的名字和三个正整数的尺寸，块名不重复，
    ``global_vertices`` 是三个正整数。单块的清单缺名字时以前会跳过一部分核对。"""
    path = _raw_version1(tmp_path / "c.npz", listing=listing)
    with pytest.raises(io.CheckpointError, match=words):
        io.load_checkpoint(str(path))


def test_block_arrays_are_float32_or_float64(tmp_path):
    """块的数组只收 float32 和 float64：别的 dtype 读回来只会算出乱七八糟的场。"""
    path = tmp_path / "c.npz"
    io.save_checkpoint(str(path), {"b0": _flow().astype(np.float16)}, OLD_META)
    with pytest.raises(io.CheckpointError, match="float32 or float64"):
        io.load_checkpoint(str(path))


def _append_member(path, name, array):
    """在同一份 NPZ 里再追加一个同名的成员。写入口（``np.savez``）写不出重名，只可能是文件被改过。"""
    import io as _bytesio
    import warnings
    import zipfile
    buffer = _bytesio.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # zipfile 对重名成员会告警
        with zipfile.ZipFile(path, "a", zipfile.ZIP_STORED) as archive:
            archive.writestr(f"{name}.npy", buffer.getvalue())
    return path


@pytest.mark.parametrize("reader", [io.load_checkpoint, io.load_mean, io.load_comp, io.load_df],
                         ids=["检查点", "时间平均", "补偿项", "数字滤波"])
def test_a_repeated_member_is_refused(tmp_path, reader):
    """同一份 NPZ 里追加第二个 ``_meta``（两份的 ``t`` 分别是 1 和 99）：``np.load`` 取最后一份，
    读到的值和文件名对不上（sol 第 53 轮）。各读入口在取值以前就拒。"""
    path = _version1(tmp_path / "c.npz", _flow())
    _append_member(path, "_meta", _meta_bytes(dict(_version1_meta(), t=99)))
    with pytest.raises(io.CheckpointError, match=r"repeated member\(s\) \['_meta'\]"):
        reader(str(path))


@pytest.mark.parametrize("which", ["_meta", "_blocks"])
def test_a_repeated_key_in_the_json_is_refused(tmp_path, which):
    """单个 ``_meta.npy`` 里的 JSON 同时有 ``"t": 1`` 和 ``"t": 99``：``json.loads`` 取最后一个，读到的值和
    文件名对不上（sol 第 54 轮）。固定格式的 JSON 解码拒同一对象里的重复键，``_meta`` 和 ``_blocks`` 共用。"""
    path = tmp_path / "c.npz"
    meta_bytes = _meta_bytes(_version1_meta())
    listing = _meta_bytes({"blocks": [{"name": "b0", "size": [8, 6, 4]}]})
    if which == "_meta":
        meta_bytes = np.frombuffer(
            ('{"t": 1, "t": 99, ' + json.dumps(_version1_meta())[1:]).encode("utf-8"), dtype=np.uint8)
    else:
        listing = np.frombuffer(
            ('{"blocks": [], "blocks": []}').encode("utf-8"), dtype=np.uint8)
    np.savez(path, b0=_flow(), _meta=meta_bytes, _blocks=listing)
    with pytest.raises(io.CheckpointError, match="repeated key"):
        io.load_checkpoint(str(path))
    if which == "_meta":
        with pytest.raises(io.CheckpointError, match="repeated key"):
            io.load_meta(str(path))


@pytest.mark.parametrize("changes, words", [
    ({"gamma": 1, "Ama": 0.1}, "gamma = 1"),
    ({"gamma": 1.0, "Ama": 0.1}, "gamma = 1.0"),
    ({"gamma": 0.0, "Ama": 0.1}, "gamma = 0.0"),
    ({"gamma": -1.4, "Ama": 0.1}, r"gamma = -1\.4"),
    ({"gamma": float("nan"), "Ama": 0.1}, "gamma = nan"),
    ({"gamma": 0.5, "Ama": 0.1}, "gamma = 0.5"),
    ({"gamma": 1.4, "Ama": 0.0}, "Ama = 0.0"),
    ({"gamma": 1.4, "Ama": float("inf")}, "Ama = inf"),
    ({"gamma": 1.4, "Ama": 1e-300}, "Ama = 1e-300"),          # Ama² 下溢成 0：原来是 ZeroDivisionError
    ({"gamma": 1.4, "Ama": 1e300}, r"Ama = 1e\+300"),         # Ama² 溢出成 inf：原来解出非有限的温度
    ({"gamma": 1, "Ama": None}, "gamma = 1"),                 # 坏值和缺项混在一起：坏值先拒
], ids=["gamma 是 1", "gamma 是 1.0", "gamma 是 0", "gamma 是负数", "gamma 不是有限数", "gamma 小于 1",
        "Ama 是 0", "Ama 不是有限数", "Ama 太小", "Ama 太大", "gamma 是 1 且缺 Ama"])
def test_a_legacy_checkpoint_with_bad_properties_is_refused(tmp_path, changes, words):
    """旧式 ``cons_0..4`` 检查点自己记的物性是坏值：逐项核已经记着的值（``gamma`` 大于 1、``Ama`` 是有限的
    正数、算出来的 ``Cv`` 有限且为正），报带路径的 ``CheckpointError``，不落到 ``ZeroDivisionError``，也不解出
    非有限的温度（sol 第 53、54 轮）。坏值和缺项混在一起时坏值先拒；确实缺项才走兼容回退。"""
    cons = np.random.default_rng(3).uniform(0.5, 1.5, (5, 4, 6, 8))
    meta = dict(OLD_META, **{key: value for key, value in changes.items() if value is not None})
    for key, value in changes.items():
        if value is None:
            meta.pop(key, None)
    path = tmp_path / "old.npz"
    io.save_npz(str(path), dict(zip(OLD_KEYS, cons)), meta)
    with pytest.raises(io.CheckpointError, match=words) as caught:
        io.load_checkpoint(str(path))
    assert "old.npz" in str(caught.value)


def test_a_legacy_checkpoint_with_one_valid_property_still_falls_back(tmp_path):
    """已经记着的那一项合法、另一项缺着：按原约定退到这一次的物性（不拒）。"""
    cons = np.random.default_rng(3).uniform(0.5, 1.5, (5, 4, 6, 8))
    path = tmp_path / "old.npz"
    meta = dict(OLD_META)
    meta.pop("Ama")
    io.save_npz(str(path), dict(zip(OLD_KEYS, cons)), meta)
    with pytest.raises(io.LegacyDecodeError):
        io.load_checkpoint(str(path))                       # 没给物性：还是换不成原始变量
    fields = io.load_checkpoint(str(path), io.phys_from_meta(OLD_META))[2]
    support.same_bits(fields[0], io.primitive_of(cons, io.phys_from_meta(OLD_META)))


def test_a_checkpoint_without_a_format_version_is_read_with_the_legacy_rules(tmp_path):
    """没记格式版本的旧文件照旧读：可以没有块清单，``_meta`` 不查必备项。"""
    path = tmp_path / "old.npz"
    io.save_checkpoint(str(path), {"b0": _flow()}, OLD_META)
    meta, listed, fields = io.load_checkpoint(str(path))
    assert (meta, listed) == (OLD_META, {}) and len(fields) == 1


def test_mesh_identity_follows_coordinates_and_connections():
    """网格身份只认坐标和 1to1 连接：同一个文件两次算的一样；坐标或连接改了就不一样；边条不算。"""
    from dataclasses import replace

    [zone] = mesh_cgns.read_cgns_zones(support.SOURCE)
    mine = io.mesh_identity((zone,))
    assert mine == io.mesh_identity(mesh_cgns.read_cgns_zones(support.SOURCE))
    assert mine["zones"] == 1 and len(mine["sha256"]) == 64
    assert io.mesh_identity((replace(zone, bcs=()),)) == mine
    moved = dict(zone.coords)
    moved["Axx"] = np.array(zone.coords["Axx"], copy=True)
    moved["Axx"][0, 0, 0] += 1e-9
    assert io.mesh_identity((replace(zone, coords=moved),))["sha256"] != mine["sha256"]
    link = mesh_cgns.CgnsConnection("c1", zone.name, ((1, 1, 1), (1, 40, 40)),
                                    ((1, 1, 1), (1, 40, 40)), (1, 2, 3))
    linked = io.mesh_identity((replace(zone, connections=(link,)),))
    assert linked["sha256"] != mine["sha256"]
    turned = io.mesh_identity((replace(zone, connections=(replace(link, transform=(3, 2, 1)),)),))
    assert turned["sha256"] != linked["sha256"]


# ---- 4. 拼回 ----

def test_assemble_matches_its_definition():
    """后写的盖住先写的。"""
    note = support.sidecar("t3")
    pieces = {block.name: np.random.default_rng(index).standard_normal((5,) + _inner(block.grid))
              for index, block in enumerate(support.blocks("t3").blocks)}
    whole = io.assemble(note, pieces)
    want = np.full((5, 40, 40, 100), np.nan)
    for entry in note["blocks"]:
        want[(slice(None),) + io.block_window(entry)] = pieces[entry["name"]]
    support.same_bits(whole, want)


def test_assemble_takes_arrays_without_a_leading_axis():
    """坐标那样的三维数组也拼得回：最后三根轴是 (k, j, i)。形状对不上时报错，不做广播。"""
    note = support.sidecar("x2")
    left, right = support.blocks("x2").blocks
    coords = {block.name: np.full(_inner(block.grid), index, dtype=float)
              for index, block in enumerate((left, right))}
    want = np.empty((40, 40, 100))
    want[:, :, :51] = 0.0
    want[:, :, 50:] = 1.0                        # 切口那一层：后写的盖住先写的
    support.same_bits(io.assemble(note, coords), want)
    for broken in ({left.name: np.zeros((5, 5, 5)), right.name: coords[right.name]},
                   {left.name: np.zeros((5, 5, 5, 5)), right.name: coords[right.name]}):
        with pytest.raises(io.CheckpointError, match="but the array interior"):
            io.assemble(note, broken)
    support.same_bits(
        io.assemble(note, {left.name: np.zeros((5,) + _inner(left.grid)),
                           right.name: np.zeros((5,) + _inner(right.grid))}),
        np.zeros((5, 40, 40, 100)))


def test_assemble_needs_positions():
    with pytest.raises(ValueError, match="positions"):
        io.assemble({"blocks": [{"name": "a"}]}, {"a": np.zeros((5, 2, 2, 2))})


@pytest.mark.parametrize("where, out_dir, prefix, step, wanted", [
    ("out", "out", "sod", 1, 2),             # 改过名：文件名是第 2 步，记的步号是 1
    ("out", "out", "sod", 2, None),          # 文件名与记的步号一致，以后的文件步号更大
    ("out", "out", "sod", 3, None),          # 记的步号已经不小于文件名里的
    ("elsewhere", "out", "sod", 1, None),    # 不在输出目录里
    ("out", "out", "tg", 1, None),           # 前缀不同
], ids=["改过名", "步号一致", "记的步号更大", "不在输出目录", "前缀不同"])
def test_clobber_step_matches_its_definition(tmp_path, where, out_dir, prefix, step, wanted):
    """这次的运行会不会把续算的检查点覆盖掉：只有它在输出目录里、文件名是这次运行的前缀
    加一个比它记的步号大的步号时才会。"""
    (tmp_path / "out").mkdir()
    (tmp_path / "elsewhere").mkdir()
    restart = tmp_path / where / io.checkpoint_name("sod", 2)
    restart.touch()
    assert io.clobber_step(restart, tmp_path / out_dir, prefix, step) == wanted


# ---- 5. 脚本 ----

def _snapshot_module():
    spec = importlib.util.spec_from_file_location(
        "snapshot_to_plt", REPO / "outputest" / "snapshot_to_plt.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_snapshot_to_plt_reads_both_layouts(tmp_path, capsys, monkeypatch):
    """转出的文件里是原始量；新旧两种格式都认。"""
    module = _snapshot_module()
    rng = np.random.default_rng(11)
    prim = np.stack([rng.uniform(0.5, 1.5, (3, 4, 5)),
                     *rng.uniform(-0.2, 0.2, (3, 3, 4, 5)),
                     rng.uniform(0.8, 1.2, (3, 4, 5))])
    cons = np.asarray(cases.cons_from_state(
        {"rho": prim[0], "u": prim[1], "v": prim[2], "w": prim[3], "T": prim[4]},
        support.reference().case["params"]))
    old, new = tmp_path / "old.npz", tmp_path / "new.npz"
    io.save_npz(str(old), dict(zip(OLD_KEYS, cons)), OLD_META)
    io.save_checkpoint(str(new), {"b0": prim}, OLD_META)
    for path in (old, new):
        got, meta = module.load_snapshot(str(path))
        assert got.shape == (5, 3, 4, 5) and meta == OLD_META
    support.same_bits(module.load_snapshot(str(new))[0], prim)
    np.testing.assert_allclose(module.load_snapshot(str(old))[0], prim, rtol=0, atol=1e-12)
    monkeypatch.setattr(sys, "argv", ["snapshot_to_plt.py", str(new), "--report-only"])
    module.main()
    assert "rho" in capsys.readouterr().out


def test_snapshot_to_plt_refuses_a_multiblock_checkpoint(tmp_path):
    """多块的检查点只导出第 0 块会悄悄丢掉其余的：明确报错。"""
    module = _snapshot_module()
    prim = np.random.default_rng(13).uniform(0.5, 1.5, (5, 3, 4, 5))
    multi = tmp_path / "multi.npz"
    io.save_checkpoint(str(multi), {"b0": prim, "b1": prim}, OLD_META, blocks={
        "blocks": [{"name": "a", "size": [5, 4, 3]}, {"name": "b", "size": [5, 4, 3]}]})
    with pytest.raises(ValueError, match="多块"):
        module.load_snapshot(str(multi))


def test_snapshot_to_plt_reads_a_single_block_checkpoint_with_a_block_list(tmp_path):
    """正式入口现在给单块的检查点也写一份块清单（只有一块）：照旧只导出这一块。"""
    module = _snapshot_module()
    prim = np.random.default_rng(17).uniform(0.5, 1.5, (5, 3, 4, 5))
    listed = tmp_path / "listed.npz"
    io.save_checkpoint(str(listed), {"b0": prim}, OLD_META,
                       blocks={"blocks": [{"name": "b0", "size": [5, 4, 3]}]})
    support.same_bits(module.load_snapshot(str(listed))[0], prim)
