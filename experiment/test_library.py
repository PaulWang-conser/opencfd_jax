"""库接口：``import oj`` 以后的 ``load``、``run``、``steps`` 和边界函数（新计划 L 组，Covers AE11 到 AE15）。

jisen 2026-11-27 定的：在自己的 Python 里 ``import oj``，读 ``input.json`` 和网格，传一个自己写的
边界函数，算完把流场拿回来。第一版只管单块 CGNS 网格；边界函数不带时间。

锁五件事：
  1. ``load`` 读配置、连带读网格，给出网格信息；配置有错时，报的错和命令行的一样、带出处。
     配置可以给 ``input.json`` 的路径，也可以直接给同样结构的字典，相对路径按当前目录。
  2. 不传边界函数：库每一步交出的流场，和命令行存下的 ``b0`` 逐位相同；从头算和续算都比。单块、多块
     都交 ``{"iblk0": 流场, "iblk1": 流场, …}``，按块的顺序（jisen 2026-12-03 定）。
  3. ``steps`` 交出的步号、时间和检查点对得上；最后一步等于 ``run`` 的返回值；一步都没走时
     ``steps`` 什么都不交出，``run`` 返回起点的流场（和检查点里的那一份在阈值内相同：读回时有一次
     原始量和守恒量的来回换算）。
  4. 边界函数：在入口外面的鬼胞里改密度，入口那一列 i=0 不变（入口面每个子步都按剖面重写），
     i=1 变得最多，第 6 列起降到次正规；什么也不改的函数和不传逐位相同。壁面外面的鬼胞不进内区
     的计算（壁面开着单侧差分带），改了逐位不变。
  5. CGNS 网格（一个 zone 或多个）在 ``load`` 里过同一套放行校验和拓扑校验；文件里不止一个 zone
     而只算其中一个时，和命令行的 ``--cgns-zone`` 一样按一块的网格走，同样要给 ``flux_scale``。
  6. 源项（sol 第 6 轮咨询；jisen 2026-11-30 定先只做单块）：``source(q, info)`` 返回五个守恒变量的
     增量，加在无粘、黏性、算例自带源项之后。全零的源项和不传逐位相同；同一个 case 各次调用各取
     各的源项。六面周期的盒子里静止流体加体力，带做功和不带做功两条轨迹对解析解；五个常数源按
     Q(τ)=Q0+τS 走。多块网格给了 source 报 ``SetupError``，只选一个 zone 时能传。源项
     读得到边界函数刚写的值。坏形状、不是函数、按位置传，各有各的错；FP32 算例里结果是 FP32，
     调用者的精度还得回来。
     逐站续算：同源续算和连续算一致，换一个力以后对解析解。
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import oj  # noqa: E402
import step6_support as support  # noqa: E402
from opencfd_jax.src import io, library, main, mesh_cgns, runner, runtime_config  # noqa: E402
from opencfd_jax.src.cases import physical_params  # noqa: E402
from opencfd_jax.src.errors import RuntimeExecutionError, SetupError  # noqa: E402
from opencfd_jax.src.fields import Grid  # noqa: E402

SOURCE = support.SOURCE                       # 100×40×40，i- 入口、i+ 出口、j- 壁面、j+ 远场、k 周期
CONST = support.CONST_PROFILE
PREFIX = SOURCE.stem
X2 = support.mesh_path("x2")                  # 法向切两块的合成网格（多块的库测试用）
X2_PREFIX = X2.stem
DT = 1e-4
pytestmark = pytest.mark.skipif(not SOURCE.exists(), reason="source mesh missing")


def _config(out, **changes):
    """external_flow 的一份配置：参考网格、常数剖面、无粘、每步存盘、走一步。``changes`` 按点路径改，
    值是 None 表示删掉这一项。"""
    cfg = {"case": {"name": "external_flow"},
           "mesh": {"format": "cgns", "file": str(SOURCE)},
           "boundary": {"aoa": 0.0, "aoss": 0.0, "wall_temperature": 1.0,
                        "inflow_profile": str(CONST)},
           "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
           "numerics": {"scheme": "WENO7", "viscous": False, "vis_order": "CD8",
                        "flux_scale": list(support.FLUX_SCALE)},     # 100×40×40 的网格都要给（Step 3.5）
           "time": {"dt": DT, "end_time": DT},
           "output": {"dir": str(out), "kstep_show": 1, "kstep_save": 1}}
    for dotted, value in changes.items():
        section, key = dotted.split(".")
        if value is None:
            cfg[section].pop(key, None)
        else:
            cfg[section][key] = value
    return cfg


def _write(tmp_path, cfg, name):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def _load(tmp_path, cfg, name, **options):
    return oj.load(_write(tmp_path, cfg, name), **options)


def _saved(directory, step):
    """命令行（或库）存下的第 ``step`` 步检查点里的流场。"""
    return io.load_checkpoint(str(directory / io.checkpoint_name(PREFIX, step)))[2][0]


def _one(fields):
    """只有一块的运行交出的流场：库交 ``{"iblk0": 数组}``，取出那一个数组。"""
    assert list(fields) == ["iblk0"], list(fields)
    return fields["iblk0"]


# ---- 1. load ----

def test_load_reads_the_config_and_the_mesh(tmp_path):
    info = _load(tmp_path, _config(tmp_path / "out"), "case").info
    assert (info.ni, info.nj, info.nk) == (100, 40, 40) and info.lap == 4
    assert info.faces == {"i-": "inflow", "i+": "outflow", "j-": "wall", "j+": "farfield",
                          "k-": "periodic", "k+": "periodic"}
    assert info.inner == (slice(4, 44), slice(4, 44), slice(4, 104))
    assert info.ghosts("i-") == (slice(4, 44), slice(4, 44), slice(0, 4))
    assert info.ghosts("k+") == (slice(44, 48), slice(4, 44), slice(4, 104))
    assert info.edge("j-") == (slice(4, 44), slice(4, 5), slice(4, 104))
    assert info.edge("i+") == (slice(4, 44), slice(4, 44), slice(103, 104))
    zone = mesh_cgns.one_zone(SOURCE)
    for name, key in zip("xyz", ("Axx", "Ayy", "Azz")):
        assert info.coords[name].shape == (40, 40, 100)
        np.testing.assert_array_equal(info.coords[name], zone.coords[key])
    assert (tmp_path / "out").is_dir()                 # 输出目录在建算例以前就建好


def test_load_reports_errors_like_the_command_line(tmp_path, capsys):
    broken = tmp_path / "broken.cgns"
    broken.write_text("这不是一个 HDF5 文件", encoding="utf-8")
    cases = [
        ("JSON 里一个字段的类型不对", _config(tmp_path / "out", **{"boundary.aoa": "5"})),
        ("网格文件不在", _config(tmp_path / "out", **{"mesh.file": str(tmp_path / "nope.cgns")})),
        ("网格读不出来", _config(tmp_path / "out", **{"mesh.file": str(broken)})),
        ("有入口面，没给剖面", _config(tmp_path / "out", **{"boundary.inflow_profile": None})),
        ("没给步长", _config(tmp_path / "out", **{"time.dt": None})),
    ]
    for number, (what, cfg) in enumerate(cases):
        path = _write(tmp_path, cfg, f"bad{number}")
        with pytest.raises((runtime_config.ConfigError, SetupError)) as library:
            oj.load(path)
        with pytest.raises(SystemExit) as cli:
            main.main(["--config", str(path)])
        assert cli.value.code == 2
        kind = "config error" if isinstance(library.value, runtime_config.ConfigError) else "init error"
        assert capsys.readouterr().err.splitlines() == [f"{kind}: {library.value}"], what
        with pytest.raises(type(library.value)) as given:            # 同一份配置写成字典：消息相同
            oj.load(cfg)
        assert str(given.value) == str(library.value), what


# ---- 1b. 配置写成字典 ----

def test_load_takes_the_config_as_a_dict(tmp_path, capsys):
    """配置直接写成字典，结构和 input.json 相同：解析出的参数和读文件的只差配置的出处
    （``config_path`` 是路径还是空、``config_dict``），算一步的结果逐位相同，启动信息里
    ``config=`` 那一项写 ``dict``。"""
    from_file = _load(tmp_path, _config(tmp_path / "out"), "file")
    from_dict = oj.load(_config(tmp_path / "out"))
    assert from_file.args.config_path and not from_file.args.config_dict
    assert from_dict.args.config_path is None and from_dict.args.config_dict
    origin = {"config_path", "config_dict"}
    assert {k: v for k, v in vars(from_dict.args).items() if k not in origin} == {
        k: v for k, v in vars(from_file.args).items() if k not in origin}
    capsys.readouterr()
    _same_blocks(oj.run(from_dict), oj.run(from_file))
    assert "config=dict" in capsys.readouterr().out


def test_a_multiblock_config_too_can_be_a_dict(tmp_path, capsys):
    case = oj.load(_multiblock_config(tmp_path / "dict"))
    assert case.setup is not None and case.state is None
    capsys.readouterr()
    fields = oj.run(case)
    assert list(fields) == ["iblk0", "iblk1"]                # 按块的顺序
    assert "config=dict" in capsys.readouterr().out


def test_relative_paths_in_a_dict_are_taken_from_the_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)                 # 字典里的相对路径按当前目录解析
    cfg = _config(str(tmp_path / "out"), **{
        "mesh.file": SOURCE.relative_to(REPO).as_posix(),
        "boundary.inflow_profile": CONST.relative_to(REPO).as_posix()})
    case = oj.load(cfg)
    assert (case.args.mesh, case.args.inflow_profile) == (str(SOURCE), str(CONST))
    monkeypatch.chdir(tmp_path)             # 换了目录，同一个字典就找不到网格了
    with pytest.raises(runtime_config.ConfigError) as info:
        oj.load(cfg)
    message = str(info.value)
    assert "file pointed to by mesh.file does not exist" in message and str(tmp_path / SOURCE.relative_to(REPO)) in message


def test_a_dict_config_must_be_a_dict_at_the_top(tmp_path):
    with pytest.raises(runtime_config.ConfigError) as info:
        oj.load([_config(tmp_path / "out")])
    assert str(info.value) == "top level of the config dict must be an object, got list"


class _FsPath:
    """只实现了文件系统协议的路径对象，不是 pathlib.Path。"""

    def __init__(self, path):
        self._path = str(path)

    def __fspath__(self):
        return self._path


def test_load_takes_any_path_like_object(tmp_path):
    """凡是有 ``__fspath__`` 的都当路径读（sol 第 5 轮：起先 ``str()`` 把它转成了一串不是
    路径的文字）。"""
    case = oj.load(_FsPath(_write(tmp_path, _config(tmp_path / "out"), "case")))
    assert case.args.config_path == str(tmp_path / "case.json")


# ---- 2、3. 不传边界函数：和命令行逐位相同 ----

def test_without_a_boundary_function_the_library_is_the_command_line(tmp_path, capsys):
    three = {"time.end_time": 3 * DT}
    main.main(["--config", str(_write(tmp_path, _config(tmp_path / "cli", **three), "cli"))])
    capsys.readouterr()
    got = list(oj.steps(_load(tmp_path, _config(tmp_path / "lib", **three), "lib")))
    assert [(step, t) for step, t, _ in got] == [
        (meta["step"], meta["t"]) for meta in
        (io.load_checkpoint(str(tmp_path / "cli" / io.checkpoint_name(PREFIX, n)))[0] for n in (1, 2, 3))]
    for step, _, field in got:                        # 每一步都和命令行存下的 b0 逐位相同
        assert list(field) == ["iblk0"]
        support.same_bits(field["iblk0"], _saved(tmp_path / "cli", step))
    assert sorted(p.name for p in (tmp_path / "lib").iterdir()) == [        # 库也照 input.json 存盘
        io.checkpoint_name(PREFIX, n) for n in (1, 2, 3)]
    support.same_bits(_saved(tmp_path / "lib", 3), _saved(tmp_path / "cli", 3))
    capsys.readouterr()
    final = oj.run(_load(tmp_path, _config(tmp_path / "again", **three), "again"))
    _same_blocks(final, got[-1][2])                   # run 的返回值是最后一步交出的流场
    assert list(final) == ["iblk0"] and final["iblk0"].shape == (5, 40, 40, 100)

    # 续算：从命令行存下的第 2 步接着算两步，和命令行自己的续算比
    again = {"time.restart": str(tmp_path / "cli" / io.checkpoint_name(PREFIX, 2)), "time.end_time": 4 * DT}
    main.main(["--config", str(_write(tmp_path, _config(tmp_path / "cli2", **again), "cli2"))])
    capsys.readouterr()
    again_case = _load(tmp_path, _config(tmp_path / "lib2", **again), "lib2")
    got = list(oj.steps(again_case))
    assert [step for step, _, _ in got] == [3, 4]
    for step, _, field in got:
        support.same_bits(_one(field), _saved(tmp_path / "cli2", step))
    _same_blocks(oj.run(again_case), got[-1][2])                # 同一个 case 续算两遍，逐位相同


def test_nothing_to_advance(tmp_path, capsys):
    """起点已经在终点：steps 什么都不交出，不写检查点；run 返回起点的流场。

    起点的流场和检查点里的那一份在阈值内相同，不逐位相同：读回时要经过原始量到守恒量再回来
    的一次换算，差在舍入量级。
    """
    main.main(["--config", str(_write(tmp_path, _config(tmp_path / "cli", **{"time.end_time": 2 * DT}), "cli"))])
    capsys.readouterr()
    done = {"time.restart": str(tmp_path / "cli" / io.checkpoint_name(PREFIX, 2)), "time.end_time": 2 * DT}
    assert list(oj.steps(_load(tmp_path, _config(tmp_path / "lib", **done), "lib"))) == []
    assert not list((tmp_path / "lib").iterdir())
    support.compare(_saved(tmp_path / "cli", 2),
                    _one(oj.run(_load(tmp_path, _config(tmp_path / "lib", **done), "again"))), "起点的流场")


# ---- 4. 边界函数 ----

def _density_under(side):
    """把 ``side`` 外面四层鬼胞里的密度固定成 2。"""
    return lambda q, info: q.at[(0, *info.ghosts(side))].set(2.0)


def _same(one, other):
    one, other = np.asarray(one), np.asarray(other)
    return one.shape == other.shape and one.tobytes() == other.tobytes()


def test_a_boundary_function_changes_only_what_it_should(tmp_path, capsys):
    case = _load(tmp_path, _config(tmp_path / "out"), "case")       # 同一个 case 反复用
    plain = _one(oj.run(case))
    capsys.readouterr()
    touched = _one(oj.run(case, boundary=_density_under("i-")))
    assert touched.shape == plain.shape == (5, 40, 40, 100)
    along = np.abs(touched - plain).max(axis=(0, 1, 2))          # 每一列 i 上的最大差
    assert along[0] == 0.0 and along[1] > 1e-8 and np.all(along[6:] < 1e-12)
    # 实测（无粘，参考网格，沿 i 轴）：入口那一列 i=0 不变（入口面每个子步都按剖面重写），
    # i=1 差最大 3.4e-5，i=2..5 依次衰减，第 6 列起是舍入量级（CPU 上 1e-41 次正规，GPU 上
    # 2.2e-16：两个设备的编译次序不同，和 1.2 说的是同一件事），阈值给 1e-12
    assert _same(_one(oj.run(case, boundary=lambda q, info: q)), plain)       # 什么也不改的函数：逐位相同
    assert _same(_one(oj.run(case, boundary=_density_under("j-"))), plain)    # 壁面开着单侧带，外面的鬼胞不进内区
    # 起点的状态不因为算过一次就不能用了：推进时它的一份拷贝被捐出去，算例里的那一份还在
    assert _same(_one(oj.run(case)), plain)
    assert _same(_one([field for _, _, field in oj.steps(case)][-1]), plain)


def test_a_write_outside_the_window_is_dropped_on_a_single_block(tmp_path, capsys):
    """单块的写权和多块相同（jisen 2026-12-03 定）：只保留本块物理面边界点一层和外侧鬼胞里的改动。
    往内区深处写的改动被丢弃，和不挂逐位相同；写在远场边界点层里的在窗口里，照常生效。"""
    case = _load(tmp_path, _config(tmp_path / "out"), "case")
    plain = oj.run(case)
    capsys.readouterr()

    def deep(q, info):
        return q.at[0, 20, 20, 50].set(7.0)          # 离六面都远的内点
    assert _same_blocks(oj.run(case, boundary=deep), plain), "窗口外的改动没有被丢弃"

    def on_far_edge(q, info):                        # j+ 远场面的边界点层：在窗口里
        return q.at[(0, *info.edge("j+"))].set(1.5)
    assert not _same_blocks(oj.run(case, boundary=on_far_edge), plain), "窗口里的改动没有生效"


def test_a_boundary_function_with_a_broadcastable_shape_is_refused(tmp_path):
    """库的边界函数返回能广播的坏形状（整块只有一个值）：第一次取步就报错，里面套着 ``SetupError``，
    消息里有实得和期望的形状。不让它借“窗口外还原”的广播写成一整片边界（sol 第 17 轮）。"""
    case = _load(tmp_path, _config(tmp_path / "out"), "case")
    with pytest.raises(RuntimeExecutionError) as bad:
        next(oj.steps(case, boundary=lambda q, info: jnp.full((5, 1, 1, 1), 2.0)))
    message = str(bad.value)
    assert "(5, 1, 1, 1)" in message and "(5, 48, 48, 108)" in message
    assert "the library boundary function on block blk-1" in message
    assert isinstance(bad.value.__cause__, SetupError)


def test_a_boundary_function_returning_another_dtype_keeps_the_precision_of_the_state(tmp_path):
    """边界函数返回的 dtype 和状态不同（FP64 的算例里返回 float32）：转成状态的 dtype 再合并，结果还是
    float64；改的只是壁面外面的鬼胞，和不挂逐位相同（jisen 2026-12-03 定，和 ``source=`` 一样）。
    FP32 的算例里造不出 float64 的返回值——x64 关着，JAX 自己就把它截成 float32——所以用 FP64 的
    算例反着验这条转换。"""
    case = _load(tmp_path, _config(tmp_path / "out"), "case")
    plain = oj.run(case)
    touched = oj.run(case, boundary=lambda q, info: jnp.asarray(_density_under("j-")(q, info), jnp.float32))
    assert np.asarray(_one(touched)).dtype == np.float64
    assert _same_blocks(touched, plain)
    # 包装层本身：float32 的返回值在进“窗口外还原”以前已经是状态的 dtype（只看末态的话，删掉这层
    # 转换、靠 jnp.where 的提升也能过；sol 第 18 轮）
    from opencfd_jax.src import multiblock
    wrapped = multiblock._checked_callback(lambda q, info: jnp.asarray(q, jnp.float32), "x")
    assert wrapped(jnp.ones((5, 4, 4, 4)), None).dtype == jnp.float64


# ---- 5. 多块网格 ----

def test_the_precision_of_one_case_does_not_leak(tmp_path, capsys):
    """先 load FP64、再 load FP32，回头算 FP64 的算例还是 float64；反过来也是。"""
    fp64 = _load(tmp_path, _config(tmp_path / "p64"), "p64")
    cfg = _config(tmp_path / "p32")
    cfg["precision"] = "fp32"                       # 顶层单值字段，不在 _config 的点路径里
    fp32 = _load(tmp_path, cfg, "p32")
    assert np.asarray(_one(oj.run(fp64))).dtype == np.float64
    assert np.asarray(_one(oj.run(fp32))).dtype == np.float32
    assert np.asarray(_one(oj.run(fp64))).dtype == np.float64


def _fp32(tmp_path, name, **changes):
    """FP32 的算例（``precision`` 是顶层单值字段，不走 ``_config`` 的点路径）。"""
    cfg = _config(tmp_path / name, **changes)
    cfg["precision"] = "fp32"
    return _load(tmp_path, cfg, name)


def test_the_caller_keeps_his_own_precision_between_steps(tmp_path):
    """第 4 轮必须改 1：``steps`` 交出结果的间隙里，全局精度是调用者的。交错推进 FP64 和
    FP32 两个算例、提前关闭，精度都不串用；交错取步的结果和各自单独跑逐位相同。"""
    two = {"time.end_time": 2 * DT}
    fp64 = _load(tmp_path, _config(tmp_path / "a64", **two), "a64")
    fp32 = _fp32(tmp_path, "a32", **two)
    assert config.precision_name() == "float64"      # 建生成器不动精度
    first, second = oj.steps(fp64), oj.steps(fp32)
    got64, got32 = [next(first)], [next(second)]     # 交错取第一步
    assert config.precision_name() == "float64"      # 取完一步，调用者的精度还在
    assert np.asarray(got64[0][2]["iblk0"]).dtype == np.float64
    assert np.asarray(got32[0][2]["iblk0"]).dtype == np.float32
    got64.append(next(first))
    got32.append(next(second))
    assert config.precision_name() == "float64"
    second.close()                                   # 提前关闭：还原
    assert config.precision_name() == "float64"
    alone64 = _load(tmp_path, _config(tmp_path / "b64", **two), "b64")
    for got, alone in ((got64, alone64), (got32, _fp32(tmp_path, "b32", **two))):
        for (_, _, mine), (_, _, solo) in zip(got, oj.steps(alone)):
            _same_blocks(mine, solo)


def test_a_step_generator_respects_precision_changes_in_the_gap(tmp_path):
    """第 4 轮复审必须改 1：调用者在两次取步之间**主动改**自己的精度，改动被保留——
    第二步交出后他停在改后的精度上。第 43 轮：交出那一刻已经还清，关闭生成器时不再拿
    上一次进入时的快照去盖调用者后来改的设置。"""
    two = {"time.end_time": 2 * DT}
    case = _load(tmp_path, _config(tmp_path / "chg", **two), "chg")
    stream = oj.steps(case)
    next(stream)                                     # 第一步：交出后调用者在 FP64
    assert config.precision_name() == "float64"
    config.disable_x64()                             # 调用者在间隙切到 FP32
    try:
        step, t, field = next(stream)                # 第二步：交出后还原到 FP32
        assert config.precision_name() == "float32"
        assert np.asarray(field["iblk0"]).dtype == np.float64  # 交出的流场仍是算例精度算的
    finally:
        config.enable_x64()                          # 测试自己收尾
    stream.close()                                   # 交出那一刻已经还清：关闭不动调用者的设置
    assert config.precision_name() == "float64"      # 调用者自己改回的 FP64 保留


def test_an_advance_error_gives_the_current_precision_back(tmp_path, monkeypatch):
    """三审必须改 2：异常要来自推进路径，还原目标是**当次进入时**的精度——调用者取完
    第一步切到 FP32，第二次推进（存盘）抛错，异常抛出后他停在 FP32。撤掉生成器的异常
    恢复时，全局会留在算例的 FP64，这条回归会挂。"""
    two = {"time.end_time": 2 * DT, "output.kstep_save": 1}
    case = _load(tmp_path, _config(tmp_path / "adv", **two), "adv")
    real, calls = io.save_checkpoint, {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise OSError("第二次存盘失败")
        return real(*args, **kwargs)
    monkeypatch.setattr(io, "save_checkpoint", flaky)

    stream = oj.steps(case)
    next(stream)                                     # 第一步：存盘放行，交出后 FP64
    assert config.precision_name() == "float64"
    config.disable_x64()                             # 调用者在间隙切到 FP32
    try:
        with pytest.raises(RuntimeExecutionError, match="第二次存盘失败"):
            next(stream)                             # 第二步：存盘抛错（不是别处的错）
        assert config.precision_name() == "float32"  # 还原到当次进入时的设置
    finally:
        config.enable_x64()                          # 测试自己收尾


def test_a_failing_case_gives_the_precision_back(tmp_path):
    """第 4 轮必须改 1：FP32 算例在 run 里抛错，调用者不留在 float32。CGNS 网格的脚本在 run 时才查
    （V1.0 计划 Step 3.5 起 load 只读网格、做校验，不装配），所以缺脚本这个错也从 load 挪到了 run。"""
    config.enable_x64()                              # 前置：调用者以 FP64 进入
    cfg = _config(tmp_path / "bad")
    cfg["precision"], cfg["specificboundary"] = "fp32", "absent.py"
    bad = oj.load(_write(tmp_path, cfg, "bad"))      # load 时不查脚本
    assert config.precision_name() == "float64"
    with pytest.raises(SetupError, match="script does not exist"):
        oj.run(bad)
    assert config.precision_name() == "float64"
    with pytest.raises(RuntimeExecutionError):
        oj.run(_fp32(tmp_path, "out"), boundary=lambda q, info: q[0, 0, 0, 0, 0, 0])
    assert config.precision_name() == "float64"


# ---- 5b. 混合精度的两个开关也要还回去（sol 第 42 轮）----

def test_the_precision_context_gives_the_plan_back():
    """``_precision_for`` 退出时除了 x64，混合精度的两个开关也要还回去；调用者自己开着的
    开关原样还回去；里面抛错也还。"""
    assert (config.flux_fp32(), config.state_fp32()) == (False, False)
    with library._precision_for(SimpleNamespace(precision_plan="state-fp32-compensated")):
        assert (config.flux_fp32(), config.state_fp32()) == (True, True)
    assert (config.flux_fp32(), config.state_fp32(), config.precision_plan()) == (
        False, False, "fp64")
    config.set_flux_fp32(True)                       # 调用者自己开着通量链 FP32
    try:
        with library._precision_for(SimpleNamespace(precision_plan="fp64")):
            assert config.flux_fp32() is False
        assert (config.flux_fp32(), config.state_fp32()) == (True, False)
        with pytest.raises(RuntimeError):
            with library._precision_for(SimpleNamespace(precision_plan="state-fp32-compensated")):
                raise RuntimeError("boom")
        assert (config.flux_fp32(), config.state_fp32()) == (True, False)
    finally:
        config.set_flux_fp32(False)


def test_the_precision_plan_of_one_case_does_not_leak(tmp_path):
    """先跑带混合精度的算例，再跑不带策略的算例：全局开关还是 fp64。"""
    plain = _load(tmp_path, _config(tmp_path / "plain"), "plain")
    cfg = _config(tmp_path / "plan")
    cfg["numerics"]["precision_plan"] = "state-fp32-compensated"
    plan = _load(tmp_path, cfg, "plan")
    assert (config.flux_fp32(), config.state_fp32()) == (False, False)   # load 不留开关
    _one(oj.run(plan))
    assert (config.flux_fp32(), config.state_fp32(), config.precision_plan()) == (
        False, False, "fp64")
    assert np.asarray(_one(oj.run(plain))).dtype == np.float64


def test_the_caller_keeps_his_own_plan_between_steps(tmp_path):
    """``steps`` 交出结果的间隙里，两个开关是调用者的；交错取步、提前关闭都不串。"""
    two = {"time.end_time": 2 * DT}
    plain = _load(tmp_path, _config(tmp_path / "a", **two), "a")
    cfg = _config(tmp_path / "b", **two)
    cfg["numerics"]["precision_plan"] = "state-fp32-compensated"
    plan = _load(tmp_path, cfg, "b")
    first, second = oj.steps(plain), oj.steps(plan)
    assert (config.flux_fp32(), config.state_fp32()) == (False, False)
    next(first), next(second)
    assert (config.flux_fp32(), config.state_fp32()) == (False, False)
    next(first), next(second)
    assert (config.flux_fp32(), config.state_fp32()) == (False, False)
    second.close()                                  # 提前关闭：还原
    assert (config.flux_fp32(), config.state_fp32()) == (False, False)
    first.close()


def test_a_step_generator_respects_plan_changes_in_the_gap(tmp_path):
    """调用者在两次取步之间自己打开通量链 FP32：交出后停在他改后的设置上；关闭时还原到
    最近一次进入时的设置（和 x64 一样）。"""
    two = {"time.end_time": 2 * DT}
    case = _load(tmp_path, _config(tmp_path / "chg", **two), "chg")
    stream = oj.steps(case)
    next(stream)
    assert config.precision_plan() == "fp64"
    config.set_flux_fp32(True)
    try:
        next(stream)
        assert (config.flux_fp32(), config.state_fp32()) == (True, False)
        stream.close()                               # 当时调用者开着通量链 FP32，就保留它
        assert (config.flux_fp32(), config.state_fp32()) == (True, False)
    finally:
        config.set_flux_fp32(False)


def test_a_failing_case_gives_the_plan_back(tmp_path):
    """带混合精度的算例在 run 里抛错，调用者不留在那个策略上。"""
    assert config.precision_plan() == "fp64"        # 前置：调用者以 fp64 进入
    cfg = _config(tmp_path / "bad")
    cfg["numerics"]["precision_plan"] = "state-fp32-compensated"
    cfg["specificboundary"] = "absent.py"
    bad = _load(tmp_path, cfg, "bad")                # load 时不查脚本
    with pytest.raises(SetupError, match="script does not exist"):
        oj.run(bad)
    assert (config.flux_fp32(), config.state_fp32(), config.precision_plan()) == (
        False, False, "fp64")


def test_an_advance_error_gives_the_plan_back(tmp_path, monkeypatch):
    """推进中途抛错：混合精度的两个开关也还原到当次进入时的设置（和 x64 那条一样）。"""
    two = {"time.end_time": 2 * DT, "output.kstep_save": 1}
    cfg = _config(tmp_path / "adv", **two)
    cfg["numerics"]["precision_plan"] = "state-fp32-compensated"
    case = _load(tmp_path, cfg, "adv")
    real, calls = io.save_checkpoint, {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise OSError("第二次存盘失败")
        return real(*args, **kwargs)
    monkeypatch.setattr(io, "save_checkpoint", flaky)

    stream = oj.steps(case)
    next(stream)                                     # 第一步：存盘放行，交出后是调用者的设置
    assert (config.flux_fp32(), config.state_fp32()) == (False, False)
    with pytest.raises(RuntimeExecutionError, match="第二次存盘失败"):
        next(stream)                                 # 第二步：存盘抛错
    assert (config.flux_fp32(), config.state_fp32(), config.precision_plan()) == (
        False, False, "fp64")


def test_a_step_generator_that_never_started_changes_nothing(tmp_path):
    """生成器建了没取过步就关闭：什么都不改，调用者自己开着的开关也不动。"""
    case = _load(tmp_path, _config(tmp_path / "idle"), "idle")
    stream = oj.steps(case)
    config.set_flux_fp32(True)
    try:
        stream.close()
        assert (config.flux_fp32(), config.state_fp32()) == (True, False)
    finally:
        config.set_flux_fp32(False)


def test_closing_after_the_caller_changed_his_settings_keeps_them(tmp_path):
    """取一步、调用者在交出以后改自己的设置、直接关闭（中间没有第二次 ``next``）：关闭时
    不动他的设置（交出那一刻已经还清了，不该拿旧快照再盖一次）。"""
    case = _load(tmp_path, _config(tmp_path / "close"), "close")
    stream = oj.steps(case)
    next(stream)
    config.set_flux_fp32(True)
    config.disable_x64()
    try:
        stream.close()
        assert (config.flux_fp32(), config.state_fp32()) == (True, False)
        assert config.precision_name() == "float32"
    finally:
        config.set_flux_fp32(False)
        config.enable_x64()


def test_a_single_zone_mesh_needs_the_reference_scale(tmp_path):
    """单 zone 的网格也要给 flux_scale（V1.0 计划 Step 3.5 起不再替它自动算）：库和命令行一样
    报配置错误。"""
    cfg = _config(tmp_path / "out", **{"numerics.flux_scale": None})
    with pytest.raises(runtime_config.ConfigError, match="flux_scale"):
        oj.load(_write(tmp_path, cfg, "single"))


def test_an_explicit_zone_without_the_reference_scale_is_refused_by_the_library(tmp_path):
    """只算文件里的一个 zone、没给参考尺度：库和命令行一样报配置错误（sol 第 17 轮建议的短验收）。"""
    solo = _config(tmp_path / "solo", **{"mesh.file": str(_two_lonely_zones(tmp_path)),
                                         "boundary.inflow_profile": None,
                                         "numerics.flux_scale": None})
    with pytest.raises(runtime_config.ConfigError, match="flux_scale"):
        oj.load(_write(tmp_path, solo, "one"), zone="second")


# ---- 6. 多块网格 ----

def _two_lonely_zones(tmp_path):
    """一个文件里两个互不相连的 zone，各是参考网格的一整块；入口面换成出口，免去
    剖面旁记（这里只看多块跑得起来，不看来流）。"""
    from Grid.make_cgns_fixture import ZoneSpec, build_multizone
    zone = mesh_cgns.one_zone(SOURCE)
    path = tmp_path / "lonely.cgns"
    build_multizone(path, [ZoneSpec(name, dict(zone.coords), tuple(
        (bc.name, "BCOutflow" if bc.bc_type == "BCInflow" else bc.bc_type,
         tuple(tuple(v + 1 for v in end) for end in bc.point_range))
        for bc in zone.bcs)) for name in ("first", "second")])
    return path


def _multiblock_config(out, **changes):
    """x2（法向切两块）的多块配置：参考尺度给足，其余同单块。"""
    return _config(out, **{"mesh.file": str(X2),
                           "numerics.flux_scale": list(support.FLUX_SCALE), **changes})


def test_two_lonely_zones_run_as_two_blocks_and_one_zone_runs_alone(tmp_path):
    """互不相连的两个 zone 也是一份多块网格（每块算自己的边条）：库按 zone 交出两块；
    显式选一个 zone 的只读那一个，按一块的网格走（同样要给参考尺度）。"""
    mesh = _two_lonely_zones(tmp_path)
    cfg = _config(tmp_path / "out", **{"mesh.file": str(mesh),
                                       "numerics.flux_scale": list(support.FLUX_SCALE),
                                       "boundary.inflow_profile": None})
    fields = oj.run(_load(tmp_path, cfg, "two"))
    assert list(fields) == ["iblk0", "iblk1"]            # 按 zone 在文件里的顺序
    assert all(field.shape == (5, 40, 40, 100) for field in fields.values())
    solo = _config(tmp_path / "out2", **{"mesh.file": str(mesh),
                                         "boundary.inflow_profile": None})
    case = oj.load(_write(tmp_path, solo, "one"), zone="second")
    alone = oj.run(case)                                  # 选中的一个 zone：只有 iblk0
    assert list(alone) == ["iblk0"] and alone["iblk0"].shape == (5, 40, 40, 100)


def test_multiblock_needs_the_reference_scale(tmp_path):
    """多块不给 flux_scale：load 报配置错误，和命令行一样带出处。"""
    cfg = _config(tmp_path / "out", **{"mesh.file": str(X2), "numerics.flux_scale": None})
    with pytest.raises(runtime_config.ConfigError, match="flux_scale"):
        oj.load(_write(tmp_path, cfg, "noscale"))


def _multiblock_saved(directory, step):
    """命令行（或库）存下的第 ``step`` 步检查点：块名清单和各块的原始变量。"""
    _, blocks, fields = io.load_checkpoint(str(directory / io.checkpoint_name(X2_PREFIX, step)))
    return [entry["name"] for entry in blocks["blocks"]], fields


def test_multiblock_library_matches_the_command_line(tmp_path, capsys):
    """多块的库对命令行（AE2）：每步每块逐位相同；run 返回最后一步；续算；一步没走返回起点。"""
    three = {"time.end_time": 3 * DT}
    main.main(["--config",
               str(_write(tmp_path, _multiblock_config(tmp_path / "cli", **three), "cli"))])
    capsys.readouterr()
    got = list(oj.steps(_load(tmp_path, _multiblock_config(tmp_path / "lib", **three), "lib")))
    names, _ = _multiblock_saved(tmp_path / "cli", 1)
    keys = [f"iblk{index}" for index in range(len(names))]      # 库按块的顺序交：iblk0、iblk1…
    assert len(got) == 3 and all(isinstance(fields, dict) and list(fields) == keys
                                 for _, _, fields in got)
    for step, _, fields in got:                 # 每一步都和命令行存下的各块 b{i} 逐位相同
        saved_names, saved = _multiblock_saved(tmp_path / "cli", step)
        assert saved_names == names
        for index in range(len(names)):
            support.same_bits(fields[keys[index]], saved[index])
    assert sorted(p.name for p in (tmp_path / "lib").iterdir()) == [        # 库也照 input.json 存盘
        io.checkpoint_name(X2_PREFIX, n) for n in (1, 2, 3)]
    capsys.readouterr()
    final = oj.run(_load(tmp_path, _multiblock_config(tmp_path / "again", **three), "again"))
    for name, field in final.items():           # run 的返回值是最后一步交出的各块流场
        support.same_bits(field, got[-1][2][name])

    # 续算：从命令行存下的第 2 步接着算两步，和命令行自己的续算比
    again = {"time.restart": str(tmp_path / "cli" / io.checkpoint_name(X2_PREFIX, 2)),
             "time.end_time": 4 * DT}
    main.main(["--config",
               str(_write(tmp_path, _multiblock_config(tmp_path / "cli2", **again), "cli2"))])
    capsys.readouterr()
    again_case = _load(tmp_path, _multiblock_config(tmp_path / "lib2", **again), "lib2")
    got = list(oj.steps(again_case))
    assert [step for step, _, _ in got] == [3, 4]
    for step, _, fields in got:
        saved_names, saved = _multiblock_saved(tmp_path / "cli2", step)
        for index, name in enumerate(saved_names):
            support.same_bits(fields[f"iblk{index}"], saved[index])
    final = oj.run(again_case)                  # 同一个 case 续算两遍，逐位相同
    for name, field in final.items():
        support.same_bits(field, got[-1][2][name])


def test_multiblock_nothing_to_advance(tmp_path, capsys):
    """起点已经在终点：steps 什么都不交出，不写检查点；run 返回起点的各块流场（阈值内）。"""
    main.main(["--config",
               str(_write(tmp_path, _multiblock_config(tmp_path / "cli"), "cli"))])
    capsys.readouterr()
    done = {"time.restart": str(tmp_path / "cli" / io.checkpoint_name(X2_PREFIX, 1)),
            "time.end_time": DT}
    assert list(oj.steps(_load(tmp_path, _multiblock_config(tmp_path / "lib", **done), "lib"))) == []
    assert not list((tmp_path / "lib").iterdir())
    fields = oj.run(_load(tmp_path, _multiblock_config(tmp_path / "again", **done), "again"))
    names, saved = _multiblock_saved(tmp_path / "cli", 1)
    for index, name in enumerate(names):
        support.compare(saved[index], fields[f"iblk{index}"], f"起点 {name}")


def test_the_precision_of_a_multiblock_case_does_not_leak(tmp_path):
    """多块的 load 前后，调用者的全局精度保持不变（enter 里的精度设置挪到了 start）。"""
    before = config.precision_name()
    _load(tmp_path, _multiblock_config(tmp_path / "out"), "case")
    assert config.precision_name() == before


# ---- 8. 多块的特殊边界脚本（MO4）：按块调用，权限和边界函数相同 ----

MULTIBLOCK_SCRIPT = '''
from types import SimpleNamespace


def build_special_boundary(case):
    """多块脚本：case["blocks"] 是 {"iblk0": 网格信息, "iblk1": 网格信息, …}（断言写在工厂里）；
    只改等价整块 i 起点 0 那块的 k- 周期鬼胞，值里带上块数（2），验证块清单真的给到了脚本。"""
    count = len(case["blocks"])
    assert sorted(case["blocks"]) == [f"iblk{index}" for index in range(count)], sorted(case["blocks"])

    def bc_apply(q, info):
        if info.position[2][0] == 0:
            return q.at[(0, *info.ghosts("k-"))].set(1.0 + count)
        return q
    return SimpleNamespace(name="per_block", bc_apply=bc_apply)
'''

SINGLE_ARG_SCRIPT = '''
from types import SimpleNamespace


def build_special_boundary(case):
    def bc_apply(q):
        return q
    return SimpleNamespace(name="single", bc_apply=bc_apply)
'''

BAD_SHAPE_SCRIPT = '''
import jax.numpy as jnp
from types import SimpleNamespace


def build_special_boundary(case):
    def bc_apply(q, info):
        return jnp.zeros((5, 7, 7, 7))
    return SimpleNamespace(name="badshape", bc_apply=bc_apply)
'''


def _with_script(tmp_path, text, monkeypatch, name="script.py"):
    """把脚本目录指到临时目录，写一份脚本，返回文件名。"""
    import opencfd_jax.src.init as init
    d = tmp_path / "special"
    d.mkdir(exist_ok=True)
    (d / name).write_text(text, encoding="utf-8")
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", d)
    return name


def _multiblock_with_script(tmp_path, monkeypatch, text, name="script.py"):
    """多块配置加一份脚本（specificboundary 是顶层单值字段，不走点路径）。"""
    cfg = _multiblock_config(tmp_path / "out")
    cfg["specificboundary"] = _with_script(tmp_path, text, monkeypatch, name)
    return cfg


def test_a_multiblock_script_runs_per_block(tmp_path, monkeypatch):
    """AE4：脚本按块调用，case["blocks"] 给到每块的网格信息（块数 2 写进回调的值）；
    端到端跑通且改动进了计算。末态的鬼胞会被最后一次准备重写，所以回调直接写的值
    在装配层验。"""
    from opencfd_jax.src import multiblock

    # 装配层：直接调每块的回调，验证块清单给到了脚本、按块改
    cfg = _multiblock_with_script(tmp_path, monkeypatch, MULTIBLOCK_SCRIPT, "per_block.py")
    case = _load(tmp_path, cfg, "case")
    built = multiblock.attach_script_boundaries(
        multiblock.build_blocks(case.setup.topology, case.args,
                                multiblock._global_sizes(case.args.mesh)),
        case.setup.topology, case.args)
    starts = {block.name: block.window[0][0] for block in built.blocks}
    target = next(name for name, start in starts.items() if start == 0)
    out = next(b.execution.callback(b.cons0) for b in built.blocks if b.name == target)
    assert float(np.asarray(out)[0, 0, 4, 4]) == pytest.approx(3.0)    # 1.0 + 块数 2
    for name in (n for n in starts if n != target):
        out = next(b.execution.callback(b.cons0) for b in built.blocks if b.name == name)
        assert float(np.asarray(out)[0, 0, 4, 4]) == pytest.approx(0.0)  # 没改（初值鬼胞是零）

    # 端到端：改动进了计算（和不带脚本的运行不一样）
    plain = oj.run(_load(tmp_path, _multiblock_config(tmp_path / "out2"), "plain"))
    cfg2 = _multiblock_with_script(tmp_path, monkeypatch, MULTIBLOCK_SCRIPT, "per_block.py")
    touched = oj.run(_load(tmp_path, cfg2, "again"))
    assert [n for n in touched if not _same(touched[n], plain[n])], "脚本没有任何效果"


def test_a_single_argument_script_is_refused_on_multiblock(tmp_path, monkeypatch):
    """单参 bc_apply 在多块上拒绝：拿不到 info 分不清块。"""
    cfg = _multiblock_with_script(tmp_path, monkeypatch, SINGLE_ARG_SCRIPT, "single.py")
    with pytest.raises(SetupError, match="bc_apply"):
        oj.run(_load(tmp_path, cfg, "case"))


def test_a_wrong_shape_is_refused_on_multiblock(tmp_path, monkeypatch):
    """回调返回错形状：包装成带块名的错误（预热期抛出，套着 RuntimeExecutionError）。"""
    cfg = _multiblock_with_script(tmp_path, monkeypatch, BAD_SHAPE_SCRIPT, "badshape.py")
    with pytest.raises((SetupError, RuntimeExecutionError), match="same shape"):
        oj.run(_load(tmp_path, cfg, "case"))


def test_a_missing_multiblock_script_reports_the_origin(tmp_path):
    """多块配不存在的脚本：报带出处的初始化错误，不套"装配失败"的壳。"""
    cfg = _multiblock_config(tmp_path / "out")
    cfg["specificboundary"] = "absent.py"
    with pytest.raises(SetupError, match="specificboundary.*script does not exist"):
        oj.run(_load(tmp_path, cfg, "case"))


SAME_RULE_SCRIPT = '''
from types import SimpleNamespace


def build_special_boundary(case):
    def bc_apply(q, info):
        return q.at[(0, *info.ghosts("k-"))].set(2.0)
    return SimpleNamespace(name="same_rule", bc_apply=bc_apply)
'''


def test_a_script_and_a_boundary_function_do_the_same_thing(tmp_path, monkeypatch):
    """AE4 补（sol 第 4 轮）：同一个操作——k- 周期鬼胞的密度守恒量写成 2——写成库的边界
    函数和写成特殊边界脚本，多块上各跑一步，每块的末态逐位相同。"""
    def rule(q, info):
        return q.at[(0, *info.ghosts("k-"))].set(2.0)
    via_function = oj.run(_load(tmp_path, _multiblock_config(tmp_path / "fn"), "fn"),
                          boundary=rule)
    cfg = _multiblock_config(tmp_path / "script")
    cfg["specificboundary"] = _with_script(tmp_path, SAME_RULE_SCRIPT, monkeypatch, "same_rule.py")
    via_script = oj.run(_load(tmp_path, cfg, "script"))
    assert _same_blocks(via_function, via_script)


def test_declaring_faces_is_a_migration_error(tmp_path, monkeypatch):
    """faces 退出了契约（面类型、执行器和差分带由网格和算例定）：还声明非空的 faces 就报错。"""
    with_faces = SAME_RULE_SCRIPT.replace('name="same_rule",', 'name="same_rule", faces=(1,) * 6,')
    cfg = _multiblock_config(tmp_path / "out")
    cfg["specificboundary"] = _with_script(tmp_path, with_faces, monkeypatch, "faces.py")
    with pytest.raises(SetupError, match="declares faces"):
        oj.run(_load(tmp_path, cfg, "case"))


def test_a_block_with_only_interfaces_never_calls_the_boundary_function():
    """AE4 补（sol 第 4 轮）：box27 的中心块六面全是切口，没有物理面：物理准备整块
    跳过，边界函数一次也不跑。其余 26 块各带远场面，每步各跑一次。"""
    from opencfd_jax.src import multiblock

    built = support.blocks("box27")
    center = next(block for block in built.blocks if not block.faces)
    assert center.name == "blk-i1j1k1"
    seen = []

    def spy(q, info):
        seen.append(info.position)
        return q

    plain = multiblock.solve_step(
        multiblock.compile_blocks(built, (576.0, 576.0, 576.0)),     # 25×25×25 的等价单块
        {block.name: block.cons0 for block in built.blocks}, DT)
    attached = multiblock.attach_boundaries(built, support.topology("box27"), spy)
    trace = multiblock.solve_step(
        multiblock.compile_blocks(attached, (576.0, 576.0, 576.0)),
        {block.name: block.cons0 for block in attached.blocks}, DT)
    assert seen == [multiblock._window_kji(block.window)
                    for block in built.blocks if block.faces]      # 没有物理面的块不跑
    for block in built.blocks:                     # 挂了和不挂逐位相同
        support.same_bits(np.asarray(trace.final[block.name]),
                          np.asarray(plain.final[block.name]))


# ---- 7. 多块的边界函数（MO3）：按块调用，只许改本块物理面的窗口 ----

def _same_blocks(one, other):
    """两份流场逐块逐位相同（库交出的字典，一块或多块）。"""
    return one.keys() == other.keys() and all(_same(one[name], other[name]) for name in one)


def test_a_multiblock_boundary_function_runs_per_block_with_window_rights(tmp_path):
    """AE3：按块调用、info 按块给；空回调逐位相同；接口槽的改动不生效；
    本块周期鬼胞的改动只影响本块；position 两块拼起来是整块。"""
    seen = []
    case = _load(tmp_path, _multiblock_config(tmp_path / "out"), "case")

    def spy(q, info):
        seen.append((info.ni, info.nj, info.nk, info.faces["i+"], info.faces["i-"],
                     info.position))
        return q

    plain = oj.run(case)
    _ = oj.run(case, boundary=spy)
    assert len(seen) == 2, seen                        # 每块一次
    assert sorted((ni, nj, nk) for ni, nj, nk, _, _, _ in seen) == [
        (50, 40, 40), (51, 40, 40)]                    # 法向切块的两段，长短不一样
    assert {s[3] for s in seen} == {"interface", "outflow"}     # 块 0 的 i+ 接口、块 1 的出口
    assert {s[4] for s in seen} == {"inflow", "interface"}      # 块 0 的入口、块 1 的 i- 接口
    starts = sorted(position[2][0] for *_, position in seen)    # position 的 i 向起点
    assert starts == [0, 50]                           # 两块的窗口拼起来是整块（100）

    assert _same_blocks(oj.run(case, boundary=lambda q, info: q), plain)   # 空回调逐位相同

    # 改接口槽（每块自己的接口侧）：交换照常写，改动不生效——和不传逐位相同
    def touch_interface(q, info):
        side = "i+" if info.faces["i+"] == "interface" else "i-"
        return q.at[(0, *info.ghosts(side))].set(2.0)
    assert _same_blocks(oj.run(case, boundary=touch_interface), plain)

    # 只改块 0（等价整块 i 起点 0 的那块）的 k- 周期鬼胞：本块生效；块 1 跟着变是
    # 接口交换把变了的供体内点写了过来——块间传播本来就该有（多块对整块的一致性）
    def first_block_ghost(q, info):
        if info.position[2][0] == 0:
            return q.at[(0, *info.ghosts("k-"))].set(2.0)
        return q
    touched = oj.run(case, boundary=first_block_ghost)
    changed = [name for name in plain if not _same(touched[name], plain[name])]
    assert changed, "没有任何块变化：窗口里的改动没有生效"


def _cut_layer_rule(low_value, high_value):
    """两块的回调各自改 j+ 远场面边界点层里、落在切口层上的那一列：低侧那块（左）写
    ``low_value``，高侧那块（右）写 ``high_value``。"""
    def rule(q, info):
        low = info.position[2][0] == 0
        cut = slice(4 + info.ni - 1, 4 + info.ni) if low else slice(4, 5)
        return q.at[(0, slice(4, 4 + info.nk), slice(3 + info.nj, 4 + info.nj), cut)].set(
            low_value if low else high_value)
    return rule


def test_the_cut_layer_has_one_writer(tmp_path):
    """切口层归低侧那块管（jisen 2026-11-29 定，第 4 轮必须改 2）：两块在切口层同一个
    物理点上故意写不同的值。末态里两份逐位相同，是低侧写的那个；高侧写的等于没改，
    它那份由程序从低侧同步过来（没同步的话高侧那份还是来流值）。"""
    case = _load(tmp_path, _multiblock_config(tmp_path / "out"), "case")
    fields = oj.run(case, boundary=_cut_layer_rule(2.0, 3.0))
    left, right = (np.asarray(fields[key]) for key in ("iblk0", "iblk1"))    # 按 zone 在文件里的顺序
    on_far = (slice(None), slice(None), -1)        # j+ 远面的边界点层，每块的 (变量, k)
    support.same_bits(left[on_far + (-1,)], right[on_far + (0,)])   # 两份逐位相同
    assert (left[0, :, -1, -1] == 2.0).all()       # 低侧写的 2；高侧写的 3 没生效


def _far_rule(start_of_block):
    """j+ 远场面边界点层里、全局 i 下标不小于 30 的点，密度守恒量写成 1.5。
    ``start_of_block`` 给出本块在等价整块里 i 向的起点（整块是 0）。"""
    def rule(q, info):
        ni, nj, nk = info.ni, info.nj, info.nk
        low = max(30 - start_of_block(info), 0)
        if low >= ni:
            return q
        return q.at[(0, slice(4, 4 + nk), slice(3 + nj, 4 + nj), slice(4 + low, 4 + ni))].set(1.5)
    return rule


def test_with_a_boundary_function_the_multiblock_still_matches_the_whole_block(tmp_path):
    """挂了边界函数，多块拼回来仍然和等价整块对得上：同一个规则（远场边界点按全局
    i 下标分区）在整块上写一次，在多块上每块各写一次。切口层（左块的最后一列、右块
    的第一列）两边都归左块写，右块那份靠同步。走两步，末态在阈值内；规则确实生效
    （末态里被改的那段远场边界点就是写进去的值——回调在每次准备的最后执行）。"""
    two = {"time.end_time": 2 * DT, "numerics.precision_plan": "fp64"}   # 多块和整块按 FP64 阈值比
    runs = (("whole", _load(tmp_path, _config(tmp_path / "whole", **two), "whole"),
             _far_rule(lambda info: 0), PREFIX),
            ("multi", _load(tmp_path, _multiblock_config(tmp_path / "multi", **two), "multi"),
             _far_rule(lambda info: info.position[2][0]), X2_PREFIX))
    saved = {}
    for kind, case, rule, prefix in runs:
        oj.run(case, boundary=rule)
        meta, listing, fields = io.load_checkpoint(str(tmp_path / kind / io.checkpoint_name(prefix, 2)))
        saved[kind] = (listing, [np.asarray(io.conservative_of(f, io.phys_from_meta(meta)))
                                 for f in fields])
    back = io.assemble(saved["multi"][0], dict(zip(
        [entry["name"] for entry in saved["multi"][0]["blocks"]], saved["multi"][1])))
    support.compare(saved["whole"][1][0], back, "挂了边界函数的两步末态")
    for field in (saved["whole"][1][0], saved["multi"][1][0]):      # 全局 i≥30 的远场边界点
        np.testing.assert_allclose(field[0, :, 39, 30:], 1.5)


# ---- 9. 源项（sol 第 6 轮咨询；jisen 2026-11-30 定：先只做单块）----

ZERO = lambda q, info: jnp.zeros_like(q)                      # noqa: E731


def _constant_source(rates):
    """五个守恒变量的常数源：每单位时间各加 ``rates`` 里的值。"""
    rates = np.asarray(rates, dtype=np.float64)

    def source(q, info):
        return jnp.ones(q.shape, q.dtype) * jnp.asarray(rates, dtype=q.dtype)[:, None, None, None]
    return source


def _body_force(g, work=True):
    """x 向的单位质量体力：动量源 ρG，做功打开时能量源 (ρu)G。"""
    def source(q, info):
        du = jnp.zeros_like(q)
        du = du.at[1].set(q[0] * g)
        if work:
            du = du.at[4].set(q[1] * g)
        return du
    return source


def _periodic_box(tmp_path):
    """六面全周期的小盒子 8×7×7：源项解析解用的网格，没有入口也没有壁面。"""
    from Grid.make_cgns_fixture import build_multizone
    ni, nj, nk = 8, 7, 7
    bcs = support.outer_bcs(ni, nj, nk, low=("Ilo", "BCSymmetryPolar"),
                            high=("Ihi", "BCSymmetryPolar"), bottom=None, top=None) + (
        ("Jlo", "BCSymmetryPolar", ((1, 1, 1), (ni, 1, nk))),
        ("Jhi", "BCSymmetryPolar", ((1, nj, 1), (ni, nj, nk))))
    path = tmp_path / "periodic.cgns"
    build_multizone(path, [support.block("Zone 1", ni, nj, nk, bcs=bcs)])
    return path


def _box_config(tmp_path, name, **changes):
    """周期盒子的 external_flow 配置：无粘，dt=1e-3，缺省走 10 步、每 10 步存盘。"""
    return _config(tmp_path / name, **{
        "mesh.file": str(_periodic_box(tmp_path)), "boundary.inflow_profile": None,
        "numerics.flux_scale": [36, 42, 42],                  # 8×7×7 的盒子：其余两轴 (N-1) 的乘积
        "time.dt": 1e-3, "time.end_time": 1e-2, "output.kstep_save": 10,
        "output.kstep_show": 10, **changes})


def _still_fluid(tmp_path, cfg, name, rho=1.0, temp=1.0):
    """把 ``cfg`` 的起点换成静止流体 (ρ0, 0, 0, 0, T0)：写成一张第 0 步的检查点，``cfg`` 从它起算。"""
    case = oj.load(cfg)
    [zone] = case.setup.topology.zones
    grid, params = Grid(*zone.vertex_size), physical_params(case.args)
    field = np.zeros((5, grid.nk, grid.nj, grid.ni))
    field[0], field[4] = rho, temp
    path = tmp_path / f"{name}-initial.npz"
    io.save_checkpoint(                      # 现在的写法：一块的清单，_meta 里只有格式和文件
        path, {"b0": field},
        meta=io.checkpoint_meta(case.args, params, 0.0, 0, case.args.dt, viscous=False,
                                mesh={"format": "cgns", "file": case.args.mesh},
                                identity=io.mesh_identity(case.setup.topology.zones)),
        blocks={"blocks": [{"name": zone.name, "size": [grid.ni, grid.nj, grid.nk]}]})
    cfg["time"]["restart"] = str(path)
    return cfg


def _energy(cv):
    """由库交出的原始变量算 ρE。"""
    def energy(field):
        f = np.asarray(field)
        return f[0] * (cv * f[4] + 0.5 * (f[1] ** 2 + f[2] ** 2 + f[3] ** 2))
    return energy


def test_a_zero_source_is_no_source_and_each_call_takes_its_own(tmp_path):
    """(b)：全零的 source 和不传逐位相同；同一个 case 交替传两种 source、再不传，各取各的值。"""
    two = {"time.end_time": 2 * DT}
    case = _load(tmp_path, _config(tmp_path / "out", **two), "case")
    plain = oj.run(case)
    assert _same_blocks(oj.run(case, source=ZERO), plain)
    plus, minus = _constant_source([0, 0, 0, 0, 1.0]), _constant_source([0, 0, 0, 0, -1.0])
    a, b = oj.run(case, source=plus), oj.run(case, source=minus)
    assert not _same_blocks(a, plain) and not _same_blocks(a, b), "两种源项的结果要不同，也要和不传不同"
    assert _same_blocks(oj.run(case, source=minus), b)     # 同一个 case 再来一遍，各取各的值
    assert _same_blocks(oj.run(case), plain)
    assert _same_blocks(oj.run(case, source=plus), a)


def test_a_source_leaves_the_ghost_cells_alone(tmp_path):
    """源项只加在内区：保持原值的出口鬼层（零状态）不能被源项改成 ρ=0 而 ρE≠0——那样下一阶段的
    通量分裂在那里除以零，出口附近整片出 NaN（2026-12-12 坏状态检查查出）。"""
    case = _load(tmp_path, _config(tmp_path / "out", **{"time.end_time": 2 * DT}), "case")
    field = np.asarray(_one(oj.run(case, source=_constant_source([0, 0, 0, 0, 1.0]))))
    assert np.isfinite(field).all()


def test_a_source_that_only_writes_ghost_cells_changes_nothing(tmp_path):
    """源项只在鬼胞里返回非零值：三个 RK 阶段的右端项和末态与不传源项相同（源项只加在内区；
    Astra 第 53 轮建议）。右端项按位比时把 −0.0 归一成 +0.0：挂了源项就多一次"加全零的内区"，
    零的符号会变；末态逐位相同。"""
    from opencfd_jax.src import multiblock

    def ghost_only(q, info):
        du = jnp.zeros_like(q)
        for side in ("i-", "i+", "j-", "j+", "k-", "k+"):
            du = du.at[(4, *info.ghosts(side))].set(3.0)
        return du

    def same_stage(got, want, label):
        got, want = np.asarray(got), np.asarray(want)
        np.testing.assert_array_equal(got, want, err_msg=label)
        support.same_bits(got + 0.0, want + 0.0, label)       # 加 +0.0：−0.0 归一成 +0.0

    case = _load(tmp_path, _config(tmp_path / "out", **{"time.end_time": 2 * DT}), "case")
    plain = oj.run(case)
    assert _same_blocks(oj.run(case, source=ghost_only), plain)

    built = multiblock.build_blocks(case.setup.topology, case.args, None)
    [block] = built.blocks

    def stages(source):
        blocks = built if source is None else multiblock.attach_source(
            built, runner._source_adapter(source, case.info))
        kernels = multiblock.compile_blocks(blocks, case.setup.flux_scale, None, case.args.scheme)
        return multiblock.solve_step(kernels, {block.name: block.cons0}, DT, lean=False)

    without, with_ghosts = stages(None), stages(ghost_only)
    for stage in range(3):
        same_stage(with_ghosts.du[stage][block.name], without.du[stage][block.name],
                   f"第 {stage} 个阶段的右端项")
    support.same_bits(np.asarray(with_ghosts.final[block.name]),
                      np.asarray(without.final[block.name]), "末态")


def test_a_body_force_in_a_periodic_box_matches_the_analytic_solution(tmp_path):
    """(c)(d)：六面周期的盒子里静止流体加 x 向体力，τ 取 steps 交出的时间，每一步都比
    （sol 第 7 轮建议 4）。带做功：ρ、T 不变，u=Gτ，Δ(ρE)=½ρ0G²τ²；只给动量：速度相同，
    Δ(ρE)=0，T=T0−G²τ²/(2Cv)。ρE 由库交出的 ρ、u、v、w、T 重构。"""
    g = 1.0
    for work in (True, False):
        cfg = _still_fluid(tmp_path, _box_config(          # 和解析解比到 1e-13：显式钉 fp64
            tmp_path, f"work{work}", **{"numerics.precision_plan": "fp64"}), f"work{work}")
        case = oj.load(cfg)
        cv = physical_params(case.args).Cv
        trace = list(oj.steps(case, source=_body_force(g, work)))
        assert [step for step, _, _ in trace] == list(range(1, 11))
        for step, tau, field in trace:
            rho, u, v, w, temp = np.asarray(_one(field))
            np.testing.assert_allclose(rho, 1.0, rtol=0, atol=1e-13)
            np.testing.assert_allclose(u, g * tau, rtol=0, atol=1e-13)
            np.testing.assert_allclose(v, 0.0, rtol=0, atol=1e-13)
            np.testing.assert_allclose(w, 0.0, rtol=0, atol=1e-13)
            energy = rho * (cv * temp + 0.5 * u ** 2)
            if work:                                # ρE≈178.6，来回换算的舍入约 1e-13
                np.testing.assert_allclose(temp, 1.0, rtol=0, atol=1e-13)
                np.testing.assert_allclose(energy - cv, 0.5 * g ** 2 * tau ** 2,
                                           rtol=1e-7, atol=5e-13)   # 第一步的信号是 5e-7
            else:
                np.testing.assert_allclose(energy, cv, rtol=1e-13, atol=0)   # 能量一点没加
                drop = -g ** 2 * tau ** 2 / (2 * cv)
                np.testing.assert_allclose(temp - 1.0, drop, rtol=1e-4, atol=1e-16)


def test_five_constant_sources_add_up_linearly(tmp_path):
    """五个不同的非零常数源：盒子里的状态保持均匀，五个守恒量按 Q(τ)=Q0+τS 走。体力用例
    只激发流向动量和总能量，这条把质量和另外两个动量分量也覆盖到。"""
    rates = np.array([0.1, 0.2, 0.3, 0.05, 0.5])
    case = oj.load(_still_fluid(tmp_path, _box_config(        # 线性叠加比到 1e-11：显式钉 fp64
        tmp_path, "five", **{"numerics.precision_plan": "fp64"}), "five"))
    cv = physical_params(case.args).Cv
    step, tau, field = list(oj.steps(case, source=_constant_source(rates)))[-1]
    f = np.asarray(_one(field))
    q = np.stack([f[0], f[0] * f[1], f[0] * f[2], f[0] * f[3], _energy(cv)(f)])
    q0 = np.array([1.0, 0.0, 0.0, 0.0, cv])
    expected = np.broadcast_to((q0 + tau * rates)[:, None, None, None], q.shape)
    np.testing.assert_allclose(q, expected, rtol=1e-11, atol=1e-13)


def test_a_source_is_refused_on_a_multiblock_mesh_but_taken_on_one_zone(tmp_path):
    """(e)：多块网格传 source：run 立刻报，steps 第一次取步报，都是 SetupError；
    同一个文件只选一个 zone 时能传。"""
    case = _load(tmp_path, _multiblock_config(tmp_path / "out"), "case")
    with pytest.raises(SetupError, match="source= is only supported on a mesh with one block"):
        oj.run(case, source=ZERO)
    with pytest.raises(SetupError, match="source= is only supported on a mesh with one block"):
        next(oj.steps(case, source=ZERO))
    solo = _config(tmp_path / "solo", **{"mesh.file": str(_two_lonely_zones(tmp_path)),
                                         "boundary.inflow_profile": None})
    alone = oj.load(_write(tmp_path, solo, "one"), zone="second")
    solo_plain = oj.run(alone)
    assert _same_blocks(oj.run(alone, source=ZERO), solo_plain)
    touched = oj.run(alone, source=_constant_source([0, 0, 0, 0, 1.0]))   # 看得见的源项：
    assert not _same_blocks(touched, solo_plain)                          # 没有被单块路径悄悄忽略


def test_a_source_on_a_multiblock_mesh_is_refused_before_any_script_is_loaded(tmp_path, monkeypatch):
    """多块传 ``source=``：装配、加载脚本以前就拒，报的是源项这一条，不是脚本的那条（sol 第 17 轮）。"""
    cfg = _multiblock_with_script(tmp_path, monkeypatch, SINGLE_ARG_SCRIPT, "old.py")
    case = _load(tmp_path, cfg, "case")
    with pytest.raises(SetupError, match="source= is only supported on a mesh with one block"):
        oj.run(case, source=ZERO)


def test_a_source_reads_what_the_boundary_function_wrote(tmp_path):
    """(f)：边界函数把 j- 壁外面鬼胞的密度写成 2；源项在那之后的 q 里读它，乘上系数 c 作为
    全场的能量源。边界和源项一起传时读到的是 2：内区的 ρE 比只挂边界多 2c·τ。不挂边界时
    那里是清零的鬼胞，源项为零，和不传逐位相同。"""
    two = {"time.end_time": 2 * DT, "numerics.precision_plan": "fp64"}   # 增量 2e-4 叠在 179 上：FP64 才量得出
    case = _load(tmp_path, _config(tmp_path / "out", **two), "case")
    cv, c, tau = physical_params(case.args).Cv, 0.5, 2 * DT

    def reads(q, info):
        value = q[(0, *info.ghosts("j-"))][0, 0, 0]
        return jnp.zeros_like(q).at[4].set(jnp.full(q.shape[1:], c, q.dtype) * value)

    both = oj.run(case, boundary=_density_under("j-"), source=reads)
    bound = oj.run(case, boundary=_density_under("j-"))
    plain = oj.run(case)
    inner = (slice(2, -2), slice(6, -6), slice(20, -20))         # 离四面边界都远一些的内点
    gain = (_energy(cv)(_one(both)) - _energy(cv)(_one(bound)))[inner]
    np.testing.assert_allclose(gain, 2.0 * c * tau, rtol=1e-3, atol=0)
    assert _same_blocks(oj.run(case, source=reads), plain)


def test_a_wrong_shape_or_a_non_callable_source_is_reported(tmp_path):
    """(g)：能广播的坏形状在第一次取步时报 RuntimeExecutionError，消息里有实得和期望的形状，
    原因是适配器的 ValueError；不是函数的 source 报 SetupError（run 和 steps 都是）；
    source 只能用关键字传。"""
    case = _load(tmp_path, _config(tmp_path / "out"), "case")
    bad_shape = lambda q, info: jnp.zeros((5, 1, info.nj + 8, 1))     # noqa: E731
    with pytest.raises(RuntimeExecutionError) as bad:
        oj.run(case, source=bad_shape)
    assert "(5, 1, 48, 1)" in str(bad.value) and "(5, 48, 48, 108)" in str(bad.value)
    assert isinstance(bad.value.__cause__, ValueError)
    with pytest.raises(SetupError, match="source must be a function"):
        oj.run(case, source=1.5)
    with pytest.raises(SetupError, match="source must be a function"):
        next(oj.steps(case, source=1.5))
    with pytest.raises(TypeError):
        oj.run(case, None, ZERO)


def test_a_source_in_an_fp32_case_keeps_the_precision_and_gives_it_back(tmp_path):
    """(g)：FP32 算例里，回调把 NumPy 的 float64 常数按 q.dtype 转成源项：交出的结果是 FP32、
    贡献对得上；生成器停着的时候、走完以后、回调抛错以后，调用者都在自己的 FP64。坏形状
    的那条分支也用 FP32 算例（sol 第 7 轮：用 FP64 的话，漏了还原这条断言照样过）。"""
    g = 1.0
    cfg = _still_fluid(tmp_path, _box_config(tmp_path, "p32", **{"time.end_time": 2e-3}), "p32")
    cfg["precision"] = "fp32"
    force = np.float64(g)

    def source(q, info):
        return jnp.zeros_like(q).at[1].set(q[0] * jnp.asarray(force, dtype=q.dtype))

    config.enable_x64()
    stream = oj.steps(oj.load(cfg), source=source)
    _, tau, field = next(stream)                     # 只取一步，生成器停着
    assert config.precision_name() == "float64"
    _, tau, field = next(stream)                     # 第二步走完，生成器结束
    assert config.precision_name() == "float64"
    f = np.asarray(_one(field))
    assert f.dtype == np.float32
    np.testing.assert_allclose(f[1], g * tau, rtol=1e-5, atol=0)
    bad = _box_config(tmp_path, "bad", **{"time.end_time": 2e-3})
    bad["precision"] = "fp32"
    broken = oj.steps(oj.load(bad), source=lambda q, info: jnp.zeros((5, 1, info.nj + 8, 1)))
    with pytest.raises(RuntimeExecutionError, match="shape"):
        next(broken)
    assert config.precision_name() == "float64"


def test_the_adapter_casts_the_increment_to_the_dtype_of_q(tmp_path):
    """库那一层的转换（sol 第 7 轮建议 2）：x64 打开时给适配器一个 FP32 的 q，回调交回的是
    FP64 的 NumPy 数组，出来的增量是 FP32，不会把 FP32 算例的右端项提升成 FP64。"""
    case = _load(tmp_path, _config(tmp_path / "out"), "case")
    constant = lambda q, info: np.full(q.shape, 1.0)            # noqa: E731
    adapted = runner._source_adapter(constant, case.info)
    out = adapted(jnp.zeros((5, 48, 48, 108), jnp.float32))
    assert np.asarray(out).dtype == np.float32 and np.all(np.asarray(out) == 1.0)
    assert np.asarray(adapted(jnp.zeros((5, 48, 48, 108)))).dtype == np.float64


def test_a_restart_picks_up_the_same_or_a_new_source(tmp_path):
    """逐站续算：带做功的体力走 6 步，在第 3 步（存盘步）切开，用同一个源续 3 步，步号、
    时间、流场和连续算在阈值内一致；用同一张检查点换成 G2 续算，u=u3+G2τ、
    Δ(ρE)=ρ0(u3·G2τ+½G2²τ²)。"""
    g1, g2 = 1.0, -0.5
    fp64 = {"numerics.precision_plan": "fp64"}       # 续算和连续算比到 1e-13：显式钉 fp64
    whole = list(oj.steps(oj.load(_still_fluid(tmp_path, _box_config(
        tmp_path, "whole", **{"time.end_time": 6e-3, "output.kstep_save": 3, **fp64}), "whole")),
        source=_body_force(g1)))
    half = oj.load(_still_fluid(tmp_path, _box_config(
        tmp_path, "half", **{"time.end_time": 3e-3, "output.kstep_save": 3, **fp64}), "half"))
    saved = list(oj.steps(half, source=_body_force(g1)))[-1]
    checkpoint = tmp_path / "half" / io.checkpoint_name("periodic", 3)
    assert checkpoint.exists()
    cv = physical_params(half.args).Cv

    def continued(force):
        cfg = _box_config(tmp_path, f"cont{force}",
                          **{"time.end_time": 6e-3, "output.kstep_save": 3, **fp64})
        cfg["time"]["restart"] = str(checkpoint)
        return list(oj.steps(oj.load(cfg), source=_body_force(force)))

    again = continued(g1)
    assert [s for s, _, _ in again] == [4, 5, 6] == [s for s, _, _ in whole[3:]]
    assert [t for _, t, _ in again] == pytest.approx([t for _, t, _ in whole[3:]])
    for (_, _, mine), (_, _, solo) in zip(again, whole[3:]):
        support.compare(_one(solo), _one(mine), "同源续算")

    energy = _energy(cv)
    f3 = np.asarray(_one(saved[2]))
    for step, tau, field in continued(g2):              # 换力以后的每一步，第一步也在内
        f = np.asarray(_one(field))
        spent = tau - saved[1]
        np.testing.assert_allclose(f[1], f3[1] + g2 * spent, rtol=0, atol=1e-13)
        np.testing.assert_allclose(energy(f) - energy(f3),     # ρE≈178.6，舍入约 1e-13
                                   f3[0] * (f3[1] * g2 * spent + 0.5 * g2 ** 2 * spent ** 2),
                                   rtol=1e-6, atol=1e-13)
