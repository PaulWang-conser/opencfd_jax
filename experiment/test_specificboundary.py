"""specificboundary 配置入口的行为测试（Step 4.n ⑥，2026-11-23；Step 3.5 ②a 改成双参、统一挂载，2026-12-03）。

覆盖：合法脚本挂在 generic 执行器的回调上（内置网格、单 zone 的 CGNS），脚本工厂拿到的块清单和物性；
非法文件名、缺脚本、缺入口、与 plate、channel 互斥（external_flow 从 MO4 起不再互斥）、load_config 顶层键解析；
旧的写法（单参的 ``bc_apply(q)``、声明非空的 ``faces``）报迁移错；同一个操作写成脚本和写成库的边界函数，
单块上结果逐位相同。脚本目录用 monkeypatch 指向临时目录，不污染 src/special_boundaries/。
这些配置错一律报 SetupError，消息带出处（补尾巴 A 组，jisen 2026-11-27 定的）。
多块的脚本验收在 experiment/test_library.py（复用那里的多块配置）。
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

import jax.numpy as jnp  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import oj  # noqa: E402
import step6_support as support  # noqa: E402
from opencfd_jax.src import init, runtime_config  # noqa: E402
from opencfd_jax.src.cases import build_case  # noqa: E402
from opencfd_jax.src.errors import SetupError  # noqa: E402
from opencfd_jax.src.mesh_data import FaceBoundary  # noqa: E402

VALID_SCRIPT = '''
from types import SimpleNamespace


def build_special_boundary(case):
    """最小合法脚本：在边界点层的一个点注入固定密度。"""
    def bc_apply(q, info):
        return q.at[0, 4, 4, 4].set(2.0)
    return SimpleNamespace(name="demo", bc_apply=bc_apply)
'''

SEEING_SCRIPT = '''
import json
from pathlib import Path
from types import SimpleNamespace


def build_special_boundary(case):
    """把工厂拿到的东西记到脚本旁边的 seen.json 里：块清单的键、物性、第一块的网格信息。"""
    info = case["blocks"]["iblk0"]
    Path(__file__).with_name("seen.json").write_text(json.dumps({
        "keys": sorted(case["blocks"]), "gamma": case["params"].gamma,
        "coords": None if info.coords is None else sorted(info.coords),
        "faces": info.faces, "position": info.position, "lap": info.lap}), encoding="utf-8")

    def bc_apply(q, info):
        return q
    return SimpleNamespace(bc_apply=bc_apply)
'''


def _base_args(**kw):
    args = SimpleNamespace(case="sod", ni=16, nj=4, nk=4, Re=1000.0, Ama=1.0,
                           p_grad=0.1, scheme="UP7", viscous=True,
                           plate_dif_bound=None, specificboundary=None)
    for k, v in kw.items():
        setattr(args, k, v)
    return args


def _make_script(tmp_path, text=VALID_SCRIPT, name="demo.py"):
    d = tmp_path / "special"
    d.mkdir(exist_ok=True)
    (d / name).write_text(text, encoding="utf-8")
    return d


def _seen(tmp_path):
    return json.loads((tmp_path / "special" / "seen.json").read_text(encoding="utf-8"))


def _same(one, other):
    one, other = np.asarray(one), np.asarray(other)
    return one.dtype == other.dtype and one.shape == other.shape and one.tobytes() == other.tobytes()


def _cgns_config(out, steps=1):
    """external_flow 的一份配置：参考网格（100×40×40，i- 入口、i+ 出口、j- 壁面、j+ 远场、k 周期），
    常数剖面、WENO7、无粘，走 ``steps`` 步。"""
    return {"case": {"name": "external_flow"},
            "mesh": {"format": "cgns", "file": str(support.SOURCE)},
            "boundary": {"aoa": 0.0, "aoss": 0.0, "wall_temperature": 1.0,
                         "inflow_profile": str(support.CONST_PROFILE)},
            "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
            "numerics": {"scheme": "WENO7", "viscous": False, "vis_order": "CD8",
                         "flux_scale": [1521, 3861, 3861]},
            "time": {"dt": 1e-4, "end_time": steps * 1e-4},
            "output": {"dir": str(out), "kstep_show": 1, "kstep_save": 1}}


# ---- 合法脚本：挂在 generic 执行器的回调上 ----

def test_a_valid_script_is_attached_to_the_generic_execution(tmp_path, monkeypatch):
    """合法脚本挂在 generic 执行器的回调上：和不挂脚本相比，只有脚本写的那个点不一样。"""
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path))
    state = init.prepare(_base_args(specificboundary="demo.py"))
    assert state.execution.mode == "generic" and state.execution.callback is not None
    plain = np.asarray(init.prepare(_base_args()).execution.prepare(state.cons0))
    out = np.asarray(state.execution.prepare(state.cons0))
    assert out.shape == plain.shape
    assert out[0, 4, 4, 4] == pytest.approx(2.0) and plain[0, 4, 4, 4] != pytest.approx(2.0)
    touched = np.zeros(out.shape[1:], dtype=bool)
    touched[4, 4, 4] = True
    np.testing.assert_array_equal(out[:, ~touched], plain[:, ~touched])


def test_without_a_script_the_execution_has_no_callback():
    state = init.prepare(_base_args())
    assert state.execution.mode == "generic" and state.execution.callback is None


def test_prepare_end_to_end_with_specificboundary(tmp_path, monkeypatch):
    """init.prepare 全链：JIT 前挂载、精度先于数组、回调可达。"""
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path))
    state = init.prepare(_base_args(specificboundary="demo.py"))
    assert state.execution.mode == "generic" and state.execution.callback is not None
    out = state.execution.prepare(state.cons0)
    assert float(out[0, 4, 4, 4]) == pytest.approx(2.0)
    assert jnp.asarray(state.cons0).dtype == jnp.float64


def test_builtin_poiseuille_with_a_wall_takes_a_script(tmp_path, monkeypatch):
    """内置 Poiseuille（j 向 WALL）+ 脚本能装上：脚本挂在 generic 执行器上，壁面照旧由常规处理写
    （通用 WALL 无回调面是合法组合——曾 validate 被误拒，Astra 复审）。"""
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path))
    state = init.prepare(_base_args(case="poiseuille", specificboundary="demo.py"))
    assert state.execution.mode == "generic" and state.execution.callback is not None
    assert [face.kind for face in state.execution.faces if face.side == "j-"] == ["wall"]


def test_cgns_mixed_sides_inherited_and_executable(tmp_path, monkeypatch):
    """终审 P2：i- 出流 / i+ 远场的异类面挂脚本能装配、可执行；面由算例定，脚本不声明面。"""
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path))
    args = _base_args(specificboundary="demo.py", case="poiseuille")
    faces = (
        FaceBoundary("i-", 0, "outflow", "halo", False),
        FaceBoundary("i+", 0, "farfield", "halo", False),
        FaceBoundary("j-", 1, "outflow", "halo", False),
        FaceBoundary("j+", 1, "outflow", "halo", False),
        FaceBoundary("k-", 2, "outflow", "halo", False),
        FaceBoundary("k+", 2, "outflow", "halo", False),
    )
    case = build_case(args)
    case["faces"] = faces
    case["farfield"] = [1.0, 1.0, 0.0, 0.0, 2.5]
    state = init.attach_specificboundary(args, init.state_of(case, args))
    assert state.execution.mode == "generic"
    out = state.execution.prepare(case["cons0"])
    assert float(out[0, 4, 4, 4]) == pytest.approx(2.0)  # 回调生效


# ---- 工厂拿到什么 ----

def test_the_factory_gets_the_block_list_and_the_params_on_a_builtin_mesh(tmp_path, monkeypatch):
    """工厂拿到 {"blocks": {"iblk0": 网格信息}, "params": 物性}：单块只有 iblk0；内置网格没有坐标，
    窗口是整块的（(k, j, i)，左闭右开），边条是算例的六侧。"""
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path, SEEING_SCRIPT, "seeing.py"))
    state = init.prepare(_base_args(specificboundary="seeing.py"))
    seen = _seen(tmp_path)
    assert seen["keys"] == ["iblk0"] and seen["gamma"] == state.case["params"].gamma
    assert seen["coords"] is None and seen["lap"] == 4
    assert seen["position"] == [[0, 4], [0, 4], [0, 16]]
    assert seen["faces"] == {"i-": "outflow", "i+": "outflow", "j-": "periodic", "j+": "periodic",
                             "k-": "periodic", "k+": "periodic"}


def test_external_flow_takes_a_script_on_a_single_zone_mesh(tmp_path, monkeypatch):
    """external_flow 不与脚本互斥：单 zone 的 CGNS 网格上脚本照常挂上，工厂拿到的网格信息带
    坐标和整块的窗口。V1.0 计划 Step 3.5 起 CGNS 网格的脚本都在 oj.run 时检查，oj.load 时不查。"""
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path, SEEING_SCRIPT, "seeing.py"))
    case = oj.load(dict(_cgns_config(tmp_path / "script"), specificboundary="seeing.py"))
    assert case.setup is not None and case.info is not None
    assert not (tmp_path / "special" / "seen.json").exists()    # oj.load 时不装配，工厂还没被调用
    oj.run(case)
    seen = _seen(tmp_path)
    assert seen["keys"] == ["iblk0"] and seen["coords"] == ["x", "y", "z"]
    assert seen["position"] == [[0, 40], [0, 40], [0, 100]]
    assert seen["faces"] == {"i-": "inflow", "i+": "outflow", "j-": "wall", "j+": "farfield",
                             "k-": "periodic", "k+": "periodic"}


# ---- 旧的写法报迁移错 ----

def test_a_single_argument_callback_is_a_migration_error(tmp_path, monkeypatch):
    """旧的写法 bc_apply(q) 拒绝（单块、多块一样）：拿不到 info 就分不清块。"""
    old = VALID_SCRIPT.replace("def bc_apply(q, info):", "def bc_apply(q):")
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path, old, "old.py"))
    with pytest.raises(SetupError, match=r"bc_apply\(q, info\)"):
        init.prepare(_base_args(specificboundary="old.py"))


def test_declaring_faces_is_a_migration_error_and_the_name_is_optional(tmp_path, monkeypatch):
    """faces 退出了契约（面类型、执行器和差分带由网格和算例定）：还声明非空的 faces 就报错；name 可给可不给。"""
    with_faces = VALID_SCRIPT.replace('name="demo",', 'name="demo", faces=(1, 2, 3, 4, 5, 6),')
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path, with_faces, "faces.py"))
    with pytest.raises(SetupError, match="declares faces"):
        init.prepare(_base_args(specificboundary="faces.py"))
    no_name = VALID_SCRIPT.replace('name="demo", ', "")
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path, no_name, "noname.py"))
    state = init.prepare(_base_args(specificboundary="noname.py"))
    assert state.execution.callback is not None


# ---- 配置错：报带出处的初始化错误 ----

def test_rejects_pathlike_name(tmp_path, monkeypatch):
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path))
    with pytest.raises(SetupError, match="plain file name"):
        init.prepare(_base_args(specificboundary="../escape.py"))


def test_rejects_missing_script(tmp_path, monkeypatch):
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path))
    with pytest.raises(SetupError, match="does not exist"):
        init.prepare(_base_args(specificboundary="absent.py"))


def test_rejects_missing_entry(tmp_path, monkeypatch):
    d = _make_script(tmp_path, text="X = 1\n", name="noentry.py")
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", d)
    with pytest.raises(SetupError, match="build_special_boundary"):
        init.prepare(_base_args(specificboundary="noentry.py"))


def test_rejects_conflict_with_plate(tmp_path, monkeypatch):
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path))
    with pytest.raises(SetupError, match="mutually exclusive"):
        init.prepare(_base_args(case="plate", specificboundary="demo.py"))


def test_load_config_parses_top_level_string(tmp_path):
    cfg_file = tmp_path / "run.json"
    cfg_file.write_text(
        '{"case": {"name": "sod"}, "specificboundary": "demo.py",'
        ' "time": {"dt": 1e-4, "end_time": 1e-4}}', encoding="utf-8")
    cfg = runtime_config.load_config(str(cfg_file))
    assert cfg.values["specificboundary"] == "demo.py"
    bad = tmp_path / "bad.json"
    bad.write_text('{"specificboundary": 42}', encoding="utf-8")
    with pytest.raises(Exception, match="must be a string naming a script"):
        runtime_config.load_config(str(bad))


def test_rejects_non_py_and_directory_escape(tmp_path, monkeypatch):
    """README.md 之类的非 .py 纯文件名必须拒绝。"""
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path))
    for bad in ("README.md", "demo.PY ", "sub/dir.py"):
        with pytest.raises((SetupError,)):
            init.prepare(_base_args(specificboundary=bad.strip() if bad != "sub/dir.py" else bad))


FIXTURE = Path(__file__).resolve().parents[1] / "Grid" / "fixtures" / "poiseuille_box.cgns"


def test_poiseuille_no_longer_runs_on_a_cgns_mesh():
    """2026-12-03 起 poiseuille 只剩内置网格，配 CGNS 网格直接报错。external_flow 上手填的六元组
    由入口的放行校验拒绝（test_step6_config 的 UNRELEASED 表里有 --plate-dif-bound）。"""
    case = "poiseuille"
    kw = dict(case=case, ni=16, nj=16, nk=8, Re=1000.0, Ama=0.1,
              p_grad=0.0, scheme="UP7", viscous=True, vis_order="CD8",
              ref_t=288.15, pr=0.7, plate_dif_bound="0 0 0 0 1 0",
              mesh_format="cgns", mesh=str(FIXTURE),
              boundary_wall_temperature=None)
    with pytest.raises(ValueError, match="poiseuille uses the built-in mesh"):
        build_case(_base_args(**kw))


# ---- 走库：端到端 ----

def test_single_block_cgns_with_plain_inflow_mounts_and_runs(tmp_path, monkeypatch):
    """MO4 收尾（第 4 轮必须改 5）：单块 CGNS 的普通入口按剖面写（executor=halo，轴级代表值取低侧的
    inflow），挂脚本走真实的初始化和一步推进——脚本挂在 generic 执行器的回调上，和入口的常规写法共存。
    脚本在边界点层注入密度 2，走一步后内区有变化、最大差在注入点。"""
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path))

    def load(name, script=None):
        cfg = _cgns_config(tmp_path / name)
        if script is not None:
            cfg["specificboundary"] = script
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return oj.load(path)

    plain = oj.run(load("plain"))["iblk0"]
    touched = oj.run(load("script", "demo.py"))["iblk0"]
    assert touched.shape == plain.shape == (5, 40, 40, 100)
    gap = np.abs(touched - plain)
    assert gap[0, 0, 0, 0] > 1e-6                # 注入点（k=j=i=4 是内区第一个点）
    assert np.unravel_index(gap.argmax(), gap.shape)[1:] == (0, 0, 0)


def test_a_script_and_a_library_function_do_the_same_thing_on_a_single_block(tmp_path, monkeypatch):
    """同一个操作——把入口外面四层鬼胞的密度写成 2（入口鬼胞会被模板读到，内区看得见变化）——写成脚本和
    写成库的边界函数，单块 CGNS 上各跑一步，末态逐位相同；规则确实生效（和不挂的不一样）。"""
    def rule(q, info):
        return q.at[(0, *info.ghosts("i-"))].set(2.0)

    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path, '''
from types import SimpleNamespace


def build_special_boundary(case):
    def bc_apply(q, info):
        return q.at[(0, *info.ghosts("i-"))].set(2.0)
    return SimpleNamespace(name="same", bc_apply=bc_apply)
''', "same.py"))
    via_function = oj.run(oj.load(_cgns_config(tmp_path / "fn")), boundary=rule)
    via_script = oj.run(oj.load(dict(_cgns_config(tmp_path / "script"), specificboundary="same.py")))
    plain = oj.run(oj.load(_cgns_config(tmp_path / "plain")))
    assert list(via_function) == list(via_script) == list(plain) == ["iblk0"]
    assert _same(via_script["iblk0"], via_function["iblk0"])
    assert not _same(via_script["iblk0"], plain["iblk0"]), "规则没有生效"


def test_a_script_writing_deep_inside_is_dropped(tmp_path, monkeypatch):
    """脚本的写权和库的边界函数相同：往内区深处写的改动被丢弃，和不挂脚本逐位相同。"""
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", _make_script(tmp_path, '''
from types import SimpleNamespace


def build_special_boundary(case):
    def bc_apply(q, info):
        return q.at[0, 20, 20, 50].set(7.0)
    return SimpleNamespace(name="deep", bc_apply=bc_apply)
''', "deep.py"))
    plain = oj.run(oj.load(_cgns_config(tmp_path / "plain")))["iblk0"]
    touched = oj.run(oj.load(dict(_cgns_config(tmp_path / "script"), specificboundary="deep.py")))["iblk0"]
    assert _same(touched, plain), "窗口外的改动没有被丢弃"
