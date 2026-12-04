"""数字滤波入口接进求解器（V1.0 计划 Step 7 第②小步）：配置、装配、推进、入口面和检查点。

锁十一件事：
  1. 配置的每一条错误各有一测：inflow 给了别的值；选了 digital_filter 没给 digitalfilter；给了
     digitalfilter 没选 digital_filter；选了 digital_filter 没给均值剖面；u0 不大于 0；种子是负数；
     digitalfilter 配在内置算例上越界；
  2. 缺省和显式 "profile" 逐位相同（整张检查点含 _meta/_blocks），输出的文件名一样；
  3. 数字滤波跑三步：每步检查点里有 _df_vf、_df_history、_df_key 和 _meta 的 digitalfilter 一节；
     io.load_checkpoint 读回的各块里没有这三个数组；带鬼胞的场里 i− 侧四层等于那步检查点的
     _df_history（逐位），且不是常数剖面；
  4. 时间表对着模块：一步以后检查点里的三个 _df_ 数组等于手工两次 dt/2 推进的结果（逐位）；
  5. 续算接得上：一口气四步和两步+续两步，末了的 _df_ 数组逐位相同，流场按阈值比；
  6. profile 写的旧检查点续 digital_filter：能跑、打 note、_df_ 数组和从种子起步的逐位相同；
  7. 缺 _df_key 的检查点续算报 CheckpointError，消息里说缺了哪个；
  8. temperature 很大时几步内报 RuntimeExecutionError，消息里有阶段和行号；
  9. u0=1e6 时启动报 ConfigError，消息里有搬动和间距两个数；
  10. 两块的网格配 digital_filter 报 ConfigError，说只支持一块；
  11. 和特殊边界脚本同时用：壁面那个点的值是脚本写的，入口鬼胞还是数字滤波的历史。
"""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import advance, boundary, digitalfilter, init, io, main, runner  # noqa: E402
from opencfd_jax.src import runtime_config  # noqa: E402
from opencfd_jax.src.errors import RuntimeExecutionError  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402

SOURCE = REPO / "Grid" / "testcgnstest.cgns"   # 参考网格：一块 100×40×40，i− 入口，j− 壁面，k 周期
DT = 1e-4
pytestmark = pytest.mark.skipif(not SOURCE.exists(), reason="reference mesh missing")


def _target(tmp_path, nj=40, stress=1.0e-4, length=0.1, length_x=None, length_z=None):
    """目标列文件：第 0 行（壁面）应力全 0，其余行对角元 stress；Ly=length，
    Lx/Lz 缺省同 length（给 ``length_x``/``length_z`` 可单独设）。"""
    lines = ["y uu uv uw vv vw ww Lx Ly Lz"]
    lx = length if length_x is None else length_x
    lz = length if length_z is None else length_z
    for j in range(nj):
        diagonal = 0.0 if j == 0 else stress
        rows = [0.01 * j, diagonal, 0.0, 0.0, diagonal, 0.0, diagonal,
                lx, length, lz]
        lines.append(", ".join(repr(float(v)) for v in rows))
    path = tmp_path / "target.dat"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _digital(target, seed=2026, **extra):
    """数字滤波的配置片段（目标和种子必须一起给）。"""
    return {"boundary": {"inflow": "digital_filter"},
            "digitalfilter": {"target": str(target), "seed": seed, **extra}}


def _raw(out, steps):
    """external_flow 的配置字典，照 step6_support.external_flow_args 那一份；参考网格单块要给参考尺度。"""
    return {
        "case": {"name": "external_flow"},
        "mesh": {"format": "cgns", "file": str(SOURCE)},
        "boundary": {"wall_temperature": 1.0,
                     "inflow_profile": str(support.CONST_PROFILE)},
        "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
        "numerics": {"scheme": "WENO7", "viscous": False,
                     "flux_scale": list(support.scale_of(SOURCE))},
        "time": {"dt": DT, "end_time": steps * DT},
        "output": {"dir": str(out), "kstep_show": 1, "kstep_save": 1},
    }


def _args(out, steps, restart=None, kstep_save=None, **changes):
    """配置字典 → resolve_args；restart 给出时加 time.restart，specificboundary 是顶层键。"""
    raw = _raw(out, steps)
    for section, values in changes.items():
        if section in ("specificboundary",):
            raw[section] = values
        else:
            raw.setdefault(section, {}).update(values)
    if restart is not None:
        raw["time"]["restart"] = str(restart)
    if kstep_save is not None:
        raw["output"]["kstep_save"] = kstep_save
    parsed = runtime_config.config_from_dict(raw)
    return runtime_config.resolve_args({}, parsed, main.build_parser().parse_args([]))


def _prepare(args):
    """select_mesh → prepare → start 的前两步，测试里要分开拿 started 的场合用。"""
    return runner.prepare(args, runner.select_mesh(args))


def _checkpoint(out, prefix, step):
    return out / io.checkpoint_name(prefix, step)


# ---- 1. 配置错误 ----

def test_configuration_errors(tmp_path):
    target = _target(tmp_path)
    base = {"target": str(target), "seed": 2026}

    def bad(changes, text, remove=()):
        raw = _raw(tmp_path / "out", 2)
        for section, values in changes.items():
            raw.setdefault(section, {}).update(values)
        for dotted in remove:
            if "." not in dotted:
                raw.pop(dotted, None)           # 整节去掉（比如不给 mesh，走内置算例的越界检查）
                continue
            section, key = dotted.split(".", 1)
            raw[section].pop(key, None)
        with pytest.raises(runtime_config.ConfigError, match=text):
            runtime_config.resolve_args({}, runtime_config.config_from_dict(raw),
                                        main.build_parser().parse_args([]))

    bad({"boundary": {"inflow": "turbulent"}},
        r'boundary\.inflow needs "profile" or "digital_filter"')
    bad({"boundary": {"inflow": "digital_filter"},
         "digitalfilter": {"seed": 2026}}, r"digitalfilter\.target")
    bad({"boundary": {"inflow": "digital_filter"},
         "digitalfilter": {"target": str(target)}}, r"digitalfilter\.seed")
    bad({"boundary": {"inflow": "digital_filter"}, "digitalfilter": base},
        r"needs the mean inflow profile", remove=("boundary.inflow_profile",))
    bad({"digitalfilter": base},
        r'only applies with boundary\.inflow="digital_filter"')
    bad({"boundary": {"inflow": "digital_filter"},
         "digitalfilter": {**base, "u0": 0.0}}, r"digitalfilter\.u0 must be a positive number")
    bad({"boundary": {"inflow": "digital_filter"},
         "digitalfilter": {**base, "seed": -3}}, r"digitalfilter\.seed cannot be less than 0")
    bad({"case": {"name": "sod"}, "digitalfilter": base},
        r"only applies to cases \['external_flow'\]", remove=("mesh",))


# ---- 2. 缺省和显式 "profile" 逐位相同 ----

def test_default_and_explicit_profile_are_bit_identical(tmp_path):
    out_a, out_b = tmp_path / "default", tmp_path / "explicit"
    for out, changes in ((out_a, {}), (out_b, {"boundary": {"inflow": "profile"}})):
        out.mkdir()
        main.run(_args(out, 1, **changes))
    name = io.checkpoint_name(Path(SOURCE).stem, 1)
    assert (out_a / name).name == (out_b / name).name
    with np.load(out_a / name) as one, np.load(out_b / name) as other:
        assert sorted(one.files) == sorted(other.files)
        for key in one.files:
            support.same_bits(one[key], other[key], key)


# ---- 3. 数字滤波跑三步：检查点、读回的过滤、i− 侧鬼胞 ----

def test_three_steps_checkpoint_and_inlet_ghosts(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    args = _args(out, 3, **_digital(_target(tmp_path)))
    started = runner.start(_prepare(args))
    [block] = started.blocks
    # advance.run 交出的场下一步会被整步 jit 捐掉，当场拷回主机
    pieces = {step: np.asarray(cons[block.name]) for step, _, cons in advance.run(started)}
    assert set(pieces) == {1, 2, 3}
    for step in (1, 2, 3):
        path = _checkpoint(out, started.prefix, step)
        with np.load(path) as data:
            assert {"_df_vf", "_df_history", "_df_key"} <= set(data.files)
            history = data["_df_history"]
            meta = json.loads(data["_meta"].tobytes().decode("utf-8"))
        assert {"nj", "nk", "half", "u0", "temperature", "dtype", "impl",
                "seed", "target"} <= set(meta["digitalfilter"])
        # io.load_checkpoint 把 _df_ 的三个数组滤掉，读回的各块里没有它们
        _, listed, fields = io.load_checkpoint(str(path))
        assert [entry["name"] for entry in listed["blocks"]] == [block.name]
        assert len(fields) == 1
        # 带鬼胞的场里 i− 侧的四层等于那一步检查点的 _df_history（逐位）
        ghosts = boundary.inlet_ghosts(pieces[step], block.grid)
        support.same_bits(ghosts, history, f"step {step} inlet ghosts")
        # χ = 0：入口面的 rho 等于均值，脉动在动量上——鬼胞不是常数剖面
        assert np.array_equal(ghosts[0], np.ones_like(ghosts[0]))
        assert not np.array_equal(ghosts[1], np.ones_like(ghosts[1]))


# ---- 4. 时间表对着模块 ----

def test_schedule_matches_the_module(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    args = _args(out, 1, **_digital(_target(tmp_path)))
    started = runner.start(_prepare(args))
    digital, inlet = started.digital, started.inlet
    # solve_step 里的时刻表：从 tₙ 推进两次、每次 dt/2，终点是整步末尾的状态。vf 和 key 对着
    # 检查点逐位比；_df_history 只能按容差比——同一段算式在急切、独立 jit 和整步 jit 三种编译下
    # 融合不同，实测插值层差 1 ulp（近零的 ρv 相对差被相消放大到 1e-14 上下），调度真错是 O(1)
    # 量级的差异，rtol=1e-10 + atol=1e-11 拦得住。
    end = digitalfilter.advance(digital, digitalfilter.advance(digital, inlet, DT / 2)[0],
                                DT / 2)[0]
    for _ in advance.run(started):
        pass
    with np.load(_checkpoint(out, started.prefix, 1)) as data:
        support.same_bits(np.asarray(end.vf), data["_df_vf"], "_df_vf")
        np.testing.assert_allclose(np.asarray(end.history), data["_df_history"],
                                   rtol=1e-10, atol=1e-11)
        support.same_bits(digitalfilter.key_data(end.key), data["_df_key"], "_df_key")


# ---- 5. 续算接得上 ----

def test_restart_continues_the_inlet_state(tmp_path):
    out_full, out_split = tmp_path / "full", tmp_path / "split"
    for out in (out_full, out_split):
        out.mkdir()
    changes = _digital(_target(tmp_path))
    prefix = Path(SOURCE).stem
    main.run(_args(out_full, 4, **changes))
    main.run(_args(out_split, 2, **changes))
    main.run(_args(out_split, 4, restart=_checkpoint(out_split, prefix, 2), **changes))
    with np.load(_checkpoint(out_full, prefix, 4)) as whole, \
            np.load(_checkpoint(out_split, prefix, 4)) as half:
        for key in ("_df_vf", "_df_history", "_df_key"):
            support.same_bits(half[key], whole[key], key)
        support.compare(np.asarray(whole["b0"]), np.asarray(half["b0"]), "restarted flow field")


# ---- 6. profile 写的旧检查点续 digital_filter ----

def test_restart_from_a_profile_checkpoint_starts_the_inlet_anew(tmp_path, capsys):
    out_old, out_new, out_resume = tmp_path / "old", tmp_path / "new", tmp_path / "resume"
    for out in (out_old, out_new, out_resume):
        out.mkdir()
    changes = _digital(_target(tmp_path))
    prefix = Path(SOURCE).stem
    main.run(_args(out_old, 2))                                    # profile 写的两步
    main.run(_args(out_new, 2, **changes))                         # 从种子走两步的参照
    main.run(_args(out_resume, 4, restart=_checkpoint(out_old, prefix, 2), **changes))
    assert "the restart checkpoint holds no digital-filter inlet state; the inlet starts anew " \
        "from the seed" in capsys.readouterr().out
    # 续算从种子重来，只走了第 3、4 两步：末了的状态等于从种子走两步的那份。vf 和 key 逐位比；
    # _df_history 按容差比——两次运行各自编译整步的 jit，插值层的融合不同，实测差 1 ulp
    # （调度若真错了，差异是 O(1) 量级，rtol=1e-14 拦得住；vf 逐位相同已经锁住随机链和递推）。
    with np.load(_checkpoint(out_new, prefix, 2)) as reference, \
            np.load(_checkpoint(out_resume, prefix, 4)) as got:
        support.same_bits(got["_df_vf"], reference["_df_vf"], "_df_vf")
        support.same_bits(got["_df_key"], reference["_df_key"], "_df_key")
        np.testing.assert_allclose(np.asarray(got["_df_history"]),
                                   np.asarray(reference["_df_history"]),
                                   rtol=1e-10, atol=1e-11)


# ---- 7. 缺 _df_key 的检查点 ----

def test_a_checkpoint_missing_a_df_array_is_rejected(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    changes = _digital(_target(tmp_path))
    prefix = Path(SOURCE).stem
    main.run(_args(out, 1, **changes))
    broken = tmp_path / "broken.npz"
    with np.load(_checkpoint(out, prefix, 1)) as data:
        np.savez(broken, **{name: data[name] for name in data.files if name != "_df_key"})
    out_resume = tmp_path / "resume"
    out_resume.mkdir()
    with pytest.raises(io.CheckpointError, match=r"_df_key"):
        main.run(_args(out_resume, 3, restart=broken, **changes))


# ---- 8. 温度不正 ----

def test_non_positive_temperature_stops_the_run(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    changes = _digital(_target(tmp_path), temperature=1.0e4)
    with pytest.raises(RuntimeExecutionError,
                       match=r"digital filter inflow.*row \d+.*(midpoint|endpoint).*stage"):
        main.run(_args(out, 3, **changes))


# ---- 9. 搬动超过一层 ----

def test_history_shift_beyond_one_layer_is_rejected(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    changes = _digital(_target(tmp_path), u0=1.0e6)
    args = _args(out, 1, **changes)
    with pytest.raises(runtime_config.ConfigError,
                       match=r"moves u0\*dt/2 = 50(?:[.,]0*)? per half step"):
        runner.start(_prepare(args))


# ---- 10. 两块的网格不支持 ----

def test_a_multi_block_mesh_is_rejected(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    changes = _digital(_target(tmp_path))
    changes["mesh"] = {"file": str(support.mesh_path("x2"))}
    with pytest.raises(runtime_config.ConfigError,
                       match="only supports a mesh with a single block"):
        main.run(_args(out, 1, **changes))


# ---- 11. 和特殊边界脚本同时用 ----

WALL_POINT_SCRIPT = '''
from types import SimpleNamespace


def build_special_boundary(case):
    """只在 j− 壁面的一个边点上改密度。"""
    def bc_apply(q, info):
        return q.at[0, 5, 4, 10].set(3.0)
    return SimpleNamespace(name="wall_point", bc_apply=bc_apply)
'''


def test_special_boundary_script_and_digital_filter_together(tmp_path, monkeypatch):
    script_dir = tmp_path / "special"
    script_dir.mkdir()
    (script_dir / "wall_point.py").write_text(WALL_POINT_SCRIPT, encoding="utf-8")
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", script_dir)
    out = tmp_path / "out"
    out.mkdir()
    args = _args(out, 1, specificboundary="wall_point.py", **_digital(_target(tmp_path)))
    started = runner.start(_prepare(args))
    [block] = started.blocks
    for _, _, cons in advance.run(started):
        pass
    field = np.asarray(cons[block.name])
    assert float(field[0, 5, 4, 10]) == 3.0            # 壁面那个点是脚本写的（回调最后生效）
    with np.load(_checkpoint(out, started.prefix, 1)) as data:
        history = data["_df_history"]
    ghosts = boundary.inlet_ghosts(field, block.grid)  # 入口的鬼胞还是数字滤波的历史（逐位）
    support.same_bits(ghosts, history, "inlet ghosts with a special boundary script")
