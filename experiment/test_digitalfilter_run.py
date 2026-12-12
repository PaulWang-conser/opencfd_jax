"""数字滤波入口接进求解器（V1.0 计划 Step 7 第②小步起，含 sol 第 23、24 轮审查后的修复）。

锁这些：
  1. 配置：每一条错误各有一测（inflow 的取值、digital_filter 模式缺 target/seed/均值剖面、
     u0/period/initial 的范围、配在不适用的算例上）；profile 模式（含不写 inflow）给了
     digitalfilter 这一组不报错、也不生效，和只给剖面逐位相同；
  2. 不开数字滤波时逐位不变：缺省和显式 "profile" 的检查点（含 _meta、_blocks）逐位相同；
  3. 跑三步：检查点里有 _df_vf、_df_history、_df_key 和 _meta 的一节，io.load_checkpoint 读回的
     各块里没有它们；i− 侧四层鬼胞等于那一步检查点的 _df_history，不是常数剖面；
  4. 时刻表：一步以后的状态等于模块推进两次 dt/2 的结果；四次准备依次用起点、终点、中点、终点的
     历史；回调写进 i− 鬼胞时场里以回调为准，检查点里的历史不受影响；
  5. 续算：_df_ 数组逐位接上；旧检查点没有这一节就从种子起步并提示；换了种子提示、随机流照旧；
     换了均值剖面、目标文件、u0、温度系数任一样都报错，说得出是哪一段指纹；换了步长，过得了
     搬运检查就接着算，过不了就拒绝；
  6. 坏的检查点进不了流场：缺数组、历史里有 NaN、key 形状不对、这一节是列表或 null、只有数组
     没有这一节、带着不认识的 _df_ 数组、版本号不对（不是整数也不对）、随机数实现不是
     threefry2x32、半宽不是整数或和这一次的不一样、数组存成了字符串、密度极小让速度温度溢出——
     各报各的错，读盘的错带着路径；其中一例走公开入口 main.main，只报一行、退出码 2；
  7. 温度：χ 很大时几步内停算，报出阶段和行；归约的小函数把展平位置解成阶段和行，jit 里的归约对着
     NumPy 数出来的个数和第一个的位置（只有终点有坏点的情况也有）；
  8. 限制：u0·dt/2 在入口任何一点超过鬼胞间距就拒绝，报出层、行、列（含离中心的角落）；两块的
     网格不支持；长度尺度太大是配置错误；
  9. 入口的几何：参考网格上法向间距是拉伸的 0.01..0.44、周期是 40·3/39；曲线网格上 dn、arc、
     gap 和手算一致，能在上面跑；period 键给定展向周期；展向拉伸的不给 period 就报错（首尾两步
     等长、中间拉伸的也算，曲线入口展向边长的实际长度随 k 变的也算），给了的周期盖不住展向
     就报错；鬼胞层折返的网格报错（只有最里层到第一个内点那一段折返的也算）；
 10. 两个入口：multiblock.solve 带着入口状态往下走，BoundaryExecution.apply 对数字滤波明确拒绝；
 11. 和特殊边界脚本同时用，各管各的面。
"""

import copy
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import (advance, boundary, digitalfilter, init, io, main,  # noqa: E402
                             multiblock, runner)
from opencfd_jax.src import runtime_config  # noqa: E402
from opencfd_jax.src.errors import RuntimeExecutionError, SetupError  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402

SOURCE = REPO / "Grid" / "testcgnstest.cgns"   # 参考网格：一块 100×40×40，i− 入口，j− 壁面，k 周期
DT = 1e-4
pytestmark = pytest.mark.skipif(not SOURCE.exists(), reason="reference mesh missing")


_HEIGHTS = None                       # 入口每一行的高度（第一次用的时候从网格读，缓存）


def _inlet_heights():
    """参考网格入口每一行的高度（Ayy 第一列沿 k 平均）——目标文件和均值剖面都用它。"""
    global _HEIGHTS
    if _HEIGHTS is None:
        from opencfd_jax.src import mesh_cgns
        [zone] = mesh_cgns.read_cgns_zones(str(SOURCE))
        _HEIGHTS = np.mean(np.asarray(zone.coords["Ayy"])[:, :, 0], axis=0)
    return _HEIGHTS


def _target(tmp_path, nj=40, stress=1.0e-4, length=0.1, length_x=None, length_z=None,
            heights=None):
    """目标列文件：第 0 行（壁面）应力全 0，其余行对角元 stress；Ly=length，
    Lx/Lz 缺省同 length（给 ``length_x``/``length_z`` 可单独设）。高度从网格读（sol
    第 23 轮第 2 条：目标文件的 y 要和入口对上），别硬编码。"""
    heights = _inlet_heights()[:nj] if heights is None else np.asarray(heights)
    lines = ["y uu uv uw vv vw ww Lx Ly Lz"]
    lx = length if length_x is None else length_x
    lz = length if length_z is None else length_z
    for j in range(nj):
        diagonal = 0.0 if j == 0 else stress
        rows = [float(heights[j]), diagonal, 0.0, 0.0, diagonal, 0.0, diagonal,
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


def _at_state_precision(values, ghosts):
    """入口历史按状态的精度写进鬼胞：缺省策略下状态是 FP32，把历史也舍到那个精度再比。"""
    return np.asarray(values, dtype=ghosts.dtype)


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
    bad({"boundary": {"inflow": "digital_filter"},
         "digitalfilter": {**base, "u0": 0.0}}, r"digitalfilter\.u0 must be a positive number")
    bad({"boundary": {"inflow": "digital_filter"},
         "digitalfilter": {**base, "seed": -3}}, r"digitalfilter\.seed cannot be less than 0")
    bad({"boundary": {"inflow": "digital_filter"},
         "digitalfilter": {**base, "seed": 2 ** 100}}, r"must be below 4294967296")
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


def test_profile_mode_ignores_the_digitalfilter_group(tmp_path):
    """``inflow`` 写 profile 时，给了 ``digitalfilter`` 这一组也按层流剖面跑：检查点和只给剖面的
    运行键一样、逐位相同，没有 ``_df_*``（jisen 2026-12-06 定：切换模式只改 inflow 一个值，
    另一组的参数留着不报错、也不生效；不写 ``inflow`` 那一半由前面缺省和显式 profile 的
    逐位比较守着）。"""
    out_plain, out_with = tmp_path / "plain", tmp_path / "with-df"
    for out in (out_plain, out_with):
        out.mkdir()
    main.run(_args(out_plain, 2))
    main.run(_args(out_with, 2, boundary={"inflow": "profile"},
                   digitalfilter={"target": str(_target(tmp_path)), "seed": 2026,
                                  "temperature": 0.0, "u0": 1.0, "initial": 0.0}))
    name = io.checkpoint_name(Path(SOURCE).stem, 2)
    with np.load(out_plain / name) as one, np.load(out_with / name) as other:
        assert not [key for key in other.files if key.startswith("_df_")]   # 没走数字滤波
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
        # 带鬼胞的场里 i− 侧的四层等于那一步检查点的 _df_history（逐位，按状态的精度）
        ghosts = boundary.inlet_ghosts(pieces[step], block.grid)
        support.same_bits(ghosts, _at_state_precision(history, ghosts),
                          f"step {step} inlet ghosts")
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
        np.testing.assert_allclose(np.asarray(end.vf), np.asarray(data["_df_vf"]),
                                   rtol=1e-10, atol=1e-11)   # CPU 上急切/整步 jit 差 1 ulp
        support.same_bits(digitalfilter.key_data(end.key), data["_df_key"], "_df_key")
        np.testing.assert_allclose(np.asarray(end.history), data["_df_history"],
                                   rtol=1e-10, atol=1e-11)


def test_the_schedule_feeds_each_stage_its_own_history(tmp_path):
    """sol 第 23 轮：只比终点时，中点和终点给反了也能过。直接走 solve_step，用
    StepTrace.prepared 的四次准备核 i− 四层鬼胞依次等于起点、终点、中点、终点的历史。"""
    out = tmp_path / "out"
    out.mkdir()
    args = _args(out, 1, **_digital(_target(tmp_path)))
    started = runner.start(_prepare(args))
    digital, inlet = started.digital, started.inlet
    [block] = started.blocks
    middle = digitalfilter.advance(digital, inlet, DT / 2)[0]
    end = digitalfilter.advance(digital, middle, DT / 2)[0]
    built = multiblock.build_blocks(runner.select_mesh(args).topology, args, None)
    kernels = multiblock.compile_blocks(built, support.scale_of(SOURCE), None, args.scheme)
    trace = multiblock.solve_step(kernels, started.cons, DT, inlet=inlet)
    histories = (inlet.history, end.history, middle.history, end.history)
    for prepared, want in zip(trace.prepared, histories):
        ghosts = boundary.inlet_ghosts(np.asarray(prepared[block.name]), block.grid)
        np.testing.assert_allclose(np.asarray(ghosts), _at_state_precision(want, ghosts),
                                   rtol=1e-10, atol=1e-11)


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
    with pytest.raises(SetupError, match=r"cannot restart from the checkpoint.*_df_key"):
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
                       match=r"the inlet history moves u0.dt/2 up to .* of the local ghost-cell spacing"):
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
    ghosts = boundary.inlet_ghosts(field, block.grid)  # 入口的鬼胞还是数字滤波的历史（逐位，按状态的精度）
    support.same_bits(ghosts, _at_state_precision(history, ghosts),
                      "inlet ghosts with a special boundary script")


# ---- 9. 续算参数指纹（sol 第 23 轮第 3 条） ----

def test_resume_rejects_changed_inlet_parameters(tmp_path):
    """均值剖面、目标文件内容、u0、温度系数换了任何一样，续算都报 ConfigError，
    消息里说得出是哪段指纹（jisen 定：不一致就报错，不加绕过的开关）。"""
    base = tmp_path / "base"
    base.mkdir()
    heights = _inlet_heights()
    profile = tmp_path / "profile.dat"
    profile.write_text("y rho u v T\n" + "\n".join(
        f"{float(h):.6f} 1.0 1.0 0.0 1.0" for h in heights) + "\n", encoding="utf-8")
    changes = _digital(_target(tmp_path))
    changes["boundary"]["inflow_profile"] = str(profile)
    main.run(_args(base, 2, **changes))
    prefix = Path(SOURCE).stem
    checkpoint = _checkpoint(base, prefix, 2)
    out = tmp_path / "resume"
    out.mkdir()

    def resume(extra=None):
        merged = copy.deepcopy(changes)      # 深拷贝：每个用例的改动不泄漏给后面的用例
        if extra:
            for section, values in extra.items():
                merged.setdefault(section, {}).update(values)
        return _args(out, 4, restart=checkpoint, **merged)

    # 换均值剖面文件：mean 段
    profile2 = tmp_path / "profile2.dat"
    profile2.write_text("y rho u v T\n" + "\n".join(
        f"{float(h):.6f} 1.02 1.0 0.0 0.98" for h in heights) + "\n", encoding="utf-8")
    with pytest.raises(runtime_config.ConfigError, match=r"differ: mean\b"):
        main.run(resume({"boundary": {"inflow_profile": str(profile2)}}))
    # 换温度系数：params 段
    with pytest.raises(runtime_config.ConfigError, match=r"differ: params\b"):
        main.run(resume({"digitalfilter": {"temperature": 0.3}}))
    # 换 u0：tau（kernel）和 params 两段都变
    with pytest.raises(runtime_config.ConfigError, match=r"differ: kernel, params\b"):
        main.run(resume({"digitalfilter": {"u0": 1.5 * 1010.1010101010094}}))
    # 换目标文件的内容（应力加倍）：kernel 段
    target_path = Path(changes["digitalfilter"]["target"])
    target_path.write_text(target_path.read_text(encoding="utf-8").replace("0.0001", "0.0002"),
                           encoding="utf-8")
    with pytest.raises(runtime_config.ConfigError, match=r"differ: kernel\b"):
        main.run(resume({}))


def test_resume_with_a_different_seed_keeps_the_random_stream(tmp_path, capsys):
    """续算的随机流由检查点里的 key 接着走：换了 digitalfilter.seed 打一句 note，
    入口仍逐位接上。"""
    out_full, out_base, out_seed = tmp_path / "full", tmp_path / "base", tmp_path / "seed"
    for out in (out_full, out_base, out_seed):
        out.mkdir()
    changes = _digital(_target(tmp_path))
    prefix = Path(SOURCE).stem
    main.run(_args(out_full, 4, **changes))
    main.run(_args(out_base, 2, **changes))
    main.run(_args(out_seed, 4, restart=_checkpoint(out_base, prefix, 2),
                          **_digital(_target(tmp_path), seed=999)))
    assert "digitalfilter.seed only applies when the inlet starts anew" in capsys.readouterr().out
    with np.load(_checkpoint(out_full, prefix, 4)) as whole, \
            np.load(_checkpoint(out_seed, prefix, 4)) as half:
        for key in ("_df_vf", "_df_history", "_df_key"):
            support.same_bits(half[key], whole[key], key)


# ---- 10. 坏的入口状态不能混进流场（sol 第 23 轮第 4 条） ----

def test_broken_digital_filter_states_are_rejected(tmp_path):
    """历史里的 NaN、错误的 key 形状、不是字典的 _meta 一节、只有数组没有这一节、
    不存在的 PRNG 实现——各报各的错，坏状态不能混进流场。"""
    out = tmp_path / "out"
    out.mkdir()
    changes = _digital(_target(tmp_path))
    main.run(_args(out, 2, **changes))
    prefix = Path(SOURCE).stem
    good = _checkpoint(out, prefix, 2)
    out_resume = tmp_path / "resume"
    out_resume.mkdir()

    def broken(name, mutate_arrays=None, mutate_meta=None):
        path = tmp_path / f"broken-{name}.npz"
        with np.load(good) as data:
            meta = json.loads(data["_meta"].tobytes().decode("utf-8"))
            arrays = {k: data[k] for k in data.files if k != "_meta"}
        if mutate_arrays is not None:
            mutate_arrays(arrays)
        if mutate_meta is not None:
            mutate_meta(meta)
        np.savez(path, _meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
                 **arrays)
        return path

    def put_nan(arrays):                       # 历史里有 NaN：restore 核有限值
        arrays["_df_history"] = arrays["_df_history"].copy()
        arrays["_df_history"][4, 0, 10, 10] = np.nan
    with pytest.raises(runtime_config.ConfigError, match=r"_df_history holds NaN"):
        main.run(_args(out_resume, 3, restart=broken("nan", mutate_arrays=put_nan),
                              **changes))

    def reshape_key(arrays):                   # key 的形状不对：restore 核形状和 dtype
        arrays["_df_key"] = np.zeros((3,), dtype=np.uint32)
    with pytest.raises(runtime_config.ConfigError, match=r"_df_key has shape \(3,\)"):
        main.run(_args(out_resume, 3, restart=broken("key", mutate_arrays=reshape_key),
                              **changes))
    # _meta 的这一节是列表：load_df 核结构，runner.start 把检查点错误包成初始化错误
    with pytest.raises(SetupError, match="cannot restart from the checkpoint.*not an object"):
        main.run(_args(
            out_resume, 3, restart=broken("list", mutate_meta=lambda m: m.__setitem__(
                "digitalfilter", ["kernel", "mean", "params"])), **changes))
    # 只有数组、没有这一节：不再当作旧文件
    with pytest.raises(SetupError, match="cannot restart from the checkpoint.*no digitalfilter section"):
        main.run(_args(
            out_resume, 3, restart=broken("nosec", mutate_meta=lambda m: m.pop("digitalfilter")),
            **changes))
    # impl 不是 threefry2x32：restore 报配置错误，说清期望的是什么
    with pytest.raises(runtime_config.ConfigError, match="expects 'threefry2x32'"):
        main.run(_args(
            out_resume, 3, restart=broken(
                "impl", mutate_meta=lambda m: m["digitalfilter"].update({"impl": "no-such-impl"})),
            **changes))


# ---- 11. 两个没接上数字滤波的入口（sol 第 23 轮建议） ----

def test_solve_requires_the_inlet_state_for_digital_kernels(tmp_path):
    """multiblock.solve 的数字滤波块必须带着入口状态（比如 started.inlet）；
    带上以后每一步把上一步的 trace.inlet 接下去。

    走缺省精度策略（state-fp32-compensated）：先按算例配置把精度定下来再装配块核，
    ``started.comp`` 一起传进去（不带的话编出来的核和这次运行对不上，程序会报 SetupError）。"""
    args = _args(tmp_path / "out", 1, **_digital(_target(tmp_path)))
    case = _prepare(args)
    init.configure_runtime(args)
    built = multiblock.build_blocks(case.setup.topology, args, None)
    kernels = multiblock.compile_blocks(built, support.scale_of(SOURCE), None, "WENO7")
    [block] = built.blocks
    with pytest.raises(SetupError, match="a digital-filter inlet must be carried"):
        multiblock.solve(kernels, DT, 1, initial={block.name: jnp.array(block.cons0)})
    started = runner.start(_prepare(args))
    traces = multiblock.solve(kernels, DT, 2, initial=started.cons, inlet=started.inlet,
                              comp=started.comp)
    assert traces[0].inlet is not None and traces[1].inlet is not None
    assert traces[1].inlet.vf.dtype == traces[0].inlet.vf.dtype


def test_apply_rejects_digital_filter_executors(tmp_path):
    """apply 只管定常的边界执行器；数字滤波的入口走 prepare(q, inlet_history)。"""
    args = _args(tmp_path / "out", 1, **_digital(_target(tmp_path)))
    built = multiblock.build_blocks(runner.select_mesh(args).topology, args, None)
    [block] = built.blocks
    with pytest.raises(SetupError, match=r"prepare\(q, inlet_history\)"):
        block.execution.apply(np.zeros((5, 48, 48, 108)))


# ---- 12. 长度尺度太大：装配适配器转成带出处的 ConfigError ----

def test_a_huge_length_scale_is_a_config_error(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(runtime_config.ConfigError,
                       match="length scales in the target file are too large"):
        main.run(_args(out, 1, **_digital(_target(tmp_path, stress=1e-4, length=1.0e4))))


# ---- 14. 回调也写入口鬼胞（sol 第 23 轮建议）：回调最后生效，生成器的历史不被覆盖 ----

INLET_GHOST_SCRIPT = '''
from types import SimpleNamespace


def build_special_boundary(case):
    """往 i- 的鬼胞里写两个固定的守恒量（数字滤波装完历史之后执行，最后生效）。"""
    def bc_apply(q, info):
        return q.at[0, 6, 8, 1].set(5.0).at[0, 6, 8, 2].set(6.0)
    return SimpleNamespace(name="inlet_ghost", bc_apply=bc_apply)
'''


def test_a_callback_can_also_write_into_the_inlet_ghosts(tmp_path, monkeypatch):
    """sol 第 23 轮建议：回调也写入口鬼胞——回调最后生效（交出去的带鬼胞的场里是回调写的值），
    而检查点里的 _df_history 还是按生成器推进的、不含回调写的东西。"""
    script_dir = tmp_path / "special"
    script_dir.mkdir()
    (script_dir / "inlet_ghost.py").write_text(INLET_GHOST_SCRIPT, encoding="utf-8")
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", script_dir)
    out_plain, out_script = tmp_path / "plain", tmp_path / "script"
    for out in (out_plain, out_script):
        out.mkdir()
    changes = _digital(_target(tmp_path))
    args_p = _args(out_plain, 1, **changes)
    started_p = runner.start(_prepare(args_p))
    [block_p] = started_p.blocks
    for _, _, cons_p in advance.run(started_p):
        pass
    args_s = _args(out_script, 1, specificboundary="inlet_ghost.py", **changes)
    started_s = runner.start(_prepare(args_s))
    [block_s] = started_s.blocks
    for _, _, cons_s in advance.run(started_s):
        pass
    # 交出去的带鬼胞的场：回调最后生效
    field = np.asarray(cons_s[block_s.name])
    assert float(field[0, 6, 8, 1]) == 5.0 and float(field[0, 6, 8, 2]) == 6.0
    # 生成器的 _df_history 不含回调写的东西：有脚本和没脚本的运行逐位相同
    with np.load(_checkpoint(out_script, Path(SOURCE).stem, 1)) as data:
        history_s = np.asarray(data["_df_history"])
    with np.load(_checkpoint(out_plain, Path(SOURCE).stem, 1)) as data:
        history_p = np.asarray(data["_df_history"])
    support.same_bits(history_s, history_p, "history unaffected by the callback")


# ---- 16. 参考网格上的几何回归（sol 第 23 轮第 2 条：盯住轴） ----

def test_reference_grid_inlet_geometry(tmp_path):
    """参考网格（y 拉伸 0.01→0.44、k 等距 3/39）：
    dn 的第一行约 0.01、最后一行约 0.44（沿 j、对 k 不变）；arc 沿 k 等步长 3/39；
    period = 3。直接盯住法向和展向的轴没有切反。"""
    out = tmp_path / "out"
    out.mkdir()
    changes = _digital(_target(tmp_path))
    args = _args(out, 1, **changes)
    started = runner.start(_prepare(args))
    plan = started.digital.plan
    # dn 逐行递增（拉伸），第一行约 0.01、最后一行约 0.44；对 k 不变（参考网格 k 方向均匀）
    dn = np.asarray(plan.dn)                                        # (nj, nk) = (40, 40)
    np.testing.assert_allclose(dn[0, :], dn[0, 0], rtol=1e-6)       # 行内对 k 不变
    np.testing.assert_allclose(dn[-1, :], dn[-1, 0], rtol=1e-6)
    assert abs(dn[0, 0] - 0.01) < 5e-4, dn[0, 0]
    assert abs(dn[-1, 0] - 0.4393) < 5e-3, dn[-1, 0]
    np.testing.assert_allclose(dn[:, 0], np.sort(dn[:, 0]))          # 沿 j 递增
    # arc 沿 k 等步长 3/39 = 0.0769（40 个点跨越 [0, 3.0]，步长 3/39；每行一样）
    arc = np.asarray(plan.arc)                                      # (nj, nk)
    np.testing.assert_allclose(arc, np.broadcast_to(np.arange(plan.nk) * (3.0 / (plan.nk - 1)),
                                                    (plan.nj, plan.nk)), rtol=1e-6)
    # period = arc[-1] + 0.5·(first + last) = 3.0 + 0.5·(3/39 + 3/39) = 40·3/39 ≈ 3.077
    np.testing.assert_allclose(np.asarray(plan.period), 40.0 * 3.0 / 39.0, rtol=1e-6)
    # gap 逐层对 k、j 不变（参考网格 k 方向均匀、i 方向等距）
    gap = np.asarray(plan.gap)                                      # (3, nj, nk)
    for g in range(3):
        np.testing.assert_allclose(gap[g], gap[g, 0, 0], rtol=1e-6)


# ---- 17. 曲线网格上的几何（j 和 k 的间距不同，切错轴就看不出来） ----

CURVED_LZ = 1.2                           # 弯入口网格展向的真实周期


def _curved_mesh_and_heights():
    """弯入口网格和它的入口高度（第一次调用时写出网格和高度）。"""
    ni, nj, nk = 30, 16, 12
    lz, big_h = CURVED_LZ, 4.0
    path = support.MESH_DIR / "digitalfilter-curved.cgns"
    y = big_h * (np.arange(nj) / (nj - 1)) ** 1.5                   # y 方向拉伸
    z = lz * np.arange(nk) / nk                                     # k 周期
    offset = np.zeros((nk, nj, ni))
    for i in range(ni):
        offset[:, :, i] = 0.5 * np.sin(np.pi * z / lz)[:, None] \
            * (y / big_h)[None, :] * (1.0 - i / (ni - 1))
    x = 10.0 * np.arange(ni) / (ni - 1) + offset
    yy = np.broadcast_to(y[None, :, None], (nk, nj, ni))
    zz = np.broadcast_to(z[:, None, None], (nk, nj, ni))
    bcs = (("Ilo", "BCInflow", ((1, 1, 1), (1, nj, nk))),
           ("Ihi", "BCOutflow", ((ni, 1, 1), (ni, nj, nk))),
           ("Jlo", "BCWall", ((1, 1, 1), (ni, 1, nk))),
           ("Jhi", "BCFarfield", ((1, nj, 1), (ni, nj, nk))),
           ("Klo", "BCSymmetryPolar", ((1, 1, 1), (ni, nj, 1))),
           ("Khi", "BCSymmetryPolar", ((1, 1, nk), (ni, nj, nk))))
    from Grid.make_cgns_fixture import ZoneSpec, build_multizone
    build_multizone(path, [ZoneSpec(name="blk-1",
                                    coords={"Axx": x, "Ayy": yy, "Azz": zz}, bcs=bcs)])
    heights = np.mean(yy[:, :, 0], axis=0)                          # 入口第一列的 y 沿 k 平均
    return path, heights, x, y, z


def _curved_case(tmp_path, **extra):
    """弯入口网格的数字滤波配置：目标文件（对角应力 1e-4、长度尺度 0.2）和常数剖面都按入口的
    高度写。交回 (配置片段, 给的展向周期)。

    ``period`` 是所有行共用的一圈展向弧长。这张网格的展向坐标等距，但 x 有随 z 变的偏移，每一行
    展向边长的实际长度都随 k 变，不给 ``period`` 装配就拒绝。各行真实的周长不一样（偏移和高度
    成正比），一个数只能取最长的那一行的。"""
    mesh_path, heights, x_raw, y_raw, z_raw = _curved_mesh_and_heights()
    nk, nj, ni = x_raw.shape
    pts = np.stack([x_raw[:, :, 0], np.broadcast_to(y_raw[None, :], (nk, nj)),
                    np.broadcast_to(z_raw[:, None], (nk, nj))],
                   axis=-1).transpose(1, 0, 2)                       # (nj, nk, 3) 入口 i=0
    arc = np.cumsum(np.linalg.norm(np.diff(pts, axis=1), axis=-1), axis=1)   # (nj, nk-1)
    closing = np.linalg.norm(pts[:, 0] + [0.0, 0.0, CURVED_LZ] - pts[:, -1], axis=-1)  # 末点到下一圈的首点
    period = float(np.max(arc[:, -1] + closing))
    lines = ["y uu uv uw vv ww Lx Ly Lz"]
    for j, h in enumerate(heights):
        d = 0.0 if j == 0 else 1e-4
        rows = [float(h), d, 0.0, 0.0, d, 0.0, d, 0.2, 0.2, 0.2]
        lines.append(", ".join(repr(float(v)) for v in rows))
    target = tmp_path / "curved-target.dat"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    profile = tmp_path / "curved-profile.dat"
    profile.write_text("y rho u v T\n" + "\n".join(
        f"{float(h):.6f} 1.0 1.0 0.0 1.0" for h in heights) + "\n", encoding="utf-8")
    changes = _digital(target, period=period, **extra)
    changes["boundary"]["inflow_profile"] = str(profile)
    changes["mesh"] = {"file": str(mesh_path)}
    return changes, period


def test_curved_inlet_geometry_matches_hand_calculation(tmp_path):
    """弯入口：dn、arc、gap 和手算一致（从网格坐标独立重算，不照抄程序里的式子）。
    j 和 k 方向的间距明显不同：dn 沿 j 约 0.01..0.44、arc 沿 k 约 0.1·sin(πz/Lz) 的弧长。
    展向边长的实际长度随 k 变，闭合段估不出来：不给 period 装配就拒绝，给了所有行都是这一个数。"""
    _, _, x_raw, y_raw, z_raw = _curved_mesh_and_heights()
    nj, nk = len(y_raw), len(z_raw)
    changes, period = _curved_case(tmp_path)
    plan = _plan_of(_args(tmp_path / "plan", 1, **changes))

    # 手算（从网格坐标出发，独立重算）：raw 坐标是 (nk, nj, ni)，入口 i=0
    pts = np.stack([x_raw[:, :, 0], np.broadcast_to(y_raw[None, :], (nk, nj)),
                    np.broadcast_to(z_raw[:, None], (nk, nj))],
                   axis=-1).transpose(1, 0, 2)                       # (nj, nk, 3)
    # dn：法向（j 方向，轴 0）
    hand_dn = np.empty((nj, nk))
    hand_dn[0, :] = np.linalg.norm(pts[1, :] - pts[0, :], axis=-1)
    hand_dn[-1, :] = np.linalg.norm(pts[-1, :] - pts[-2, :], axis=-1)
    hand_dn[1:-1, :] = 0.5 * (np.linalg.norm(pts[2:, :] - pts[1:-1, :], axis=-1)
                              + np.linalg.norm(pts[1:-1, :] - pts[:-2, :], axis=-1))
    # arc：沿 k（轴 1）的累计弧长
    hand_arc = np.zeros((nj, nk))
    hand_arc[:, 1:] = np.cumsum(np.linalg.norm(np.diff(pts, axis=1), axis=-1), axis=1)
    from opencfd_jax.src import mesh as mesh_mod
    from opencfd_jax.src.boundary import LAP
    ni = x_raw.shape[2]
    yy_3d = np.broadcast_to(y_raw[None, :, None], (nk, nj, ni))
    zz_3d = np.broadcast_to(z_raw[:, None, None], (nk, nj, ni))
    raw_padded = {key: mesh_mod.pad_coords(value, periodic=(False, False, True))
                  for key, value in (("Axx", x_raw), ("Ayy", yy_3d), ("Azz", zz_3d))}
    ghosts_pts = np.stack([raw_padded[key][LAP:LAP + nk, LAP:LAP + nj, :LAP]
                           for key in ("Axx", "Ayy", "Azz")],
                          axis=-1).transpose(1, 0, 2, 3)             # (nj, nk, LAP, 3)
    hand_gap = np.transpose(np.linalg.norm(np.diff(ghosts_pts, axis=2), axis=-1),
                            (2, 0, 1))                               # (3, nj, nk)

    np.testing.assert_allclose(np.asarray(plan.dn), hand_dn, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(plan.arc), hand_arc, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(plan.period), period, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(plan.gap), hand_gap, rtol=1e-12, atol=1e-14)
    # dn 沿 j 递增（拉伸）、跨 k 变化（弯入口的 x 偏移随 k 变）
    assert plan.dn[0, 0] < plan.dn[-1, 0] * 0.5                    # 壁面第一行 << 最后一行
    assert np.std(plan.dn[:, 0]) > 0                               # 沿 j 不均匀
    assert np.std(plan.dn[:, 0].flat) > 0 or np.std(np.asarray(plan.dn).flat) > 0
    # 各行真实的周长不同（偏移和高度成正比），所以不给 period 估不出来
    without = {**changes, "digitalfilter": {key: value for key, value in changes["digitalfilter"].items()
                                            if key != "period"}}
    with pytest.raises(runtime_config.ConfigError,
                       match=r"digitalfilter.period.*spanwise spacing of the inlet is stretched"):
        _plan_of(_args(tmp_path / "noperiod", 1, **without))


def test_curved_inlet_runs_and_checkpoint_has_df(tmp_path):
    """弯入口上数字滤波跑 3 步：场有限、检查点里有 _df_*。"""
    out = tmp_path / "out"
    out.mkdir()
    changes, _ = _curved_case(tmp_path)
    main.run(_args(out, 3, **changes))
    prefix = _curved_mesh_and_heights()[0].stem
    with np.load(_checkpoint(out, prefix, 3)) as data:
        assert {"_df_vf", "_df_history", "_df_key"} <= set(data.files)
        assert np.all(np.isfinite(np.asarray(data["b0"])))


def test_curved_inlet_startup_rejects_big_u0_pointwise(tmp_path):
    """弯入口上 u0 太大时启动检查逐点报错，消息里有层、行、列和间距。"""
    out = tmp_path / "out"
    out.mkdir()
    changes, _ = _curved_case(tmp_path, u0=1.0e6)
    with pytest.raises(runtime_config.ConfigError, match="local ghost-cell spacing"):
        runner.start(_prepare(_args(out, 1, **changes)))


# ---- 18. 温度检查的归约：逐点判，再解出阶段和行（sol 第 24 轮必改 5） ----

def test_temperature_violation_reports_the_stage_and_row():
    """两份入口面 (2, nj, nk) 展平以后的位置解出阶段和行：个数为 0 就是没有非法点。"""
    nj, nk = 3, 4
    assert advance.temperature_violation(0, 0, nj, nk) is None
    assert advance.temperature_violation(2, 1 * nk + 0, nj, nk) == (0, 1)     # 中点、第 1 行
    assert advance.temperature_violation(1, nj * nk + 2 * nk + 3, nj, nk) == (1, 2)   # 终点、第 2 行


def test_the_temperature_count_matches_numpy():
    """jit 里的归约对着 NumPy（sol 第 26 轮建议）：两份入口面上放已知的非法点——只有中点有、只有终点
    有、两边都有、都没有——个数和第一个的位置逐个对得上，解出来是预期的阶段和行。只有终点有坏点的
    情况要单独有：两份都有坏点时，归约就算丢了终点，报出来的也一样。"""
    nj, nk = 4, 6
    count = jax.jit(digitalfilter.temperature_count)
    both = np.zeros((2, nj, nk), dtype=bool)
    both[0, 3, 5] = both[0, 1, 2] = True
    both[1, 0, 0] = both[1, 3, 4] = True
    midpoint_only, endpoint_only = both.copy(), both.copy()
    midpoint_only[1] = False
    endpoint_only[0] = False
    for flags, expected in ((both, (0, 1)), (midpoint_only, (0, 1)), (endpoint_only, (1, 0)),
                            (np.zeros_like(both), None)):
        total, first = count(jnp.asarray(flags[0]), jnp.asarray(flags[1]))
        first_illegal = int(np.flatnonzero(flags.ravel())[0]) if flags.any() else 0
        assert (int(total), int(first)) == (int(flags.sum()), first_illegal)
        assert advance.temperature_violation(int(total), int(first), nj, nk) == expected


# ---- 19. 检查点的版本、随机数实现、坏掉的热力学状态（sol 第 24 轮必改 4、5） ----

def _save_broken_checkpoint(path, good_checkpoint, mutate_meta=None, mutate_arrays=None):
    """从一张好的检查点出发改出一张坏的。"""
    with np.load(good_checkpoint) as data:
        meta = json.loads(data["_meta"].tobytes().decode("utf-8"))
        arrays = {key: data[key] for key in data.files if key != "_meta"}
    if mutate_meta is not None:
        mutate_meta(meta)
    if mutate_arrays is not None:
        mutate_arrays(arrays)
    np.savez(path, _meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
             **arrays)


def _resume_raises(tmp_path, name, changes, kind, **mutations):
    """从一张改坏的检查点续算：``main.run`` 直接抛 ``kind``，带着原因交回来。"""
    broken = tmp_path / name
    _save_broken_checkpoint(broken, _GOOD[0], **mutations)
    resume = tmp_path / f"resume-{name}"
    resume.mkdir()
    with pytest.raises(kind) as excinfo:
        main.run(_args(resume, 4, restart=str(broken), **changes))
    return str(excinfo.value)


_GOOD = {}


def test_broken_inlet_states_are_rejected_at_the_public_entry(tmp_path, capsys):
    """版本号不对（不是整数也不对）、随机数实现不对、半宽不是整数或和这一次的不一样、key 的
    形状不对、数组存成了字符串、历史换回原始量溢出——读回时各报一行配置错误，带着原因；
    其中一例走公开入口 ``main.main``：只写一行 stderr、退出码 2。"""
    out = tmp_path / "out"
    out.mkdir()
    changes = _digital(_target(tmp_path))
    main.run(_args(out, 2, **changes))
    _GOOD[0] = _checkpoint(out, Path(SOURCE).stem, 2)
    with np.load(_GOOD[0]) as data:
        half = json.loads(data["_meta"].tobytes().decode("utf-8"))["digitalfilter"]["half"]
    ConfigError = runtime_config.ConfigError
    section = lambda **values: (lambda meta: meta["digitalfilter"].update(values))  # noqa: E731

    assert "version 999" in _resume_raises(tmp_path, "ver.npz", changes, ConfigError,
                                          mutate_meta=section(version=999))
    for index, value in enumerate((True, 1.0)):     # 等于 1 但不是整数类型
        assert f"version {value!r}" in _resume_raises(tmp_path, f"ver{index}.npz", changes, ConfigError,
                                                     mutate_meta=section(version=value))
    assert "threefry2x32" in _resume_raises(tmp_path, "impl.npz", changes, ConfigError,
                                           mutate_meta=section(impl="rbg"))
    for index, value in enumerate(("bad", half + 0.9, float("nan"), float("inf"))):  # 不是整数、截不成这次的半宽
        assert f"half={value!r}" in _resume_raises(tmp_path, f"half{index}.npz", changes, ConfigError,
                                                   mutate_meta=section(half=value))
    assert "shape (3,)" in _resume_raises(tmp_path, "key.npz", changes, ConfigError,
                                         mutate_arrays=lambda arrays: arrays.update(
                                             _df_key=np.zeros(3, np.uint32)))

    def text_arrays(arrays):                    # 数组存成了字符串：dtype 不符要报，不能拿它去查 isfinite
        for name in ("_df_vf", "_df_history"):
            arrays[name] = np.full(arrays[name].shape, "oops")
    message = _resume_raises(tmp_path, "text.npz", changes, ConfigError, mutate_arrays=text_arrays)
    assert "_df_vf holds <U4 arrays" in message and "_df_history holds <U4 arrays" in message

    def overflow(arrays):                       # 密度极小：换回原始量时速度和温度溢出
        arrays["_df_history"] = arrays["_df_history"].copy()
        arrays["_df_history"][0, 0, 10, 10] = 1e-300
    assert "non-finite velocity or temperature" in _resume_raises(
        tmp_path, "thermo.npz", changes, ConfigError, mutate_arrays=overflow)

    # 公开入口：JSON 配置、半宽差 0.9 的检查点——一行 stderr、退出码 2
    broken = tmp_path / "half-float.npz"
    _save_broken_checkpoint(broken, _GOOD[0], mutate_meta=section(half=half + 0.9))
    config = _raw(tmp_path / "resume", 4)
    config["time"]["restart"] = str(broken)
    config["boundary"].update(changes["boundary"])
    config["digitalfilter"] = changes["digitalfilter"]
    path = tmp_path / "resume.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        main.main(["--config", str(path)])
    assert excinfo.value.code == 2
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1 and lines[0].startswith("config error:") \
        and f"half={half + 0.9!r}" in lines[0]


def test_damaged_checkpoints_are_rejected_before_the_inlet_is_restored(tmp_path):
    """``digitalfilter`` 这一节是 null、带着名字不认识的数组、或者只有数组没有这一节：都是坏文件，
    读盘时就报带路径的初始化错误，不会被当成旧文件从种子起步。"""
    out = tmp_path / "out"
    out.mkdir()
    changes = _digital(_target(tmp_path))
    main.run(_args(out, 1, **changes))
    _GOOD[0] = _checkpoint(out, Path(SOURCE).stem, 1)

    assert "not an object" in _resume_raises(tmp_path, "null.npz", changes, SetupError,
                                            mutate_meta=lambda meta: meta.update(digitalfilter=None))
    assert "unknown digital-filter" in _resume_raises(
        tmp_path, "unknown.npz", changes, SetupError,
        mutate_arrays=lambda arrays: arrays.update(_df_unknown=np.zeros(3)))
    assert "damaged" in _resume_raises(tmp_path, "orphan.npz", changes, SetupError,
                                       mutate_meta=lambda meta: meta.pop("digitalfilter"))


# ---- 20. 换了步长续算（sol 第 24 轮建议） ----

def test_resume_with_a_changed_dt(tmp_path):
    """换了步长续算：新步长过得了搬运检查就接着推进，过不了就拒绝。参考网格鬼胞的间距是
    0.101，u0 = 1500 时半步挪 74%：步长减半还过得去，加倍就超过一层了。"""
    base, half, double = tmp_path / "base", tmp_path / "half", tmp_path / "double"
    for out in (base, half, double):
        out.mkdir()
    changes = _digital(_target(tmp_path), u0=1500.0)
    prefix = Path(SOURCE).stem
    main.run(_args(base, 2, **changes))
    checkpoint = _checkpoint(base, prefix, 2)

    args = _args(half, 4, restart=checkpoint, **changes)
    args.dt, args.end_time = DT / 2, 4 * DT
    main.run(args)                                             # 4 个半步，接着推进
    assert _checkpoint(half, prefix, 6).exists()
    with np.load(_checkpoint(half, prefix, 6)) as data:
        assert json.loads(data["_meta"].tobytes().decode("utf-8"))["dt"] == pytest.approx(DT / 2)

    args = _args(double, 4, restart=checkpoint, **changes)
    args.dt, args.end_time = 2 * DT, 4 * DT
    with pytest.raises(runtime_config.ConfigError, match=r"u0\*dt/2"):
        runner.start(_prepare(args))


# ---- 21. 展向的周期、鬼胞的层序（sol 第 24 轮必改 1、2；jisen 2026-12-05 定 period 键） ----

_MESHES = {}


def _single_zone_mesh(name, x, y, z):
    """写一张单块的网格（写过的不重写）：i− 入口、j− 壁面、i+ 出口、j+ 远场、k 周期。
    ``x (nk, nj, ni)``、``y (nj,)``、``z (nk,)``。"""
    if name in _MESHES:
        return _MESHES[name]
    nk, nj, ni = x.shape
    bcs = (("Ilo", "BCInflow", ((1, 1, 1), (1, nj, nk))),
           ("Ihi", "BCOutflow", ((ni, 1, 1), (ni, nj, nk))),
           ("Jlo", "BCWall", ((1, 1, 1), (ni, 1, nk))),
           ("Jhi", "BCFarfield", ((1, nj, 1), (ni, nj, nk))),
           ("Klo", "BCSymmetryPolar", ((1, 1, 1), (ni, nj, 1))),
           ("Khi", "BCSymmetryPolar", ((1, 1, nk), (ni, nj, nk))))
    from Grid.make_cgns_fixture import ZoneSpec, build_multizone
    path = support.MESH_DIR / f"digitalfilter-{name}.cgns"
    build_multizone(path, [ZoneSpec(
        name="blk-1", coords={"Axx": x, "Ayy": np.broadcast_to(y[None, :, None], x.shape),
                              "Azz": np.broadcast_to(z[:, None, None], x.shape)}, bcs=bcs)])
    _MESHES[name] = path
    return path


def _case_for(tmp_path, name, mesh, heights, **extra):
    """一张网格的数字滤波配置：目标文件和常数剖面都按 ``heights`` 写，文件名带上 ``name``。"""
    profile = tmp_path / f"{name}-profile.dat"
    profile.write_text("y rho u v T\n" + "\n".join(
        f"{float(h)!r} 1.0 1.0 0.0 1.0" for h in heights) + "\n", encoding="utf-8")
    target = tmp_path / f"{name}-target.dat"
    _target(tmp_path, nj=len(heights), heights=heights).replace(target)
    changes = _digital(target, **extra)
    changes["boundary"]["inflow_profile"] = str(profile)
    changes["mesh"] = {"file": str(mesh)}
    return changes


def _plan_of(args):
    """只装配、不预热：交回入口的滤波计划。"""
    case = runner.prepare(args, runner.select_mesh(args))
    built = multiblock.build_blocks(case.setup.topology, args, None)
    return built.blocks[0].execution.digital.plan


def test_the_period_key_sets_the_spanwise_period(tmp_path):
    """参考网格展向等距：不给 period 时闭合段按首尾两步的平均估，是 40·3/39；给了就按
    给的算。给的周期盖不住整个展向，报配置错误。"""
    target = _target(tmp_path)
    plan = _plan_of(_args(tmp_path / "est", 1, **_digital(target)))
    np.testing.assert_allclose(np.asarray(plan.period), 40.0 * 3.0 / 39.0, rtol=1e-6)
    plan = _plan_of(_args(tmp_path / "given", 1, **_digital(target, period=3.2)))
    np.testing.assert_allclose(np.asarray(plan.period), 3.2, rtol=1e-15)
    with pytest.raises(runtime_config.ConfigError, match="digitalfilter.period.*leave room"):
        _plan_of(_args(tmp_path / "short", 1, **_digital(target, period=2.0)))


def test_a_stretched_span_needs_its_period(tmp_path):
    """展向拉伸的网格首尾两步不一样长，闭合段从坐标里估不出来：不给 ``period`` 装配就拒绝，
    报错指到 digitalfilter.period；给了就按给的周期算，数字滤波能在它上面跑。"""
    ni, nj, nk = 20, 8, 16
    lz = 1.5
    z = lz * (np.arange(nk) / nk) ** 1.6            # 一头密一头疏，真实的周期是 lz
    y = np.linspace(0.0, 1.0, nj)
    mesh = _single_zone_mesh("stretched-span", np.broadcast_to(
        np.linspace(0.0, 4.0, ni)[None, None, :], (nk, nj, ni)), y, z)
    with pytest.raises(runtime_config.ConfigError,
                       match=r"digitalfilter.period.*spanwise spacing of the inlet is stretched"):
        _plan_of(_args(tmp_path / "est", 1, **_case_for(tmp_path, "span", mesh, y)))
    given = np.asarray(_plan_of(_args(
        tmp_path / "given", 1, **_case_for(tmp_path, "span", mesh, y, period=lz))).period)
    np.testing.assert_allclose(given, lz, rtol=1e-15)
    out = tmp_path / "out"
    out.mkdir()
    main.run(_args(out, 2, **_case_for(tmp_path, "span", mesh, y, period=lz)))
    with np.load(_checkpoint(out, "digitalfilter-stretched-span", 2)) as data:
        assert {"_df_vf", "_df_history", "_df_key"} <= set(data.files)


def test_a_span_stretched_only_inside_needs_its_period(tmp_path):
    """首尾两步一样长、中间拉伸的展向：按首尾两步的平均估闭合段会偏，只看首尾两步拦不住；
    判别看的是每行全部的展向边长，所以照样要 ``period``。"""
    ni, nj, nk = 20, 8, 16
    steps = 1.0 + 0.5 * np.sin(np.pi * np.arange(nk - 1) / (nk - 2))   # 首尾都是 1，中间到 1.5
    z = np.concatenate([[0.0], np.cumsum(steps)])                      # nk 个点，首尾相接一周
    y = np.linspace(0.0, 1.0, nj)
    mesh = _single_zone_mesh("inside-stretched-span", np.broadcast_to(
        np.linspace(0.0, 4.0, ni)[None, None, :], (nk, nj, ni)), y, z)
    with pytest.raises(runtime_config.ConfigError, match=r"digitalfilter.period.*row 0"):
        _plan_of(_args(tmp_path / "est", 1, **_case_for(tmp_path, "inside", mesh, y)))
    period = float(np.sum(steps) + steps[-1])                # 已知的展向弧长再加一步闭合段
    plan = _plan_of(_args(tmp_path / "given", 1, **_case_for(tmp_path, "inside", mesh, y, period=period)))
    np.testing.assert_allclose(np.asarray(plan.period), period, rtol=1e-15)


def test_ghost_layers_that_fold_back_are_rejected(tmp_path):
    """入口的头几列里 x 不是单调的（0、0.3、0.1、0.4…），补出来的鬼胞层往回折：相邻层的
    欧氏间距全是正的，但层序不对，装配时要报配置错误。"""
    ni, nj, nk = 20, 8, 8
    x = np.broadcast_to(np.linspace(0.0, 4.0, ni)[None, None, :], (nk, nj, ni)).copy()
    x[:, :, 1:4] = np.array([0.3, 0.1, 0.4])          # 第 1 到第 3 列：先退回去再往前
    mesh = _single_zone_mesh("folded-ghosts", x, np.linspace(0.0, 1.0, nj), np.linspace(0.0, 1.0, nk))
    changes = _case_for(tmp_path, "fold", mesh, np.linspace(0.0, 1.0, nj))
    with pytest.raises(runtime_config.ConfigError, match="ghost layers are not ordered"):
        _plan_of(_args(tmp_path / "fold", 1, **changes))


def test_a_fold_between_the_innermost_ghost_and_the_first_point_is_rejected(tmp_path):
    """四层鬼胞之间层层往前，只有最里一层鬼胞到第一个内点那一段折回去（sol 第 25 轮必改 3）：
    这一段不搬运历史，但网格一样不对。第一个内点比它外面那列还靠后，奇镜像补出的最里层鬼胞
    就落到它前面去了。"""
    ni, nj, nk = 20, 8, 8
    x = np.broadcast_to(np.linspace(0.0, 4.0, ni)[None, None, :], (nk, nj, ni)).copy()
    x[:, :, 1] = -0.1                              # 第 1 列退到第一个内点后面
    mesh = _single_zone_mesh("folded-last-step", x, np.linspace(0.0, 1.0, nj),
                             np.linspace(0.0, 1.0, nk))
    changes = _case_for(tmp_path, "laststep", mesh, np.linspace(0.0, 1.0, nj))
    with pytest.raises(runtime_config.ConfigError,
                       match="layer 3 to the first interior point"):
        _plan_of(_args(tmp_path / "laststep", 1, **changes))


def test_the_move_limit_names_the_offending_point(tmp_path):
    """角落里第 1、2 列挨得极近，补出的鬼胞最里面一层间距只有 5e-5：启动检查报的就是
    那一层、那一行、那一列，不是正中间。"""
    ni, nj, nk = 20, 8, 8
    x = np.broadcast_to(np.linspace(0.0, 4.0, ni)[None, None, :], (nk, nj, ni)).copy()
    x[nk - 1, nj - 1, 2] = x[nk - 1, nj - 1, 1] + 5e-5
    mesh = _single_zone_mesh("tiny-corner-gap", x, np.linspace(0.0, 1.0, nj), np.linspace(0.0, 1.0, nk))
    out = tmp_path / "out"
    out.mkdir()
    changes = _case_for(tmp_path, "tiny", mesh, np.linspace(0.0, 1.0, nj), u0=20.0)
    with pytest.raises(runtime_config.ConfigError,
                       match=f"ghost layer 2, row {nj - 1}, column {nk - 1}"):
        runner.start(_prepare(_args(out, 1, **changes)))
