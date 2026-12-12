"""第八步 U3：单块续算。

锁六件事：
  1. 从正式入口“跑一步再续一步”，与一口气跑两步相比，第二张检查点在阈值内一致，
     步号和时间接续，保存和显示按累计的步号触发；
  2. 续算那一步的三个阶段右端项、q1、q2、末态，与不中断的第二步在阈值内一致；四个
     内置算例各一条；
  3. 带特殊边界脚本：不依赖历史的脚本，续算在阈值内一致；把历史留在鬼胞里的脚本能续完，
     结果超出阈值，启动信息里有一句提示；
  4. 启动时只核对网格：算例名、zone 的名字、顶点数对不上，各报一行配置错误；这一步之前
     写的检查点只核对了算例名和 N，其余提示没核对；
  5. 多块的检查点给单块运行、检查点坏了、场放不进这一次的内区，都报一行初始化错误；
  6. JSON 的 ``time.restart`` 相对路径按 JSON 所在目录解析；文件不存在在配置阶段报错；
  7. 多块续算（U4）：粘性 CD8 的 t3、box27 和关闭粘性的 x2，续算那一步的各阶段量与不中断的
     第二步在阈值内一致；正式入口“跑一步再续一步”；拦住块数、名字、尺寸的改变；单块的
     检查点给多块运行、坏文件，都报初始化错误；
  8. 一块的 CGNS 运行（走多块的装配）续单块的检查点（V1.0 计划 Step 3.5）：新式、入口合并
     以后写的、更早的、最早的四种写法恢复出的场逐位相同；别的网格、清单和 ``_meta`` 对不上、
     内置网格的检查点都拦住，反过来内置网格的运行也拦住新式的 CGNS 检查点。

验收只做 float64。比法见方案 KTD10：阈值用 ``step6_support.compare`` 的两个数。
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import init, io, main, mesh_cgns, multiblock, runner, runtime_config  # noqa: E402
from opencfd_jax.src.errors import SetupError  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402
import step7_support as step7  # noqa: E402

PROJECT = REPO.parent
DT = 1e-4
needs_source = pytest.mark.skipif(not support.SOURCE.exists(), reason="source mesh missing")
STATELESS = '''
from types import SimpleNamespace


def build_special_boundary(case):
    """固定赋值：回调不读上一步留下的任何东西。"""
    def bc_apply(q, info):
        return q.at[0, 4, 4, 4].set(2.0)
    return SimpleNamespace(name="fixed", bc_apply=bc_apply)
'''
HISTORY = '''
from types import SimpleNamespace


def build_special_boundary(case):
    """把历史留在出口的状态鬼层里，再用它改最外面一层内区的密度。

    sod 的出口保持鬼层原值。k、j 取内区的第一层：放在周期面的鬼层里会被周期拷贝冲掉。
    """
    def bc_apply(q, info):
        history = q[0, 4, 4, -1]
        q = q.at[0, 4, 4, -1].set(history + 1.0)
        return q.at[0, 4, 4, -5].set(history + 2.0)
    return SimpleNamespace(name="history", bc_apply=bc_apply)
'''


def _builtin(case, out, *extra):
    """内置网格的小算例（16×8×4）的参数；终止时间、输出间隔由 extra 给。

    精度策略显式钉 ``fp64``：这些用例和 ``support.formal_step`` / ``formal_trace``（直接调内核的
    FP64 整步）比。"""
    args = main.build_parser().parse_args(
        ["--case", case, "--dt", "1e-4", "--ni", "16", "--nj", "8", "--nk", "4",
         "--kstep-show", "1", "--kstep-save", "1", "--out-dir", str(out), *extra])
    args.precision_plan = "fp64"
    return args


def _restarting(args, **changes):
    return argparse.Namespace(**{**vars(args), **changes})


def _single_restart(args, state):
    """内置网格的续算起点：走共享的恢复函数 ``io.restore_run``——读盘、核对网格、以 cons0 为底换内区。
    返回 (起点, t, step, 启动时要提示的事)。"""
    blocks = multiblock.build_single(state).blocks
    cons, t, step, messages = io.restore_run(
        args, blocks, state.case["params"], single=True,
        mesh=io.mesh_meta(state.desc.grid))
    return cons["b0"], t, step, messages


def _cgns_restart(args, state, checkpoint):
    """一块的 CGNS 网格的续算起点，按正式入口的走法：多块的分支，网格只记格式和文件，块是装配
    出来的那一块（V1.0 计划 Step 3.5 起）。返回 (起点, t, step, 启动时要提示的事)。"""
    restarted = _restarting(args, restart=str(checkpoint))
    cons, t, step, messages = io.restore_run(
        restarted, state.built.blocks, state.case["params"], single=False,
        mesh={"format": "cgns", "file": args.mesh})
    return cons[state.name], t, step, messages


def _save(path, cons, args, state, step, t):
    """按新格式写一张单块检查点：``cons`` 是含鬼胞的整场。"""
    grid, params = state.desc.grid, state.case["params"]
    io.save_checkpoint(
        str(path), {"b0": io.primitive_field(cons, grid, params)},
        io.checkpoint_meta(args, params, t, step, DT,
                           viscous=bool(args.viscous or state.case.get("needs_viscous", False)),
                           mesh=io.mesh_meta(grid), ni=grid.ni))


def _old_save(path, cons, args, state, step, t, shape=None, **meta):
    """按这一步之前的格式写一张单块检查点：cons_0..4，``_meta`` 只有原来的项。

    ``shape`` 给出时写这个形状的数组（用来造放不进内区的场）。
    """
    grid, params = state.desc.grid, state.case["params"]
    whole = np.asarray(cons)
    interior = whole[grid.inner()]
    if shape is not None:
        interior = np.random.default_rng(0).uniform(0.5, 1.5, (5,) + shape)
    meta = {"t": t, "step": step, "dt": DT, "case": args.case, "N": grid.ni,
            "scheme": args.scheme, "gamma": params.gamma, "Re": params.Re,
            "Ama": params.Ama, "Ref_T": params.Ref_T, "Pr": params.Pr, **meta}
    io.save_npz(str(path), {f"cons_{i}": interior[i] for i in range(5)}, meta)


def _fields_of(path):
    with np.load(path, allow_pickle=False) as z:
        fields = {name: z[name] for name in z.files if name != "_meta"}
        meta = (json.loads(z["_meta"].tobytes().decode("utf-8"))
                if "_meta" in z.files else None)
    return fields, meta


def _rewritten(path, **changes):
    """改检查点的 ``_meta`` 以后另存，返回新文件。"""
    fields, meta = _fields_of(path)
    out = path.with_name("rewritten.npz")
    io.save_checkpoint(str(out), fields, dict(meta, **changes))
    return out


def _second_step(state, args, checkpoint):
    """不中断的第二步，与从 ``checkpoint`` 续出来的第二步。续算的起点走正式的恢复函数
    ``io.restore_run``：读盘、核对网格、以 cons0 为底换内区。返回 (不中断, 续算)。"""
    one = support.formal_step(state, state.cons0, args.dt)
    _save(checkpoint, one, args, state, 1, args.dt)
    start, t, step, messages = _single_restart(_restarting(args, restart=str(checkpoint)), state)
    assert (t, step, messages) == (args.dt, 1, [])
    return (support.formal_step(state, one, args.dt),
            support.formal_step(state, start, args.dt))


def _compare_interior(plain, again, grid, label):
    inner = grid.inner()
    support.compare(np.asarray(plain)[inner], np.asarray(again)[inner], label)


# ---- 1. 正式入口：跑一步再续一步 ----

@needs_source
def test_restart_through_the_entry_matches_an_uninterrupted_run(tmp_path, capsys):
    """external_flow 的 CGNS 源网格（平板），粘性 CD8。第二张检查点在阈值内一致，步号和时间接续。"""
    whole, part = tmp_path / "whole", tmp_path / "part"
    whole.mkdir()
    part.mkdir()
    base = step7.viscous_args(step7.SOURCE)
    main.run(argparse.Namespace(**{**vars(base), "out_dir": str(whole), "kstep_save": 1}))
    first, second = (io.checkpoint_name(base.out_prefix, step) for step in (1, 2))
    assert sorted(p.name for p in whole.iterdir()) == [first, second]
    capsys.readouterr()
    main.run(argparse.Namespace(**{
        **vars(base), "out_dir": str(part), "restart": str(whole / first),
        "kstep_save": 2, "kstep_show": 2}))
    assert [p.name for p in part.iterdir()] == [second]          # 保存按累计的步号触发
    meta, _, [got] = io.load_checkpoint(str(part / second))
    want_meta, _, [want] = io.load_checkpoint(str(whole / second))
    support.compare(want, got, "续算的第二步")
    assert meta["step"] == 2 and meta["t"] == want_meta["t"]
    out = capsys.readouterr().out
    started = [line for line in out.splitlines() if line.startswith("restart")]
    assert len(started) == 1 and "step=1" in started[0] and first in started[0]
    assert "( step 2 )" in out                                  # 显示也按累计的步号触发


@needs_source
def test_restart_step_matches_the_uninterrupted_stages(tmp_path):
    """续算那一步的三个阶段右端项、q1、q2、末态，与不中断的第二步在阈值内一致。

    不中断的一边第二步接在第一步含鬼胞的末态后面；续算的一边走写盘，再用正式的恢复
    函数 ``io.restore_run`` 读盘、核对、回填。
    """
    state = step7.reference()
    args = step7.viscous_args(step7.SOURCE)
    grid = state.desc.grid
    one = support.formal_step(state, state.cons0, DT)
    plain = support.formal_trace(state, one, DT)
    support.single_checkpoint(tmp_path / "c.npz", args, state, one, 1, DT, DT, viscous=True)
    start, t, step, messages = _cgns_restart(args, state, tmp_path / "c.npz")
    assert (t, step, messages) == (DT, 1, [])
    again = support.formal_trace(state, start, DT)
    inner = grid.inner()
    for stage in range(3):
        support.compare(plain.du[stage][inner], again.du[stage][inner],
                        f"第 {stage} 个阶段的右端项")
    for stage in (1, 2):                               # q1、q2 是准备之前的阶段态
        support.compare(plain.inputs[stage][inner], again.inputs[stage][inner], f"q{stage}")
    support.compare(plain.final[inner], again.final[inner], "末态")


@pytest.mark.parametrize("case", ["sod", "tg", "poiseuille", "plate"])
def test_restart_step_matches_the_uninterrupted_run_on_builtin_cases(tmp_path, case):
    """四个内置算例：续一步，与不中断的第二步在内区、在阈值内一致。"""
    args = _builtin(case, tmp_path)
    state = init.prepare(args)
    plain, again = _second_step(state, args, tmp_path / "c.npz")
    _compare_interior(plain, again, state.desc.grid, case)


def test_warm_up_runs_on_the_restarted_state(tmp_path, monkeypatch):
    """先续算、再从实际起点预热（jisen 2026-12-02 定）：预热那一次空走吃的是检查点续出来的场，
    正式的第一步从同一份没推进过的起点走。"""
    args = _builtin("sod", tmp_path / "out")
    (tmp_path / "out").mkdir()
    state = init.prepare(args)
    checkpoint = tmp_path / "c.npz"
    _save(checkpoint, support.formal_step(state, state.cons0, args.dt), args, state, 1, args.dt)
    seen = []
    real_whole_step = multiblock.whole_step

    def recording(kernels):
        stepper = real_whole_step(kernels)

        def step(q, dt):
            seen.append(np.asarray(q)[:, 4:-4, 4:-4, 4:-4].copy())
            return stepper(q, dt)
        return step

    monkeypatch.setattr(multiblock, "whole_step", recording)
    restarted = _restarting(args, restart=str(checkpoint), end_time=3 * args.dt)
    runner.run(runner.prepare(restarted, runner.select_mesh(restarted)))
    [field] = io.load_checkpoint(str(checkpoint))[2]
    from_checkpoint = np.asarray(io.conservative_of(field, state.case["params"]))
    assert len(seen) == 3                                    # 预热一次，正式两步
    for label, got in zip(("预热", "正式的第一步"), seen[:2]):
        assert np.array_equal(got, from_checkpoint), label
    assert not np.array_equal(seen[0], np.asarray(state.cons0)[:, 4:-4, 4:-4, 4:-4])


# ---- 2. 特殊边界脚本 ----

def _mount(monkeypatch, tmp_path, text, name):
    folder = tmp_path / "special"
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.py").write_text(text, encoding="utf-8")
    monkeypatch.setattr(init, "SPECIAL_BOUNDARY_DIR", folder)
    return f"{name}.py"


@pytest.mark.parametrize("name, text, within", [("fixed", STATELESS, True),
                                                ("history", HISTORY, False)],
                         ids=["不依赖历史", "把历史留在鬼胞里"])
def test_runs_with_a_special_boundary_script_can_restart(tmp_path, monkeypatch, capsys,
                                                          name, text, within):
    """两种脚本都能从检查点续完；不依赖历史的在阈值内一致，把历史留在鬼胞里的超出阈值。
    启动信息里有一句不保证阈值内一致的提示。"""
    case = "sod"
    args = _builtin(case, tmp_path, "--end-time", "2e-4")
    args.specificboundary = _mount(monkeypatch, tmp_path, text, name)
    state = init.prepare(args)
    plain, again = _second_step(state, args, tmp_path / "c.npz")
    if within:
        _compare_interior(plain, again, state.desc.grid, "续算的第二步")
    else:
        with pytest.raises(AssertionError, match="超出容差"):
            _compare_interior(plain, again, state.desc.grid, "续算的第二步")
    main.run(_restarting(args, restart=str(tmp_path / "c.npz")))
    assert "not guaranteed" in capsys.readouterr().out
    assert sorted(p.name for p in tmp_path.glob("*.npz")) == [
        "c.npz", io.checkpoint_name(case, 2)]                   # 续完了一步并存盘


# ---- 3. 累计的终止条件和保存时机 ----

def test_restart_counts_steps_and_saves_by_the_accumulated_step(tmp_path, capsys):
    """从第 2 步的检查点续、终止时间 3 步：只跑一步，这一步到达终止时间就存盘（3 不是保存
    间隔 5 的倍数也存）。显示和保存都按累计的步号触发。"""
    args = _builtin("sod", tmp_path)
    state = init.prepare(args)
    _save(tmp_path / "c2.npz", state.cons0, args, state, 2, 2 * args.dt)
    out = tmp_path / "out"
    out.mkdir()
    main.run(_restarting(args, out_dir=str(out), restart=str(tmp_path / "c2.npz"),
                         end_time=3 * args.dt, kstep_save=5, kstep_show=3))
    assert [p.name for p in out.iterdir()] == [io.checkpoint_name("sod", 3)]
    text = capsys.readouterr().out
    assert "( step 3 )" in text
    meta = io.load_checkpoint(str(out / io.checkpoint_name("sod", 3)))[0]
    assert meta["step"] == 3 and meta["dt"] == pytest.approx(args.dt)
    started = [line for line in text.splitlines() if line.startswith("restart")]
    assert len(started) == 1 and "step=2" in started[0] and "t=" in started[0]


def test_restart_from_a_shortened_last_step_still_ends_at_end_time(tmp_path):
    """上一段在截短的步上停（end_time 是 4.5 步，第 5 步只走了半个 dt），从它的检查点续到
    更晚的 end_time：步数按剩余时间算，最后一步还是正好落在 end_time 上。"""
    first = tmp_path / "first"
    first.mkdir()
    args = _builtin("sod", first, "--end-time", "4.5e-4")
    main.run(args)
    out = tmp_path / "out"
    out.mkdir()
    main.run(_restarting(args, out_dir=str(out), restart=str(first / io.checkpoint_name("sod", 5)),
                         end_time=7e-4))
    assert sorted(p.name for p in out.iterdir()) == [
        io.checkpoint_name("sod", step) for step in (6, 7, 8)]
    meta = io.load_checkpoint(str(out / io.checkpoint_name("sod", 8)))[0]
    assert meta["t"] == pytest.approx(7e-4) and meta["dt"] == pytest.approx(0.5e-4)


def test_restarting_at_the_end_time_takes_no_step(tmp_path, capsys):
    """到了 end_time 的检查点、同一个 end_time 再启动：一步都不走、不存盘，只报 done。"""
    first = tmp_path / "first"
    first.mkdir()
    args = _builtin("sod", first, "--end-time", "3e-4")
    main.run(args)
    out = tmp_path / "out"
    out.mkdir()
    main.run(_restarting(args, out_dir=str(out), restart=str(first / io.checkpoint_name("sod", 3))))
    assert not list(out.iterdir())
    assert "steps=3" in capsys.readouterr().out


# ---- 4. 只核对网格 ----

def _old_single_checkpoint(path, zone, name=None):
    """按入口合并以后的单块写法存一张检查点（V1.0 计划 Step 3.5 以前，一块的 CGNS 运行写的那种）：
    ``_meta`` 里记着 zone 和尺寸；``name`` 给出时另带块清单，清单里的块名记它。场是参考网格的初场。"""
    state, args = step7.reference(), step7.viscous_args(step7.SOURCE)
    grid, params = state.desc.grid, state.case["params"]
    size = [grid.ni, grid.nj, grid.nk]
    io.save_checkpoint(
        str(path), {"b0": io.primitive_field(state.cons0, grid, params)},
        io.checkpoint_meta(args, params, DT, 1, DT, viscous=False,
                           mesh={"format": "cgns", "file": args.mesh, "zone": zone, "size": size}),
        blocks=None if name is None else {"blocks": [{"name": name, "size": size}]})


@pytest.mark.parametrize("how, words", [("case", "case name"), ("size", "size"),
                                       ("zone", "zone name differs")],
                         ids=["算例名不同", "顶点数不同", "zone 名不同"])
def test_restart_rejects_a_checkpoint_of_another_mesh(tmp_path, how, words):
    """网格对不上报配置错误，消息里点出对不上的项，没有输出文件。zone 名只有 CGNS 网格才有：拿
    入口合并以后的单块检查点换一个 zone 名，一块的 CGNS 运行照样核得出。"""
    out = tmp_path / "out"
    out.mkdir()
    if how == "zone":                                   # zone 名只有 CGNS 网格才有
        if not support.SOURCE.exists():
            pytest.skip("source mesh missing")
        args = _restarting(step7.viscous_args(step7.SOURCE), end_time=2 * DT, kstep_save=1, kstep_show=1)
        other = tmp_path / "c.npz"
        _old_single_checkpoint(other, "blk-other")
    else:
        args = _builtin("sod", tmp_path)
        state = init.prepare(args)
        _save(tmp_path / "c.npz", state.cons0, args, state, 1, args.dt)
        mesh = io.mesh_meta(state.desc.grid)
        changes = {"case": dict(case="tg"),
                   "size": dict(mesh=dict(mesh, size=[16, 8, 5]))}[how]
        other = _rewritten(tmp_path / "c.npz", **changes)
    with pytest.raises(runtime_config.ConfigError, match=words):
        main.run(_restarting(args, out_dir=str(out), restart=str(other),
                             end_time=2 * DT, kstep_save=1, kstep_show=1))
    assert not list(out.iterdir())


def test_mesh_mismatch_is_one_line_from_the_command_line(tmp_path):
    args = _builtin("sod", tmp_path)
    state = init.prepare(args)
    _save(tmp_path / "c.npz", state.cons0, args, state, 1, args.dt)
    other = _rewritten(tmp_path / "c.npz", case="tg")
    out = tmp_path / "out"
    done = subprocess.run(
        [sys.executable, "-m", "opencfd_jax.src.main", "--case", "sod", "--dt", "1e-4",
         "--ni", "16", "--nj", "8", "--nk", "4", "--restart", str(other),
         "--out-dir", str(out)], cwd=PROJECT, capture_output=True, text=True)
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    reported = [line for line in done.stderr.splitlines() if "config error" in line]
    assert len(reported) == 1 and "case name" in reported[0], done.stderr
    assert not out.exists() or not list(out.iterdir())


def test_restart_from_a_checkpoint_written_before_this_step(tmp_path, capsys):
    """这一步之前写的检查点（cons_0..4，_meta 只记了算例名和 N）能续，在阈值内一致；
    启动信息里提示 zone 的名字和另外两维的尺寸没有核对。"""
    args = _builtin("sod", tmp_path, "--end-time", "2e-4", "--kstep-save", "5")
    state = init.prepare(args)
    one = support.formal_step(state, state.cons0, args.dt)
    old = tmp_path / "old.npz"
    _old_save(old, one, args, state, 1, args.dt)
    plain = support.formal_step(state, one, args.dt)
    start, t, step, messages = _single_restart(_restarting(args, restart=str(old)), state)
    assert (t, step) == (args.dt, 1)
    assert len(messages) == 1 and "not checked" in messages[0]
    again = support.formal_step(state, start, args.dt)
    _compare_interior(plain, again, state.desc.grid, "旧检查点")
    main.run(_restarting(args, restart=str(old)))
    assert "not checked" in capsys.readouterr().out


def test_default_is_not_to_restart():
    assert main.build_parser().parse_args([]).restart is None


# ---- 5. 给反了、坏了、放不进去 ----

def test_restart_rejects_a_multiblock_checkpoint(tmp_path):
    args = _builtin("sod", tmp_path, "--end-time", "2e-4")
    state = init.prepare(args)
    grid, params = state.desc.grid, state.case["params"]
    field = io.primitive_field(state.cons0, grid, params)
    meta = io.checkpoint_meta(args, params, args.dt, 1, args.dt, viscous=False,
                              mesh={"format": "builtin", "file": ""})
    multi = tmp_path / "multi.npz"
    io.save_checkpoint(str(multi), {"b0": field, "b1": field}, meta,
                       blocks={"blocks": [{"name": "a", "size": [16, 8, 4]},
                                          {"name": "b", "size": [16, 8, 4]}]})
    with pytest.raises(SetupError, match="multi-block checkpoint"):
        main.run(_restarting(args, restart=str(multi)))


@pytest.mark.parametrize("damage", ["not-npz", "truncated", "no-meta", "bad-meta",
                                   "meta-list", "no-step", "no-time"])
def test_restart_rejects_damaged_checkpoints(tmp_path, damage):
    """读不了、写到一半中断、不是检查点、缺 _meta、_meta 不是 JSON、_meta 不是对象、缺步号或
    时间：初始化错误。"""
    args = _builtin("sod", tmp_path, "--end-time", "2e-4")
    state = init.prepare(args)
    path = tmp_path / "c.npz"
    _save(path, state.cons0, args, state, 1, args.dt)
    fields, meta = _fields_of(path)
    if damage == "not-npz":
        path.write_text("这不是 npz", encoding="utf-8")
    elif damage == "truncated":
        with path.open("r+b") as handle:
            handle.truncate(path.stat().st_size // 2)
    elif damage == "no-meta":
        np.savez(path, **fields)
    elif damage == "bad-meta":
        np.savez(path, **fields, _meta=np.frombuffer(b"{ not json", dtype=np.uint8))
    elif damage == "meta-list":
        # 合法的 JSON，但不是对象：以前会绕过 CheckpointError 裸抛（sol 第 1 轮）
        np.savez(path, **fields, _meta=np.frombuffer(b"[1, 2, 3]", dtype=np.uint8))
    elif damage == "no-step":
        io.save_checkpoint(str(path), fields, {k: v for k, v in meta.items() if k != "step"})
    elif damage == "no-time":
        io.save_checkpoint(str(path), fields, {k: v for k, v in meta.items() if k != "t"})
    with pytest.raises(SetupError, match="cannot restart from the checkpoint"):
        main.run(_restarting(args, restart=str(path)))


def test_damaged_checkpoint_is_one_line_from_the_command_line(tmp_path):
    out = tmp_path / "out"
    broken = tmp_path / "broken.npz"
    broken.write_text("这不是 npz", encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-m", "opencfd_jax.src.main", "--case", "sod", "--dt", "1e-4",
         "--ni", "16", "--nj", "8", "--nk", "4", "--restart", str(broken),
         "--out-dir", str(out)], cwd=PROJECT, capture_output=True, text=True)
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    reported = [line for line in done.stderr.splitlines() if "init error" in line]
    assert len(reported) == 1 and "checkpoint" in reported[0], done.stderr


def test_restart_rejects_a_field_that_does_not_fit_this_interior(tmp_path):
    """旧检查点的场放不进这一次的内区（ni 相同、nj 不同）：初始化错误，不做广播。"""
    args = _builtin("sod", tmp_path, "--end-time", "2e-4")
    state = init.prepare(args)
    old = tmp_path / "old.npz"
    _old_save(old, state.cons0, args, state, 1, args.dt, shape=(4, 6, 16))
    with pytest.raises(SetupError, match="shapes differ"):
        main.run(_restarting(args, restart=str(old)))


# ---- 6. 路径 ----

def test_json_restart_path_is_resolved_against_the_json_directory(tmp_path):
    args = _builtin("sod", tmp_path, "--end-time", "2e-4")
    state = init.prepare(args)
    _save(tmp_path / "c.npz", state.cons0, args, state, 1, args.dt)
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"case": {"name": "sod"},
                                "time": {"dt": 1e-4, "restart": "c.npz"}}), encoding="utf-8")
    args = runtime_config.resolve_args({}, runtime_config.load_config(str(path)),
                                       main.build_parser().parse_args([]))
    assert Path(args.restart) == tmp_path / "c.npz"


def test_missing_restart_file_is_a_config_error(tmp_path, capsys):
    for how in ("json", "cli"):
        missing = tmp_path / f"missing-{how}.npz"
        with pytest.raises(SystemExit) as info:
            if how == "json":
                path = tmp_path / "case.json"
                path.write_text(json.dumps(
                    {"case": {"name": "sod"},
                     "time": {"dt": 1e-4, "restart": missing.name}}), encoding="utf-8")
                main.main(["--config", str(path), "--out-dir", str(tmp_path / "out")])
            else:
                main.main(["--case", "sod", "--dt", "1e-4", "--restart", str(missing),
                           "--out-dir", str(tmp_path / "out")])
        assert info.value.code == 2
        reported = [line for line in capsys.readouterr().err.splitlines() if "config error" in line]
        assert len(reported) == 1 and missing.name in reported[0]


# ---- 7. 多块续算（U4）----

FLOW = np.array([1.0, 1.0, 0.0, 0.0, 1.0])       # 均匀来流的原始变量：ρ、u、v、w、T
FLOW_ARGS = argparse.Namespace(case="external_flow", scheme="WENO7", vis_order="CD8")


def _multi_checkpoint(path, built, final, params, step, t, viscous=True):
    """按新格式写一张多块检查点：``final`` 是 {块名: 含鬼胞的整场}；块清单只记名字和尺寸。"""
    io.save_checkpoint(
        str(path),
        {f"b{index}": io.primitive_field(final[block.name], block.grid, params)
         for index, block in enumerate(built.blocks)},
        io.checkpoint_meta(FLOW_ARGS, params, t, step, DT, viscous=viscous,
                           mesh={"format": "cgns", "file": ""}),
        blocks={"blocks": [{"name": block.name,
                            "size": [block.grid.ni, block.grid.nj, block.grid.nk]}
                           for block in built.blocks]})


def _crafted(path, listing, params):
    """手搭一张多块检查点：块清单按 ``listing`` 写，数组是均匀来流。"""
    fields = {f"b{index}": np.broadcast_to(
        FLOW[:, None, None, None], (5, size[2], size[1], size[0]))
        for index, entry in enumerate(listing["blocks"]) for size in [entry["size"]]}
    meta = io.checkpoint_meta(FLOW_ARGS, params, DT, 1, DT, viscous=False,
                              mesh={"format": "cgns", "file": ""})
    io.save_checkpoint(str(path), fields, meta, blocks=listing)


def _compare_stages(built, plain, again, label, viscous):
    """逐块比内区：三个阶段的右端项、准备态、粘性分项，q1、q2，末态。"""
    for name in plain.final:
        inner = built[name].grid.inner()
        for stage in range(3):
            for what in ("du", "prepared", "viscous"):
                if what == "viscous" and not viscous:
                    continue
                support.compare(
                    np.asarray(getattr(plain, what)[stage][name])[inner],
                    np.asarray(getattr(again, what)[stage][name])[inner],
                    f"{label} {name} 第 {stage} 个阶段的 {what}")
        for what in ("q1", "q2", "final"):
            support.compare(np.asarray(getattr(plain, what)[name])[inner],
                            np.asarray(getattr(again, what)[name])[inner],
                            f"{label} {name} {what}")


def _multiblock_second_step(name, viscous, tmp_path):
    """不中断的第二步，与从检查点续出来的第二步。续算的起点走正式的恢复函数
    ``io.restore_run``：读盘、核对网格、各块以自己的 cons0 为底换内区。"""
    preset = step7.preset(name)
    state = step7.box_reference() if name == "box27" else step7.reference()
    built, params = preset.built, state.case["params"]
    kernels = multiblock.compile_blocks(
        built, preset.scale, multiblock.CD_ORDER["CD8"] if viscous else None)
    one = multiblock.solve_step(kernels, preset.initial, DT)
    plain = multiblock.solve_step(kernels, one.final, DT)
    _multi_checkpoint(tmp_path / "c.npz", built, one.final, params, 1, DT, viscous)
    args = support.run_args(name, restart=str(tmp_path / "c.npz"))
    start, t, step, messages = io.restore_run(args, built.blocks, params, single=False)
    assert (t, step, messages) == (DT, 1, [])
    return built, plain, multiblock.solve_step(kernels, start, DT)


@pytest.mark.parametrize("name", ["t3", "box27"])
def test_multiblock_restart_step_matches_the_uninterrupted_stages(tmp_path, name):
    """粘性 CD8 的 t3、box27：续算那一步各块内区的三个阶段右端项、粘性分项、准备态、q1、
    q2、末态，与不中断的第二步在阈值内一致。只比内区。"""
    built, plain, again = _multiblock_second_step(name, True, tmp_path)
    _compare_stages(built, plain, again, name, viscous=True)


def test_multiblock_restart_step_matches_with_viscosity_off(tmp_path):
    built, plain, again = _multiblock_second_step("x2", False, tmp_path)
    _compare_stages(built, plain, again, "x2", viscous=False)


def test_multiblock_restart_through_the_entry_matches_an_uninterrupted_run(tmp_path, capsys):
    """x2，粘性 CD8：跑一步再续一步，第二张检查点的各块数组与一口气跑两步在阈值内一致，
    步号和时间接续。显式给出 --restart 的运行通过放行校验。"""
    whole, part = tmp_path / "whole", tmp_path / "part"
    whole.mkdir()
    part.mkdir()
    args = support.run_args("x2", out_dir=str(whole), viscous=True,
                            kstep_save=1, kstep_show=1)
    main.run(args)
    first, second = io.checkpoint_name("x2", 1), io.checkpoint_name("x2", 2)
    assert sorted(p.name for p in whole.iterdir()) == [first, second]
    capsys.readouterr()
    main.run(_restarting(args, out_dir=str(part), restart=str(whole / first),
                         kstep_save=2, kstep_show=2))
    assert [p.name for p in part.iterdir()] == [second]
    meta, _, got = io.load_checkpoint(str(part / second))
    want_meta, _, want = io.load_checkpoint(str(whole / second))
    for index in range(2):
        support.compare(want[index], got[index], f"第 {index} 块续算的第二步")
    assert meta["step"] == 2 and meta["t"] == want_meta["t"]
    out = capsys.readouterr().out
    started = [line for line in out.splitlines() if line.startswith("restart")]
    assert len(started) == 1 and "step=1" in started[0]
    assert out.count("( step 2 )") == 2                # 每块一行诊断，按累计的步号触发


@pytest.mark.parametrize("how, words", [("count", "block names"), ("name", "block names"), ("size", "block sizes")],
                         ids=["块数不同", "某块的 zone 名不同", "某块的形状不同"])
def test_multiblock_restart_rejects_a_checkpoint_of_another_mesh(tmp_path, how, words):
    """拦住的是块数、名字、尺寸的改变；坐标不同而结构相同的网格拦不住（方案 Assumptions
    第 2 条）。报配置错误，消息里点出对不上的项。"""
    args = support.run_args("x2", out_dir=str(tmp_path), end_time=DT, kstep_save=1, kstep_show=1)
    built = support.blocks("x2")
    listing = {"blocks": [{"name": block.name,
                           "size": [block.grid.ni, block.grid.nj, block.grid.nk]}
                          for block in built.blocks]}
    if how == "count":
        listing["blocks"].append({"name": "blk-extra", "size": [40, 40, 40]})
    elif how == "name":
        listing["blocks"][1]["name"] = "blk-other"
    else:
        listing["blocks"][0]["size"] = [50, 40, 40]
    other = tmp_path / "other.npz"
    _crafted(other, listing, step7.reference().case["params"])
    with pytest.raises(runtime_config.ConfigError, match=words):
        main.run(_restarting(args, restart=str(other)))
    assert sorted(p.name for p in tmp_path.glob("*.npz")) == ["other.npz"]   # 没有输出文件


def test_multiblock_restart_works_without_positions_in_the_block_list(tmp_path):
    """没有旁记的合成网格：块清单里没有位置，照常能续。"""
    step7.synthetic("stair")
    out, again = tmp_path / "out", tmp_path / "again"
    out.mkdir()
    again.mkdir()
    args = argparse.Namespace(**{
        **vars(support.external_flow_args(support.MESH_DIR / "step7-stair.cgns")),
        "flux_scale": (144.0, 144.0, 144.0), "out_dir": str(out),
        "end_time": DT, "kstep_save": 1, "kstep_show": 1})
    main.run(args)
    [first] = out.iterdir()
    assert "start" not in io.load_checkpoint(str(first))[1]["blocks"][0]
    main.run(_restarting(args, out_dir=str(again), restart=str(first),
                         end_time=2 * DT, kstep_save=2, kstep_show=2))
    assert [p.name for p in again.iterdir()] == [io.checkpoint_name(args.out_prefix, 2)]


def test_multiblock_restart_rejects_a_single_block_checkpoint(tmp_path):
    args = support.run_args("x2", out_dir=str(tmp_path), end_time=DT, kstep_save=1, kstep_show=1)
    built = support.blocks("x2")
    single = tmp_path / "single.npz"
    field = io.primitive_field(built.blocks[0].cons0, built.blocks[0].grid,
                               step7.reference().case["params"])
    io.save_checkpoint(str(single), {"b0": field},
                       io.checkpoint_meta(FLOW_ARGS, step7.reference().case["params"], DT, 1, DT,
                                          viscous=False, mesh={"format": "cgns", "file": ""}))
    with pytest.raises(SetupError, match="single-block checkpoint"):
        main.run(_restarting(args, restart=str(single)))


@pytest.mark.parametrize("damage", ["not-npz", "no-step", "blocks-list", "blocks-empty"])
def test_multiblock_restart_rejects_damaged_checkpoints(tmp_path, damage):
    """坏文件、缺步号：与单块的报法相同。块清单是合法的 JSON、但不是对象，或者给了清单却没有块
    （以前多块会因此跳过块名、尺寸的核对，sol 第 13 轮）：也是初始化错误。"""
    args = support.run_args("x2", out_dir=str(tmp_path), end_time=DT, kstep_save=1, kstep_show=1)
    built = support.blocks("x2")
    params = step7.reference().case["params"]
    path = tmp_path / "c.npz"
    _multi_checkpoint(path, built, {block.name: block.cons0 for block in built.blocks},
                      params, 1, DT)
    if damage == "not-npz":
        path.write_text("这不是 npz", encoding="utf-8")
    else:
        with np.load(path, allow_pickle=False) as z:
            fields = {name: z[name] for name in z.files
                      if name not in ("_meta", "_blocks")}
            meta = json.loads(z["_meta"].tobytes().decode("utf-8"))
            blocks = json.loads(z["_blocks"].tobytes().decode("utf-8"))
        if damage == "blocks-list":
            blocks = [1, 2, 3]                  # 以前会裸抛 AttributeError（sol 第 1 轮）
        elif damage == "blocks-empty":
            blocks = {}
        else:
            meta = {k: v for k, v in meta.items() if k != "step"}
        io.save_checkpoint(str(path), fields, meta, blocks=blocks)
    with pytest.raises(SetupError, match="cannot restart from the checkpoint"):
        main.run(_restarting(args, restart=str(path)))


# ---- 8. 不覆盖输入、空路径、真的换了网格、zone 的原名 ----

def test_restart_refuses_to_overwrite_its_own_checkpoint(tmp_path):
    """检查点的文件名里步号比它记的步号大（比如改过名），又在输出目录里：续算写到那一步
    会把输入覆盖。启动时就报配置错误，输入文件原样保留。"""
    args = _builtin("sod", tmp_path, "--end-time", "3e-4", "--kstep-save", "1")
    state = init.prepare(args)
    renamed = tmp_path / io.checkpoint_name("sod", 2)
    _save(renamed, state.cons0, args, state, 1, args.dt)     # 文件名是第 2 步，记的步号是 1
    before = renamed.read_bytes()
    with pytest.raises(runtime_config.ConfigError, match="overwritten"):
        main.run(_restarting(args, restart=str(renamed)))
    assert renamed.read_bytes() == before
    assert sorted(p.name for p in tmp_path.glob("*.npz")) == [renamed.name]


# ---- 一块的 CGNS 运行（走多块的装配）续单块的检查点：新旧写法都认（V1.0 计划 Step 3.5） ----

MESH_OF_SOURCE = {"format": "cgns", "file": str(support.SOURCE)}


def _one_block_run():
    """参考网格只有一个 zone：按多块的装配装出来，只有一块（blk-1）。场在内区加一个密度鼓包，
    续出来的内区要和它换算的守恒量逐位相同。"""
    from opencfd_jax.src.cases import physical_params
    args = support.external_flow_args(support.SOURCE)
    topology = multiblock.build_topology(mesh_cgns.read_cgns_zones(support.SOURCE))
    blocks = multiblock.build_blocks(topology, args, None).blocks
    cons = np.asarray(blocks[0].cons0).copy()
    cons[blocks[0].grid.inner()] += 0.05               # grid.inner() 是三根空间轴，五个分量一起
    field = io.primitive_field(cons, blocks[0].grid, physical_params(args))
    return args, blocks, physical_params(args), field


def _one_block_files(tmp_path, args, block, params, field):
    """同一份场的四种单块检查点：新式（清单记名字和尺寸，``_meta`` 只有格式和文件）、入口合并
    以后写的（清单加 ``_meta`` 里的 zone 和尺寸）、更早的（没有清单）、最早的（``cons_0..4``）。"""
    grid, size = block.grid, [block.grid.ni, block.grid.nj, block.grid.nk]
    listing = {"blocks": [{"name": block.name, "size": size}]}
    files = {}
    io.save_checkpoint(str(tmp_path / "new.npz"), {"b0": field},
                       io.checkpoint_meta(args, params, 3 * DT, 3, DT, viscous=False, mesh=MESH_OF_SOURCE),
                       blocks=listing)
    old_meta = io.checkpoint_meta(args, params, 3 * DT, 3, DT, viscous=False,
                                  mesh=dict(MESH_OF_SOURCE, zone=block.name, size=size), ni=grid.ni)
    io.save_checkpoint(str(tmp_path / "listed.npz"), {"b0": field}, old_meta, blocks=listing)
    io.save_checkpoint(str(tmp_path / "bare.npz"), {"b0": field}, old_meta)
    inner = io.conservative_of(field, params)
    io.save_npz(str(tmp_path / "legacy.npz"), {f"cons_{i}": inner[i] for i in range(5)},
                {"t": 3 * DT, "step": 3, "dt": DT, "case": args.case, "N": grid.ni})
    return files, old_meta


def _restore_one_block(args, blocks, params, path):
    return io.restore_run(_restarting(args, restart=str(path)), blocks, params, single=False,
                          mesh=MESH_OF_SOURCE)


@needs_source
@pytest.mark.parametrize("style", ["new", "listed", "bare", "legacy"])
def test_a_one_block_multiblock_run_restarts_from_every_single_block_checkpoint(tmp_path, style):
    """一块的 CGNS 运行走多块的装配，单块检查点的四种写法都能续：恢复出的内区逐位相同，时间和
    步号接上；最早的和更早的那两种记的项不全，照旧提示没核对到。"""
    args, blocks, params, field = _one_block_run()
    _one_block_files(tmp_path, args, blocks[0], params, field)
    start, t, step, messages = _restore_one_block(args, blocks, params, tmp_path / f"{style}.npz")
    assert (t, step) == (3 * DT, 3)
    support.same_bits(np.asarray(start[blocks[0].name])[blocks[0].grid.inner()],
                      io.conservative_of(field, params))
    assert bool(messages) == (style == "legacy"), messages


@needs_source
def test_a_one_block_multiblock_run_rejects_checkpoints_of_other_meshes(tmp_path):
    """两个数组的检查点、清单和 ``_meta`` 对不上、别的名字或尺寸、没有清单但记着别的 zone，都拦住。"""
    args, blocks, params, field = _one_block_run()
    block, grid = blocks[0], blocks[0].grid
    size = [grid.ni, grid.nj, grid.nk]
    _, old_meta = _one_block_files(tmp_path, args, block, params, field)
    new_meta = io.checkpoint_meta(args, params, 3 * DT, 3, DT, viscous=False, mesh=MESH_OF_SOURCE)
    save = lambda name, meta, blocks_list, fields=None: io.save_checkpoint(  # noqa: E731
        str(tmp_path / name), {"b0": field} if fields is None else fields, meta, blocks=blocks_list)

    save("two.npz", new_meta, {"blocks": [{"name": block.name, "size": size},
                                           {"name": "blk-extra", "size": size}]},
         {"b0": field, "b1": field})
    with pytest.raises(SetupError, match="multi-block checkpoint"):
        _restore_one_block(args, blocks, params, tmp_path / "two.npz")
    save("odd.npz", old_meta, {"blocks": [{"name": "blk-other", "size": size}]})
    with pytest.raises(SetupError, match="the block list names the block 'blk-other' but _meta records "
                                         "the zone"):
        _restore_one_block(args, blocks, params, tmp_path / "odd.npz")
    for name, listed_size, arrays, words in (
            ("blk-other", size, {"b0": field}, "block names"),
            (block.name, [grid.ni - 1, grid.nj, grid.nk], {"b0": field[:, :, :, :-1]}, "block sizes")):
        save("other.npz", new_meta, {"blocks": [{"name": name, "size": listed_size}]}, arrays)
        with pytest.raises(runtime_config.ConfigError, match=words):
            _restore_one_block(args, blocks, params, tmp_path / "other.npz")
    save("bare-other.npz", dict(old_meta, mesh=dict(old_meta["mesh"], zone="blk-other")), None)
    with pytest.raises(runtime_config.ConfigError, match="zone name differs"):
        _restore_one_block(args, blocks, params, tmp_path / "bare-other.npz")


@needs_source
def test_a_builtin_checkpoint_is_refused_by_a_cgns_run_even_when_the_zone_is_called_b0(tmp_path):
    """同名的内置/CGNS 错配：zone 恰好也叫 ``b0`` 时清单的名字对得上，靠格式那一项拦住。"""
    from opencfd_jax.src.cases import physical_params
    mesh = tmp_path / "b0.cgns"
    from Grid.make_cgns_fixture import build_multizone
    build_multizone(mesh, [support.block("b0", 8, 7, 7, bcs=support.outer_bcs(
        8, 7, 7, low=("Ilo", "BCOutflow"), high=("Ihi", "BCOutflow")))])
    args = support.external_flow_args(mesh)
    params = physical_params(args)
    blocks = multiblock.build_blocks(multiblock.build_topology(mesh_cgns.read_cgns_zones(mesh)), args, None).blocks
    grid = blocks[0].grid
    meta = io.checkpoint_meta(args, params, DT, 1, DT, viscous=False, ni=grid.ni,
                              mesh={"format": "builtin", "file": "", "zone": "",
                                    "size": [grid.ni, grid.nj, grid.nk]})
    path = tmp_path / "builtin.npz"
    io.save_checkpoint(str(path), {"b0": io.primitive_field(blocks[0].cons0, grid, params)},
                       meta, blocks={"blocks": [{"name": "b0",
                                                 "size": [grid.ni, grid.nj, grid.nk]}]})
    with pytest.raises(runtime_config.ConfigError, match="mesh format differs"):
        io.restore_run(_restarting(args, restart=str(path)), blocks, params, single=False,
                       mesh={"format": "cgns", "file": str(mesh)})


@needs_source
def test_a_cgns_run_rejects_a_checkpoint_that_records_another_format(tmp_path):
    """清单的名字和尺寸都对得上，``_meta`` 里的格式却写着内置网格：一块和两块的 CGNS 运行都不续，
    同一条冲突只报一遍。没记格式的文件照旧能续（sol 第 17、18 轮）。"""
    args, blocks, params, field = _one_block_run()
    block = blocks[0]
    size = [block.grid.ni, block.grid.nj, block.grid.nk]
    listing = {"blocks": [{"name": block.name, "size": size}]}
    for name, mesh in (("builtin.npz", {"format": "builtin", "file": "", "size": size}),
                       ("no-format.npz", {"file": "elsewhere.cgns", "size": size})):
        path = tmp_path / name
        io.save_checkpoint(str(path), {"b0": field},
                           io.checkpoint_meta(args, params, 3 * DT, 3, DT, viscous=False,
                                              mesh=mesh), blocks=listing)
        if name == "builtin.npz":
            with pytest.raises(runtime_config.ConfigError, match="mesh format differs") as info:
                _restore_one_block(args, blocks, params, path)
            assert str(info.value).count("mesh format differs") == 1
        else:
            _restore_one_block(args, blocks, params, path)      # 没记格式：照旧能续
    # 两块的运行：按清单核对过名字和尺寸以后，格式不对照样拒
    built, params = support.blocks("x2"), step7.reference().case["params"]
    listing = {"blocks": [{"name": b.name, "size": [b.grid.ni, b.grid.nj, b.grid.nk]}
                          for b in built.blocks]}
    two = tmp_path / "two.npz"
    _crafted(two, listing, params)
    fields, meta = _fields_of(two)
    meta["mesh"] = {"format": "builtin", "file": ""}
    io.save_checkpoint(str(two), {key: value for key, value in fields.items() if key != "_blocks"},
                       meta, blocks=listing)
    args = support.run_args("x2", out_dir=str(tmp_path), end_time=DT, kstep_save=1, kstep_show=1)
    with pytest.raises(runtime_config.ConfigError, match="mesh format differs"):
        main.run(_restarting(args, restart=str(two)))


def test_a_builtin_run_rejects_a_new_style_cgns_checkpoint(tmp_path):
    """反过来：内置网格的运行拿到新式的一块 CGNS 检查点（身份只在清单里），``_meta`` 的格式对不上，
    报配置错误。"""
    state = init.prepare(_builtin("sod", tmp_path))
    blocks, grid, params = multiblock.build_single(state).blocks, state.desc.grid, state.case["params"]
    args = _builtin("sod", tmp_path, "--restart", str(tmp_path / "cgns.npz"))
    io.save_checkpoint(args.restart, {"b0": io.primitive_field(state.cons0, grid, params)},
                       io.checkpoint_meta(args, params, DT, 1, DT, viscous=False,
                                          mesh={"format": "cgns", "file": "elsewhere.cgns"}),
                       blocks={"blocks": [{"name": "b0", "size": [grid.ni, grid.nj, grid.nk]}]})
    with pytest.raises(runtime_config.ConfigError, match="mesh format differs"):
        io.restore_run(args, blocks, params, single=True, mesh=io.mesh_meta(grid))


def test_multiblock_restart_refuses_to_overwrite_its_own_checkpoint(tmp_path):
    args = support.run_args("x2", out_dir=str(tmp_path), end_time=3 * DT, kstep_save=1, kstep_show=1)
    built = support.blocks("x2")
    renamed = tmp_path / io.checkpoint_name("x2", 2)
    _multi_checkpoint(renamed, built, {block.name: block.cons0 for block in built.blocks},
                      step7.reference().case["params"], 1, DT)
    before = renamed.read_bytes()
    with pytest.raises(runtime_config.ConfigError, match="overwritten"):
        main.run(_restarting(args, restart=str(renamed)))
    assert renamed.read_bytes() == before


def test_an_empty_restart_path_means_no_restart(tmp_path, capsys):
    """`--restart ""` 等于没给，从头算（jisen 的决定）；单块、多块都是。"""
    out = tmp_path / "out"
    done = subprocess.run(
        [sys.executable, "-m", "opencfd_jax.src.main", "--case", "sod", "--dt", "1e-4",
         "--ni", "16", "--nj", "8", "--nk", "4", "--restart", "", "--end-time", "1e-4",
         "--kstep-save", "1", "--out-dir", str(out)], cwd=PROJECT, capture_output=True,
        text=True)
    assert done.returncode == 0, done.stderr
    assert [p.name for p in out.iterdir()] == [io.checkpoint_name("sod", 1)]
    assert not [line for line in done.stdout.splitlines() if line.startswith("restart")]
    multi = tmp_path / "multi"
    multi.mkdir()
    main.run(support.run_args("x2", out_dir=str(multi), restart="",
                              end_time=DT, kstep_save=1, kstep_show=1))
    assert [p.name for p in multi.iterdir()] == [io.checkpoint_name("x2", 1)]
    assert not [line for line in capsys.readouterr().out.splitlines()
                if line.startswith("restart")]


def test_a_checkpoint_of_another_grid_size_is_a_config_error(tmp_path):
    """正式入口写出的 16×8×4 的检查点，拿到 20×8×4 上续算：先核对网格，报配置错误。"""
    main.run(_builtin("sod", tmp_path, "--end-time", "1e-4"))
    [checkpoint] = tmp_path.glob("*.npz")
    out = tmp_path / "out"
    out.mkdir()
    wider = _builtin("sod", out, "--ni", "20", "--end-time", "2e-4")
    with pytest.raises(runtime_config.ConfigError, match="size"):
        main.run(_restarting(wider, restart=str(checkpoint)))
    assert not list(out.iterdir())


@needs_source
def test_the_block_list_records_the_actual_zone_name(tmp_path):
    """--cgns-zone 前后带空白时选中的还是同一个 zone，块清单里记它的原名（V1.0 计划 Step 3.5 起
    ``_meta.mesh`` 只有格式和文件）；不给 --cgns-zone、自己选区的运行能从它续算。"""
    args = _restarting(step7.viscous_args(step7.SOURCE), cgns_zone="  blk-1  ",
                       out_dir=str(tmp_path), end_time=DT, kstep_save=1, kstep_show=1)
    main.run(args)
    [checkpoint] = tmp_path.glob("*.npz")
    meta, listed, _ = io.load_checkpoint(str(checkpoint))
    assert set(meta["mesh"]) == {"format", "file"} and listed["blocks"][0]["name"] == "blk-1"
    main.run(_restarting(args, cgns_zone=None, restart=str(checkpoint), end_time=2 * DT,
                         kstep_save=2, kstep_show=2))


@needs_source
def test_starting_and_saving_do_not_open_the_mesh_again(tmp_path, monkeypatch):
    """zone 的原名是读网格时记下的：选完网格以后文件读不了，续算、存盘照常，块清单里还是原名
    （sol 第 13 轮：以前启动时为了取这个名字又打开一次文件，零步运行也碰网格）。"""
    args = _restarting(step7.viscous_args(step7.SOURCE), out_dir=str(tmp_path),
                       end_time=DT, kstep_save=1, kstep_show=1)
    main.run(args)
    [first] = tmp_path.glob("*.npz")

    def gone(*args, **kwargs):
        raise mesh_cgns.CgnsError("(模拟) 网格文件在选完以后读不了了")

    restarted = _restarting(args, restart=str(first), end_time=2 * DT, kstep_save=2, kstep_show=2)
    case = runner.prepare(restarted, runner.select_mesh(restarted))
    monkeypatch.setattr(mesh_cgns, "read_cgns_zones", gone)
    monkeypatch.setattr(mesh_cgns, "zone_metadata", gone)
    runner.run(case)
    _, listed, _ = io.load_checkpoint(str(tmp_path / io.checkpoint_name(args.out_prefix, 2)))
    assert listed["blocks"][0]["name"] == "blk-1"


@needs_source
def test_restart_rejects_a_checkpoint_whose_block_list_and_meta_disagree(tmp_path):
    """一块的 CGNS 运行拿到入口合并以后写的单块检查点（清单记块名，``_meta`` 记 zone 名），两处对不上：
    文件改坏了，不续（sol 第 13 轮）。现在写的检查点 ``_meta`` 里没有 zone，无从对起。"""
    args = _restarting(step7.viscous_args(step7.SOURCE), out_dir=str(tmp_path),
                       end_time=2 * DT, kstep_save=2, kstep_show=2)
    bad = tmp_path / "bad.npz"
    _old_single_checkpoint(bad, "blk-1", name="another-zone")
    with pytest.raises(SetupError, match="block list names the block"):
        main.run(_restarting(args, restart=str(bad)))


def test_restart_rejects_a_builtin_checkpoint_whose_block_list_name_is_not_b0(tmp_path):
    """内置网格的检查点，清单里的块名不是 b0（``_meta`` 里 zone 是空串）：也是改坏的，不续（sol 第 14 轮）。"""
    args = _builtin("sod", tmp_path, "--end-time", "2e-4")
    state = init.prepare(args)
    _save(tmp_path / "c.npz", state.cons0, args, state, 1, args.dt)
    meta, _, fields = io.load_checkpoint(str(tmp_path / "c.npz"))
    assert meta["mesh"]["zone"] == ""
    size = [state.desc.grid.ni, state.desc.grid.nj, state.desc.grid.nk]
    for name in ("b0", "foreign zone"):
        listed = tmp_path / "listed.npz"
        io.save_checkpoint(str(listed), {"b0": fields[0]}, meta,
                           blocks={"blocks": [{"name": name, "size": size}]})
        restarted = _restarting(args, restart=str(listed))
        if name == "b0":
            runner.start(runner.prepare(restarted, runner.select_mesh(restarted)))
        else:
            with pytest.raises(SetupError, match="block list names the block"):
                runner.start(runner.prepare(restarted, runner.select_mesh(restarted)))


# ---- 8. 续算的两处不一致（补尾巴 A4）----
#
# JSON 的 ``time.restart`` 写空字符串，等于没给，和命令行的 ``--restart ""`` 一致。
# 读 JSON 时只解析它的相对路径、不核对存在：命令行给了 ``--restart`` 时 JSON 的这一个不生效，
# 合并以后只核对最终生效的那一个。其余路径字段（``mesh.file``）照旧在读 JSON 时就核对。

SMALL = ("--ni", "16", "--nj", "8", "--nk", "4", "--end-time", "1e-4", "--kstep-save", "1")


def _case_json(tmp_path, restart):
    """只带续算路径的配置；``restart`` 按原样写进 JSON（None 表示不写这一项）。"""
    path = tmp_path / f"case-{len(list(tmp_path.iterdir()))}.json"
    time = {"dt": 1e-4} if restart is None else {"dt": 1e-4, "restart": restart}
    path.write_text(json.dumps({"case": {"name": "sod"}, "time": time}), encoding="utf-8")
    return path


def _resolved(path, *argv):
    """按 main.main 的顺序解析：默认值、显式命令行、JSON。"""
    parser = main.build_parser(explicit_only=True)
    _, explicit = main.resolve_cli(vars(parser.parse_args(argv)))
    return runtime_config.resolve_args(explicit, runtime_config.load_config(str(path)),
                                       main.build_parser().parse_args([]))


def test_empty_restart_in_json_is_merged_as_not_given(tmp_path):
    """JSON 的空字符串合并成没给；命令行给了空字符串时压掉 JSON 里的路径。"""
    assert _resolved(_case_json(tmp_path, "")).restart is None
    args = _resolved(_case_json(tmp_path, "c.npz"), "--restart", "")
    assert args.restart == ""
    args = _resolved(_case_json(tmp_path, "c.npz"), "--restart", "d.npz")
    assert args.restart == "d.npz"                       # 命令行的为准


def test_empty_restart_in_json_runs_from_the_start(tmp_path, capsys):
    """Covers AE3。JSON 里给了空字符串，或者 JSON 里有路径而命令行给了空字符串：都从头算，
    启动信息里没有 ``restart:`` 那一行。"""
    out = tmp_path / "out"
    runs = (
        ["--config", str(_case_json(tmp_path, "")), "--dt", "1e-4", *SMALL,
         "--out-dir", str(out)],
        ["--config", str(_case_json(tmp_path, "c.npz")), "--restart", "", *SMALL,
         "--out-dir", str(out)],
    )
    for argv in runs:
        main.main(argv)
        lines = capsys.readouterr().out.splitlines()
        assert not [line for line in lines if line.startswith("restart")]
    assert [p.name for p in out.iterdir()] == [io.checkpoint_name("sod", 1)]


def test_stale_restart_in_json_does_not_block_a_command_line_restart(tmp_path, capsys):
    """Covers AE4。JSON 里的路径已经失效，命令行给了存在的检查点：读 JSON 时不报错，
    按命令行的续算。"""
    first = tmp_path / "first"
    first.mkdir()
    main.run(_builtin("sod", first, "--end-time", "1e-4"))
    [good] = first.glob("*.npz")
    path = _case_json(tmp_path, "moved-away.npz")
    out = tmp_path / "out"
    main.main(["--config", str(path), "--restart", str(good), "--ni", "16", "--nj", "8",
               "--nk", "4", "--end-time", "2e-4", "--kstep-save", "1", "--out-dir", str(out)])
    lines = capsys.readouterr().out.splitlines()
    assert any(line.startswith(f"restart: file={good} step=1 ") for line in lines)
    assert [p.name for p in out.iterdir()] == [io.checkpoint_name("sod", 2)]


def test_missing_restart_file_names_which_side_gave_it(tmp_path, capsys):
    """最终生效的那个不存在：配置错误，原因里写它是命令行给的还是 JSON 给的。"""
    out = tmp_path / "out"
    for how, origin in (("cli", "CLI"), ("json", "JSON")):
        missing = tmp_path / f"missing-{how}.npz"
        with pytest.raises(SystemExit) as info:
            if how == "cli":
                main.main(["--restart", str(missing), "--dt", "1e-4", *SMALL,
                           "--out-dir", str(out)])
            else:
                main.main(["--config", str(_case_json(tmp_path, missing.name)), *SMALL,
                           "--out-dir", str(out)])
        assert info.value.code == 2
        lines = capsys.readouterr().err.splitlines()
        assert lines == ["config error: restart (CLI --restart, JSON time.restart): "
                         f"file from {origin} does not exist or is unreadable: {missing}"]
        assert not out.exists() or not list(out.iterdir())


def test_restart_path_that_is_a_directory_is_a_config_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as info:
        main.main(["--restart", str(tmp_path), "--dt", "1e-4", *SMALL,
                   "--out-dir", str(tmp_path / "out")])
    assert info.value.code == 2
    assert capsys.readouterr().err.splitlines() == [
        "config error: restart (CLI --restart, JSON time.restart): "
        f"file from CLI is not a regular file: {tmp_path}"]


def test_a_stale_mesh_file_in_json_is_reported_when_the_json_is_read(tmp_path):
    """``mesh.file`` 的行为不变：JSON 里失效的路径在读 JSON 时就报错，不看命令行。"""
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"case": {"name": "external_flow"},
                                "mesh": {"format": "cgns", "file": "nope.cgns"}}),
                    encoding="utf-8")
    with pytest.raises(runtime_config.ConfigError, match="file pointed to by mesh.file does not exist"):
        runtime_config.load_config(str(path))
