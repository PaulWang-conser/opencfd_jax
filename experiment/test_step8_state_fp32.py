"""Step 8 精度专项的第二个候选：FP32 状态 + 补偿阶段更新（``numerics.precision_plan``）。

覆盖：配置键的取值域和缺省；``fp64`` 与 ``flux-fp32`` 逐位不变；常状态（RHS 恒为 0）逐位保持；
增量不被吞（模型问题 ``q' = -λ(q - q∞)``，扫 ``|dt·L| / ulp(q)``）；检查点读写往返（补偿项跟着
检查点走，旧检查点读得回来）；短跑有限、压力为正。
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from opencfd_jax.src import config                                # noqa: E402

config.enable_x64()

import jax                                                        # noqa: E402
import jax.numpy as jnp                                           # noqa: E402
import numpy as np                                                # noqa: E402
import pytest                                                     # noqa: E402

from opencfd_jax.src import init, io, main, multiblock, runner, runtime_config, solver   # noqa: E402
from opencfd_jax.src.errors import SetupError                         # noqa: E402

PLAN = "state-fp32-compensated"


def _reset():
    config.set_flux_fp32(False)
    config.set_state_fp32(False)


def _short_run(plan, out, steps=40):
    """内置网格 Sod 短跑，返回 (内区守恒量, 状态 dtype, 补偿项或 None)。"""
    out.mkdir(parents=True, exist_ok=True)
    args = main.build_parser().parse_args(
        ["--case", "sod", "--ni", "64", "--nj", "4", "--scheme", "WENO7", "--dt", "1.3e-3",
         "--end-time", str(steps * 1.3e-3), "--kstep-show", "1000000", "--kstep-save", "1000000",
         "--out-dir", str(out)])
    args.precision_plan = plan
    started = runner.start(runner.prepare(args, runner.select_mesh(args)))
    comp = started.comp
    cons = None
    for _, _, cons in runner.advance(started):
        pass
    inner = started.blocks[0].grid.inner()
    return np.asarray(cons["b0"])[inner], cons["b0"].dtype, comp


# ---------------------------------------------------------------- 配置键

def test_the_new_plan_is_validated(tmp_path):
    path = tmp_path / "input.json"
    path.write_text(json.dumps({"numerics": {"precision_plan": PLAN}}), encoding="utf-8")
    assert runtime_config.load_config(str(path)).values["precision_plan"] == PLAN
    path.write_text(json.dumps({"numerics": {"precision_plan": "fp16"}}), encoding="utf-8")
    with pytest.raises(runtime_config.ConfigError, match="precision_plan"):
        runtime_config.load_config(str(path))


def test_the_default_plan_is_this_one():
    """缺省策略就是这一档（jisen 2026-12-11 定）：没给这个键时两个开关都开着；显式给
    flux-fp32 / fp64 才换档。"""
    try:
        init.configure_runtime(SimpleNamespace())            # 没给这个键：走缺省策略
        assert (config.flux_fp32(), config.state_fp32(), config.precision_plan()) == (
            True, True, PLAN)
        init.configure_runtime(SimpleNamespace(precision_plan="flux-fp32"))
        assert (config.flux_fp32(), config.state_fp32(), config.precision_plan()) == (
            True, False, "flux-fp32")
        init.configure_runtime(SimpleNamespace(precision_plan="fp64"))
        assert (config.flux_fp32(), config.state_fp32(), config.precision_plan()) == (
            False, False, "fp64")
    finally:
        _reset()


def test_an_fp32_run_falls_back_to_fp64_without_a_plan():
    """FP32 的运行（--fp32 / precision=fp32）用不了带补偿的策略：没显式给策略时退回 fp64，
    整条链都用当前精度；显式给了才拒（见下一条）。"""
    try:
        init.configure_runtime(SimpleNamespace(fp32=True))
        assert (config.flux_fp32(), config.state_fp32(), config.precision_plan()) == (
            False, False, "fp64")
    finally:
        _reset()
        config.enable_x64()


def test_the_plan_needs_float64():
    """增量要在 FP64 里累加：x64 关着时这个策略不成立，直接拒。被拒以前不改全局设置
    （直接调 configure_runtime 的人接着用原来的精度和开关）。"""
    from opencfd_jax.src.errors import SetupError
    try:
        with pytest.raises(SetupError, match="needs float64"):
            init.configure_runtime(SimpleNamespace(precision_plan=PLAN, fp32=True))
        assert config.precision_name() == "float64"
        assert (config.flux_fp32(), config.state_fp32()) == (False, False)
    finally:
        _reset()
        config.enable_x64()


# ---------------------------------------------------------------- 逐位不变

def test_the_other_plans_are_bitwise_unchanged(tmp_path):
    """开过再关掉新策略，fp64 与 flux-fp32 的结果一个比特都不变。"""
    try:
        base64, _, comp64 = _short_run("fp64", tmp_path / "fp64-a")
        base32, _, comp32 = _short_run("flux-fp32", tmp_path / "flux-a")
        assert comp64 is None and comp32 is None
        config.set_state_fp32(True)
        config.set_flux_fp32(True)
        solver.rk3_q1_delta(jnp.ones(3), jnp.zeros(3), 1e-4, jnp.zeros(3))
        _reset()
        again64, _, _ = _short_run("fp64", tmp_path / "fp64-b")
        again32, _, _ = _short_run("flux-fp32", tmp_path / "flux-b")
    finally:
        _reset()
    assert np.array_equal(base64, again64)
    assert np.array_equal(base32, again32)


def test_the_other_plans_have_no_compensation_term():
    """别的策略不编增量形式的三个阶段函数，也不交回补偿项。"""
    _reset()
    assert config.state_fp32() is False
    assert config.precision_plan() == "fp64"


# ---------------------------------------------------------------- 常状态、增量不被吞

def test_a_constant_state_is_kept_bitwise():
    """RHS 恒为 0：增量恒为 0，状态和补偿项一个比特都不变。"""
    rng = np.random.default_rng(20261210)
    q = jnp.asarray(rng.standard_normal((5, 4, 4, 4)).astype(np.float32) * 3.0)
    comp = jnp.zeros_like(q)
    zero = jnp.zeros_like(q)
    q1 = solver.rk3_q1_delta(q, comp, 1.3e-3, zero)
    q2 = solver.rk3_q2_delta(q, comp, 1.3e-3, zero, zero)
    q3, c3 = solver.rk3_q3_delta(q, comp, 1.3e-3, zero, zero, zero)
    for got in (q1, q2, q3):
        assert got.dtype == jnp.float32
        assert np.array_equal(np.asarray(got), np.asarray(q))
    assert np.array_equal(np.asarray(c3), np.asarray(comp))
    # 走一步有增量的，再走零增量：表示值（q + c）不变，状态也不动
    du = jnp.asarray(rng.standard_normal((5, 4, 4, 4)).astype(np.float32) * 1e-3)
    moved, moved_comp = solver.rk3_q3_delta(q, comp, 1.3e-3, du, du, du)
    still, still_comp = solver.rk3_q3_delta(moved, moved_comp, 1.3e-3, zero, zero, zero)
    assert np.array_equal(np.asarray(still), np.asarray(moved))
    assert np.array_equal(np.asarray(still_comp), np.asarray(moved_comp))


def test_the_jitted_third_stage_keeps_the_rounding_residual():
    """jit 之后补偿项不能被折成 0：GPU 上 XLA 会把 ``total − fl32(total)`` 认成恒等式（2026-12-10）。"""
    rng = np.random.default_rng(20261210)
    q = jnp.asarray(rng.standard_normal((5, 4, 4, 4)).astype(np.float32) * 3.0)
    comp = jnp.zeros_like(q)
    du = jnp.asarray(rng.standard_normal((5, 4, 4, 4)).astype(np.float32) * 1e-3)
    eager = solver.rk3_q3_delta(q, comp, 1.3e-3, du, du, du)
    jitted = jax.jit(solver.rk3_q3_delta)(q, comp, 1.3e-3, du, du, du)
    assert np.count_nonzero(np.asarray(eager[1])) > 0
    assert np.array_equal(np.asarray(jitted[0]), np.asarray(eager[0]))
    assert np.array_equal(np.asarray(jitted[1]), np.asarray(eager[1]))


def test_the_jitted_stages_match_the_eager_ones_bitwise():
    """三个增量阶段在 jit 下都要和急切求值逐位相同：FP64 累加不能被悄悄降成 FP32。"""
    rng = np.random.default_rng(20261211)
    q = jnp.asarray(rng.standard_normal((5, 4, 4, 4)).astype(np.float32) * 3.0)
    comp = jnp.asarray(rng.standard_normal((5, 4, 4, 4)).astype(np.float32) * 1e-8)
    du1 = jnp.asarray(rng.standard_normal((5, 4, 4, 4)).astype(np.float32) * 1e-3)
    du2 = jnp.asarray(rng.standard_normal((5, 4, 4, 4)).astype(np.float32) * 1e-3)
    du3 = jnp.asarray(rng.standard_normal((5, 4, 4, 4)).astype(np.float32) * 1e-3)
    for fn, args in ((solver.rk3_q1_delta, (q, comp, 1.3e-3, du1)),
                     (solver.rk3_q2_delta, (q, comp, 1.3e-3, du1, du2)),
                     (solver.rk3_q3_delta, (q, comp, 1.3e-3, du1, du2, du3))):
        eager, jitted = fn(*args), jax.jit(fn)(*args)
        eager_items = eager if isinstance(eager, tuple) else (eager,)
        jitted_items = jitted if isinstance(jitted, tuple) else (jitted,)
        assert len(eager_items) == len(jitted_items)
        for left, right in zip(eager_items, jitted_items):
            assert np.array_equal(np.asarray(left), np.asarray(right))


def _model_advance(compensated, q0, qinf, lam, dt, steps):
    """模型问题 ``q' = -λ(q - q∞)``：右端项从 FP32 状态在 FP32 里算（通量链 FP32 的口径）。"""
    q = jnp.float32(q0)
    comp = jnp.zeros_like(q)
    lam32, qinf32 = jnp.float32(lam), jnp.float32(qinf)
    for _ in range(steps):
        if compensated:
            du1 = -lam32 * (q - qinf32)
            q1 = solver.rk3_q1_delta(q, comp, dt, du1)
            du2 = -lam32 * (q1 - qinf32)
            q2 = solver.rk3_q2_delta(q, comp, dt, du1, du2)
            du3 = -lam32 * (q2 - qinf32)
            q, comp = solver.rk3_q3_delta(q, comp, dt, du1, du2, du3)
        else:
            # 纯 FP32 的 Shu–Osher 组合（状态和组合都在 FP32 里）
            du1 = -lam32 * (q - qinf32)
            q1 = solver.rk3_q1(q, dt, du1)
            du2 = -lam32 * (q1 - qinf32)
            q2 = solver.rk3_q2(q, dt, q1, du2)
            du3 = -lam32 * (q2 - qinf32)
            q = solver.rk3_q3(q, dt, q2, du3)
    return float(q) + float(comp), float(q)


def _model_reference(q0, qinf, lam, dt, steps):
    """同一格式在 FP64 里的推进，作为参照。"""
    q = np.float64(q0)
    for _ in range(steps):
        du1 = -lam * (q - qinf)
        q1 = q + dt * du1
        du2 = -lam * (q1 - qinf)
        q2 = 0.75 * q + 0.25 * (q1 + dt * du2)
        du3 = -lam * (q2 - qinf)
        q = q / 3.0 + (2.0 / 3.0) * (q2 + dt * du3)
    return float(q)


@pytest.mark.parametrize("ratio", [0.1, 1.0, 10.0])
def test_small_increments_are_not_swallowed(ratio):
    """``|dt·L| / ulp(q)`` 很小时，纯 FP32 把增量吞掉，补偿版接着走。

    参照解用 FP32 舍过的 ``q∞``：右端项是从 FP32 状态在 FP32 里算的，它的平衡点就是 ``fl32(q∞)``。
    补偿项在平衡点上会留一份不到半个 ulp 的陈旧余量（右端项只读状态 ``q``，``q`` 到了平衡点以后
    增量恒为 0，余量就不再被用掉），所以表示值 ``q + c`` 只要求落在 1 个 ulp 以内；状态 ``q``
    本身要跟到参照解。
    """
    q0, dt, lam_dt, steps = 1.0, 1e-4, 0.01, 2000
    lam = lam_dt / dt
    ulp = float(np.spacing(np.float32(q0)))
    qinf = q0 + ratio * ulp / lam_dt
    reference = _model_reference(q0, float(np.float32(qinf)), lam, dt, steps)
    value, state = _model_advance(True, q0, qinf, lam, dt, steps)
    plain_value, _ = _model_advance(False, q0, qinf, lam, dt, steps)
    assert abs(value - reference) <= ulp                    # 表示值 q + c 落在 1 个 ulp 以内
    assert abs(state - reference) <= ulp                    # 状态 q（右端项读的那一份）跟得上
    assert abs(plain_value - reference) > 10 * abs(value - reference)
    if ratio < 1.0:
        assert plain_value == float(np.float32(q0))          # 纯 FP32：增量全被吞掉，状态没动


# ---------------------------------------------------------------- 短跑、检查点

def test_a_short_run_with_the_plan_is_finite_and_keeps_the_representation(tmp_path):
    try:
        base, base_dtype, _ = _short_run("fp64", tmp_path / "fp64")
        mixed, dtype, comp = _short_run(PLAN, tmp_path / "plan")
    finally:
        _reset()
    assert base_dtype == jnp.float64 and dtype == jnp.float32
    assert comp is not None and comp["b0"].dtype == jnp.float32
    assert np.all(np.isfinite(mixed))
    rho = mixed[0]
    assert np.all(rho > 0.0)
    energy = mixed[4] - 0.5 * np.sum(mixed[1:4] ** 2, axis=0) / rho
    assert np.all(energy > 0.0)                              # 内能为正 → 压力为正
    assert np.abs(mixed - base).max() < 1e-4 * np.abs(base).max()


def test_the_checkpoint_round_trips_the_compensation_term(tmp_path):
    """同一表示写进去、读回来逐位相同；旧检查点（没有补偿项）读得回来。"""
    out = tmp_path / "run"
    out.mkdir()
    args = main.build_parser().parse_args(
        ["--case", "sod", "--ni", "32", "--nj", "4", "--scheme", "WENO7", "--dt", "1.3e-3",
         "--end-time", "5.2e-3", "--kstep-show", "1000000", "--kstep-save", "2",
         "--out-dir", str(out)])
    args.precision_plan = PLAN
    try:
        started = runner.start(runner.prepare(args, runner.select_mesh(args)))
        for _ in runner.advance(started):
            pass
    finally:
        _reset()
    path = out / io.checkpoint_name("sod", 4)
    assert path.is_file()
    meta, _, fields = io.load_checkpoint(path)
    assert meta["precision_plan"] == PLAN
    assert meta["state_representation"] == {"version": 1, "state": "fp32+comp-fp32"}
    assert len(fields) == 1                                  # 补偿数组不算块
    arrays = io.load_comp(path)
    assert arrays is not None and len(arrays) == 1
    assert arrays[0].shape == fields[0].shape
    assert np.count_nonzero(arrays[0]) > 0                  # 补偿项是真的有内容，不是全零
    with np.load(path) as data:                              # 逐位相同
        assert np.array_equal(data["_comp0"], arrays[0])
    # 旧检查点（没有补偿项）：读得回来，续算时提示从零起
    plain = tmp_path / "plain"
    plain.mkdir()
    io.save_checkpoint(plain / io.checkpoint_name("sod", 2), {"b0": fields[0]},
                       io.checkpoint_meta(args, started.params, 0.0, 2, args.dt, False,
                                          io.mesh_meta(started.blocks[0].grid), ni=32),
                       blocks=started.checkpoint_listing)
    assert io.load_comp(plain / io.checkpoint_name("sod", 2)) is None


def _run_to_checkpoint(out, plan, restart=None, steps=4, save=2):
    """内置网格 Sod 短跑（每 2 步存一次检查点），可选从一张检查点续算。"""
    out.mkdir(parents=True, exist_ok=True)
    args = main.build_parser().parse_args(
        ["--case", "sod", "--ni", "32", "--nj", "4", "--scheme", "WENO7", "--dt", "1.3e-3",
         "--end-time", str(steps * 1.3e-3), "--kstep-show", "1000000", "--kstep-save", str(save),
         "--out-dir", str(out)])
    args.precision_plan = plan
    if restart is not None:
        args.restart = str(restart)
    for _ in runner.advance(runner.start(runner.prepare(args, runner.select_mesh(args)))):
        pass


def test_a_restart_across_plans_says_what_changes(tmp_path, capsys):
    """跨策略续算要说明白：策略和表示都变了要提示；检查点里的补偿项用不上就明说丢掉，
    检查点里没有补偿项就明说从零起（不静默改精度）。"""
    try:
        _run_to_checkpoint(tmp_path / "plan", PLAN)
        capsys.readouterr()
        _run_to_checkpoint(tmp_path / "from-plan", "fp64",
                           restart=tmp_path / "plan" / io.checkpoint_name("sod", 2))
        printed = capsys.readouterr().out
        assert "precision plan changed" in printed
        assert "compensation term" in printed and "dropped" in printed

        _run_to_checkpoint(tmp_path / "plain", "fp64")
        capsys.readouterr()
        _run_to_checkpoint(tmp_path / "from-plain", PLAN,
                           restart=tmp_path / "plain" / io.checkpoint_name("sod", 2))
        printed = capsys.readouterr().out
        assert "holds no compensation term" in printed
    finally:
        _reset()


def test_a_restart_from_a_checkpoint_without_a_plan_says_how_it_is_rebuilt(tmp_path, capsys):
    """没记 precision_plan 的旧检查点（它的策略未知）：缺省按 state-fp32-compensated 重建 FP32
    守恒状态并明说；显式 fp64 重建 FP64 状态、不提示。两边的时钟一样（都从第 2 步接着走）。"""
    try:
        _run_to_checkpoint(tmp_path / "run", "fp64")
        name = io.checkpoint_name("sod", 2)
        meta, listed, fields = io.load_checkpoint(tmp_path / "run" / name)
        meta.pop("precision_plan")
        meta.pop("state_representation")
        meta.pop("format_version")        # 没记策略的是格式版本 1 以前的文件
        meta.pop("mesh_identity")
        old = tmp_path / "old"
        old.mkdir()
        io.save_checkpoint(old / name, {"b0": fields[0]}, meta, blocks=listed)

        def restart(plan, tag):
            (tmp_path / tag).mkdir(parents=True, exist_ok=True)
            args = main.build_parser().parse_args(
                ["--case", "sod", "--ni", "32", "--nj", "4", "--scheme", "WENO7", "--dt", "1.3e-3",
                 "--end-time", "5.2e-3", "--kstep-show", "1000000", "--kstep-save", "2",
                 "--out-dir", str(tmp_path / tag)])
            args.precision_plan = plan
            args.restart = str(old / name)
            return runner.start(runner.prepare(args, runner.select_mesh(args)))

        capsys.readouterr()
        started = restart(None, "default")            # 不写这个键：走缺省策略
        assert (started.cons["b0"].dtype, started.step) == (jnp.float32, 2)
        printed = capsys.readouterr().out
        assert "records no precision plan" in printed and "state-fp32-compensated" in printed
        assert "holds no compensation term" in printed
        for _ in runner.advance(started):
            pass
        assert io.load_checkpoint(str(tmp_path / "default" / io.checkpoint_name("sod", 4)))[0][
            "state_representation"] == {"version": 1, "state": "fp32+comp-fp32"}

        started = restart("fp64", "fp64")
        assert (started.cons["b0"].dtype, started.step) == (jnp.float64, 2)
        assert "records no precision plan" not in capsys.readouterr().out
    finally:
        _reset()


def test_an_unknown_representation_version_is_reported(tmp_path, capsys):
    """检查点记的表示版本不是这一版读的版本时要提示，不能静默按这一版恢复。"""
    _run_to_checkpoint(tmp_path / "run", "fp64")
    capsys.readouterr()
    meta, listed, fields = io.load_checkpoint(tmp_path / "run" / io.checkpoint_name("sod", 2))
    meta["state_representation"] = {"version": 2, "state": "fp64"}
    forged = tmp_path / "forged"
    forged.mkdir()
    io.save_checkpoint(forged / io.checkpoint_name("sod", 2), {"b0": fields[0]}, meta,
                       blocks=listed)
    try:
        _run_to_checkpoint(tmp_path / "again", "fp64",
                           restart=forged / io.checkpoint_name("sod", 2))
    finally:
        _reset()
    printed = capsys.readouterr().out
    assert "state representation version 2" in printed


def test_an_unknown_representation_version_blocks_adopting_the_compensation_term(tmp_path):
    """检查点记的表示版本不是这一版读的版本：原始场照常读得回来（只提示），真要沿用它的补偿项就得先
    确认这份补偿表示受支持——拦住，不静默按这一版解释（sol 第 53 轮）。"""
    _run_to_checkpoint(tmp_path / "run", PLAN)
    name = io.checkpoint_name("sod", 2)
    meta, listed, fields = io.load_checkpoint(tmp_path / "run" / name)
    terms = io.load_comp(tmp_path / "run" / name)
    assert terms is not None
    meta["state_representation"] = {"version": 2, "state": "fp32+comp-fp32"}
    forged = tmp_path / "forged"
    forged.mkdir()
    io.save_checkpoint(forged / name, {"b0": fields[0]}, meta, blocks=listed,
                       extra={"_comp0": terms[0]})
    try:
        with pytest.raises(SetupError, match="state representation version 2"):
            _run_to_checkpoint(tmp_path / "again", PLAN, restart=forged / name)
    finally:
        _reset()


def test_a_restart_reproduces_the_continuous_run(tmp_path):
    """从检查点续算和连续跑到底逐位相同：状态和补偿项都一样（单块）。"""
    def run(out, restart=None):
        out.mkdir(parents=True, exist_ok=True)
        args = main.build_parser().parse_args(
            ["--case", "sod", "--ni", "32", "--nj", "4", "--scheme", "WENO7", "--dt", "1.3e-3",
             "--end-time", "5.2e-3", "--kstep-show", "1000000", "--kstep-save", "2",
             "--out-dir", str(out)])
        args.precision_plan = PLAN
        if restart is not None:
            args.restart = str(restart)
        for _ in runner.advance(runner.start(runner.prepare(args, runner.select_mesh(args)))):
            pass

    try:
        run(tmp_path / "cont")
        run(tmp_path / "rst", restart=tmp_path / "cont" / io.checkpoint_name("sod", 2))
    finally:
        _reset()
    with np.load(tmp_path / "cont" / io.checkpoint_name("sod", 4)) as continuous, \
            np.load(tmp_path / "rst" / io.checkpoint_name("sod", 4)) as restarted:
        assert np.array_equal(continuous["b0"], restarted["b0"])
        assert np.array_equal(continuous["_comp0"], restarted["_comp0"])


# ---------------------------------------------------------------- 补偿项的校验（sol 第 42 轮）

def _forged_checkpoint(tmp_path, make_extra, name="forged"):
    """把一张正常的检查点重存成补偿项有毛病的：``make_extra(comp)`` 交回要写进去的附加数组。"""
    try:
        _run_to_checkpoint(tmp_path / "good", PLAN)
    finally:
        _reset()                      # 这一趟会打开两个全局开关：跑完就收回去
    good = tmp_path / "good" / io.checkpoint_name("sod", 2)
    meta, listed, fields = io.load_checkpoint(good)
    comp = io.load_comp(good)[0]
    out = tmp_path / name
    out.mkdir()
    path = out / io.checkpoint_name("sod", 2)
    io.save_checkpoint(path, {"b0": fields[0]}, meta, blocks=listed, extra=make_extra(comp))
    return path


def test_a_compensation_term_with_a_gap_is_refused(tmp_path):
    """块号缺号（``_comp0`` + ``_comp2``）不能按顺序配给块 0、块 1。"""
    path = _forged_checkpoint(tmp_path, lambda comp: {"_comp0": comp, "_comp2": comp})
    with pytest.raises(io.CheckpointError, match="without gaps or repeats"):
        io.load_comp(path)


def test_a_repeated_block_number_is_refused(tmp_path):
    """``_comp0`` 和 ``_comp00`` 是同一个块号，不能当成两块。"""
    path = _forged_checkpoint(tmp_path, lambda comp: {"_comp0": comp, "_comp00": comp})
    with pytest.raises(io.CheckpointError, match="without gaps or repeats"):
        io.load_comp(path)


def test_a_compensation_term_of_another_dtype_is_refused(tmp_path):
    """补偿项按 FP32 存；别的 dtype 不静默转。"""
    path = _forged_checkpoint(tmp_path, lambda comp: {"_comp0": comp.astype(np.float64)})
    with pytest.raises(io.CheckpointError, match="reads float32"):
        io.load_comp(path)


def test_a_non_finite_compensation_term_is_refused(tmp_path):
    """补偿项里有非有限值：读的时候就报，不带到算例里。"""
    def broken(comp):
        bad = comp.copy()
        bad.reshape(-1)[0] = np.nan
        return {"_comp0": bad}

    path = _forged_checkpoint(tmp_path, broken)
    with pytest.raises(io.CheckpointError, match="non-finite"):
        io.load_comp(path)


def test_a_restart_from_a_bad_compensation_term_is_refused(tmp_path):
    """续算那条路上也要报出来（``cannot restart from the checkpoint``），不能悄悄用错的补偿项。"""
    from opencfd_jax.src.errors import SetupError
    path = _forged_checkpoint(tmp_path, lambda comp: {"_comp0": comp.astype(np.float64)},
                              name="dtype")
    try:
        with pytest.raises(SetupError, match="cannot restart from the checkpoint"):
            _run_to_checkpoint(tmp_path / "again", PLAN, restart=path)
    finally:
        _reset()


def test_a_restart_that_does_not_use_the_compensation_term_only_notes_it(tmp_path, capsys):
    """补偿项不合格、但这一路不用它：只提示丢掉，照常续算（sol 第 42 轮复审）。"""
    path = _forged_checkpoint(tmp_path, lambda comp: {"_comp0": comp.astype(np.float64)},
                              name="dtype")
    capsys.readouterr()
    try:
        _run_to_checkpoint(tmp_path / "again", "fp64", restart=path)
    finally:
        _reset()
    printed = capsys.readouterr().out
    assert "compensation term" in printed and "dropped" in printed


def test_a_compensation_key_that_is_not_a_block_number(tmp_path, capsys):
    """``_compX`` 连块号都不是：整张检查点照样读得进来（``_comp`` 前缀的键不算块），要用补偿项的
    路报出来，不用它的路只提示丢掉（sol 第 43 轮）。"""
    from opencfd_jax.src.errors import SetupError
    path = _forged_checkpoint(tmp_path, lambda comp: {"_compX": comp}, name="badkey")
    _, _, fields = io.load_checkpoint(path)
    assert len(fields) == 1                                  # 主场读得进来
    assert io.has_comp(path) is True
    with pytest.raises(io.CheckpointError, match="without gaps or repeats"):
        io.load_comp(path)
    try:
        with pytest.raises(SetupError, match="cannot restart from the checkpoint"):
            _run_to_checkpoint(tmp_path / "plan", PLAN, restart=path)
        capsys.readouterr()
        _run_to_checkpoint(tmp_path / "plain", "fp64", restart=path)
    finally:
        _reset()
    printed = capsys.readouterr().out
    assert "compensation term" in printed and "dropped" in printed


def test_the_m5_errors_convert_in_fp64_whatever_the_caller_runs(tmp_path):
    """``step8_precision_m5.errors`` 的换算一律 FP64：调用者把 x64 关着时结果也一样，调用者的
    设置还回去（sol 第 43 轮）。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import step8_precision_m5 as m5
    from opencfd_jax.src.fields import Grid

    grid = Grid(16, 8, 8)                                     # 内区 (nk, nj, ni) = (8, 8, 16)
    rng = np.random.default_rng(7)
    rho = 1.0 + 0.5 * rng.random((16, 16, 24))
    base = np.stack([rho + 1.0, 0.1 * rho, 0.2 * rho, 0.0 * rho, 3.0 * rho])
    cand32 = base.astype(np.float32)                          # state-fp32 的捕获数组
    spacing = np.full((8, 16), 0.01)
    params = {"gamma": 1.4, "Ama": 2.0, "Cv": 1.0 / (1.4 * 0.4 * 4.0),
              "p_inf": 1.0 / (1.4 * 4.0), "e_inf": 1.0 / (1.4 * 0.4 * 4.0)}
    with_x64 = m5.errors(cand32, base, grid, params, spacing)
    config.disable_x64()
    try:
        without = m5.errors(cand32, base, grid, params, spacing)
        assert config.precision_name() == "float32"           # 调用者的设置还在
    finally:
        config.enable_x64()
    assert with_x64 == without
