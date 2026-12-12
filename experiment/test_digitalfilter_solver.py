"""数字滤波入口的求解器验收（V1.0 计划 Step 7“验收”的求解器一层）。

锁六件事（网格、均值剖面、参考尺度和算例参数照 test_digitalfilter_run）：
  1. 零脉动时入口鬼胞和 "profile" 写的是同一份自由来流：离壁面远的行两种模式一致到舍入量级
     （逐行实测：j=0 是 1.8e-3（壁面点由相邻行外推，两模式的相邻行不同）、j=1 是 0.149、
     j=2 是 1.4e-2，指数衰减；从第 12 行起全部 ≤ 3.6e-12，断言从第 12 行往后 ≤ 1e-10）。
     靠壁那几行本来就该不同：profile 每个阶段把入口第一个内点重写成自由来流，数字滤波
     让它自己演化——实测 (j=1, 第一个内点) 差 0.149，断言它大于一半；
  2. 脉动进了流场、没有炸、压力和质量没跑：u0 取 0.5*min(gaps)/(dt/2)（每推进一次挪半层），
     目标文件的 Lx = u0*100*dt——τ = Lx/u0 = 100 步。声波把入口信号响应到第一个内点要
     Δx/a ≈ 0.1/10 = 100 步（a = 10，Ma 0.1）：信号的时间常数得比响应时间长，幅值才站得住
     （上一版 Lx=0.2、τ=2 步，信号近白噪声，实测只剩目标均方根的 2%–7%）。跑 60 步对照
     profile 基线：场有限；第一个内点列 j=5..35 的 std_k(dig-base) 每个分量沿 j 的中位数
     落在目标均方根的 0.1–3 倍（实测 u 中位 2.7e-3、v/w 中位 1.6e-3，目标 rms 0.01）；
     沿 k 平均的压力差不超过入口压力的 5%（实测 ~5e-7 相对）；出口质量流率差不超过
     入口质量流率的 10%（实测 0，两份逐位相同）。沿 i 的衰减（j=5..35 的 std_k 平均，
     i=0..11 实测）：2.8e-3、3.6e-4、2.7e-5、1.4e-6、7.8e-8、1.0e-8、2.7e-9、4.4e-10、
     1.4e-10、2.1e-11、5.3e-12、2.2e-12。60 步对流只走 60*dt*u≈0.006，不到一个格子（0.1），
     下游更远处这条测试不查；
  3. 截短的末步用实际的 dt：end_time = 2.5*dt（三步：dt、dt、dt/2），检查点里的 _df_vf、
     _df_key 和“两个整步各推进两次 dt/2、末步推进两次实际 dt/2”逐位相同，_df_history
     按 test_digitalfilter_run 同样的容差（融合差 1 ulp，逐位不可达）；
  4. 和时间平均一起开：statistics(istride=1, time_mean=0) + 数字滤波，检查点里 _df_* 和
     _mean0 都在、_meta 两节都有；从第 2 步续到第 4 步，入口 _df_* 逐位接上，
     _FILEm.npz 的样本数接着数（4）；
  5. FP32：precision=fp32 跑 3 步，_df_vf、_df_history 是 float32、场有限；从第 2 步续到
     第 4 步，入口逐位接上（和一口气 4 步的比）；两个坏历史读回时被拒——一个点的守恒量是
     [1e-24, 1e-4, 0, 0, 1e20]（FP64 解码过得去、FP32 推进溢出），和 [1e-40, 1e-40, 0, 0, 3e-40]
     （次正规数，各后端处理不一致）；χ 很大时停算的诊断（jit 里的归约、第一个非法点、阶段和行）
     和急切算出来、NumPy 数出来的对得上；
  6. 库接口：oj.load 一个带 digital_filter 的配置字典，oj.run 跑 2 步交回流场，
     检查点里有 _df_*。
"""

import sys
from pathlib import Path

import jax
import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import advance, digitalfilter, io, main, runner  # noqa: E402
from opencfd_jax.src import runtime_config  # noqa: E402
from opencfd_jax.src.errors import RuntimeExecutionError  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import oj  # noqa: E402
import step6_support as support  # noqa: E402
from test_digitalfilter_run import (DT, SOURCE, _args, _checkpoint,  # noqa: E402
                                    _digital, _prepare, _raw, _target)

GAMMA, AMA = 1.4, 0.1                   # 照 test_digitalfilter_run 的 physics
P_INLET = 1.0 / (GAMMA * AMA * AMA)     # 常数来流的压力 p = rho*T/(gamma*Ama^2)
pytestmark = pytest.mark.skipif(not SOURCE.exists(), reason="reference mesh missing")


def _solver_args(out, steps, restart=None, kstep_save=None, **changes):
    """``_args`` 的变体：changes 里允许顶层键（比如 precision）。"""
    raw = _raw(out, steps)
    for key, values in changes.items():
        if key in ("specificboundary", "precision"):
            raw[key] = values
        else:
            raw.setdefault(key, {}).update(values)
    if restart is not None:
        raw["time"]["restart"] = str(restart)
    if kstep_save is not None:
        raw["output"]["kstep_save"] = kstep_save
    parsed = runtime_config.config_from_dict(raw)
    return runtime_config.resolve_args({}, parsed, main.build_parser().parse_args([]))


def _gaps_and_u0(tmp_path, tag):
    """先随便给一个 u0 跑一次 start 拿鬼胞间距，再按“每推进一次挪半层”定 u0。"""
    target = _target(tmp_path, stress=1e-4, length=0.2)
    args = _solver_args(tmp_path / f"gaps-{tag}", 1, **_digital(target))
    started = runner.start(_prepare(args))
    gap = np.asarray(started.digital.plan.gap)                  # (3, nj, nk) 逐点鬼胞间距
    u0 = 0.5 * float(gap.min()) / (DT / 2)
    return target, float(gap.min()), u0


# ---- 1. 零脉动：离壁远的行和 "profile" 到舍入量级一致；靠壁的瞬变两模式本来就该不同 ----

def test_zero_stress_inlet_stays_uniform(tmp_path):
    """零脉动时入口鬼胞和 "profile" 写的是同一份自由来流：两种模式的结果只差在
    “profile 每步把入口边界点重写成剖面、数字滤波让它自己演化”这一处，靠壁的启动瞬变
    沿 j 指数衰减，20 步最多传几个格子；从第 12 行往后应当一致到舍入量级。"""
    out_p, out_d = tmp_path / "prof", tmp_path / "dig"
    for out in (out_p, out_d):
        out.mkdir()
    t_zero = tmp_path / "t-zero"
    t_zero.mkdir()
    target = _target(t_zero, stress=0.0)
    fp64 = {"numerics": {"precision_plan": "fp64"}}     # 两模式比到 1e-10（FP64 的舍入量级）
    main.run(_solver_args(out_p, 20, **fp64))
    main.run(_solver_args(out_d, 20, **_digital(target), **fp64))
    f_prof = np.asarray(io.load_checkpoint(str(_checkpoint(out_p, Path(SOURCE).stem, 20)))[2][0])
    f_dig = np.asarray(io.load_checkpoint(str(_checkpoint(out_d, Path(SOURCE).stem, 20)))[2][0])
    # 逐行量（每个 j：分量、k、i 上的最大差）：j=0 是 1.8e-3（壁面点由 j=1..2 外推，两模式的
    # j=1..2 不同）、j=1 是 0.149、j=2 是 1.4e-2，往下指数衰减；第 10、11 行是 1.2e-10、
    # 6.7e-11，从第 12 行起全部 ≤ 3.6e-12。
    per_row = np.abs(f_dig - f_prof).max(axis=(0, 1, 3))                 # (nj,)
    assert per_row[12:].max() <= 1e-10, (float(per_row[12:].max()),
                                         int(np.argmax(per_row[12:])) + 12)
    # 靠壁那一两行本来就不一样：profile 每个阶段把入口第一个内点重写成自由来流，数字滤波
    # 让它自己演化，靠壁的启动瞬变把它带开（实测 j=1 差 0.149、j=2 差 1.4e-2）。
    first_point_j1 = float(np.abs(f_dig[:, :, 1, 0] - f_prof[:, :, 1, 0]).max())
    first_point_j2 = float(np.abs(f_dig[:, :, 2, 0] - f_prof[:, :, 2, 0]).max())
    assert first_point_j1 > 0.07, first_point_j1
    assert first_point_j2 > 0.007, first_point_j2


# ---- 2. 脉动进了流场、没有炸、压力和质量没跑 ----

def test_fluctuations_reach_the_first_interior_column(tmp_path):
    """60 步对流只走 0.006，不到一个格子：这条只看入口附近，不查下游。

    沿 i 的衰减（j=5..35 的 std_k(dig-base) 平均，i=0..11 实测）：2.8e-3、3.6e-4、
    2.7e-5、1.4e-6、7.8e-8、1.0e-8、2.7e-9、4.4e-10、1.4e-10、2.1e-11、5.3e-12、2.2e-12。
    """
    t_cal = tmp_path / "cal"
    t_cal.mkdir()
    _, gaps, u0 = _gaps_and_u0(t_cal, "cal")
    # τ = Lx/u0 = 100·dt：声波把入口信号响应到第一个内点要 Δx/a ≈ 0.1/10 = 100 步，
    # 信号的时间常数得比响应时间长，幅值才站得住（上一版 Lx=0.2、τ=2 步，信号近白噪声，
    # 实测只剩目标均方根的百分之几）。
    t_in = tmp_path / "t-in"
    t_in.mkdir()
    target = _target(t_in, stress=1e-4, length=0.2, length_x=u0 * 100 * DT)
    changes = _digital(target, u0=u0)
    out_d, out_b = tmp_path / "dig", tmp_path / "base"
    for out in (out_d, out_b):
        out.mkdir()
    main.run(_solver_args(out_d, 60, **changes))
    main.run(_solver_args(out_b, 60))
    prefix = Path(SOURCE).stem
    f_dig = np.asarray(io.load_checkpoint(str(_checkpoint(out_d, prefix, 60)))[2][0])
    f_base = np.asarray(io.load_checkpoint(str(_checkpoint(out_b, prefix, 60)))[2][0])
    assert np.all(np.isfinite(f_dig)) and np.all(np.isfinite(f_base))
    # 第一个内点列（检查点只存内区，i=0 就是整场的 i=LAP）、j=5..35（避开壁面和远场行）：
    # std 沿 k（每个 j 一个），u/v/w 各分量的中位数落在目标均方根（0.01）的 0.1–3 倍。
    # 实测（τ = 100 步）：u 中位 2.68e-3（min 2.15e-3、max 3.31e-3）、v 中位 1.55e-3
    # （1.05e-3..2.06e-3）、w 中位 1.55e-3（1.05e-3..2.04e-3）。
    rows = slice(5, 36)
    measured = {}
    for comp, name in ((1, "u"), (2, "v"), (3, "w")):
        diff = f_dig[comp][:, rows, 0] - f_base[comp][:, rows, 0]          # (k, j)
        per_j = np.std(diff, axis=0)                                       # 沿 k 的 std
        measured[name] = (float(per_j.min()), float(np.median(per_j)), float(per_j.max()))
        assert 1e-3 <= measured[name][1] <= 3e-2, (name, measured[name])
    # 壁面行（j=0，应力全 0）和远场行（j=39，每步被远场重写）沿 k 都不脉动
    for row in (0, 39):
        for comp in (1, 2, 3):
            assert np.std(f_dig[comp][:, row, 0] - f_base[comp][:, row, 0]) == 0.0, (row, comp)
    # 沿 k 平均的压力：两份运行的差不超过入口压力的 5%（实测 i=0 约 5e-7 相对、i=5 约 1e-12）
    for ic in (0, 5):
        p_dig = f_dig[0][:, rows, ic] * f_dig[4][:, rows, ic]
        p_base = f_base[0][:, rows, ic] * f_base[4][:, rows, ic]
        diff = abs(float(np.mean(p_dig)) - float(np.mean(p_base)))
        assert diff <= 0.05 * P_INLET, (ic, diff, diff / P_INLET)
    # 出口那一列的质量流率：两份运行的差不超过入口质量流率的 10%（实测 0，逐位相同）
    m_in = float(np.sum(f_dig[0][:, :, 0] * f_dig[1][:, :, 0]))
    m_out_d = float(np.sum(f_dig[0][:, :, -1] * f_dig[1][:, :, -1]))
    m_out_b = float(np.sum(f_base[0][:, :, -1] * f_base[1][:, :, -1]))
    assert abs(m_out_d - m_out_b) <= 0.10 * m_in, (m_out_d, m_out_b, m_in)


# ---- 3. 截短的末步用实际的 dt ----

def test_truncated_last_step_uses_the_actual_dt(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    end_time = 2.5 * DT
    args = _solver_args(out, 3, **{**_digital(_target(tmp_path)),
                                   "time": {"end_time": end_time}})
    started = runner.start(_prepare(args))
    digital, inlet = started.digital, started.inlet
    # 推进循环的 dt：每步 min(dt, end_time - t)，t 一步步累加；末步是截短的
    dts, t = [], 0.0
    while t < end_time - 1e-9 * max(1.0, abs(end_time)):
        dt = min(DT, end_time - t)
        dts.append(dt)
        t += dt
    state = inlet
    for dt in dts:                         # 每个整步按时刻表推进两次 dt/2
        state = digitalfilter.advance(digital, digitalfilter.advance(digital, state, dt / 2)[0],
                                      dt / 2)[0]
    assert [float(d) for d in dts[:2]] == [DT, DT]
    assert dts[2] < DT                                     # 末步确实是截短的
    for _ in advance.run(started):                         # 正式跑，检查点在 kstep_save=1 的第 3 步
        pass
    with np.load(_checkpoint(out, Path(SOURCE).stem, 3)) as data:
        np.testing.assert_allclose(np.asarray(state.vf), np.asarray(data["_df_vf"]),
                                   rtol=1e-10, atol=1e-11)   # CPU 急切 vs jit 差 1 ulp
        np.testing.assert_array_equal(digitalfilter.key_data(state.key),
                                      np.asarray(data["_df_key"]))
        np.testing.assert_allclose(np.asarray(state.history), np.asarray(data["_df_history"]),
                                   rtol=1e-10, atol=1e-11)


# ---- 4. 和时间平均一起开 ----

def test_runs_together_with_statistics(tmp_path):
    changes = {**_digital(_target(tmp_path)),
               "statistics": {"istride": 1, "time_mean": 0}}
    out_a, out_b = tmp_path / "full", tmp_path / "split"
    for out in (out_a, out_b):
        out.mkdir()
    main.run(_solver_args(out_a, 4, **changes))
    prefix = Path(SOURCE).stem
    meta3, _, _ = io.load_checkpoint(str(_checkpoint(out_a, prefix, 3)))
    assert {"digitalfilter", "statistics"} <= set(meta3)
    with np.load(_checkpoint(out_a, prefix, 3)) as data:
        assert {"_df_vf", "_df_history", "_df_key", "_mean0"} <= set(data.files)
    main.run(_solver_args(out_b, 2, **changes))
    main.run(_solver_args(out_b, 4, restart=_checkpoint(out_b, prefix, 2), **changes))
    with np.load(_checkpoint(out_a, prefix, 4)) as whole, \
            np.load(_checkpoint(out_b, prefix, 4)) as half:
        for key in ("_df_vf", "_df_history", "_df_key"):
            support.same_bits(half[key], whole[key], key)
    file_meta, _, _ = io.load_checkpoint(str(out_b / f"{prefix}_FILEm.npz"))
    assert file_meta["samples"] == 4 and file_meta["step"] == 4        # 样本数接着数
    assert file_meta["first_t"] == DT and file_meta["last_t"] == 4 * DT


# ---- 5. FP32 的运行 ----

def test_fp32_run_and_restart(tmp_path):
    changes = {**_digital(_target(tmp_path)), "precision": "fp32"}
    out_full, out_split = tmp_path / "full", tmp_path / "split"
    for out in (out_full, out_split):
        out.mkdir()
    main.run(_solver_args(out_full, 3, **changes))
    prefix = Path(SOURCE).stem
    with np.load(_checkpoint(out_full, prefix, 3)) as data:
        assert np.asarray(data["_df_vf"]).dtype == np.float32
        assert np.asarray(data["_df_history"]).dtype == np.float32
        assert np.all(np.isfinite(np.asarray(data["b0"])))
    main.run(_solver_args(out_split, 2, **changes))
    main.run(_solver_args(out_split, 4, restart=_checkpoint(out_split, prefix, 2), **changes))
    main.run(_solver_args(out_full, 4, **changes))
    with np.load(_checkpoint(out_full, prefix, 4)) as whole, \
            np.load(_checkpoint(out_split, prefix, 4)) as half:
        for key in ("_df_vf", "_df_history", "_df_key"):
            support.same_bits(half[key], whole[key], key)

    # 坏历史的两个反例，读回时都要拒。第一个（sol 第 25 轮必改 5）：FP32 的历史里一个点的守恒量是
    # [1e-24, 1e-4, 0, 0, 1e20]，数组全是有限数、密度是正的，按 FP64 解码也过得去，FP32 推进却溢出。
    # 第二个（sol 第 26 轮必改 2）：[1e-40, 1e-40, 0, 0, 3e-40] 是次正规数，按数学算 ρu/ρ = 1 过得了关，
    # 但各后端对它的处理不一致（有的运算当成零，ρu/ρ 成了 0/0），读回时见到就拒，不看设备。
    def broken_history(tag, values):
        path = tmp_path / f"bad-{tag}.npz"
        with np.load(_checkpoint(out_split, prefix, 2)) as data:
            arrays = {key: data[key] for key in data.files if key != "_meta"}
            meta = data["_meta"]
        arrays["_df_history"] = arrays["_df_history"].copy()
        arrays["_df_history"][:, 0, 10, 10] = np.array(values, dtype=np.float32)
        np.savez(path, _meta=meta, **arrays)
        return path

    for tag, values, message in (
            ("overflow", [1e-24, 1e-4, 0.0, 0.0, 1e20], "non-finite velocity or temperature"),
            ("subnormal", [1e-40, 1e-40, 0.0, 0.0, 3e-40], "holds subnormal numbers")):
        with pytest.raises(runtime_config.ConfigError, match=message):
            main.run(_solver_args(tmp_path / f"resume-{tag}", 4, restart=broken_history(tag, values),
                                  **changes))


def test_fp32_temperature_check_reports_the_first_illegal_point(tmp_path):
    """FP32、χ 很大（sol 第 25 轮建议）：第一步的中点和终点两份入口面上都有温度非法的点。
    jit 里走完整步，归约给出第一个非法点的位置，停算的诊断解出阶段和行；期望值由急切的
    advance 逐点算出来、在主机上用 NumPy 找第一个，两边对得上。"""
    changes = {**_digital(_target(tmp_path), temperature=1.0e4), "precision": "fp32"}
    started = runner.start(_prepare(_solver_args(tmp_path / "out", 3, **changes)))
    with pytest.raises(RuntimeExecutionError, match="digital filter inflow") as excinfo:
        for _ in advance.run(started):
            pass
    digital, inlet, plan = started.digital, started.inlet, started.digital.plan
    middle, _, bad_mid = digitalfilter.advance(digital, inlet, DT / 2)
    _, _, bad_end = digitalfilter.advance(digital, middle, DT / 2)
    flags = np.stack([np.asarray(bad_mid), np.asarray(bad_end)])     # (2, nj, nk)
    assert flags[0].any() and flags[1].any()                          # 两个阶段都有非法点
    # jit 里的归约（整步走的就是它）：个数和第一个的位置等于 NumPy 在逐点标记上数出来的
    cold = jax.jit(digitalfilter.temperature_count)(bad_mid, bad_end)
    assert (int(cold[0]), int(cold[1])) == (int(flags.sum()), int(np.flatnonzero(flags.ravel())[0]))
    expected = advance.temperature_violation(int(flags.sum()),
                                             int(np.flatnonzero(flags.ravel())[0]), plan.nj, plan.nk)
    stage, row = expected
    where = "midpoint (t+dt/2)" if stage == 0 else "endpoint (t+dt)"
    assert (f"the inlet temperature of row {row} is non-positive or non-finite in the {where} stage"
            in str(excinfo.value)), str(excinfo.value)


# ---- 6. 库接口 ----

def test_library_interface_runs_digital_filter(tmp_path):
    out = tmp_path / "out"
    cfg = {
        "case": {"name": "external_flow"},
        "mesh": {"format": "cgns", "file": str(SOURCE)},
        "boundary": {"wall_temperature": 1.0, "inflow_profile": str(support.CONST_PROFILE),
                     "inflow": "digital_filter"},
        "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
        "numerics": {"scheme": "WENO7", "viscous": False,
                     "flux_scale": list(support.scale_of(SOURCE))},
        "time": {"dt": DT, "end_time": 2 * DT},
        "output": {"dir": str(out), "kstep_show": 1, "kstep_save": 2},
        "digitalfilter": {"target": str(_target(tmp_path)), "seed": 2026},
    }
    case = oj.load(cfg)
    fields = oj.run(case)
    [field] = fields.values()
    assert field.shape == (5, 40, 40, 100) and np.all(np.isfinite(field))
    with np.load(_checkpoint(out, Path(SOURCE).stem, 2)) as data:
        assert {"_df_vf", "_df_history", "_df_key"} <= set(data.files)


# ---- 7. 一条开着黏性的运行（sol 第 23 轮建议）：数字滤波 + 粘性 + 温度脉动 30 步 ----

def test_viscous_run_with_temperature_fluctuations(tmp_path):
    """数字滤波 + viscous(CD8) + χ=0.5，30 步对照 profile 基线：场有限；入口列和第一个
    内点列沿 k 平均的压力差不超过入口压力的 5%；出口质量流率差不超过入口流率的 10%；
    没有温度不正的停算（能跑完就是没报）。"""
    target, gap_min, u0 = _gaps_and_u0(tmp_path, "visc")            # 每半步挪半层的 u0
    lx = u0 * 100 * DT                                   # τ = 100 步
    out_d, out_b = tmp_path / "dig", tmp_path / "base"
    for out in (out_d, out_b):
        out.mkdir()
    changes = {**_digital(target, u0=u0, temperature=0.5),
               "numerics": {"viscous": True, "vis_order": "CD8"}}
    main.run(_args(out_d, 30, **changes))
    main.run(_args(out_b, 30))
    prefix = Path(SOURCE).stem
    f_dig = np.asarray(io.load_checkpoint(str(_checkpoint(out_d, prefix, 30)))[2][0])
    f_base = np.asarray(io.load_checkpoint(str(_checkpoint(out_b, prefix, 30)))[2][0])
    assert np.all(np.isfinite(f_dig)) and np.all(np.isfinite(f_base))
    gamma, ama = 1.4, 0.1
    p_in = 1.0 / (gamma * ama * ama)
    for ic in (0, 1):                                    # 入口列和第一个内点列（内区 0 和 1）
        p_dig = f_dig[0][:, 5:36, ic] * f_dig[4][:, 5:36, ic]
        p_base = f_base[0][:, 5:36, ic] * f_base[4][:, 5:36, ic]
        diff = abs(float(np.mean(p_dig)) - float(np.mean(p_base)))
        assert diff <= 0.05 * p_in, (ic, diff, diff / p_in)
    m_in = float(np.sum(f_dig[0][:, :, 0] * f_dig[1][:, :, 0]))
    m_out_d = float(np.sum(f_dig[0][:, :, -1] * f_dig[1][:, :, -1]))
    m_out_b = float(np.sum(f_base[0][:, :, -1] * f_base[1][:, :, -1]))
    assert abs(m_out_d - m_out_b) <= 0.10 * m_in, (m_out_d, m_out_b, m_in)
