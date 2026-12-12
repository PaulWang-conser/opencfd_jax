"""主机和显卡之间的往返（V1.0 计划 Step 8 第二阶段 E）：换算只取回一次、只采样的统计不出显卡、
存盘只换算一次、库接口复用存盘换算好的场、诊断行在显卡上归约、切片只换算窗口。

锁六件事：
  1. 换算逐位相同：primitive_array、primitive_of、primitive_field 都和老办法一步步写的参照
     （内区取回主机 → 上传 → boundary.primitive → 主机 np.stack）逐位相同，FP64 和 FP32 各一遍；
     鬼胞里有数，内区有 ρ 不大于 0 的点（走到 rho_safe 那一支）；交回的主机数组独立、可写；
  2. 只采样不存盘的步不出显卡：推进循环不调取回主机的换算函数，统计拿到的是设备数组，检查点里
     的和和 _FILEm.npz 都和 test_statistics.py 的算法（各步的原始量在主机上一步一步累加）逐位相同；
  3. 存盘那一步只换算一次：采样正好撞上存盘，每个存盘步每块恰好一次，检查点和不开统计时的
     同一步逐位相同；
  4. 库接口：oj.steps 存盘步交出的就是推进循环存检查点用的那一份，不存盘的步照旧换算，两种都
     和 library._field 对同一步算出来的逐位相同，数组可写、两次交出的不共用内存；oj.run 交回
     末步换算好的那份；一步都没走时交回起点的场；
  5. 诊断行：check_nan 和 NumPy 的算法相同（有 NaN、没 NaN、含鬼胞有 NaN 而内区没有，主机和
     设备数组都试）；total_energy（显卡上归约）和主机算法的相对差在容差以内；
  6. 切片：window_field 和老办法（窗口取回主机再上传、逐 op 换算）逐位相同——窗口在显卡上
     切好、换算好，只取回这一片。和“整块换算再切窗口”的比较进不了测试：整块那一趟的分量求和
     XLA 按形状自动调序，进程之间会变（实测 10 个进程里 1 个不同，差在 T 的末位一两个 ulp），
     这个性质改动以前就是这样，不是这次引入的；存盘步的整块换算另有 test_slices.py 对着
     检查点锁。
"""

import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import ana, advance, io, library, main, runner, slices, statistics  # noqa: E402
from opencfd_jax.src.fields import Grid  # noqa: E402
from opencfd_jax.src.viscous import PhysParams  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import oj  # noqa: E402
import step6_support as support  # noqa: E402

DT = 1e-4
PHYS = PhysParams(gamma=1.4, Ama=0.1)
NI, NJ, NK = 7, 6, 5                     # 小网格的内区；带鬼胞是 (5, nk+8, nj+8, ni+8)
PREFIX = support.SOURCE.stem
pytestmark = pytest.mark.skipif(not support.SOURCE.exists(), reason="source mesh missing")


def _cons(dtype=np.float64, seed=0):
    """带鬼胞的随机守恒量：鬼胞里也放数；内区至少有一个 ρ 不大于 0 的点（rho_safe 那一支）。"""
    rng = np.random.default_rng(seed)
    cons = rng.random((5, NK + 8, NJ + 8, NI + 8)).astype(dtype) - 0.25
    cons[0, 4, 4, 4] = dtype(-1.0)       # 内区从 4 起：这一个 ρ 是负的
    return jnp.asarray(cons)


def _reference(cons_inner):
    """老办法一步步写的参照：内区取回主机 → 上传 → boundary.primitive 逐 op → 主机 np.stack。"""
    from opencfd_jax.src.boundary import primitive
    rho, u, T = primitive(jnp.asarray(np.asarray(cons_inner)), PHYS)
    return np.stack([rho, u[0], u[1], u[2], T])


def _args(out, steps, kstep_save=1, **changes):
    """x2 走 ``steps`` 步，每 ``kstep_save`` 步存盘；``changes`` 加在参数上（test_statistics.py 的写法）。

    主机往返是行为测试，不靠 FP64 阈值：走缺省精度策略（step6_support 给的是显式 fp64）。"""
    return support.on_default_plan(support.run_args(
        "x2", out_dir=str(out), end_time=steps * DT, kstep_save=kstep_save, kstep_show=steps,
        **changes))


def _statistics(stride=1, start=0.0):
    return {"statistics_stride": stride, "statistics_start": start}


def _config(out, **changes):
    """SOURCE 网格的 external_flow 配置（test_library.py 的写法）：无粘、常数剖面、走三步。
    ``changes`` 按点路径改。"""
    cfg = {"case": {"name": "external_flow"},
           "mesh": {"format": "cgns", "file": str(support.SOURCE)},
           "boundary": {"aoa": 0.0, "aoss": 0.0, "wall_temperature": 1.0,
                        "inflow_profile": str(support.CONST_PROFILE)},
           "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
           "numerics": {"scheme": "WENO7", "viscous": False, "vis_order": "CD8",
                        "flux_scale": list(support.FLUX_SCALE)},
           "time": {"dt": DT, "end_time": 3 * DT},
           "output": {"dir": str(out), "kstep_show": 100, "kstep_save": 2}}
    for dotted, value in changes.items():
        section, key = dotted.split(".")
        cfg[section][key] = value
    return cfg


def _write(tmp_path, cfg, name):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def _running(values):
    """几步的场的和：和程序一样一步一步累加，精度跟着场（test_statistics.py 的算法）。"""
    total = values[0].copy()
    for value in values[1:]:
        total += value
    return total


# ---- 1. 换算逐位相同 ----

def test_the_conversion_matches_the_reference_bitwise():
    """primitive_array、primitive_of、primitive_field 都和参照 same_bits，FP64 和 FP32 各一遍；
    primitive_field 交回的主机数组独立、可写。"""
    grid = Grid(ni=NI, nj=NJ, nk=NK)
    for label, dtype in (("FP64", np.float64), ("FP32", np.float32)):
        cons = _cons(dtype, seed=42)
        want = _reference(cons[grid.inner()])
        support.same_bits(np.asarray(io.primitive_array(cons[grid.inner()], PHYS)), want,
                          f"{label}: primitive_array")
        support.same_bits(io.primitive_of(cons[grid.inner()], PHYS), want, f"{label}: primitive_of")
        got = io.primitive_field(cons, grid, PHYS)
        support.same_bits(got, want, f"{label}: primitive_field")
        assert got.flags.writeable and got.flags.owndata, label


# ---- 2. 只采样不存盘的步不出显卡 ----

def test_sample_only_steps_stay_on_the_device(tmp_path, monkeypatch):
    """开统计、存盘间隔大于步数（x2 走 3 步，第 1、2 步只采样，第 3 步到终点才存盘）：
    推进循环没有调取回主机的换算函数，统计拿到的是设备数组；检查点里的和、``_FILEm.npz``
    都和各步原始量在主机上一步一步累加的结果逐位相同。"""
    out = tmp_path / "out"
    out.mkdir()
    calls, devices = [], []
    real_field, real_of, real_update = io.primitive_field, io.primitive_of, statistics.update

    def counting_field(*args, **kwargs):
        calls.append("primitive_field")
        return real_field(*args, **kwargs)

    def counting_of(*args, **kwargs):
        calls.append("primitive_of")
        return real_of(*args, **kwargs)

    def recording_update(acc, fields, t):
        devices.extend(support.computed_on(field) for field in fields.values())
        return real_update(acc, fields, t)

    monkeypatch.setattr(io, "primitive_field", counting_field)
    monkeypatch.setattr(io, "primitive_of", counting_of)
    monkeypatch.setattr(statistics, "update", recording_update)
    main.run(_args(out, 3, kstep_save=10, **_statistics()))
    assert calls == [], calls             # 推进循环没有走取回主机的换算
    assert len(devices) == 6              # 3 步 × 2 块，每一步都拿到了
    assert all(where != (("cpu", 0),) for where in devices), devices

    # 参照：同一份配置再走一遍，各步的原始量在主机上取回、累加（test_statistics.py 的算法）
    plain = tmp_path / "plain"
    plain.mkdir()
    args = _args(plain, 3, kstep_save=10)
    started = runner.start(runner.prepare(args, runner.select_mesh(args)))
    per_step = [[io.primitive_field(cons[block.name], block.grid, started.params)
                 for block in started.blocks] for _, _, cons in advance.run(started)]
    sums, info = io.load_mean(str(out / io.checkpoint_name("x2", 3)))
    assert info == {"samples": 3, "first_t": DT, "last_t": 3 * DT}
    for index in range(2):
        want = _running([step[index] for step in per_step])
        support.same_bits(sums[index], want, f"检查点里 b{index} 的和")
    meta, _, filem = io.load_checkpoint(str(out / "x2_FILEm.npz"))
    assert meta["samples"] == 3 and meta["first_t"] == DT and meta["last_t"] == 3 * DT
    for index, field in enumerate(filem):
        support.same_bits(field, sums[index] / 3, f"_FILEm.npz 的 b{index}")


# ---- 3. 存盘那一步只换算一次 ----

def test_a_saving_step_converts_each_block_once(tmp_path, monkeypatch):
    """开统计、存盘间隔小（采样正好撞上存盘，x2 走 4 步、每 2 步存一次盘）：每个存盘步每块
    恰好换算一次，不存盘的步（第 1、3 步）不换算；检查点的 ``b{块号}`` 和不开统计时的同一步
    逐位相同。"""
    out = tmp_path / "with"
    out.mkdir()
    counts = []
    real = io.primitive_array

    def counting(cons, phys):
        counts.append(cons.shape)
        return real(cons, phys)

    monkeypatch.setattr(io, "primitive_array", counting)
    main.run(_args(out, 4, kstep_save=2, **_statistics(2)))
    assert len(counts) == 4, counts       # 第 2、4 步存盘（又采样），x2 两块各一次
    assert all(len(shape) == 4 and shape[0] == 5 for shape in counts)

    plain = tmp_path / "plain"
    plain.mkdir()
    main.run(_args(plain, 4, kstep_save=2))
    for step in (2, 4):
        _, _, with_stats = io.load_checkpoint(str(out / io.checkpoint_name("x2", step)))
        _, _, without = io.load_checkpoint(str(plain / io.checkpoint_name("x2", step)))
        for index, (got, want) in enumerate(zip(with_stats, without)):
            support.same_bits(got, want, f"第 {step} 步的 b{index}")


# ---- 4. 库接口 ----

def test_the_library_hands_out_the_saved_conversion(tmp_path):
    """``oj.steps``：不存盘的步照旧换算，存盘的步交出的就是推进循环存检查点用的那一份，两种都
    和 ``library._field`` 对同一步算出来的逐位相同；数组可写，两次交出的不共用内存。``oj.run``
    交回末步换算好的那份。"""
    out = tmp_path / "out"
    out.mkdir()
    case = oj.load(_write(tmp_path, _config(out), "case"))
    handed = [(step, field) for step, _, field in oj.steps(case)]
    assert [step for step, _ in handed] == [1, 2, 3]

    with library._precision_for(case.args):          # 参照：同样的推进，每步的场照旧换算
        started = runner.start(case)
        refs = [library._field(started, cons) for _, _, cons in runner.advance(started)]
    for (step, field), ref in zip(handed, refs):
        assert sorted(field) == ["iblk0"], sorted(field)
        piece = field["iblk0"]
        support.same_bits(piece, ref["iblk0"], f"oj.steps 第 {step} 步")
        assert piece.flags.writeable
    pieces = [field["iblk0"] for _, field in handed]
    for one, other in zip(pieces, pieces[1:]):
        assert not np.shares_memory(one, other), "两次交出的数组共用内存"
    support.same_bits(oj.run(case)["iblk0"], refs[-1]["iblk0"], "oj.run 的末态")


def test_a_run_that_walks_nowhere_returns_the_start_field(tmp_path):
    """起点已经在终点：``oj.run`` 一步都没走，交回起点的流场（和 ``_field`` 对起点算的逐位相同）。"""
    out = tmp_path / "cli"
    out.mkdir()
    main.main(["--config", str(_write(tmp_path, _config(out, **{"time.end_time": 2 * DT}), "cli"))])
    done = _config(tmp_path / "zero", **{"time.end_time": 2 * DT,
                                         "time.restart": str(out / io.checkpoint_name(PREFIX, 2))})
    case = oj.load(_write(tmp_path, done, "zero"))
    field = oj.run(case)
    assert sorted(field) == ["iblk0"], sorted(field)
    started = runner.start(case)
    support.same_bits(field["iblk0"], library._field(started, started.cons)["iblk0"], "起点的流场")


# ---- 5. 诊断行 ----

def test_check_nan_matches_numpy():
    """check_nan 和 NumPy 的算法相同：有 NaN、没 NaN、含鬼胞有 NaN 而内区没有；主机和设备数组
    都照常能算。"""
    rng = np.random.default_rng(7)
    cons = rng.random((5, NK + 8, NJ + 8, NI + 8))
    with_nan = cons.copy()
    with_nan[2, 5, 5, 5] = np.nan                     # 内区从 4 起：这一点在内区
    ghost = cons.copy()
    ghost[2, 1, 1, 1] = np.nan                        # 鬼胞里，内区是干净的
    assert ana.check_nan(cons) is False and ana.check_nan(with_nan) is True
    assert ana.check_nan(ghost) is True               # 全场（含鬼胞）检查，鬼胞里的也查
    for field in (cons, with_nan, ghost):
        want = bool(np.isnan(field).any())
        assert ana.check_nan(field) == want           # 主机数组
        assert ana.check_nan(jnp.asarray(field)) == want   # 设备数组


def test_total_energy_stays_within_the_tolerance_of_the_host_mean():
    """total_energy（显卡上归约，只取回一个数）和主机算法 ``total_energy_host`` 的相对差：
    FP64 不超过 1e-14，FP32 不超过 1e-6。"""
    grid = Grid(ni=NI, nj=NJ, nk=NK)
    rng = np.random.default_rng(11)
    for label, dtype, tol in (("FP64", np.float64, 1e-14), ("FP32", np.float32, 1e-6)):
        cons = rng.random((5, NK + 8, NJ + 8, NI + 8)).astype(dtype) + 0.5
        got = ana.total_energy(cons, grid)            # 主机数组也能算
        want = ana.total_energy_host(cons, grid)
        assert abs(got - want) <= tol * abs(want), (label, got, want)


# ---- 6. 切片 ----

def _window_reference(cons, grid, window):
    """老办法一步步写的窗口参照：窗口取回主机、上传、boundary.primitive 逐 op、主机 np.stack。

    改动以前 window_field 就是这么算的（同一批 op、同一个窗口形状），取它的结果当参照。不拿
    “整块换算再切窗口”当参照：整块那一趟的分量求和（u₀²+u₁²+u₂²）XLA 按形状自动调序，进程
    之间会变（实测 10 个进程里 1 个不同，差在 T 的末位一两个 ulp）；窗口形状的那一趟是稳定的，
    和参照同形状、同进程，逐位可比。这个性质改动以前就是这样，不是这次引入的。
    """
    from opencfd_jax.src.boundary import primitive
    inner = grid.inner()
    window_slice = tuple(slice(base.start + low - 1, base.start + high)
                         for base, low, high in zip(inner[1:], (window.kb, window.jb, window.ib),
                                                     (window.ke, window.je, window.ie)))
    piece = np.asarray(cons[(slice(None),) + window_slice])
    rho, u, T = primitive(jnp.asarray(piece), PHYS)
    return np.stack([rho, u[0], u[1], u[2], T])


def test_window_field_matches_the_old_path_bitwise():
    """window_field 和老办法逐位相同（窗口在显卡上切好、换算好，只取回这一片，比改动以前少
    一趟上传加几趟取回）；交回的主机数组独立、可写。存盘步走的整块换算由 test_slices.py 的
    检查点断言锁着。"""
    cons = _cons(np.float64, seed=3)
    grid = Grid(ni=NI, nj=NJ, nk=NK)
    window = slices.Window(kind=0, block=0, ib=2, ie=6, jb=3, je=6, kb=1, ke=4)
    got = slices.window_field(cons, grid, window, PHYS)
    support.same_bits(got, _window_reference(cons, grid, window), "window_field")
    assert got.flags.writeable and got.flags.owndata
