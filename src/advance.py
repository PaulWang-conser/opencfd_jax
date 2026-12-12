"""推进循环：单块和多块共用的一份（V1.0 计划 Step 3、Step 3 之后的入口合并）。

判停、步长截短、计时、显示和存盘的节奏、运行期错误的包装、``done`` 行都在这里。
开了 ``output.rolling_plt`` 时，每个保存步存完 npz 顺手写一张 ``<前缀>-field.plt``（:mod:`tecplot`）；
配了 ``collection`` 时，到了取片的步每一种切片各写一个 npz（:mod:`slices`）。
``started`` 是启动函数的返回值，带着本次的 ``args``、有序的 ``blocks``、``params``、起点
``cons``（{块名: 数组}）、``t``、``step``、``total_steps``、``prefix``、``step_once(cons, dt)``
和检查点布局。单块的 ``step_once`` 在里面把数组拆开交给整步 jit，多块直接走
``solve_step``；这里只看见同一份块状态。

每算完一步交出 ``(step, t, cons)``：先更新时钟，再输出，再交场。命令行和库接口（``oj.run``、
``oj.steps``）走的都是这个循环。``cons`` 带鬼胞，到下一步开始以前有效：整步的 jit 可能把输入的
缓冲捐出去了。要留住这一步的流场，先拷走或者换成原始变量（库接口的 ``steps`` 就是这么做的）。
"""

from dataclasses import dataclass
import time
from typing import Any

import jax
import numpy as np

from . import config, digitalfilter, io, slices, statistics, tecplot
from .ana import diagnostic_line, invalid_point
from .errors import RuntimeExecutionError
from .mesh import COORD_KEYS


@dataclass(frozen=True)
class StartedRun:
    """一次运行在推进以前所需的东西，由启动函数装配。

    ``blocks`` 按输出和交换的顺序排；``cons`` 的键是块名。``diagnose_template`` 是每块诊断行的
    前缀，单块为空，多块为 ``"{name}: "``。检查点布局三项 ``checkpoint_mesh``、
    ``checkpoint_listing``、``checkpoint_ni`` 决定 ``_meta`` 和 ``_blocks`` 的写法；单块也写一块的
    清单，旧检查点由读入口兼容。``mesh_identity`` 写进 ``_meta``，续算时拿来核网格的坐标和连接。
    """

    args: Any
    blocks: tuple
    params: Any
    cons: dict
    t: float
    step: int
    total_steps: int
    prefix: str
    step_once: Any
    diagnose_template: str
    checkpoint_mesh: dict
    checkpoint_listing: dict
    checkpoint_ni: int | None
    mesh_identity: object              # 网格身份（io.mesh_identity 的结果）；内置网格是 None
    effective_viscous: bool
    where: str
    slices: object = None              # 取片的计划（src/slices.py 的 Plan）；没配 collection 是 None
    statistics: object = None          # 采样计划和累加器（src/statistics.py 的 Running）；没配 statistics 是 None
    digital: object = None             # 数字滤波入口的 Inlet；没开是 None（V1.0 计划 Step 7）
    inlet: object = None               # 入口在 tₙ 的 State；由 start 填（initial_state 或 restore）
    comp: dict = None                  # 「FP32 状态 + 补偿阶段更新」的补偿项 {块名: 数组}；别的策略是 None


def temperature_violation(count, first_flat, nj, nk):
    """数字滤波入口每步的温度检查（V1.0 计划 Step 7）。``count`` 是中点和终点两份入口面
    ``(2, nj, nk)`` 上温度非法（不大于 0 或不是有限数）的点的个数，``first_flat`` 是第一个
    非法点在这两份里展平的位置。``count > 0`` 时返回 ``(阶段号, 行号)``，没有非法点返回
    ``None``。"""
    if int(count) == 0:
        return None
    stage, rest = divmod(int(first_flat), nj * nk)
    return stage, rest // nk


def run(started: StartedRun, converted_sink=None):
    """推进循环，每算完一步交出 ``(step, t, cons)``。

    只按步数判停：``started.total_steps`` 是终点的步号（见 :func:`io.steps_to_end`）。交出的 ``cons``
    带鬼胞，到下一步开始以前有效。诊断和存盘在这里各只有一个调用点，单块和多块看的是同一份块状态。

    ``converted_sink`` 是可选的回调：这一步存盘时，主机上换算好的各块原始量（{块号: 数组}，独立、
    可写的内存）在这一步的 npz、plt、切片都写完以后、``yield`` 以前交给它——库接口接住它当这一
    步的流场，不再换算第二次。只采样不存盘的步不出显卡，没有主机数组可交。缺省 ``None``，行为
    和不给一样。
    """
    args, blocks, params = started.args, started.blocks, started.params
    cons, t, step = started.cons, started.t, started.step
    inlet = started.inlet              # 数字滤波入口在 tₙ 的状态；没开是 None
    comp = started.comp                # 「FP32 状态 + 补偿阶段更新」的补偿项；别的策略是 None
    t0 = time.time()
    # 上一条显示行的时间和步号：两条显示行之间平均每步走多久。步号从起步的算起，续算时不是 0
    shown_at, shown_step = t0, step
    while step < started.total_steps:
        dt = min(args.dt, args.end_time - t)
        previous = t
        cold = None
        try:
            if comp is None:
                if inlet is None:
                    cons = started.step_once(cons, dt)
                else:
                    # 数字滤波：状态跟着步走（V1.0 计划 Step 7）；cold 是 (非法点的个数, 第一个的
                    # 展平位置)，由 temperature_violation 解出阶段和行
                    cons, inlet, cold = started.step_once(cons, dt, inlet)
            elif inlet is None:
                # 补偿项跟着步走：step_once 多拿一份补偿项、多交回一份新的
                cons, comp = started.step_once(cons, comp, dt)
            else:
                cons, comp, inlet, cold = started.step_once(cons, comp, dt, inlet)
        except Exception as exc:
            raise RuntimeExecutionError(
                "runtime error (time stepping): "
                f"case={args.case} step={step + 1} t={t} dt={dt} {started.where} "
                f"original exception={type(exc).__name__}: {exc}") from exc
        if cold is not None:
            violation = temperature_violation(cold[0], cold[1], started.digital.plan.nj,
                                              started.digital.plan.nk)
            if violation is not None:
                # χ 不为 0 时每步查一次：不是正数或不是有限数就停算，写出阶段和行
                stage, row = violation
                where = ("midpoint (t+dt/2)" if stage == 0 else "endpoint (t+dt)")
                raise RuntimeExecutionError(
                    "runtime error (digital filter inflow): "
                    f"case={args.case} step={step + 1} t={t} dt={dt} {started.where} "
                    f"the inlet temperature of row {row} is non-positive or non-finite in the "
                    f"{where} stage")
        t += dt
        step += 1
        if step % args.kstep_show == 0:
            # 先等这一步在显卡上真算完再取时间：不然排着的活记到下一段头上，前一段显示的偏小
            jax.block_until_ready(cons)
            now = time.time()
            seconds_per_step = (now - shown_at) / (step - shown_step)
            shown_at, shown_step = now, step
            for block in blocks:
                print(started.diagnose_template.format(name=block.name)
                      + diagnostic_line(cons[block.name], block.grid, t, step, seconds_per_step))
        # 原始量：存检查点、写 plt、取片、时间平均共用，用到才算。先在显卡上备一份（
        # primitive_array 新算出来的，本来就是一份独立的显存，不和下一步要捐出去的场共用缓冲，
        # 捐出去也不影响这一份和统计累加的和）：只采样的步就停在显卡上，统计直接用它，什么都不
        # 取回主机；存盘的步从这一份一次取回成主机上的 converted，供 npz、plt、切片和库接口。
        saving = io.time_to_save(step, args.kstep_save, step >= started.total_steps)
        sample = started.statistics is not None and statistics.due(started.statistics.plan, step, t)
        converted = None
        if saving or sample:
            try:
                on_device = {index: io.primitive_array(cons[block.name][block.grid.inner()], params)
                             for index, block in enumerate(blocks)}
                if saving:
                    converted = {index: np.array(field) for index, field in on_device.items()}
            except Exception as exc:
                raise RuntimeExecutionError(
                    f"runtime error ({'saving checkpoint' if saving else 'statistics'}): "
                    f"case={args.case} step={step} t={t} dt={dt} {started.where} "
                    f"original exception={type(exc).__name__}: {exc}") from exc
        if saving or sample:
            # 坏状态不存盘、不进统计（2026-12-12 起）：存盘的步查主机上的原始量，只采样的步查显卡上
            # 的那一份（多一次取回一个布尔值）。坏点不写进检查点，不会盖掉上一张有效的。
            for index, block in enumerate(blocks):
                bad = invalid_point(converted[index] if saving else on_device[index])
                if bad is None:
                    # 守恒量再查一遍（显卡上、按实际推进的精度核通量分裂的热力学，和启动检查同一个
                    # 判据）：这一份进不了统计，存盘的步也不能写进检查点
                    bad = invalid_point(cons[block.name][block.grid.inner()], conservative=True,
                                        gamma=params.gamma)
                where = ""
                if bad is None and saving:
                    # 将写出的 bN 按续算的口径重建一遍再查（sol 第 53 轮）：写出去的原始量按同一物性
                    # 重建后恢复不出内能的状态，同策略的续算会在启动检查里拒它，写出去就是一张自己
                    # 续不上的检查点。先查后写，坏的不原子替换掉上一张有效的。
                    where = " when rebuilt from the values this checkpoint would write"
                    dtype = np.float32 if config.state_fp32() else np.asarray(block.cons0).dtype
                    rebuilt = io.rebuilt_conservative(converted[index], params, dtype)
                    bad = invalid_point(rebuilt, conservative=True, gamma=params.gamma)
                if bad is not None:
                    raise RuntimeExecutionError(
                        f"runtime error ({'saving checkpoint' if saving else 'statistics'}): "
                        f"case={args.case} step={step} t={t} the state of block {block.name} is "
                        f"invalid {bad}{where}; rho and the internal energy must be finite and "
                        "positive; "
                        + ("the checkpoint is not written" if saving
                           else "the sample is not accumulated"))
        acc = started.statistics.acc if started.statistics is not None else None
        if sample:
            # 先累上这一步的样本，再存检查点：检查点里的平均状态和它的步号对得上（V1.0 计划 Step 6）
            try:
                statistics.update(acc, on_device, t)
            except Exception as exc:
                raise RuntimeExecutionError(
                    "runtime error (statistics): "
                    f"case={args.case} step={step} t={t} dt={dt} {started.where} "
                    f"original exception={type(exc).__name__}: {exc}") from exc
        if saving:
            path = f"{args.out_dir}/{io.checkpoint_name(started.prefix, step)}"
            try:
                extra, info = statistics.to_checkpoint(acc) if acc is not None else (None, None)
                if comp is not None:
                    # 补偿项跟着检查点走（V1.0 计划 Step 8 精度专项）：每块一个内区数组，
                    # 表示和版本记在 _meta 的 state_representation 里。写以前核有限性：读回来时
                    # io.load_comp 会拒非有限的补偿项，写出去就是一张自己续不上的检查点
                    terms = [np.asarray(comp[block.name][block.grid.inner()]) for block in blocks]
                    for block, term in zip(blocks, terms):
                        if not np.isfinite(term).all():
                            raise ValueError(
                                f"the compensation term of block {block.name} holds non-finite "
                                "values")
                    extra = {**(extra or {}),
                             **{f"_comp{index}": term for index, term in enumerate(terms)}}
                meta = io.checkpoint_meta(
                    args, params, t, step, dt, viscous=started.effective_viscous,
                    mesh=started.checkpoint_mesh, ni=started.checkpoint_ni,
                    identity=started.mesh_identity)
                if info is not None:
                    meta["statistics"] = info
                if inlet is not None:
                    # 数字滤波的状态跟着检查点走（V1.0 计划 Step 7）：三个 _df_ 数组进 extra，
                    # _meta 里记一节决定滤波行为的配置（种子和目标文件另加）。
                    extra_df, info_df = digitalfilter.to_checkpoint(inlet, started.digital)
                    extra = {**(extra or {}), **extra_df}
                    meta["digitalfilter"] = {**info_df, "seed": args.digitalfilter_seed,
                                             "target": args.digitalfilter_target}
                io.save_checkpoint(path, {f"b{index}": field for index, field in converted.items()},
                                   meta, blocks=started.checkpoint_listing, extra=extra,
                                   atomic=True)
            except Exception as exc:
                raise RuntimeExecutionError(
                    "runtime error (saving checkpoint): "
                    f"case={args.case} step={step} t={t} dt={dt} {started.where} "
                    f"output path={path} original exception={type(exc).__name__}: {exc}") from exc
            if acc is not None and acc.samples:
                # 存检查点的步写一次 <前缀>_FILEm.npz（jisen 2026-12-04 定）：就是这张检查点里的和除以
                # 样本数；没采过样本的存盘步不写。写不成就停算。
                try:
                    statistics.save(args.out_dir, started.prefix, step, acc, started.checkpoint_listing,
                                    started.statistics.plan)
                except Exception as exc:
                    raise RuntimeExecutionError(
                        "runtime error (saving statistics): "
                        f"case={args.case} step={step} t={t} dt={dt} {started.where} "
                        f"output path={args.out_dir}/{started.prefix}_FILEm.npz "
                        f"original exception={type(exc).__name__}: {exc}") from exc
            if getattr(args, "rolling_plt", False):
                # 存完 npz 顺手写一张 plt（jisen 2026-12-04 定）：一块一个 zone，一律 float32，
                # 每次替换同一个文件。写不成就停算：npz 已经写好，旧的 plt 原样不动。
                path = f"{args.out_dir}/{started.prefix}-field.plt"
                try:
                    zones = [_field_zone(block, converted[index], params, t, step)
                             for index, block in enumerate(blocks)]
                    tecplot.write_plt(f"{args.case} step {step} t={t:g}", tecplot.VARIABLES, zones,
                                      path, precision="float32")
                except Exception as exc:
                    # 写盘失败时清不掉临时文件的那种：清不掉的事在异常的附注里，一起写出来
                    notes = "".join(f" {note}" for note in getattr(exc, "__notes__", ()))
                    raise RuntimeExecutionError(
                        "runtime error (saving plt): "
                        f"case={args.case} step={step} t={t} dt={dt} {started.where} "
                        f"output path={path} original exception={type(exc).__name__}: {exc}"
                        f"{notes}") from exc
        if started.slices is not None and slices.due(started.slices, t, previous):
            # 这一步越过了下一个取片的目标时刻（V1.0 计划 Step 5）：每一种切片各写一个 npz。
            # 写不成就停算；是哪一个文件写在异常的附注里，一起写出来。
            try:
                slices.save(args.out_dir, started.prefix, step, t, dt, cons, blocks, params,
                             started.slices, converted)
            except Exception as exc:
                notes = "".join(f" {note}" for note in getattr(exc, "__notes__", ()))
                raise RuntimeExecutionError(
                    "runtime error (saving slices): "
                    f"case={args.case} step={step} t={t} dt={dt} {started.where} "
                    f"original exception={type(exc).__name__}: {exc}{notes}") from exc
        if converted is not None and converted_sink is not None:
            # npz、plt、切片都写完，这一步的主机数组没人再读：交给回调（库接口接住它当这一步
            # 的流场）。数组是取回主机的新内存，调用的人怎么改都不影响推进。
            converted_sink(converted)
        yield step, t, cons
    print(f"done: t={t:.4f}, steps={step}, wall={time.time() - t0:.2f}s")


def _field_zone(block, field, params, t, step):
    """一块的流场写成 Tecplot 的一个 ORDERED zone，变量依次是 ``tecplot.VARIABLES``。

    ``field`` 是这一块内区的原始变量 (5, nk, nj, ni)，ρ、u、v、w、T；坐标取 ``block.coords``
    的内区。``p`` 和 ``Ma`` 按 ``params`` 的 gamma、Ama 现算：p = ρT/(γ·Ma∞²)，
    Ma = Ma∞·|V|/√T。``solution_time`` 是这一步的无量纲时间，辅助数据记步号和时间。
    """
    grid = block.grid
    inner = grid.inner()[1:]
    rho, u, v, w, temp = field
    gamma, mach = params.gamma, params.Ama
    arrays = [np.asarray(block.coords[key])[inner] for key in COORD_KEYS]
    arrays += [rho, u, v, w, temp, rho * temp / (gamma * mach * mach),
               mach * np.sqrt(u * u + v * v + w * w) / np.sqrt(temp)]
    data = np.concatenate([np.asarray(a, dtype=np.float64).ravel(order="C") for a in arrays])
    return {"name": block.name, "i": grid.ni, "j": grid.nj, "k": grid.nk,
            "solution_time": float(t), "strand": -1,
            "aux": [("step", str(step)), ("time", "%g" % t)], "data": data}
