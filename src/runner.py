"""启动：选网格、建算例、装配、启动信息、续算、预热。命令行和库接口共用这一份。

V1.0 计划 Step 3 之后的入口合并（sol 第 12 轮的设计，jisen 2026-12-02 定）。三步：

- :func:`select_mesh` 判定走内置网格还是 CGNS 网格：CGNS 网格（一个 zone 或多个）都走
  :func:`multiblock.enter`——放行校验、选 zone、拓扑校验；内置网格返回 None；
- :func:`prepare` 建算例：内置网格马上建好 ``InitState``；CGNS 网格只存校验过的拓扑和参考尺度，
  运行时再装配（只有一块时也给库的 ``MeshInfo``）。返回 :class:`Case`；
- :func:`start` 给这一次运行做准备：装配（两边各一个私有函数）、打印启动信息，然后是两边同一段的
  续算、报 CFL、预热，返回 :class:`advance.StartedRun`。

推进只有 :func:`advance.run` 一份。启动里内置网格和 CGNS 网格还差的几处收在 :func:`_start_single`
和 :func:`_start_multi` 两个私有函数里：装配（内置算例走 ``init.prepare → build_single``，CGNS 走
``build_blocks``）、启动信息的格式、检查点的布局。一块的块集（内置网格，或只有一个 zone 的 CGNS
文件）都走整步 jit、捐出缓冲，多块逐块逐段。回调（库的边界函数、特殊边界脚本）两边走 :mod:`multiblock`
里同一段挂载，签名和写权都一样（V1.0 计划 Step 3.5）。续算、报 CFL、预热、定终点的步号只在
:func:`start` 里写一遍，两边都从实际起点预热（jisen 2026-12-02 定）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from . import (config, digitalfilter, init, io, mesh_cgns, multiblock,
               runtime_config, slices, statistics)
from .advance import StartedRun
from .advance import run as advance
from .ana import invalid_point
from .cases import physical_params
from .errors import RuntimeExecutionError, SetupError
from .solver import cfl_report, convective_cfl, flux_scales_for, largest_cfl

REF_T_WARNING = ("WARNING: Ref_T uses the default 288.15 K (air). Ref_T is the dimensional "
                 "reference temperature (T_REF of the original code); it only affects the "
                 "temperature curve of mu (mu(T=1)=1/Re does not depend on it); for comparison "
                 "against the original code, --ref-t must give the same value as the in file.")


@dataclass(frozen=True)
class Case:
    """一次运行的输入：解析好的参数 ``args``、建好的算例。

    内置网格：``state`` 是 ``InitState``；它没有坐标，``info`` 是 ``None``，库的边界函数和源项
    函数不收。CGNS 网格：``state`` 是 ``None``，``setup`` 里是校验过的拓扑和参考尺度
    （``MultiSetup``），运行时再装配；只有一块时 ``info`` 是那一块的 ``MeshInfo``，多块是 ``None``。
    """

    args: object
    state: object
    info: object
    setup: object = None


# ---- 选网格、建算例 ----

def select_mesh(args):
    """选网格：内置网格返回 ``None``；CGNS 网格（一个 zone 或多个）过放行校验和拓扑校验，交回
    ``MultiSetup``。实现在 :func:`multiblock.enter`。"""
    return multiblock.enter(args)


def prepare_state(args):
    """建内置网格的算例。

    这一步出的任何异常都算初始化失败：读的是用户的文件，还执行用户的特殊边界脚本，抛什么
    类型枚举不完。已经分好类的两类原样往上走。
    """
    try:
        return init.prepare(args)
    except (SetupError, runtime_config.ConfigError):
        raise
    except Exception as exc:
        raise SetupError(
            "initialization failed: "
            f"case={args.case} "
            f"mesh_format={getattr(args, 'mesh_format', None)} "
            f"mesh={getattr(args, 'mesh', None)} "
            f"original exception={type(exc).__name__}: {exc}") from exc


def prepare(args, selection) -> Case:
    """把选定的网格变成可运行的算例。``selection`` 是 :func:`select_mesh` 的返回值。

    内置网格建 ``InitState``；它没有坐标，库的边界函数和源项函数不收（:func:`_single_state`）。
    CGNS 网格只存拓扑和参考尺度，运行时再装配；只有一块时给库的 ``info`` 从拓扑造
    （:func:`multiblock.single_zone_info`），不用先算度量、不重读网格。
    """
    if selection is not None:
        zones = selection.topology.zones
        info = multiblock.single_zone_info(selection.topology) if len(zones) == 1 else None
        return Case(args=args, state=None, info=info, setup=selection)
    return Case(args=args, state=prepare_state(args), info=None)


# ---- 内置网格的装配 ----

def single_kernels(state):
    """内置网格的求解函数：把算例装成“一块、没有接口”的块集，和多块用同一份内核（``multiblock.solve_step``）。

    网格、步长、求解方向、度量和边界执行器都取自 ``state``；体积力和库的 ``source=`` 装在块上
    （``multiblock.build_single``）。参考尺度按内置网格的规则自动算（直角网格是 ``None``，保留原来的
    ε）；黏性按算例是否需要打开（``--viscous`` 或算例自己要黏性），阶数取 CD6 或 CD8。
    走整步用 :func:`single_stepper`；要看三个阶段的量，把 ``{"b0": q}`` 交给 ``multiblock.solve_step``。
    """
    desc, grid = state.desc, state.desc.grid
    viscous = state.args.viscous or state.case.get("needs_viscous", False)
    order = multiblock.CD_ORDER[state.args.vis_order] if viscous else None
    return multiblock.compile_blocks(
        multiblock.build_single(state), flux_scales_for(grid, desc.dxs, desc.metrics),
        order, state.args.scheme)


def single_stepper(state):
    """内置网格的整步：:func:`single_kernels` 的求解函数整个编成一个 jit、捐出输入的缓冲
    （``multiblock.whole_step``）。"""
    return multiblock.whole_step(single_kernels(state))


def check_end_time(args):
    """end_time 和 dt 一样是运行必需的：有限、正。"""
    if args.end_time is None or not (np.isfinite(args.end_time) and args.end_time > 0.0):
        raise runtime_config.ConfigError(runtime_config.blame(
            getattr(args, "config_sources", None), "end_time",
            "end_time must be a positive finite number (time.end_time)"))


def _warn_forced_viscous(args, case, effective_viscous):
    """算例声明强制粘性时，显式关闭要如实提示（按 case.needs_viscous，无 case 名）。"""
    if (effective_viscous and not getattr(args, "viscous", False)
            and case.get("needs_viscous", False)):
        print(f"WARNING: {args.case} forces viscosity, the explicit viscous=false does not turn "
              f"off the viscous terms")


# ---- 库的边界函数、源项 ----

def _source_adapter(source, info):
    """把用户的 ``source(q, info)`` 包一层，交给块集；只有一块的网格收（:func:`_start_multi`）。

    用户的 ``source(q, info)`` 返回五个守恒变量的增量：形状必须和 ``q`` 相同，这里显式查——
    能广播的形状（比如 ``(5, 1, nj+8, 1)``）JAX 会不声不响地加上去。返回值归一到 ``q.dtype``：
    不让别的类型的数组把右端项提升精度，剖面在 FP32 算例里也按 FP32 加。形状不对在第一次
    取步、右端项预热时抛 ``ValueError``，外面套着 ``RuntimeExecutionError``。不是函数报
    ``SetupError``。
    """
    if not callable(source):
        raise SetupError(f"source must be a function source(q, info), got {source!r}")

    def adapted(q):
        got = jnp.asarray(source(q, info), dtype=q.dtype)
        if got.shape != q.shape:
            raise ValueError(
                f"source(q, info) must return the conservative increment with the shape of q "
                f"{tuple(q.shape)}, got {tuple(got.shape)}")
        return got

    return adapted


def _single_state(case, boundary, source):
    """内置网格的算例状态。内置网格没有坐标，库的边界函数和源项函数都不收：给了就报。"""
    if boundary is not None or source is not None:
        raise SetupError("the boundary and source functions need a mesh with coordinates (a CGNS "
                         "mesh); the built-in mesh has none")
    return case.state


# ---- 启动 ----

def _compensated_single(stepper, name, digital=False):
    """「FP32 状态 + 补偿阶段更新」的 ``step_once``：多拿一份补偿项、多交回一份新的。

    整步 jit 的实参顺序是 ``stepper(cons, comp, dt)``（带数字滤波时 ``stepper(cons, comp, dt,
    inlet)``），见 :func:`multiblock.whole_step`。
    """
    if digital:
        def step_once(q, c, dt, inlet):
            field, comp, new_inlet, cold = stepper(q[name], c[name], dt, inlet)
            return {name: field}, {name: comp}, new_inlet, cold
        return step_once

    def step_once(q, c, dt):
        field, comp = stepper(q[name], c[name], dt)
        return {name: field}, {name: comp}
    return step_once


def _compensated_multi(kernels):
    """多块逐段调度那一边的补偿版 ``step_once``（:func:`multiblock.solve_step` 的 lean 路径）。"""
    def step_once(q, c, dt):
        trace = multiblock.solve_step(kernels, q, dt, lean=True, comp=c)
        return trace.final, trace.comp
    return step_once


def check_output_intervals(args):
    """显示、存盘的间隔必须是正数。内置网格的命令行在选网格以后、建算例以前查（``main.run``），
    库接口在启动时查；CGNS 网格在入口就查（:func:`multiblock.enter`）。"""
    for name in ("kstep_show", "kstep_save"):
        if getattr(args, name, 0) <= 0:
            raise runtime_config.ConfigError(runtime_config.blame(
                getattr(args, "config_sources", None), name,
                f"output interval {name} must be a positive number, got {getattr(args, name)}"))


def start(case: Case, *, boundary=None, source=None) -> StartedRun:
    """给这一次运行做准备，从装配做到推进以前。

    ``boundary`` 是库的边界函数，``source`` 是库的源项函数（只有一块的网格收），命令行都不传。
    装配两边不同，各走 :func:`_start_single`（内置网格）、:func:`_start_multi`（CGNS 网格），交回来的
    是停在起点上的 ``StartedRun``；从这里往后两边是同一段：续算、提示、报告 CFL、从实际起点预热、
    定终点的步号。
    """
    args = case.args
    if case.setup is None:
        started = _start_single(args, _single_state(case, boundary, source))
    else:
        started = _start_multi(args, case.setup, boundary, source)
    # 精度策略：缺省也是混合精度（jisen 2026-12-11 定），所以每次都打这一行
    print(f"precision-plan={config.precision_plan()}")
    plan = slices.plan_for(args)          # 配了 collection 才有；块号和区间对着这一次的块核
    if plan is not None:
        slices.check(plan, started.blocks, getattr(args, "config_sources", None))
        started = replace(started, slices=plan)
    cons, t, step = started.cons, 0.0, 0
    migration = {}                           # 放行的迁移（身份或物性对不上、给了开关）：统计和补偿项要看它
    if getattr(args, "restart", None):            # 给了空字符串也算没给，从头算
        cons, t, step, messages = io.restore_run(
            args, started.blocks, started.params, single=case.setup is None,
            mesh=started.checkpoint_mesh, identity=started.mesh_identity, report=migration)
        # 续出来的起点是 NumPy 数组，留在主机上，不提前上传：多块逐段的 jit 不捐缓冲，传上去只是白占
        # 显存；单块第一次取步时才传上去，那份缓冲被整步的 jit 捐掉（sol 第 14 轮）
        _print_restart(args, t, step, messages)
    migrated = bool(migration.get("identity") or migration.get("physics"))
    running = None                          # 时间平均（V1.0 计划 Step 6）：配了 statistics 才有
    statistics_plan = statistics.plan_for(args)
    if statistics_plan is not None:
        acc = statistics.Accumulator()
        if getattr(args, "restart", None) and not getattr(args, "resetmean", False):
            # 续算默认接着平均：累加状态从检查点读回来；time.resetmean 为 true 时不读，从零开始
            acc = statistics.restore(args.restart, started.blocks, acc,
                                     getattr(args, "config_sources", None))
            if acc.samples == 0:
                print("note: the restart checkpoint holds no time averages; the averages start anew")
            elif migrated:
                # 迁移以后接着平均是默认行为，但这是跨网格或跨物性的平均，明说一句（Astra 第 53 轮建议）
                print("note: the restart checkpoint was accepted although it does not match this "
                      "run; the time averages continue from it; give time.resetmean to start them "
                      "anew")
        running = statistics.Running(statistics_plan, acc)
        started = replace(started, statistics=running)
    elif getattr(args, "restart", None) and io.has_mean(args.restart):
        # 检查点里有时间平均、这次没配 statistics：这次写出的检查点不再带它。提示一句（jisen 2026-12-04 定）
        print("note: the restart checkpoint holds time averages but statistics is not configured; "
              "the checkpoints this run writes will not hold them")
    # 数字滤波的入口状态跟着步走（V1.0 计划 Step 7）：先校搬动不超一层，再定起点（续算读到
    # 就用，读不到从种子起步并提示）；状态挂到 started.inlet 上，推进循环拿着它走。
    if started.digital is not None:
        digital = started.digital
        sources = getattr(args, "config_sources", None)
        gap = np.asarray(digital.plan.gap)                   # (3, nj, nk) 逐点的鬼胞间距
        shift = getattr(args, "digitalfilter_u0", 1.0) * args.dt / 2 / gap
        worst = float(shift.max())
        if worst > 1.0:
            layer, j, k = (int(v) for v in np.unravel_index(int(shift.argmax()), gap.shape))
            raise runtime_config.ConfigError(runtime_config.blame(
                sources, "digitalfilter_u0",
                f"the inlet history moves u0*dt/2 up to {worst:.6g} of the local ghost-cell "
                f"spacing per half step (at ghost layer {layer}, row {j}, column {k}, where "
                f"the spacing is {gap[layer, j, k]:.6g}); the history moves at most one layer "
                "per step, reduce time.dt or digitalfilter.u0", case=args.case))
        if getattr(args, "restart", None):
            try:
                arrays, info = io.load_df(args.restart)
            except io.CheckpointError as exc:
                raise SetupError(f"cannot restart from the checkpoint: {exc}") from exc
            if arrays is not None:
                inlet = digitalfilter.restore(arrays, info, digital)
                if info.get("seed") != args.digitalfilter_seed:
                    # 随机流由检查点里的 key 接着走，这次的 seed 只管新起步（jisen 定）
                    print("note: the inlet continues the random stream saved in the restart "
                          "checkpoint; digitalfilter.seed only applies when the inlet starts "
                          "anew")
            else:
                inlet = digitalfilter.initial_state(digital, args.digitalfilter_seed)
                print("note: the restart checkpoint holds no digital-filter inlet state; "
                      "the inlet starts anew from the seed")
        else:
            inlet = digitalfilter.initial_state(digital, args.digitalfilter_seed)
        started = replace(started, inlet=inlet)
        if digital.stream is not None:
            # 初场扰动（V1.0 计划 Step 7.5）：stream 只在从头算而且 initial > 0 的这条路径上
            # 不是 None，续算和 initial=0（缺省）都不到这里；"profile" 模式根本没有 digital。
            # 叠在算例原有的初场上，只动内区；在报告 CFL 和预热以前。
            [blk] = started.blocks
            cons = {**cons, blk.name: digitalfilter.initial_fluctuation(
                digital, cons[blk.name], args.digitalfilter_seed,
                getattr(args, "digitalfilter_initial", 0.0),
                where=f"block {blk.name}", case=args.case)}
            started = replace(started, cons=cons)
    comp = None
    if config.state_fp32():
        # 「FP32 状态 + 补偿阶段更新」（V1.0 计划 Step 8 精度专项）：状态按表示存成 FP32，
        # 补偿项从检查点读回来（没有、或这次不是续算，就从零起）。
        cons = {name: (q.astype(np.float32) if isinstance(q, np.ndarray)
                       else jnp.asarray(q, dtype=jnp.float32))
                for name, q in cons.items()}
        comp = {name: jnp.zeros_like(q) for name, q in cons.items()}
        if getattr(args, "restart", None):
            if not io.has_comp(args.restart):
                print("note: the restart checkpoint holds no compensation term; it starts at zero")
            elif migrated and (migration["identity"]
                               or {"gamma", "Ama"} & set(migration["physics"])):
                # 补偿项是旧表示的舍入残差：网格或 Cv 变了就不能接着用，清零并明说（Astra 第 53 轮建议）。
                # 已经决定丢弃就只看键名、不读数组：补偿项不合格（io.load_comp 会报的）不该拦住这次
                # 放行的迁移（sol 第 53 轮）。
                print("note: the mesh or Cv changed since the restart checkpoint was written; its "
                      "compensation term is dropped and starts at zero")
            else:
                version = migration.get("representation_version")
                if version is not None and version != 1:
                    # 原始场照常读得回来（restore_run 只提示），真要沿用这份补偿项就得确认补偿表示是
                    # 这一版读的那一版（sol 第 53 轮）
                    raise SetupError(
                        "cannot restart from the checkpoint: it records its compensation term in "
                        f"state representation version {version!r}; this build reads version 1")
                try:
                    arrays = io.load_comp(args.restart)
                except io.CheckpointError as exc:
                    raise SetupError(f"cannot restart from the checkpoint: {exc}") from exc
                if len(arrays) != len(started.blocks):
                    raise SetupError(
                        "cannot restart from the checkpoint: it holds the compensation terms of "
                        f"{len(arrays)} block(s) but this run has {len(started.blocks)}")
                for block, array in zip(started.blocks, arrays):
                    inner = (5, block.grid.nk, block.grid.nj, block.grid.ni)
                    if tuple(array.shape) != inner:
                        raise SetupError(
                            "cannot restart from the checkpoint: the compensation term of block "
                            f"{block.name} has shape {tuple(array.shape)}, this run's interior "
                            f"is {inner}")
                    comp[block.name] = comp[block.name].at[block.grid.inner()].set(
                        jnp.asarray(array, dtype=jnp.float32))
        started = replace(started, comp=comp)
    elif getattr(args, "restart", None):
        # 别的策略续算：检查点里若带着补偿项（state-fp32-compensated 写的），这一路用不上，
        # 明说它被丢掉，免得把续算当成和连续跑一样。只看键名、不读数组：这一路不用它，
        # 补偿项不合格也不该拦住这次续算（sol 第 42 轮复审）
        if io.has_comp(args.restart):
            print("note: the restart checkpoint holds a compensation term; this run does not "
                  "use it, it is dropped")
    # 起点的状态必须合法（2026-12-12 起）：初场和续算重建出来的都在这里查，坏状态不预热、不推进。
    # 先转成目标精度、再查实际交给求解器的那一份内区，然后才报 CFL、预热、推进：FP64 下合法、转成
    # FP32 后内能归零的状态要在这里拦住（Astra 第 53 轮）。守恒量这一遍在显卡上按实际推进的精度核
    # 通量分裂的热力学（src/ana.py 的 invalid_point）：和存盘前复查的是同一个判据（sol 第 53 轮）。
    for block in started.blocks:
        bad = invalid_point(cons[block.name][block.grid.inner()], conservative=True,
                            gamma=started.params.gamma)
        if bad is not None:
            raise SetupError(
                f"initialization failed: the state of block {block.name} is invalid {bad}; "
                f"rho and the internal energy must be finite and positive")
    _report_cfl(cons, started.blocks, started.params, args.dt)
    compile_started = time.time()
    _warm_up(started.step_once, cons, args.dt, args, t, started.where, inlet=started.inlet,
             comp=comp)
    # 所有编译都在预热那一步完成（见 _warm_up）：它花的时间就是编译耗时，打出来（jisen 2026-12-04 定）
    print(f"compile-time={time.time() - compile_started:.2f}s")
    return replace(started, cons=cons, t=t, step=step, comp=comp,
                   total_steps=step + io.steps_to_end(t, args.end_time, args.dt))


def run(case: Case, *, boundary=None, source=None) -> None:
    """从头算到尾。命令行和测试用；库接口要拿流场，走 :func:`start` 和 :func:`advance`。"""
    for _ in advance(start(case, boundary=boundary, source=source)):
        pass


def _print_restart(args, t, step, messages):
    print(f"restart: file={args.restart} step={step} t={t}")
    for message in messages:
        print(f"note: {message}")
    if getattr(args, "specificboundary", None):
        print("note: with a special boundary script attached, the restarted run is not "
              "guaranteed to agree within tolerance with an uninterrupted run")


def _report_cfl(cons, blocks, params, dt):
    """报告起点的对流 CFL 数。续算以后才算；只报告，不改步长。算的是初场或检查点内区的状态（入口
    剖面和壁面点在首个右端项里才写）。只有一块时直接用那唯一的一项（没求解的方向是 NaN，输出里
    是短横线）；多块每个方向先在各块里取最大，再跨块取最大。"""
    parts = [convective_cfl(cons[block.name], block.grid, params, block.metrics, block.dxs,
                            dt, block.axes)
             for block in blocks]
    print(cfl_report(parts[0] if len(blocks) == 1 else largest_cfl(parts)))


def _device_line() -> str:
    """启动信息的第一行：计算设备的型号。"""
    return f"device={jax.devices()[0].device_kind}"


def _warm_up(step_once, cons, dt, args, t, where, inlet=None, comp=None):
    """进循环以前先用起点状态空走一步、结果丢掉：所有编译都在这一步完成，编译出的错和第一步
    跑出来的错分得开。起点各拷一份再交出去：单块的整步 jit 会把输入的缓冲捐掉。两边都在续算、
    报 CFL 以后从实际起点预热（jisen 2026-12-02 定）。数字滤波的运行把入口的状态原样传给
    step_once（整步的 jit 不捐它，推进返回新的一份，原来那份不动），返回的新状态丢掉：预热
    不能推进真实的状态。``comp`` 是「FP32 状态 + 补偿阶段更新」的补偿项，同样各拷一份。"""
    try:
        fresh = {name: jnp.array(q) for name, q in cons.items()}
        if comp is None:
            if inlet is None:
                step_once(fresh, dt)
            else:
                step_once(fresh, dt, inlet)
        else:
            fresh_comp = {name: jnp.array(c) for name, c in comp.items()}
            if inlet is None:
                step_once(fresh, fresh_comp, dt)
            else:
                step_once(fresh, fresh_comp, dt, inlet)
    except Exception as exc:
        raise RuntimeExecutionError(
            "runtime error (RHS warm-up): "
            f"case={args.case} step=0 t={t} dt={dt} {where} "
            f"original exception={type(exc).__name__}: {exc}") from exc


def _start_single(args, state) -> StartedRun:
    """内置网格的装配：校验、装配整步、启动信息。``state`` 是 ``init.prepare`` 的结果。交回的
    ``StartedRun`` 停在起点上（t=0、step=0，``total_steps`` 还是 0）：
    续算、报 CFL、预热和终点的步号由 :func:`start` 统一做。"""
    check_output_intervals(args)
    case, desc = state.case, state.desc
    grid, params = desc.grid, case["params"]

    try:
        kernels = single_kernels(state)
        stepper = multiblock.whole_step(kernels)
    except Exception as exc:
        raise RuntimeExecutionError(
            "runtime error (building RHS): "
            f"case={args.case} step=0 t=0 dt={args.dt} "
            f"grid={grid.ni}x{grid.nj}x{grid.nk} "
            f"original exception={type(exc).__name__}: {exc}") from exc

    if args.dt is None or not (np.isfinite(args.dt) and args.dt > 0.0):
        raise runtime_config.ConfigError(runtime_config.blame(
            getattr(args, "config_sources", None), "dt",
            "a fixed dt must be given explicitly and be a positive finite number"))
    check_end_time(args)
    dt_mode = f"fixed({args.dt})"
    effective_viscous = bool(args.viscous or case.get("needs_viscous", False))
    prefix = getattr(args, "out_prefix", None) or args.case
    # 启动信息一项或一组一行（jisen 2026-12-04 定），第一行是计算设备的型号
    print("\n".join([
        _device_line(),
        f"case={args.case} grid={grid.ni}x{grid.nj}x{grid.nk} (ni/nj/nk)",
        f"scheme={args.scheme} viscous={args.viscous}"
        f"{'' if args.viscous == effective_viscous else '(effective)'}"
        f" vis-order={args.vis_order} precision={config.precision_name()}",
        f"Re={params.Re} Ama={params.Ama} Ref_T={params.Ref_T} Pr={params.Pr}",
        f"metrics={'on' if desc.has_metrics else 'off(Ajac=1)'}",
        f"dt-mode={dt_mode} out-prefix={prefix}",
        f"config={runtime_config.config_origin(args)}"]))
    _warn_forced_viscous(args, case, effective_viscous)
    if effective_viscous and args.ref_t is None:
        print(REF_T_WARNING)
    if effective_viscous and case.get("viscous_convention_note"):
        print(f"WARNING: {case['viscous_convention_note']}")

    mesh = io.mesh_meta(grid)                       # 内置网格：格式 builtin，启动和存盘不打开文件
    listing = {"blocks": [{"name": "b0", "size": [grid.ni, grid.nj, grid.nk]}]}
    return StartedRun(
        args=args, blocks=kernels.blocks, params=params,
        # 起点拷一份自己的：推进时整步的 jit 会把起点的缓冲捐出去，算例里存的那一份不能动它
        # （库接口拿同一个算例反复算，每次都要用它）
        cons={"b0": jnp.array(state.cons0)}, t=0.0, step=0, total_steps=0, prefix=prefix,
        step_once=(_compensated_single(stepper, "b0") if config.state_fp32()
                   else lambda q, dt: {"b0": stepper(q["b0"], dt)}),
        diagnose_template="",
        checkpoint_mesh=mesh, checkpoint_listing=listing, checkpoint_ni=grid.ni,
        mesh_identity=None,          # 内置网格没有坐标：算例名和尺寸已经把它定死
        effective_viscous=effective_viscous, where=f"grid={grid.ni}x{grid.nj}x{grid.nk}")


def _start_multi(args, setup, boundary, source=None) -> StartedRun:
    """CGNS 网格的装配：装配各块、挂回调、编译、启动信息。精度在这里设置（建任何 JAX 数组以前）；放行
    校验和拓扑校验（:func:`multiblock.enter`）在它之前，不受精度开关影响。``boundary`` 是库的边界
    函数（每块一次，只许改本块物理面的窗口，见 :func:`multiblock.attach_boundaries`），``source``
    是库的源项函数（只有一块的网格收），命令行都不传。

    只有一块时不读网格旁边的旁记：按自己的尺寸当整块，检查点的清单里没有位置；块集照旧走整步
    jit、捐出缓冲（:func:`multiblock.whole_step`）。交回的 ``StartedRun`` 停在起点上：续算、报
    CFL、预热和终点的步号由 :func:`start` 统一做。
    """
    one_block = len(setup.topology.zones) == 1
    if source is not None and not one_block:    # 多块不收源项：装配、加载脚本以前就拒
        raise SetupError("source= is only supported on a mesh with one block (a built-in "
                         "mesh or a CGNS file with one zone)")
    init.configure_runtime(args)
    try:
        whole = None if one_block else multiblock._global_sizes(args.mesh)
        built = multiblock.build_blocks(setup.topology, args, whole)
        script = getattr(args, "specificboundary", None)
        if script and boundary is not None:
            raise SetupError("the special boundary script in the config and the library boundary "
                             "function cannot be used together: remove specificboundary, or do "
                             "not pass boundary")
        if boundary is not None and not callable(boundary):
            raise SetupError(f"boundary must be a function boundary(q, info), got {boundary!r}")
        if script:
            built = multiblock.attach_script_boundaries(built, setup.topology, args)
        elif boundary is not None:
            built = multiblock.attach_boundaries(built, setup.topology, boundary)
        if source is not None:
            built = multiblock.attach_source(
                built, _source_adapter(source, multiblock.single_zone_info(setup.topology)))
        # external_flow 不强制粘性，生效的粘性就是 args.viscous；导数的阶数与内置网格同一张表
        vis_order = multiblock.CD_ORDER[args.vis_order] if args.viscous else None
        kernels = multiblock.compile_blocks(built, setup.flux_scale, vis_order, args.scheme)
    except mesh_cgns.CgnsError as exc:       # 交换表建完后的自检
        raise SetupError(f"the CGNS mesh failed validation: {exc}") from exc
    except runtime_config.ConfigError:
        raise                                # 入口剖面的问题：照配置错误报
    except SetupError:
        raise                                # 特殊边界脚本加载、入口校验的错：原样报
    except Exception as exc:
        raise SetupError(f"CGNS mesh assembly failed: {exc}") from exc
    params = physical_params(args)
    prefix = getattr(args, "out_prefix", None) or args.case
    listing = multiblock._block_list(built.blocks,
                                     None if one_block else multiblock._sidecar(args.mesh))
    # 启动信息一项或一组一行（jisen 2026-12-04 定），第一行是计算设备的型号
    lines = [
        _device_line(),
        f"case={args.case} blocks={len(built.blocks)}",
        f"scheme={args.scheme} viscous={vis_order is not None} precision={config.precision_name()}",
        f"flux_scale={tuple(setup.flux_scale)}"]
    if vis_order is not None:
        lines.append(f"vis-order={args.vis_order} Re={params.Re} Ama={params.Ama} "
                     f"Ref_T={params.Ref_T} Pr={params.Pr}")
    lines += [f"dt-mode=fixed({args.dt}) out-prefix={prefix}",
              f"config={runtime_config.config_origin(args)}"]
    print("\n".join(lines))
    if kernels.digital is not None:
        # 数字滤波的运行多打一行（V1.0 计划 Step 7）：半宽按截断误差自适应，启动时打出来
        print(f"digital-filter: half={kernels.digital.plan.half} u0={kernels.digital.plan.u0} "
              f"temperature={kernels.digital.temperature} seed={args.digitalfilter_seed} "
              f"initial={getattr(args, 'digitalfilter_initial', 0.0)} "
              f"target={args.digitalfilter_target}")
    if vis_order is not None and args.ref_t is None:
        print(REF_T_WARNING)

    if one_block:
        [block] = built.blocks
        stepper = multiblock.whole_step(kernels)
        # 起点拷一份自己的：推进时整步的 jit 会把起点的缓冲捐出去，装配里存的那一份不能动它
        cons0 = {block.name: jnp.array(block.cons0)}
        if config.state_fp32():
            step_once = _compensated_single(stepper, block.name,
                                            digital=block.execution.digital is not None)
        elif block.execution.digital is None:
            step_once = lambda q, dt: {block.name: stepper(q[block.name], dt)}  # noqa: E731
        else:
            # 数字滤波：整步的 jit 多拿一个入口的状态，返回 (场, 新状态, 各行的最小温度)
            def step_once(q, dt, inlet):
                field, new_inlet, cold = stepper(q[block.name], dt, inlet)
                return {block.name: field}, new_inlet, cold
    else:
        cons0 = {block.name: block.cons0 for block in built.blocks}
        step_once = (_compensated_multi(kernels) if config.state_fp32()
                     else lambda q, dt: multiblock.solve_step(kernels, q, dt, lean=True).final)  # noqa: E731
    return StartedRun(
        args=args, blocks=built.blocks, params=params,
        cons=cons0, t=0.0, step=0, total_steps=0,
        prefix=prefix, step_once=step_once,
        diagnose_template="{name}: ",
        checkpoint_mesh={"format": "cgns", "file": args.mesh},
        checkpoint_listing=listing, checkpoint_ni=None,
        mesh_identity=io.mesh_identity(setup.topology.zones),
        effective_viscous=bool(args.viscous), where=f"blocks={len(built.blocks)}",
        digital=kernels.digital)
