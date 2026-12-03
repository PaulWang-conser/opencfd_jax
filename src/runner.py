"""启动：选网格、建算例、装配、启动信息、续算、预热。命令行和库接口共用这一份。

V1.0 计划 Step 3 之后的入口合并（sol 第 12 轮的设计，jisen 2026-12-02 定）。三步：

- :func:`select_mesh` 只用 zone 元数据判定走单块还是多块，并做多块的放行校验（实现在
  :func:`multiblock.enter`）；
- :func:`prepare` 建算例：单块马上建好 ``InitState`` 和给边界函数的 ``MeshInfo``；多块只存校验过的
  拓扑和参考尺度，运行时再装配。返回 :class:`Case`；
- :func:`start` 给这一次运行做准备：装配（两边各一个私有函数）、打印启动信息，然后是两边同一段的
  续算、报 CFL、预热，返回 :class:`advance.StartedRun`。

推进只有 :func:`advance.run` 一份。启动里单块和多块还差的几处收在 :func:`_start_single` 和
:func:`_start_multi` 两个私有函数里：装配（内置算例、单 zone CGNS 走 ``init.prepare →
build_single``，多块走 ``build_blocks``）、一步的包装（单块整步 jit 并捐出缓冲）、启动信息的格式、
检查点的布局。回调（库的边界函数、特殊边界脚本）两边走 :mod:`multiblock` 里同一段挂载，签名和
写权都一样（V1.0 计划 Step 3.5）。续算、报 CFL、预热、定终点的步号只在 :func:`start` 里写一遍，
两边都从实际起点预热（jisen 2026-12-02 定）。装配的合并留给 Step 3.5 的后面几小步。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import jax.numpy as jnp
import numpy as np

from . import config, init, io, mesh_cgns, multiblock, runtime_config
from .advance import StartedRun
from .advance import run as advance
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

    单块：``state`` 是 ``InitState``，``info`` 是给边界函数的 ``MeshInfo``——网格文件给的网格才有，
    内置网格没有坐标，``info`` 是 ``None``。多块：``state`` 和 ``info`` 都是 None，``setup`` 里是
    校验过的拓扑和参考尺度（``MultiSetup``），运行时再装配。
    """

    args: object
    state: object
    info: object
    setup: object = None


# ---- 选网格、建算例 ----

def select_mesh(args):
    """入口判定与放行校验：None 是单块，否则是多块的 ``MultiSetup``。实现在 :func:`multiblock.enter`。"""
    return multiblock.enter(args)


def prepare_state(args):
    """建单块的算例。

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

    单块的 ``MeshInfo`` 要有坐标才建得起来：网格文件给的网格有，内置网格没有（度量是解析的），
    那样的算例不收库的边界函数和源项函数（:func:`_single_state`）。
    """
    if selection is not None:
        return Case(args=args, state=None, info=None, setup=selection)
    state = prepare_state(args)
    desc = state.desc
    info = (multiblock.single_info(desc.grid, desc.coords, desc.faces)
            if desc.coords is not None else None)
    return Case(args=args, state=state, info=info)


# ---- 单块的装配 ----

def single_kernels(state):
    """单块的求解函数：把算例装成“一块、没有接口”的块集，和多块用同一份内核（``multiblock.solve_step``）。

    网格、步长、求解方向、度量和边界执行器都取自 ``state``；体积力和库的 ``source=`` 装在块上
    （``multiblock.build_single``）。参考尺度按单块的规则自动算（直角网格是 ``None``，保留原来的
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
    """单块的整步：:func:`single_kernels` 的求解函数整个编成一个 jit、捐出输入的缓冲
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

def _with_boundary(case, boundary):
    """把库的边界函数装进边界执行器（常规的边界处理之后调用），返回带着它的算例状态。
    和多块走同一个 ``multiblock.attach_boundaries``（``topology`` 是 ``None`` 就是单块）。"""
    if boundary is None:
        return case.state
    if not callable(boundary):
        raise SetupError(f"boundary must be a function boundary(q, info), got {boundary!r}")
    if getattr(case.args, "specificboundary", None):
        raise SetupError("the special boundary script in the config and the library boundary "
                         "function cannot be used together: remove specificboundary, "
                         "or do not pass boundary")
    built = multiblock.attach_boundaries(multiblock.build_single(case.state), None, boundary)
    return replace(case.state, execution=built.blocks[0].execution)


def _single_state(case, boundary, source):
    """单块的算例状态：先装边界函数，再装源项。

    两步都从上一级的结果出发（sol 第 6 轮）：从原始的 ``case.state`` 另起一份装源项，会把刚装
    的边界函数丢掉。源项装在 ``CaseSpec.source`` 上；公开的算例（``external_flow``、内置平板）
    自己不带这一项，``apply_forcing`` 的均匀体积力照常生效。

    用户的 ``source(q, info)`` 返回五个守恒变量的增量：形状必须和 ``q`` 相同，这里显式查——
    能广播的形状（比如 ``(5, 1, nj+8, 1)``）JAX 会不声不响地加上去。返回值归一到 ``q.dtype``：
    不让别的类型的数组把右端项提升精度，剖面在 FP32 算例里也按 FP32 加。形状不对在第一次
    取步、右端项预热时抛 ``ValueError``，外面套着 ``RuntimeExecutionError``。
    """
    if (boundary is not None or source is not None) and case.info is None:
        raise SetupError("the boundary and source functions need a mesh with coordinates (a CGNS "
                         "mesh); the built-in mesh has none")
    state = _with_boundary(case, boundary)
    if source is None:
        return state
    if not callable(source):
        raise SetupError(f"source must be a function source(q, info), got {source!r}")
    info = case.info

    def adapted(q):
        got = jnp.asarray(source(q, info), dtype=q.dtype)
        if got.shape != q.shape:
            raise ValueError(
                f"source(q, info) must return the conservative increment with the shape of q "
                f"{tuple(q.shape)}, got {tuple(got.shape)}")
        return got

    return replace(state, case=replace(state.case, source=adapted))


def _single_only(case, source):
    """多块网格不收源项：启动就报。"""
    if source is not None and case.setup is not None:
        raise SetupError("source= is only supported on the single-block path")


# ---- 启动 ----

def check_output_intervals(args):
    """显示、存盘的间隔必须是正数。单块的命令行在选定单块以后、建算例以前查（``main.run``），
    库接口在启动时查：两处的时点同合并以前。"""
    for name in ("kstep_show", "kstep_save"):
        if getattr(args, name, 0) <= 0:
            raise runtime_config.ConfigError(runtime_config.blame(
                getattr(args, "config_sources", None), name,
                f"output interval {name} must be a positive number, got {getattr(args, name)}"))


def start(case: Case, *, boundary=None, source=None) -> StartedRun:
    """给这一次运行做准备，从装配做到推进以前。

    ``boundary`` 是库的边界函数，``source`` 是库的源项函数（只收单块），命令行都不传。装配两边不同，
    各走 :func:`_start_single`、:func:`_start_multi`，交回来的是停在起点上的 ``StartedRun``；从这里
    往后两边是同一段：续算、提示、报告 CFL、从实际起点预热、定终点的步号。
    """
    args = case.args
    if case.setup is None:
        started = _start_single(args, _single_state(case, boundary, source))
    else:
        _single_only(case, source)
        started = _start_multi(args, case.setup, boundary)
    cons, t, step = started.cons, 0.0, 0
    if getattr(args, "restart", None):            # 给了空字符串也算没给，从头算
        cons, t, step, messages = io.restore_run(
            args, started.blocks, started.params, single=case.setup is None,
            mesh=started.checkpoint_mesh)
        # 续出来的起点是 NumPy 数组，留在主机上，不提前上传：多块逐段的 jit 不捐缓冲，传上去只是白占
        # 显存；单块第一次取步时才传上去，那份缓冲被整步的 jit 捐掉（sol 第 14 轮）
        _print_restart(args, t, step, messages)
    _report_cfl(cons, started.blocks, started.params, args.dt)
    _warm_up(started.step_once, cons, args.dt, args, t, started.where)
    return replace(started, cons=cons, t=t, step=step,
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
    剖面和壁面点在首个右端项里才写）。单块直接用唯一那一项（没求解的方向是 NaN，输出里是短横线）；
    多块每个方向先在各块里取最大，再跨块取最大。"""
    parts = [convective_cfl(cons[block.name], block.grid, params, block.metrics, block.dxs,
                            dt, block.axes)
             for block in blocks]
    print(cfl_report(parts[0] if len(blocks) == 1 else largest_cfl(parts)))


def _warm_up(step_once, cons, dt, args, t, where):
    """进循环以前先用起点状态空走一步、结果丢掉：所有编译都在这一步完成，编译出的错和第一步
    跑出来的错分得开。起点各拷一份再交出去：单块的整步 jit 会把输入的缓冲捐掉。两边都在续算、
    报 CFL 以后从实际起点预热（jisen 2026-12-02 定）。"""
    try:
        step_once({name: jnp.array(q) for name, q in cons.items()}, dt)
    except Exception as exc:
        raise RuntimeExecutionError(
            "runtime error (RHS warm-up): "
            f"case={args.case} step=0 t={t} dt={dt} {where} "
            f"original exception={type(exc).__name__}: {exc}") from exc


def _start_single(args, state) -> StartedRun:
    """单块的装配：校验、装配整步、启动信息。``state`` 是 ``init.prepare`` 的结果（库接口带着边界
    函数、源项时是改过的）。交回的 ``StartedRun`` 停在起点上（t=0、step=0，``total_steps`` 还是 0）：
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
    print(f"case={args.case} grid={grid.ni}x{grid.nj}x{grid.nk} "
          f"(ni/nj/nk) "
          f"scheme={args.scheme} "
          f"viscous={args.viscous}"
          f"{'' if args.viscous == effective_viscous else '(effective)'}"
          f" vis-order={args.vis_order} "
          f"precision={config.precision_name()} "
          f"Re={params.Re} Ama={params.Ama} Ref_T={params.Ref_T} Pr={params.Pr} "
          f"metrics={'on' if desc.has_metrics else 'off(Ajac=1)'} "
          f"dt-mode={dt_mode} out-prefix={prefix} "
          f"config={runtime_config.config_origin(args)}")
    _warn_forced_viscous(args, case, effective_viscous)
    if effective_viscous and args.ref_t is None:
        print(REF_T_WARNING)
    if effective_viscous and case.get("viscous_convention_note"):
        print(f"WARNING: {case['viscous_convention_note']}")

    # zone 的原名是读网格时记下的（``desc.zone``）：启动和存盘都不再打开网格文件
    mesh = io.mesh_meta(args, grid, zone=desc.zone)
    listing = {"blocks": [{"name": mesh["zone"] or "b0",
                           "size": [grid.ni, grid.nj, grid.nk]}]}
    return StartedRun(
        args=args, blocks=kernels.blocks, params=params,
        # 起点拷一份自己的：推进时整步的 jit 会把起点的缓冲捐出去，算例里存的那一份不能动它
        # （库接口拿同一个算例反复算，每次都要用它）
        cons={"b0": jnp.array(state.cons0)}, t=0.0, step=0, total_steps=0, prefix=prefix,
        step_once=lambda q, dt: {"b0": stepper(q["b0"], dt)}, diagnose_template="",
        checkpoint_mesh=mesh, checkpoint_listing=listing, checkpoint_ni=grid.ni,
        effective_viscous=effective_viscous, where=f"grid={grid.ni}x{grid.nj}x{grid.nk}")


def _start_multi(args, setup, boundary) -> StartedRun:
    """多块的装配：装配各块、挂回调、编译、启动信息。精度在这里设置（建任何 JAX 数组以前）；放行
    校验（:func:`select_mesh`）在它之前，不受精度开关影响。``boundary`` 是库的边界函数（每块一次，
    只许改本块物理面的窗口，见 :func:`multiblock.attach_boundaries`），命令行不传。交回的
    ``StartedRun`` 停在起点上：续算、报 CFL、预热和终点的步号由 :func:`start` 统一做。"""
    init.configure_precision(args)
    whole = multiblock._global_sizes(args.mesh)
    try:
        built = multiblock.build_blocks(setup.topology, args, whole)
        script = getattr(args, "specificboundary", None)
        if script and boundary is not None:
            raise SetupError("the special boundary script in the config and the library boundary "
                             "function cannot be used together: remove specificboundary, or do "
                             "not pass boundary")
        if script:
            built = multiblock.attach_script_boundaries(built, setup.topology, args)
        elif boundary is not None:
            built = multiblock.attach_boundaries(built, setup.topology, boundary)
        # external_flow 不强制粘性，生效的粘性就是 args.viscous；导数的阶数与单块同一张表
        vis_order = multiblock.CD_ORDER[args.vis_order] if args.viscous else None
        kernels = multiblock.compile_blocks(built, setup.flux_scale, vis_order, args.scheme)
    except mesh_cgns.CgnsError as exc:       # 交换表建完后的自检
        raise SetupError(f"the multi-block mesh failed validation: {exc}") from exc
    except runtime_config.ConfigError:
        raise                                # 入口剖面的问题：照配置错误报
    except SetupError:
        raise                                # 特殊边界脚本加载、入口校验的错：原样报
    except Exception as exc:
        raise SetupError(f"multi-block mesh assembly failed: {exc}") from exc
    params = physical_params(args)
    prefix = getattr(args, "out_prefix", None) or args.case
    listing = multiblock._block_list(built.blocks, multiblock._sidecar(args.mesh))
    print(f"case={args.case} blocks={len(built.blocks)} scheme={args.scheme} "
          f"viscous={vis_order is not None} precision={config.precision_name()} "
          f"flux_scale={tuple(setup.flux_scale)} dt-mode=fixed({args.dt}) "
          f"out-prefix={prefix} "
          f"config={runtime_config.config_origin(args)}")
    if vis_order is not None:
        print(f"vis-order={args.vis_order} Re={params.Re} Ama={params.Ama} "
              f"Ref_T={params.Ref_T} Pr={params.Pr}")
        if args.ref_t is None:
            print(REF_T_WARNING)

    return StartedRun(
        args=args, blocks=built.blocks, params=params,
        cons={block.name: block.cons0 for block in built.blocks}, t=0.0, step=0, total_steps=0,
        prefix=prefix, step_once=lambda q, dt: multiblock.solve_step(kernels, q, dt).final,
        diagnose_template="{name}: ",
        checkpoint_mesh={"format": "cgns", "file": args.mesh},
        checkpoint_listing=listing, checkpoint_ni=None,
        effective_viscous=bool(args.viscous), where=f"blocks={len(built.blocks)}")
