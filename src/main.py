"""正式运行入口（对应 OCFD_NS_Solver.cu 的 NS_solver_real 主循环）。

用法（从工作区根目录运行，当前源码包路径为 opencfd_jax.src）：
    python -m opencfd_jax.src.main --case sod --ni 256 --scheme UP7 --end-time 0.2
    python -m opencfd_jax.src.main --case tg  --ni 64  --scheme UP7 --end-time 0.5 --Re 50
    python -m opencfd_jax.src.main --case poiseuille --ni 32 --nj 64 --p-grad 0.1 \
        --Re 100 --end-time 2.0 --viscous

主循环对齐原码：每步 dt_fn → RK3（+forcing）→ 每 Kstep_show 同步打印诊断
（ana_residual/NAN）→ 每 Kstep_save 存 npz
步一次（整步级，非每子步）。除打印/存盘步外不阻塞 host。
"""

import argparse
import os
import sys
import time

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from . import boundary, config, init, io, multiblock, runtime_config
from .ana import check_nan, diagnostic_line
from .cases import apply_forcing
from .errors import RuntimeExecutionError, SetupError
from .mesh_data import from_case
from .solver import cfl_report, convective_cfl, flux_scales_for, inviscid_rhs, rk3_step
from .viscous import viscous_rhs


def build_rhs(case, args, execution=None):
    """根据算例和命令行参数构造单个 RK 子步的右端项函数 ``L(q)``。

    返回的 JIT 函数依次组合物理边界、无粘通量散度、可选粘性项、通用体积力
    和算例的源项（内置槽道的体积力，或库的 ``source=`` 装进来的源项函数，见 ``library._single_state``），
    但不推进流场。激波滤波属于整步后处理，不在这个函数内。
    """
    desc = from_case(case)
    if execution is None:
        execution = boundary.build_execution(case, desc)
    grid = desc.grid
    gamma = case["gamma"]
    params = case["params"]
    bcs = execution.bcs
    dxs = desc.dxs
    axes = desc.axes

    weno_tv = None
    if args.scheme == "WENO7-SYMBO" and args.weno_tv:
        from .schemes import WENO7_TV_LIMITER_DEFAULT, WENO7_TV_MAX_DEFAULT
        weno_tv = (WENO7_TV_LIMITER_DEFAULT, WENO7_TV_MAX_DEFAULT)

    vis_order = {"CD6": 6, "CD8": 8}[args.vis_order]
    src = case.get("source")
    metrics = desc.metrics
    # 边界带由每侧 face 决定；仅在执行配置缺席时回落到旧字段。
    dif_bound = execution.band if execution.band is not None else desc.dif_bound
    dif_axis_map = desc.dif_axis_map
    farfield = execution.farfield
    faces = execution.faces
    # CGNS 单块口径下 JAX/OCFD 分裂通量的单位比（另两轴 (N-1) 乘积）；
    # 直角与 .in 网格口径返回 None，维持原 epsilon。
    flux_scale = flux_scales_for(grid, dxs, metrics)

    def rhs(q):
        """计算当前 RK 子步状态 ``q`` 的总右端项 ``du = L(q)``。"""
        # 边界点赋值 → 周期/鬼层处理 → 特殊回调。
        q = execution.prepare(q)
        du = inviscid_rhs(q, grid, gamma=gamma, bcs=bcs, axes=axes, dx=dxs,
                          scheme=args.scheme, weno_tv=weno_tv, metrics=metrics,
                          dif_bound=dif_bound, zero_state_ghosts=False,
                          dif_axis_map=dif_axis_map, farfield=farfield,
                          faces=faces, fill_state_halos=False,
                          flux_scale=flux_scale)
        if args.viscous or case.get("needs_viscous", False):
            # viscous 的 dxs 是导数步长，必须全部合法
            du = du + viscous_rhs(q, grid, params, bcs, axes=axes, dx=dxs,
                                  order=vis_order, metrics=metrics,
                                  dif_bound=dif_bound,
                                  zero_state_ghosts=False,
                                  dif_axis_map=dif_axis_map,
                                  boundary_execution=execution,
                                  farfield=farfield, faces=faces,
                                  fill_state_halos=False)
        du = du + apply_forcing(case, q)
        if src is not None:
            # 算例的源项：内置 channel 的体积力（IBC=200，channel_body_force_kernel），
            # 或库装进来的 source 回调
            du = du + src(q)
        return du

    return jax.jit(rhs)


def build_parser(explicit_only=False):
    """构造命令行解析器。

    ``explicit_only=True`` 时所有选项的缺省值改为 ``SUPPRESS``，用于区分
    “用户显式给了这个参数”与“参数取了缺省值”，从而让 JSON 配置只在用户
    没有显式覆盖时生效。两套解析器共用同一份参数定义，避免默认值漂移。
    """
    p = argparse.ArgumentParser(description="opencfd_jax runner")

    def add(*names, **kwargs):
        if explicit_only:
            kwargs["default"] = argparse.SUPPRESS
        p.add_argument(*names, **kwargs)

    add("--config", default=None,
        help="input.json run config; explicit CLI arguments take precedence over JSON")
    add("--case", default="sod",
        choices=runtime_config.CASE_NAMES)
    add("--plate-x0", type=float, default=0.05)
    add("--plate-x1", type=float, default=0.25)
    add("--plate-h", type=float, default=0.12)
    add("--plate-dif-bound", default=None,
        help="explicit six DIF_BOUND switches; default depends on the case: plate uses the OCFD "
             "setting "
             "0 0 0 0 1 0, others derive them from the face kind")
    add("--specificboundary", default=None,
        help="name of a script under src/special_boundaries/ (mutually exclusive with plate and "
             "channel)")
    add("--inflow-profile", default=None,
        help="inflow profile file (OCFD 1D format: header on the first line, then y rho u v T), "
             "matching the mesh points along j one for one; "
             "required when the external_flow mesh has an inflow face (BCInflow), must be left out "
             "when it has none"
             " (JSON key boundary.inflow_profile); the built-in plate uses the free stream "
             "constants when it is left out"
             " (JSON key case.inflow_profile)")
    add("--tw", type=float, default=None,
        help="wall temperature (non-dimensional, the Tw of the IBC wall in the original code); "
             "default: same temperature as the free stream")
    add("--outlet-ghost", dest="boundary_outlet_ghost", default=None,
        choices=runtime_config.OUTLET_GHOSTS,
        help="ghost layer of the outflow state: keep = keep the old values (original code "
             "convention, default); copy = zero-gradient extrapolation"
             " (diagnostic use; deviates from bitwise agreement with the original code)")
    add("--mesh-format", default=None, choices=runtime_config.MESH_FORMATS,
        help="mesh format: builtin (built-in mesh of the program) or cgns (CGNS/HDF5 file, "
             "single-block or multi-block)")
    add("--mesh", default=None,
        help="CGNS/HDF5 mesh path; read as cgns by default when given, may be a multi-zone file")
    add("--cgns-zone", default=None,
        help="read only this one zone of the CGNS file (single-block path); when not given, all "
             "zones in the file are read"
             " and more than one takes the multi-block path")
    add("--ni", type=int, default=256, help="number of grid points in the i direction")
    add("--nj", type=int, default=64, help="number of grid points in the j direction")
    add("--nk", type=int, default=4, help="number of grid points in the k direction")
    add("--scheme", default="UP7",
        choices=runtime_config.SCHEMES)
    add("--flux-scale", type=float, nargs=3, default=None, metavar=("SX", "SY", "SZ"),
        help="three-axis reference scale for the epsilon scaling (one number each for i, j, k): "
             "the product of the "
             "other two axes' (N-1) of the equivalent whole block's global vertex count, 100x40x40 "
             "gives 1521 3861 3861;"
             " required for multi-block meshes, JSON key numerics.flux_scale")
    add("--dt", type=float, default=None,
        help="fixed time step (required; CFL adaptation is no longer offered)")
    add("--weno-tv", action="store_true",
        help="enable the TV fast path of WENO7-SYMBO (linear weights in smooth regions)")
    add("--no-weno-tv", action="store_true",
        help="explicitly turn off the TV fast path of WENO7-SYMBO (overrides true from JSON)")
    add("--end-time", type=float, default=0.2)
    add("--end-step", type=int, default=10 ** 9)
    add("--Re", type=float, default=1.0e3)
    add("--Ama", type=float, default=0.1)
    add("--ref-t", type=float, default=None,
        help="dimensional reference temperature (K), the T_REF of the original code's in file"
             " (default 288.15 K, the same as the default of the original code's read_parameters)")
    add("--pr", type=float, default=0.7, help="Prandtl number (PR in the original code)")
    add("--vis-order", default="CD6", choices=runtime_config.VIS_ORDERS,
        help="derivative scheme of the viscous terms (SCHEME_VIS in the original code)")
    add("--forcing-work", default="on", choices=["on", "off"],
        help="whether the body force contributes the energy source rho*u*G (the original code's "
             "channel module has no such term;"
             " use off for comparison against the original code; the physical default of run is "
             "on)")
    add("--p-grad", type=float, default=0.1,
        help="poiseuille body force (per unit mass)")
    add("--viscous", action="store_true")
    add("--no-viscous", action="store_true",
        help="explicitly turn off the viscous terms (overrides true from JSON; channel/poiseuille "
             "still force viscosity)")
    add("--kstep-show", type=int, default=50)
    add("--kstep-save", type=int, default=500)
    add("--restart", default=None,
        help="restart from this checkpoint (the current format, or the older single-block format);"
             " when not given, start from the initial field")
    add("--out-dir", default="output")
    add("--fp64", action="store_true",
        help="FP64 (now the default, kept only for compatibility with old commands)")
    add("--fp32", action="store_true",
        help="switch to FP32 (for performance benchmarks only; not for comparison against the "
             "original code or verification)")
    return p


_NEGATIVE_FLAGS = (("no_viscous", "viscous"),
                   ("no_weno_tv", "weno_tv"))


def resolve_cli(parsed):
    """把一次显式命令行解析结果整理成配置合并所需的字典。

    负向开关（``--no-*``）在这里折叠成对应布尔参数；互相冲突的显式开关抛 ``ConfigError``。
    返回 ``(config_path, explicit)``。
    """
    explicit = dict(parsed)
    config_path = explicit.pop("config", None)
    if isinstance(explicit.get("flux_scale"), list):      # --flux-scale 给的三个数
        explicit["flux_scale"] = tuple(explicit["flux_scale"])
    for negative, positive in _NEGATIVE_FLAGS:
        if explicit.pop(negative, False):
            if explicit.get(positive):
                raise runtime_config.ConfigError(
                    runtime_config.blame(None, positive, "cannot both be given"))
            explicit[positive] = False
    return config_path, explicit


def _warn_forced_viscous(args, case, effective_viscous):
    """算例声明强制粘性时，显式关闭要如实提示（按 case.needs_viscous，无 case 名）。"""
    if (effective_viscous and not getattr(args, "viscous", False)
            and case.get("needs_viscous", False)):
        print(f"WARNING: {args.case} forces viscosity, the explicit viscous=false does not turn "
              f"off the viscous terms")


def _mesh_meta(args, grid):
    """检查点 ``_meta`` 里的网格一项：格式、文件、所选 zone 的原名和尺寸。"""
    size = [grid.ni, grid.nj, grid.nk]
    if not getattr(args, "mesh", None):
        return {"format": "builtin", "file": "", "zone": "", "size": size}
    from . import mesh_cgns
    return {"format": "cgns", "file": args.mesh,
            "zone": mesh_cgns.zone_title(args.mesh, args.cgns_zone), "size": size}


def _restart(args, state):
    """读检查点，核对网格，给出续算的起点、时间和步号。

    以初场 ``cons0`` 为底，只把内区换成检查点的原始变量换算出的守恒量；鬼胞留初场的，
    再由物理准备按规则填。报错分两类。``ConfigError``：这一次的输出会覆盖这张检查点、
    网格对不上。``SetupError``：检查点读不了、给反了、场放不进这一次的内区。
    先核对网格，再看场放不放得进：新格式的检查点记了网格，换了网格报配置错误；旧检查点
    没记的维度放不进，才报初始化错误。返回 (起点, t, step, 启动时要提示的事)。
    """
    grid, params = state.desc.grid, state.case["params"]
    try:
        meta, blocks, fields = io.load_checkpoint(args.restart, params)
        step, t = io.restart_clock(meta)
    except io.CheckpointError as exc:
        raise SetupError(f"cannot restart from the checkpoint: {exc}") from exc
    if blocks:
        raise SetupError("cannot restart from the checkpoint: it is a multi-block checkpoint, a "
                         "single-block run can only restart from a single-block checkpoint")
    [field] = fields
    prefix = getattr(args, "out_prefix", None) or args.case
    clash = io.clobber_step(args.restart, args.out_dir, prefix, step)
    if clash is not None:
        raise runtime_config.ConfigError(
            f"the restart checkpoint {args.restart} would be overwritten by the file this run "
            f"writes at step {clash}"
            " (the step number in its file name is larger than the one it records); use another "
            "output directory, or move the checkpoint away")
    mesh = _mesh_meta(args, grid)
    problems, unchecked = io.check_mesh(
        meta, args.case, [(mesh["zone"] or None, (grid.ni, grid.nj, grid.nk))])
    if problems:
        raise runtime_config.ConfigError(
            "the restart checkpoint does not match the mesh of this run: " + "; ".join(problems))
    inner = tuple(s.stop - s.start for s in grid.inner()[1:])
    if tuple(field.shape[1:]) != inner:
        raise SetupError(
            "cannot restart from the checkpoint: the field does not fit the interior of this run, "
            "the interior shapes differ, "
            f"the checkpoint has {field.shape[1:]}, this run has {inner}")
    messages = []
    if unchecked:
        messages.append("checkpoint does not record these items; not checked: "
                        + ", ".join(unchecked))
    note = io.legacy_case_note(meta, args.case)
    if note:
        messages.append(note)
    dtype = np.asarray(state.cons0).dtype
    if field.dtype != dtype:
        messages.append(f"precision changed: the checkpoint is {field.dtype}, this run is {dtype}, "
                        f"the restarted values will change accordingly")
    start = np.array(state.cons0)
    start[grid.inner()] = np.asarray(io.conservative_of(field.astype(dtype), params))
    return start, float(t), int(step), messages


def run(args):
    """执行一次完整计算：初始化状态、装配 RHS，然后推进、滤波、诊断并存盘。

    ``args`` 通常由 :func:`main` 的命令行解析器生成；计算到 ``end_time`` 或
    ``end_step`` 中任一条件满足时停止。输出只写物理内区，不包含鬼胞。

    单块路径分两段：:func:`start` 做准备，:func:`advance` 推进。库接口（``library.py``）
    走的也是这两段。
    """
    multi = multiblock.enter(args)        # 多块网格的入口判定与放行校验
    if multi is not None:
        return multiblock.run(args, multi)
    for _ in advance(start(args)):
        pass


def prepare_state(args):
    """建算例。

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


def start(args, state=None) -> SimpleNamespace:
    """单块路径的准备：从校验做到推进以前。

    ``state`` 给出时不再建算例（库接口带着边界函数时这样用），其余和命令行同一段代码：装配
    RHS、预热、启动信息、续算的检查点、报告 CFL 数。返回推进要用的东西：``args``、``state``、
    ``rhs``，起点 ``cons``、``t``、``step``，还有 ``grid``、``params``、``prefix`` 和
    ``effective_viscous``。
    """
    for name in ("kstep_show", "kstep_save"):
        if getattr(args, name, 0) <= 0:
            raise runtime_config.ConfigError(runtime_config.blame(
                getattr(args, "config_sources", None), name,
                f"output interval {name} must be a positive number, got {getattr(args, name)}"))
    if state is None:
        state = prepare_state(args)
    case = state.case
    desc = state.desc
    execution = state.execution
    cons = state.cons0
    gamma = 1.4
    grid = desc.grid
    params = case["params"]

    try:
        rhs = build_rhs(case, args, execution=execution)
    except Exception as exc:
        raise RuntimeExecutionError(
            "runtime error (building RHS): "
            f"case={args.case} step=0 t=0 dt={args.dt} "
            f"grid={grid.ni}x{grid.nj}x{grid.nk} "
            f"original exception={type(exc).__name__}: {exc}") from exc
    bcs = execution.bcs

    if args.dt is None or not (np.isfinite(args.dt) and args.dt > 0.0):
        raise runtime_config.ConfigError(runtime_config.blame(
            getattr(args, "config_sources", None), "dt",
            "a fixed dt must be given explicitly and be a positive finite number"))
    dt_mode = f"fixed({args.dt})"
    try:
        rhs(cons)
    except Exception as exc:
        raise RuntimeExecutionError(
            "runtime error (RHS warm-up): "
            f"case={args.case} step=0 t=0 dt={args.dt} "
            f"grid={grid.ni}x{grid.nj}x{grid.nk} "
            f"original exception={type(exc).__name__}: {exc}") from exc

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
        print("WARNING: Ref_T uses the default 288.15 K (air). Ref_T is the dimensional "
              "reference temperature (T_REF of the original code); it only affects the "
              "temperature curve of mu (mu(T=1)=1/Re does not depend on it); for comparison "
              "against the original code, --ref-t must give the same value as the in file.")
    if effective_viscous and case.get("viscous_convention_note"):
        print(f"WARNING: {case['viscous_convention_note']}")

    # 起点拷一份自己的：推进时整步的 jit 会把起点的缓冲捐出去，算例里存的那一份不能动它
    # （库接口拿同一个算例反复算，每次都要用它）
    cons, t, step = jnp.array(state.cons0), 0.0, 0
    if getattr(args, "restart", None):            # 给了空字符串也算没给，从头算
        cons, t, step, messages = _restart(args, state)
        cons = jnp.array(cons)
        print(f"restart: file={args.restart} step={step} t={t}")
        for message in messages:
            print(f"note: {message}")
        if getattr(args, "specificboundary", None):
            print("note: with a special boundary script attached, the restarted run is not "
                  "guaranteed to agree within tolerance with an uninterrupted run")
    # 续算以后才报告。算的是初场或检查点内区的状态（入口剖面和壁面点在首个右端项里才写）；
    # 只报告，不改步长
    print(cfl_report(convective_cfl(cons, grid, params, desc.metrics, desc.dxs, args.dt,
                                    desc.axes)))

    return SimpleNamespace(args=args, state=state, rhs=rhs, cons=cons, t=t, step=step,
                           grid=grid, params=params, prefix=prefix,
                           effective_viscous=effective_viscous)


def advance(started):
    """推进循环，每算完一步交出 ``(step, t, cons)``。诊断和存盘都在这里，命令行和库接口共用。

    交出的 ``cons`` 带鬼胞，到下一步开始以前有效：整步的 jit 把输入的缓冲捐出去了，下一步
    一开始它就不能再用。要留住这一步的流场，先拷走或者换成原始变量（库接口的 ``steps`` 就是
    这么做的）。
    """
    args, grid, params = started.args, started.grid, started.params
    cons, t, step = started.cons, started.t, started.step
    execution, rhs = started.state.execution, started.rhs
    prefix, effective_viscous = started.prefix, started.effective_viscous
    t0 = time.time()
    # 定 dt 时可以 jit 整步 + donate 输入缓冲（省一次全场分配，也把 3 次 RHS
    # dispatch 合成 1 次）。变 dt 时 dt 是参数，仍走同一编译体（不重新编译）。
    step_jit = jax.jit(
        lambda q, dt_: execution.prepare(rk3_step(q, dt_, rhs)),
        donate_argnums=(0,))
    while t < args.end_time and step < args.end_step:
        dt = min(args.dt, args.end_time - t)
        try:
            cons = step_jit(cons, dt)
        except Exception as exc:
            raise RuntimeExecutionError(
                "runtime error (time stepping): "
                f"case={args.case} step={step + 1} t={t} dt={dt} "
                f"grid={grid.ni}x{grid.nj}x{grid.nk} "
                f"original exception={type(exc).__name__}: {exc}") from exc
        t += dt
        step += 1
        if step % args.kstep_show == 0:
            print(diagnostic_line(cons, grid, t, step, time.time() - t0))
        if io.time_to_save(step, args.kstep_save, t >= args.end_time):
            path = f"{args.out_dir}/{io.checkpoint_name(prefix, step)}"
            try:
                io.save_checkpoint(
                    path,
                    {"b0": io.primitive_field(cons, grid, params)},
                    meta=io.checkpoint_meta(args, params, t, step, dt,
                                            viscous=effective_viscous,
                                            mesh=_mesh_meta(args, grid), ni=grid.ni))
            except Exception as exc:
                raise RuntimeExecutionError(
                    "runtime error (saving checkpoint): "
                    f"case={args.case} step={step} t={t} dt={dt} "
                    f"grid={grid.ni}x{grid.nj}x{grid.nk} "
                    f"output path={path} original exception={type(exc).__name__}: {exc}") from exc
        yield step, t, cons
    print(f"done: t={t:.4f}, steps={step}, wall={time.time() - t0:.2f}s")


def _validate_input_paths(args):
    """启动前检查输入文件；避免进入 JIT 后才因缺文件报错。"""
    sources = getattr(args, "config_sources", None)
    if args.dt is None or not (np.isfinite(args.dt) and args.dt > 0.0):
        raise runtime_config.ConfigError(runtime_config.blame(
            sources, "dt", "a fixed dt must be given explicitly and be a positive finite number"))
    if getattr(args, "mesh_format", None) == "cgns" \
            and not getattr(args, "mesh", None):
        raise runtime_config.ConfigError(runtime_config.blame(
            sources, "mesh", "mesh_format=cgns needs --mesh / mesh.file"))
    for name in ("mesh", "restart", "inflow_profile"):
        value = getattr(args, name, None)
        if value and not os.path.isfile(value):
            wrong = ("does not exist or is unreadable" if not os.path.exists(value)
                     else "is not a regular file")
            raise runtime_config.ConfigError(
                f"{runtime_config.where(name, getattr(args, 'case', None))}: "
                f"file {runtime_config.given_by(sources, name)} {wrong}: {value}")


def _make_out_dir(out_dir: str) -> None:
    """建输出目录；建不出来是配置错误。"""
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        entries = ", ".join(runtime_config.origins("out_dir"))
        raise runtime_config.ConfigError(
            f"cannot create the output directory: {out_dir} ({entries}): {exc}") from exc


def main(argv=None):
    """解析命令行与 JSON 配置，创建输出目录，并交给 :func:`run` 执行。

    解析命令行以后，配置错误和初始化错误各只往 stderr 写一行、退出码 2，不带用法说明；
    用法说明只在命令行本身解析不了时由 argparse 打印。运行期异常（含
    ``RuntimeExecutionError``）不在这里捕获，保留原始类型和 traceback。
    """
    defaults = build_parser().parse_args([])
    explicit_parser = build_parser(explicit_only=True)
    try:
        config_path, explicit = resolve_cli(vars(explicit_parser.parse_args(argv)))
        cfg = runtime_config.load_config(
            config_path, case=explicit.get("case")) if config_path else None
        args = runtime_config.resolve_args(explicit, cfg, defaults)
        _validate_input_paths(args)
        _make_out_dir(args.out_dir)
        run(args)
    except runtime_config.ConfigError as exc:
        _fail("config error", exc)
    except SetupError as exc:
        _fail("init error", exc)


def _fail(kind: str, exc: Exception) -> None:
    """启动错误只写一行，退出码 2。"""
    sys.stderr.write(f"{kind}: {str(exc).replace(chr(10), ' ')}\n")
    sys.exit(2)


if __name__ == "__main__":
    main()

