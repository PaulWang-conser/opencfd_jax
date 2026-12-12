"""正式运行入口（命令行；对应 OCFD_NS_Solver.cu 的 NS_solver_real 主循环）。

用法（从工作区根目录运行，当前源码包路径为 opencfd_jax.src）：
    python -m opencfd_jax.src.main --case sod --ni 256 --scheme UP7 --end-time 0.2
    python -m opencfd_jax.src.main --case tg  --ni 64  --scheme UP7 --end-time 0.5 --Re 50
    python -m opencfd_jax.src.main --case poiseuille --ni 32 --nj 64 --p-grad 0.1 \
        --Re 100 --end-time 2.0 --viscous

这里只管命令行：参数定义、配置合并、输入文件检查、输出目录、启动出错时的退出方式。选网格、建算例、
启动在 :mod:`runner`，推进循环在 :mod:`advance`；库接口（``library.py``）走的是同一个启动和推进，
并用这里的 :func:`build_parser` 取参数定义和缺省值。
"""

import argparse
import os
import sys

import numpy as np

from . import runner, runtime_config
from .errors import SetupError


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
        help="read only the zone of the CGNS file with this name (blanks at either end and "
             "repeated blanks in the name do not count); when not given, all zones in the file "
             "are read")
    add("--ni", type=int, default=256, help="number of grid points in the i direction")
    add("--nj", type=int, default=64, help="number of grid points in the j direction")
    add("--nk", type=int, default=4, help="number of grid points in the k direction")
    add("--scheme", default="WENO7",
        choices=runtime_config.SCHEMES)
    add("--flux-scale", type=float, nargs=3, default=None, metavar=("SX", "SY", "SZ"),
        help="three-axis reference scale for the epsilon scaling (one number each for i, j, k): "
             "the product of the "
             "other two axes' (N-1) of the equivalent whole block's global vertex count, 100x40x40 "
             "gives 1521 3861 3861;"
             " required for every CGNS mesh, JSON key numerics.flux_scale")
    add("--dt", type=float, default=None,
        help="fixed time step (required; CFL adaptation is no longer offered)")
    add("--end-time", type=float, default=0.2,
        help="the run stops when the accumulated time reaches this (JSON key time.end_time)")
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
    add("--restart-allow-mismatch", dest="restart_allow_mismatch", action="store_true",
        help="restart even when the checkpoint was written for other mesh coordinates or "
             "connections, or for other physical properties (deliberate migration; the mismatch "
             "is printed); structure (case, zone names, sizes, mesh format) is still checked "
             "(JSON key time.restart_allow_mismatch, default off)")
    add("--out-dir", default="output")
    add("--rolling-plt", dest="rolling_plt", action="store_true",
        help="after every saved checkpoint also write <prefix>-field.plt (Tecplot binary, one zone "
             "per block, float32) next to it, replacing the previous one; CGNS meshes only "
             "(JSON key output.rolling_plt, default off)")
    add("--fp64", action="store_true",
        help="turn x64 on (the default); the precision plan is still the default mixed one "
             "(numerics.precision_plan=state-fp32-compensated): for full FP64 also give "
             "numerics.precision_plan=\"fp64\" in the JSON config")
    add("--fp32", action="store_true",
        help="switch to FP32 (for performance benchmarks only; not for comparison against the "
             "original code or verification); without an explicit numerics.precision_plan the "
             "plan falls back to fp64, so the whole chain runs in FP32")
    return p


_NEGATIVE_FLAGS = (("no_viscous", "viscous"),)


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


def run(args):
    """执行一次完整计算：选网格、建算例、启动，然后推进到 ``end_time``。

    ``args`` 通常由 :func:`main` 的命令行解析器生成；从起点走完到 ``end_time`` 的整步数
    （:func:`io.steps_to_end`）时停止。输出只写物理内区，不包含鬼胞。内置网格和 CGNS 网格走
    同一个 :func:`runner.start` 和 :func:`runner.advance`；库接口（``library.py``）走的也是这两段。
    """
    selection = runner.select_mesh(args)
    if selection is None:
        runner.check_output_intervals(args)     # 内置网格：输出间隔先查，再建算例；CGNS 在入口查
    for _ in runner.advance(runner.start(runner.prepare(args, selection))):
        pass


def _validate_input_paths(args):
    """启动前检查输入文件；避免进入 JIT 后才因缺文件报错。"""
    sources = getattr(args, "config_sources", None)
    if args.dt is None or not (np.isfinite(args.dt) and args.dt > 0.0):
        raise runtime_config.ConfigError(runtime_config.blame(
            sources, "dt", "a fixed dt must be given explicitly and be a positive finite number"))
    runner.check_end_time(args)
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

