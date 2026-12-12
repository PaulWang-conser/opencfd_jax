"""一次运行的初始状态组装。

入口职责边界：
- ``main.py`` 负责 CLI/JSON 解析、求解函数的装配、时间推进与输出；
- ``init.py`` 只负责精度设置、算例构造、网格/边界描述和初场组装。

``prepare(args)`` 必须在任何 JAX 数组创建之前调用，以便 ``--fp32`` 生效。
"""

import importlib.util
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import jax

from . import boundary, config
from .cases import build_case
from .errors import SetupError
from .mesh_data import BlockMesh, from_case

# specificboundary 脚本目录（4.n 规格：值只填该目录下的脚本名）
SPECIAL_BOUNDARY_DIR = Path(__file__).resolve().parent / "special_boundaries"


@dataclass(frozen=True)
class InitState:
    """一次运行在进入时间推进前所需的只读状态。"""

    args: Any
    case: Mapping
    desc: BlockMesh
    execution: boundary.BoundaryExecution
    cons0: Any


def configure_precision(args) -> None:
    """在创建任何 JAX 数组之前设置 FP64/FP32。"""
    if getattr(args, "fp32", False):
        config.disable_x64()
    else:
        config.enable_x64()


def _cache_is_live() -> bool:
    """JAX 是不是已经建过它的编译缓存对象（第一次编译时建，之后改配置字段不生效）。"""
    try:
        from jax._src import compilation_cache
        return bool(compilation_cache._cache_initialized)
    except (ImportError, AttributeError):        # 内部名字变了：按“没建过”处理
        return False


def _note_cache_stays(current, asked) -> None:
    """缓存是进程级设置：先定下来的那个说了算，后来的配置只打一行诊断。"""
    print(f"note: the compile cache stays at {current or 'off'}: it is a process-level "
          f"setting and JAX keeps the cache it set up first ({asked} was asked for)")


def configure_compile_cache(args) -> None:
    """在创建任何 JAX 数组之前设置持久化编译缓存（V1.0 计划 Step 8 二阶段 D）。

    这是**进程级**设置：JAX 在第一次编译时建缓存对象，之后再改 ``jax.config`` 的字段不生效
    （sol 第 34 轮在 CPU 上实测：先关着编译一次再开到别的目录，条目还是写不进去）。所以这里
    只在还没建过时按 JSON 设一次，之后再来的配置不切换，只打一行诊断。

    没给 ``numerics.compile_cache`` 这个键就什么都不做；明确写 ``false`` 也不去关已经开着的
    缓存——库调用不能把调用者自己的设置改掉。环境变量 ``JAX_ENABLE_COMPILATION_CACHE`` 或
    ``JAX_COMPILATION_CACHE_DIR`` 已经设过就听环境变量的（量具和离线脚本在进程启动前定好）。
    目录建不出来或写不进去就打一行提示、不开缓存：缓存只省编译时间，不该让运行起不来。
    """
    if (os.environ.get("JAX_ENABLE_COMPILATION_CACHE")
            or os.environ.get("JAX_COMPILATION_CACHE_DIR")):
        return
    flag = getattr(args, "compile_cache", None)
    if flag is None:
        return                                   # 没给这个键：什么都不做
    current = jax.config.jax_compilation_cache_dir
    if flag is not True:
        if current is not None:
            _note_cache_stays(current, "off")
        return
    directory = getattr(args, "compile_cache_dir", None)
    if not directory:
        out_dir = getattr(args, "out_dir", None)
        directory = str(Path(out_dir) / "jax-cache") if out_dir else None
    if not directory:
        return
    wanted = str(directory)
    if jax.config.jax_enable_compilation_cache and current == wanted:
        return                                   # 已经是它了（库在一段里会多次调用）
    if jax.config.jax_enable_compilation_cache is False:
        # 调用者用 JAX 的接口显式关过（缺省是开的）：保留他的关闭，只打诊断
        print(f"note: the compile cache stays off: it was turned off explicitly in this "
              f"process ({wanted} was asked for)")
        return
    if current is not None or _cache_is_live():
        _note_cache_stays(current, wanted)
        return
    path = Path(wanted)
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path, prefix=".opencfd_jax_probe_", delete=True):
            pass                                # 独占创建：能写才往下走
    except (OSError, ValueError) as exc:
        print(f"note: the compile cache is off: cannot write to {path} ({exc})")
        return
    jax.config.update("jax_enable_compilation_cache", True)
    jax.config.update("jax_compilation_cache_dir", wanted)
    print(f"compile-cache: {path}")


def configure_runtime(args) -> None:
    """在创建任何 JAX 数组之前设置精度和编译缓存——两件事都必须在建数组以前定下来。

    混合精度（``numerics.precision_plan``）也在这里定：通量链是否降到 FP32、状态是否也存 FP32。
    没给这个键时用缺省策略（``runtime_config.DEFAULT_PRECISION_PLAN``，jisen 2026-12-11 定）。
    FP32 的运行（``--fp32`` / ``precision: fp32``）用不了带补偿的那个策略（增量要在 FP64 里累加），
    没显式给策略时退回 ``fp64``，整条链都用当前精度。
    """
    from . import runtime_config
    plan = getattr(args, "precision_plan", None)
    if plan is None:
        plan = "fp64" if getattr(args, "fp32", False) else runtime_config.DEFAULT_PRECISION_PLAN
    if plan == "state-fp32-compensated" and getattr(args, "fp32", False):
        # 增量要在 FP64 里累加；x64 关着时 jnp.float64 就是 float32，补偿不起作用。先查再改全局
        # 开关：直接调 configure_runtime 的人（测试、量具）被拒以后还是原来的设置。
        raise SetupError("numerics.precision_plan=\"state-fp32-compensated\" needs float64 enabled: "
                         "the stage increments are accumulated in FP64 (do not combine it with "
                         "--fp32 / precision=float32)")
    configure_precision(args)
    config.set_flux_fp32(plan in ("flux-fp32", "state-fp32-compensated"))
    config.set_state_fp32(plan == "state-fp32-compensated")
    if config.state_fp32() and not jax.config.jax_enable_x64:
        # 兜底：调用者绕过 configure_precision 把 x64 关了（比如直接改 jax.config）
        raise SetupError("numerics.precision_plan=\"state-fp32-compensated\" needs float64 enabled: "
                         "the stage increments are accumulated in FP64 (do not combine it with "
                         "--fp32 / precision=float32)")
    configure_compile_cache(args)


def load_script(args):
    """加载特殊边界脚本，返回 ``build_special_boundary`` 入口函数（未调用）。

    文件名、后缀、目录逃逸、缺文件、缺入口都报 ``SetupError``，消息带出处：
    ``specificboundary（命令行 --specificboundary，JSON specificboundary）：原因``。
    挂载（单块的 :func:`attach_specificboundary`、多块的 ``multiblock.attach_script_boundaries``）
    都从这儿取入口；与哪些算例互斥在挂载时查。

    信任边界：文件名校验不提供执行隔离——脚本由 ``exec_module`` 以求解器
    进程权限执行，**必须**由运行者信任并部署到 ``SPECIAL_BOUNDARY_DIR``；
    该目录不可由不受信任方写入。
    """
    name = getattr(args, "specificboundary", None)
    if not name:
        return None

    def fail(text: str) -> None:
        from . import runtime_config          # main 引用本模块，用到时再导入
        raise SetupError(runtime_config.blame(
            getattr(args, "config_sources", None), "specificboundary", text))

    if (name != Path(name).name or "/" in name or "\\" in name
            or name in (".", "..")):
        fail(f"only a plain file name under {SPECIAL_BOUNDARY_DIR} is accepted, got {name!r}")
    if not name.endswith(".py"):
        fail(f"only .py scripts are accepted, got {name!r}")
    path = SPECIAL_BOUNDARY_DIR / name
    if not path.is_file():
        fail(f"script does not exist: {path} (only .py file names under that directory are "
             f"accepted)")
    # resolve 后仍在目录内：挡 symlink 指向目录外的执行（Astra 复审）
    resolved = path.resolve()
    if resolved.parent != SPECIAL_BOUNDARY_DIR.resolve():
        fail(f"resolves outside the directory: {resolved} (symlink escape is not allowed)")
    spec = importlib.util.spec_from_file_location(
        f"opencfd_jax_special_boundaries.{path.stem}", resolved)
    if spec is None or spec.loader is None:
        fail(f"cannot build a module loader for {resolved}")
    module = importlib.util.module_from_spec(spec)
    # 脚本是用户自己的代码，抛什么类型都有可能：点名脚本，带着原始异常的类型和文字
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        fail(f"error while loading the special boundary script {name}: {type(exc).__name__}: {exc}")
    entry = getattr(module, "build_special_boundary", None)
    if not callable(entry):
        fail(f"{path} has no entry build_special_boundary(case)")
    return entry


def call_script(entry, case, args) -> object:
    """调脚本的入口，包装它自己出的错；确认返回对象带可调用的 ``bc_apply``。"""
    sources = getattr(args, "config_sources", None)
    name = getattr(args, "specificboundary", None)

    def fail(text: str) -> None:
        from . import runtime_config          # main 引用本模块，用到时再导入
        raise SetupError(runtime_config.blame(sources, "specificboundary", text))

    try:
        special = entry(case)
    except Exception as exc:
        fail(f"error in build_special_boundary(case) of the special boundary script {name}: "
             f"{type(exc).__name__}: {exc}")
    callback = getattr(special, "bc_apply", None)
    if not callable(callback):
        fail(f"the object returned by build_special_boundary of {SPECIAL_BOUNDARY_DIR / name} has "
             f"no bc_apply")
    return special


def attach_specificboundary(args, state) -> InitState:
    """按 ``args.specificboundary`` 把特殊边界脚本装到单块的执行器上（JIT 前）。

    和多块走同一个 :func:`multiblock.attach_script_boundaries`：脚本的 ``bc_apply(q, info)``
    每个子步在常规处理之后调用，``info`` 是这一块的网格信息（内置网格没有坐标，
    ``info.coords`` 是 ``None``）。面类型、执行器和差分带由算例定，脚本只给边界状态。与
    ``plate``、``channel`` 算例互斥在这里查。报错的消息带出处：
    ``specificboundary（命令行 --specificboundary，JSON specificboundary）：原因``。
    """
    name = getattr(args, "specificboundary", None)
    if not name:
        return state

    def fail(text: str) -> None:
        from . import runtime_config          # main 引用本模块，用到时再导入
        raise SetupError(runtime_config.blame(
            getattr(args, "config_sources", None), "specificboundary", text))

    case_name = str(getattr(args, "case", "") or "").strip().lower()
    if (state.case.get("plate") is not None or state.case.get("channel_bc") is not None
            or case_name in ("plate", "channel")):
        fail("mutually exclusive with the plate/channel special boundary"
             f" (case={getattr(args, 'case', None)!r})")
    from . import multiblock                  # 运行期导入：它挂脚本时用到本模块的加载
    built = multiblock.attach_script_boundaries(multiblock.build_single(state), None, args)
    return replace(state, execution=built.blocks[0].execution)


def state_of(case, args) -> InitState:
    """给已经装配好的算例配上描述、边界执行器和初场（:func:`prepare` 的后半段）。

    自己动手改过算例再走正式内核的场合用它（边界测试）：正式入口走 :func:`prepare`。
    描述和执行器在这一刻定下来（快照），``runner.single_kernels`` 用的就是这一份；以后再改
    算例里的网格、步长、边界，要重调它。
    """
    desc = from_case(case)
    return InitState(args=args, case=case, desc=desc,
                     execution=boundary.build_execution(case, desc),
                     cons0=case["cons0"])


def prepare(args) -> InitState:
    """设置精度和编译缓存，装配算例、网格描述、边界执行配置和初场；有特殊边界脚本就装上。"""
    configure_runtime(args)
    return attach_specificboundary(args, state_of(build_case(args), args))
