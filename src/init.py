"""一次运行的初始状态组装。

入口职责边界：
- ``main.py`` 负责 CLI/JSON 解析、求解函数的装配、时间推进与输出；
- ``init.py`` 只负责精度设置、算例构造、网格/边界描述和初场组装。

``prepare(args)`` 必须在任何 JAX 数组创建之前调用，以便 ``--fp32`` 生效。
"""

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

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


def load_script(args):
    """加载特殊边界脚本，返回 ``build_special_boundary`` 入口函数（未调用）。

    文件名、后缀、目录逃逸、缺文件、缺入口都报 ``SetupError``，消息带出处：
    ``specificboundary（命令行 --specificboundary，JSON specificboundary）：原因``。
    单块（:func:`attach_specificboundary`）和多块（``multiblock.attach_script_boundaries``）
    共用；与哪些算例互斥由两边各自查。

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


def attach_specificboundary(args, case) -> None:
    """按 ``args.specificboundary`` 加载特殊边界脚本并挂到 case（JIT 前）。

    脚本契约（4.n）：入口 ``build_special_boundary(case)`` 返回带
    ``name``/``bc_apply`` 的对象（``faces`` 可选，缺省继承已解析六侧）。
    加载和入口调用在 :func:`load_script` / :func:`call_script`（多块共用）；与
    plate、channel 互斥在这里查（external_flow 从 2026-11-28 起不再互斥，多块
    和单块一致）。报错的消息带出处：
    ``specificboundary（命令行 --specificboundary，JSON specificboundary）：原因``。
    """
    name = getattr(args, "specificboundary", None)
    if not name:
        return

    def fail(text: str) -> None:
        from . import runtime_config          # main 引用本模块，用到时再导入
        raise SetupError(runtime_config.blame(
            getattr(args, "config_sources", None), "specificboundary", text))

    case_name = str(getattr(args, "case", "") or "").strip().lower()
    if (case.get("plate") is not None or case.get("channel_bc") is not None
            or case_name in ("plate", "channel")):
        fail("mutually exclusive with the plate/channel special boundary"
             f" (case={getattr(args, 'case', None)!r})")
    special = call_script(load_script(args), case, args)
    case["special_boundary"] = special
    case["bc_apply"] = special.bc_apply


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
    """设置精度，装配算例、网格描述、边界执行配置和初场。"""
    configure_precision(args)
    case = build_case(args)
    attach_specificboundary(args, case)
    return state_of(case, args)
