"""`input.json` 运行配置：读取、校验、合并与输出前缀推导。

设计口径见 `docs/archive/plans/2026-11-17-step3-input-requirements.md`：

- JSON 只承载运行参数，不设置网格维数、边界类型或 `DIF_BOUND/JAC_BOUND` 开关；
- 优先级为 程序默认值 → JSON → 用户显式命令行；
- 网格只支持程序内置网格或 CGNS 文件；CGNS 的维数由文件 `VertexSize` 决定，
  多 zone 的文件由 `src/multiblock.py` 的路径读取；
- JSON 内相对路径按配置文件所在目录解析，输出前缀取网格文件名主干。
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


SCHEMES = ("UP7", "NND2", "WENO5", "WENO7")
VIS_ORDERS = ("CD6", "CD8")
# 混合精度方案（V1.0 计划 Step 8 精度专项）：fp64 = 通量链也用当前精度；
# flux-fp32 = 状态、RK 阶段组合、增量、时间和统计保持当前精度，只有通量链降到 FP32；
# state-fp32-compensated = 通量链 FP32，状态也存 FP32（另带一份 FP32 补偿项），
# RK 阶段组合改成增量形式、增量在 FP64 里累加后存回 FP32（sol 第 39 轮顺序的 ②）。
# 缺省是 state-fp32-compensated（jisen 2026-12-11 定）；FP32 的运行（--fp32 / precision=fp32）
# 没显式给策略时退回 fp64，见 init.configure_runtime。
PRECISION_PLANS = ("fp64", "flux-fp32", "state-fp32-compensated")
DEFAULT_PRECISION_PLAN = "state-fp32-compensated"
# 出口状态鬼层：keep=保持原值（原码口径，缺省）；copy=零梯度延拓
OUTLET_GHOSTS = ("keep", "copy")
from .cases import CGNS_CASES, PUBLIC_CASE_NAMES

CASE_NAMES = PUBLIC_CASE_NAMES
MESH_FORMATS = ("builtin", "cgns")
# boundary.inflow 的两个合法值：定常剖面（缺省）或数字滤波的湍流入口（V1.0 计划 Step 7）
INFLOW_MODES = ("profile", "digital_filter")


class ConfigError(ValueError):
    """配置字段、类型或来源冲突错误；消息自带 JSON 字段路径。"""


# section -> field -> (kind, argparse dest)
_SCHEMA = {
    "mesh": {
        "format": ("str", "mesh_format"),
        "file": ("path", "mesh"),
    },
    "physics": {
        "Re": ("number", "Re"),
        "Ama": ("number", "Ama"),
        "ref_t": ("number", "ref_t"),
        "pr": ("number", "pr"),
        "tw": ("number", "tw"),
    },
    "boundary": {
        "wall_temperature": ("number", "boundary_wall_temperature"),
        "aoa": ("number", "boundary_aoa"),
        "aoss": ("number", "boundary_aoss"),
        "outlet_ghost": ("str", "boundary_outlet_ghost"),
        # 远场是否保留网格文件给的单侧差分带（缺省 false = 关带，与 OCFD 参考配置一致）
        "farfield_band": ("bool", "boundary_farfield_band"),
        "inflow_profile": ("path", "inflow_profile"),
        "inflow": ("str", "boundary_inflow"),
    },
    "numerics": {
        "scheme": ("str", "scheme"),
        "vis_order": ("str", "vis_order"),
        "viscous": ("bool", "viscous"),
        "flux_scale": ("triple", "flux_scale"),
        # 混合精度（V1.0 计划 Step 8 精度专项）：缺省 DEFAULT_PRECISION_PLAN；flux-fp32 只把通量链
        # 降到 FP32
        "precision_plan": ("str", "precision_plan"),
        # 持久化编译缓存（V1.0 计划 Step 8 二阶段 D）：开了以后同一台机器、同一套配置第二次
        # 起省掉编译；地址缺省是 <output.dir>/jax-cache
        "compile_cache": ("bool", "compile_cache"),
        "compile_cache_dir": ("outpath", "compile_cache_dir"),
    },
    "time": {
        "dt": ("dt", "dt"),
        "end_time": ("number", "end_time"),
        "restart": ("restart", "restart"),
        "resetmean": ("bool", "resetmean"),
        # 续算时网格身份（坐标、1to1 连接）或物性和检查点对不上，默认报错；有意迁移时显式放行
        "restart_allow_mismatch": ("bool", "restart_allow_mismatch"),
    },
    "case": {
        "name": ("str", "case"),
        "inflow_profile": ("path", "inflow_profile"),
        "p_grad": ("number", "p_grad"),
        "forcing_work": ("forcing", "forcing_work"),
        "plate_x0": ("number", "plate_x0"),
        "plate_x1": ("number", "plate_x1"),
        "plate_h": ("number", "plate_h"),
    },
    "output": {
        "dir": ("outpath", "out_dir"),
        "kstep_show": ("int", "kstep_show"),
        "kstep_save": ("int", "kstep_save"),
        "rolling_plt": ("bool", "rolling_plt"),
    },
    # 切片保存（V1.0 计划 Step 5）：N_coll 种切片，每种一份块号和区间
    "collection": {
        "N_coll": ("int", "collection_n"),
        "time_coll": ("number", "collection_time"),
        "stridecoll": ("int", "collection_stride"),
        "slices": ("slices", "collection_slices"),
    },
    # 时间平均（V1.0 计划 Step 6）：几步采一个样本、从什么时候开始采
    "statistics": {
        "istride": ("int", "statistics_stride"),
        "time_mean": ("number", "statistics_start"),
    },
    # 数字滤波的湍流入口（V1.0 计划 Step 7）：目标列文件、随机数种子、温度脉动的系数和来流速度
    "digitalfilter": {
        "target": ("path", "digitalfilter_target"),          # 目标列文件
        "seed": ("seed", "digitalfilter_seed"),              # 随机数种子（非负整数）
        "temperature": ("number", "digitalfilter_temperature"),  # chi，缺省 0.0
        "u0": ("number", "digitalfilter_u0"),                # 来流速度，缺省 1.0，必须大于 0
        "period": ("number", "digitalfilter_period"),        # 展向周期的物理长度，可选，必须大于 0
        "initial": ("number", "digitalfilter_initial"),      # 初场扰动的幅度系数（V1.0 计划
                                                             # Step 7.5），缺省 0.0（不叠）
    },
}

# 字段只在列出的算例中生效；其余算例出现即报错，避免静默忽略。
# plate 是内置网格的平板。配 CGNS 网格的那条路（单块和多块）叫 external_flow，
# 2026-11-27 改的名，以前也叫 plate。
# 入口剖面 inflow_profile 有两个 JSON 键：内置的 plate 读 case.inflow_profile，external_flow
# 读 boundary.inflow_profile；命令行两边都是 --inflow-profile。判断适用范围时按给出值的
# 那个键算，见 _scope_ok。
_CASE_SCOPE = {
    "mesh.file": {"external_flow"},
    "boundary.wall_temperature": {"external_flow"},
    "boundary.aoa": {"external_flow"},
    "boundary.aoss": {"external_flow"},
    "boundary.outlet_ghost": {"external_flow"},
    "case.inflow_profile": {"plate"},
    "boundary.inflow_profile": {"external_flow"},
    "boundary.inflow": {"external_flow"},
    "digitalfilter.target": {"external_flow"},
    "digitalfilter.seed": {"external_flow"},
    "digitalfilter.temperature": {"external_flow"},
    "digitalfilter.u0": {"external_flow"},
    "digitalfilter.period": {"external_flow"},
    "digitalfilter.initial": {"external_flow"},
    "case.p_grad": {"poiseuille"},
    "case.forcing_work": {"poiseuille"},
    "case.plate_x0": {"plate"},
    "case.plate_x1": {"plate"},
    "case.plate_h": {"plate"},
    "numerics.flux_scale": {"external_flow"},
}

# 每个参数的 JSON 键。只有 inflow_profile 有两个（见 _PROFILE_KEY）
_DEST_KEYS: dict[str, list[str]] = {}
for _section, _spec in _SCHEMA.items():
    for _name, (_, _dest) in _spec.items():
        _DEST_KEYS.setdefault(_dest, []).append(f"{_section}.{_name}")

# 参数名 → JSON 键，只有一个键的参数才有。精度由 fp32、fp64 两个参数合用顶层的 precision
_JSON_KEY = {_dest: _keys[0] for _dest, _keys in _DEST_KEYS.items() if len(_keys) == 1}
_JSON_KEY.update({"specificboundary": "specificboundary", "fp32": "precision",
                  "fp64": "precision"})


# 有两个 JSON 键的参数只有 inflow_profile：内置的 plate 读 case.inflow_profile，external_flow
# 读 boundary.inflow_profile；命令行两边都是 --inflow-profile。报错里写哪一个键按算例选
_PROFILE_KEY = {"plate": "case.inflow_profile", "external_flow": "boundary.inflow_profile"}


def _json_key(name: str, case: str | None) -> str | None:
    """参数的 JSON 键。``inflow_profile`` 按 ``case`` 选；算例不是 plate、external_flow 时两个键都列。"""
    keys = _DEST_KEYS.get(name)
    if not keys:                         # 不按“节 → 字段”写的：specificboundary、precision
        return _JSON_KEY.get(name)
    if len(keys) == 1:
        return keys[0]
    return _PROFILE_KEY.get(case) or " / ".join(_PROFILE_KEY.values())


def origins(name: str, case: str | None = None) -> list[str]:
    """参数的各个入口：``"命令行 <选项>"``、``"JSON <键>"``，没有的那一边不列。

    命令行选项从 ``main.build_parser`` 的选项表反查，JSON 键从 ``_SCHEMA`` 反查。
    ``--no-viscous`` 是把参数关掉的开关，和它关掉的参数算同一个。
    """
    from . import main                  # main 引用本模块，只能在用到时再导入
    negatives = tuple(negative for negative, positive in main._NEGATIVE_FLAGS
                      if positive == name)
    options = [option for action in main.build_parser()._actions
               if action.dest in (name, *negatives) for option in action.option_strings]
    key = _json_key(name, case)
    return [text for text in ("CLI " + ", ".join(options) if options else "",
                              f"JSON {key}" if key else "") if text]


def where(name: str, case: str | None = None) -> str:
    """参数的出处：``<参数名>（命令行 <选项>，JSON <键>）``，只有一边有的只写那一边。"""
    listed = origins(name, case)
    return f"{name} ({', '.join(listed)})" if listed else name


def given_by(sources, name: str) -> str:
    """这个参数的值是哪一边给的：``"命令行给的"`` 或 ``"JSON 给的"``。

    ``sources`` 是 ``args.config_sources`` 那样的“参数名 → 来源”表。取的是缺省值、
    或者没有这张表时返回空串。
    """
    source = (sources or {}).get(name)
    if source == "cli":
        return "from CLI"
    return "" if not source or source == "default" else "from JSON"


def blame(sources, name: str, reason: str, case: str | None = None) -> str:
    """配置错误的原因加上出处：``<出处>：<原因>``，值的来源查得到时在后面注明。"""
    who = given_by(sources, name)
    return f"{where(name, case)}: {reason}" + (f" ({who})" if who else "")


@dataclass
class Config:
    """一份已校验的配置。从 JSON 文件读来的，``path`` 是那个文件；直接给出的字典没有路径。"""

    path: Path | None
    values: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)


def _check_string(value: Any, dotted: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{dotted} needs a non-empty string, got {value!r}")
    return value


def _check_number(value: Any, dotted: str, *, minimum: float | None = None,
                  maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{dotted} needs a number, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError:                       # 10**400 这种合法的大整数转不成 float
        result = math.inf
    if not math.isfinite(result):
        raise ConfigError(f"{dotted} needs a finite number, got {value!r}")
    if minimum is not None and result < minimum:
        raise ConfigError(f"{dotted} cannot be less than {minimum:g}, got {result:g}")
    if maximum is not None and result > maximum:
        raise ConfigError(f"{dotted} cannot be greater than {maximum:g}, got {result:g}")
    return result


def _check_positive(value: Any, dotted: str) -> float:
    """有限正数；0、负数和非数值都报错。"""
    result = _check_number(value, dotted)
    if result <= 0.0:
        raise ConfigError(f"{dotted} must be a positive number, got {result:g}")
    return result


def _check_int(value: Any, dotted: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{dotted} needs an integer, got {type(value).__name__}")
    if value < minimum:
        raise ConfigError(f"{dotted} cannot be less than {minimum}, got {value}")
    return value


def _check_bool(value: Any, dotted: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{dotted} needs a boolean true/false, got {value!r}")
    return value


def _check_dif_bound(raw: Any, sources: dict[str, str] | None) -> None:
    """命令行显式给出的 DIF_BOUND 六开关：六个 0 或 1，用空格或逗号分开。

    在配置阶段就校验，报的是带出处的配置错误；等到建算例时才报，就说不出是哪个参数。
    """
    tokens = str(raw).replace(",", " ").split()
    if len(tokens) != 6 or any(token not in ("0", "1") for token in tokens):
        reason = "only 0 or 1 is allowed" if len(tokens) == 6 else "must be six 0s or 1s"
        raise ConfigError(blame(sources, "plate_dif_bound", f"{reason}, got {raw!r}"))


def _resolve_path(value: str, directory: Path, dotted: str, *, check: bool = True) -> str:
    """相对路径按配置文件目录解析，绝对路径原样返回。``check`` 为假时不核对文件在不在。"""
    path = Path(value)
    resolved = path if path.is_absolute() else (directory / path)
    resolved = Path(os.path.normpath(str(resolved)))
    if not check:
        return str(resolved)
    if not resolved.exists():
        raise ConfigError(f"file pointed to by {dotted} does not exist: {resolved}")
    if not resolved.is_file():
        raise ConfigError(f"{dotted} is not a regular file: {resolved}")
    return str(resolved)


def _resolve_out_dir(value: str, directory: Path, dotted: str = "") -> str:
    """输出目录允许尚不存在，启动时再创建。

    含 NUL 的路径在这里就报配置错误：``Path.mkdir()`` 遇到它抛的是不带键名的 ``ValueError``，
    留到启动时才炸说不出是哪个参数（sol 第 34 轮）。
    """
    if "\x00" in value:
        raise ConfigError(f"{dotted or 'the path'} contains a NUL character: {value!r}")
    path = Path(value)
    resolved = path if path.is_absolute() else (directory / path)
    return str(Path(os.path.normpath(str(resolved))))


def _validate_value(kind: str, value: Any, dotted: str, directory: Path) -> Any:
    if kind == "str":
        return _check_string(value, dotted)
    if kind == "path":
        return _resolve_path(_check_string(value, dotted), directory, dotted)
    if kind == "restart":
        # 空字符串等于没给，和命令行的 --restart "" 一致。其余按 path 解析相对路径，但不在
        # 这里核对存在：命令行给了 --restart 时 JSON 的这一个不生效，合并以后只核对生效的那个
        return (None if value == "" else
                _resolve_path(_check_string(value, dotted), directory, dotted, check=False))
    if kind == "outpath":
        return _resolve_out_dir(_check_string(value, dotted), directory, dotted)
    if kind == "number":
        return _check_number(value, dotted)
    if kind == "int":
        return _check_int(value, dotted)
    if kind == "seed":
        # 随机数种子：0 <= seed < 2**32（jax 的 key 装不下更大的整数）；越界在这里就报
        # （带出处），语义检查不重复。负数同理。
        checked = _check_int(value, dotted, minimum=0)
        if checked >= 2 ** 32:
            raise ConfigError(f"{dotted} must be below 4294967296, got {checked}")
        return checked
    if kind == "bool":
        return _check_bool(value, dotted)
    if kind == "dt":
        if value is None:
            return None
        return _check_number(value, dotted, minimum=1.0e-15)
    if kind == "forcing":
        if isinstance(value, bool):
            return "on" if value else "off"
        if isinstance(value, str) and value.lower() in ("on", "off"):
            return value.lower()
        raise ConfigError(f"{dotted} needs true/false or \"on\"/\"off\", got {value!r}")
    if kind == "triple":
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ConfigError(f"{dotted} needs three numbers [SX, SY, SZ], got {value!r}")
        return tuple(_check_positive(value[k], f"{dotted}[{k}]") for k in range(3))
    if kind == "slices":
        # 切片的列表：每项一种切片，七个键——块号从 0 起，i、j、k 的起止下标从 1 起的闭区间
        if not isinstance(value, list):
            raise ConfigError(f"{dotted} needs a list with one object per slice, got {type(value).__name__}")
        return tuple(_check_slice(item, f"{dotted}[{index}]") for index, item in enumerate(value))
    raise AssertionError(f"unimplemented field type {kind}")


_SLICE_KEYS = ("iblk", "ib", "ie", "jb", "je", "kb", "ke")
#: collection 那一组的参数名 → JSON 键
_COLLECTION = {"collection_n": "N_coll", "collection_time": "time_coll",
               "collection_stride": "stridecoll", "collection_slices": "slices"}
#: statistics 那一组的参数名 → JSON 键
_STATISTICS = {"statistics_stride": "istride", "statistics_start": "time_mean"}
#: digitalfilter 那一组的参数名 → JSON 键（V1.0 计划 Step 7；initial 是 Step 7.5 的初场扰动）
_DIGITALFILTER = {"digitalfilter_target": "target", "digitalfilter_seed": "seed",
                  "digitalfilter_temperature": "temperature", "digitalfilter_u0": "u0",
                  "digitalfilter_period": "period", "digitalfilter_initial": "initial"}


def _check_slice(item: Any, dotted: str) -> dict[str, int]:
    """``collection.slices`` 里的一项：恰好七个键，都是整数；块号不小于 0，下标不小于 1。"""
    if not isinstance(item, dict):
        raise ConfigError(f"{dotted} needs an object with {', '.join(_SLICE_KEYS)}, got {type(item).__name__}")
    unknown = sorted(set(item) - set(_SLICE_KEYS))
    missing = [key for key in _SLICE_KEYS if key not in item]
    if unknown or missing:
        raise ConfigError(f"{dotted} needs exactly {', '.join(_SLICE_KEYS)}; missing {missing}, unknown {unknown}")
    return {key: _check_int(item[key], f"{dotted}.{key}", minimum=0 if key == "iblk" else 1)
            for key in _SLICE_KEYS}


def _cgns_only(case: str) -> str:
    """算例配不了 CGNS 网格时的原因。内置的 plate 是最容易撞上的，单独说清楚。"""
    if case == "plate":
        return ("case plate uses the built-in mesh; to run with a CGNS mesh use case external_flow"
                " (this CGNS path was called plate before 2026-11-27)")
    if case == "poiseuille":
        return ("case poiseuille uses the built-in mesh (its CGNS variant was removed on 2026-12-03); "
                "to run with a CGNS mesh use case external_flow")
    return (f"{case} does not support CGNS meshes; mesh.format=\"cgns\" only applies to "
            f"{'/'.join(CGNS_CASES)}")


def _scope_ok(dest: str, dotted: str, case: str, sources) -> bool:
    """``dest`` 的值按它的来源看，在算例 ``case`` 里适不适用。

    参数只有一个 JSON 键时只看这个键。有两个键的（``inflow_profile``）：JSON 的某一个键给的，
    只看那个键；命令行给的，两个键的算例都行。
    """
    keys = _DEST_KEYS[dest]
    if len(keys) == 1:
        return case in _CASE_SCOPE[dotted]
    given = (sources or {}).get(dest)
    if given in keys:
        return given != dotted or case in _CASE_SCOPE[dotted]
    return any(case in _CASE_SCOPE[key] for key in keys)


def _validate_applicability(values: dict[str, Any], case: str,
                            sources: dict[str, str] | None = None) -> None:
    """JSON 中已给出的字段是否适用于最终生效的算例。"""
    fmt = values.get("mesh_format")
    if fmt == "cgns" and case not in CGNS_CASES:
        raise ConfigError(blame(
            sources, "case",
            _cgns_only(case), case))
    for dotted, allowed in _CASE_SCOPE.items():
        section, name = dotted.split(".")
        dest = _SCHEMA[section][name][1]
        if dest in values and not _scope_ok(dest, dotted, case, sources):
            raise ConfigError(blame(
                sources, dest,
                f"{section}.{name} only applies to cases {sorted(allowed)}, currently "
                f"{case!r}", case))


def _semantic_checks(values: dict[str, Any], sources: dict[str, str],
                     fallback_case: str = "sod") -> None:
    """字段取值域与算例适用范围校验。"""
    case = values.get("case", fallback_case)
    if case not in CASE_NAMES:
        raise ConfigError(blame(
            sources, "case", f"case.name needs one of {CASE_NAMES}, got {case!r}"))
    if "scheme" in values and values["scheme"] not in SCHEMES:
        raise ConfigError(blame(
            sources, "scheme",
            f"numerics.scheme does not support {values['scheme']!r}; options: {SCHEMES}"))
    if "boundary_outlet_ghost" in values and values["boundary_outlet_ghost"] not in OUTLET_GHOSTS:
        raise ConfigError(blame(
            sources, "boundary_outlet_ghost",
            f"boundary.outlet_ghost does not support {values['boundary_outlet_ghost']!r}; "
            f"options: {OUTLET_GHOSTS}"))
    if "vis_order" in values and values["vis_order"] not in VIS_ORDERS:
        raise ConfigError(blame(
            sources, "vis_order",
            f"numerics.vis_order does not support {values['vis_order']!r}; options: {VIS_ORDERS}"))
    if "precision_plan" in values and values["precision_plan"] not in PRECISION_PLANS:
        raise ConfigError(blame(
            sources, "precision_plan",
            f"numerics.precision_plan does not support {values['precision_plan']!r}; "
            f"options: {PRECISION_PLANS}"))

    fmt = values.get("mesh_format")
    if fmt is not None and fmt not in MESH_FORMATS:
        raise ConfigError(blame(
            sources, "mesh_format", f"mesh.format needs one of {MESH_FORMATS}, got {fmt!r}"))
    if fmt is None:
        fmt = "cgns" if "mesh" in values else "builtin"
        values["mesh_format"] = fmt
        sources["mesh_format"] = "mesh.format (inferred)"
    if "mesh" in values and fmt != "cgns":
        raise ConfigError(blame(sources, "mesh",
                                "mesh.file is only available when mesh.format=\"cgns\""))
    if fmt == "cgns" and "mesh" not in values:
        raise ConfigError(blame(sources, "mesh", "mesh.format=\"cgns\" needs mesh.file"))
    if fmt == "cgns" and case == "external_flow":
        missing = [k for k in ("boundary_wall_temperature",) if k not in values]
        if missing:
            raise ConfigError(f"external_flow is missing boundary parameters: {missing}")
    if fmt != "cgns" and case == "external_flow":
        raise ConfigError(blame(
            sources, "mesh", "external_flow requires a CGNS mesh: give mesh.file"))

    _validate_applicability(values, case, sources)

    if values.get("plate_x0") is not None and values.get("plate_x1") is not None:
        if values["plate_x0"] >= values["plate_x1"]:
            raise ConfigError(blame(
                sources, "plate_x0",
                f"case.plate_x0 must be less than plate_x1, got {values['plate_x0']:g} "
                f"and {values['plate_x1']:g}"))

    # 切片保存：四个键要么都给，要么都不给；slices 的项数等于 N_coll。块号和区间对着块核在启动时做
    # （src/slices.py），那时才知道有几块、各块多大。
    given = [key for key in _COLLECTION if key in values]
    if given and len(given) < 4:
        raise ConfigError(blame(
            sources, "collection_slices",
            "collection needs N_coll, time_coll, stridecoll and slices together; missing "
            f"{[_COLLECTION[key] for key in _COLLECTION if key not in given]}"))
    if "collection_time" in values and values["collection_time"] < 0.0:
        raise ConfigError(blame(sources, "collection_time", "collection.time_coll cannot be negative"))
    if given and len(values["collection_slices"]) != values["collection_n"]:
        raise ConfigError(blame(
            sources, "collection_slices",
            f"collection.slices has {len(values['collection_slices'])} slice(s) but N_coll is "
            f"{values['collection_n']}"))

    # 时间平均：istride 和 time_mean 一起给，time_mean 不为负
    given = [key for key in _STATISTICS if key in values]
    if given and len(given) < 2:
        raise ConfigError(blame(
            sources, "statistics_stride",
            "statistics needs istride and time_mean together; missing "
            f"{[_STATISTICS[key] for key in _STATISTICS if key not in given]}"))
    if "statistics_start" in values and values["statistics_start"] < 0.0:
        raise ConfigError(blame(sources, "statistics_start",
                               "statistics.time_mean cannot be negative"))

    # 数字滤波的湍流入口（V1.0 计划 Step 7）：模式二选一；选了 digital_filter 就要目标和种子（一起给）
    # 加均值剖面。inflow 写 profile（或者不写）时，digitalfilter 这一组不生效、按层流剖面跑——
    # 留着不报错（jisen 2026-12-06 定：配置里可以同时放两组参数，切换只改 inflow 一个值）；模式
    # 写错才报错。temperature 和 u0 没给时不补缺省值，用的人自己 getattr（缺省 0.0 和 1.0）；
    # initial 同样（缺省 0.0，V1.0 计划 Step 7.5）。
    if "boundary_inflow" in values and values["boundary_inflow"] not in INFLOW_MODES:
        raise ConfigError(blame(
            sources, "boundary_inflow",
            f"boundary.inflow needs \"profile\" or \"digital_filter\", got "
            f"{values['boundary_inflow']!r}"))
    if values.get("boundary_inflow") == "digital_filter":
        missing = [key for key in ("digitalfilter_target", "digitalfilter_seed")
                   if key not in values]
        if missing:
            raise ConfigError(blame(
                sources, missing[0],
                "boundary.inflow=\"digital_filter\" needs digitalfilter.target and "
                "digitalfilter.seed together; missing "
                f"{[_DIGITALFILTER[key] for key in missing]}"))
        if "inflow_profile" not in values:
            raise ConfigError(blame(
                sources, "inflow_profile",
                "boundary.inflow=\"digital_filter\" needs the mean inflow profile "
                "boundary.inflow_profile: the digital-filter inlet fluctuates around it"))
    if "digitalfilter_u0" in values and values["digitalfilter_u0"] <= 0.0:
        raise ConfigError(blame(
            sources, "digitalfilter_u0",
            f"digitalfilter.u0 must be a positive number, got {values['digitalfilter_u0']:g}"))
    if "digitalfilter_period" in values and values["digitalfilter_period"] <= 0.0:
        raise ConfigError(blame(
            sources, "digitalfilter_period",
            f"digitalfilter.period must be a positive number, "
            f"got {values['digitalfilter_period']:g}"))
    if "digitalfilter_initial" in values and values["digitalfilter_initial"] < 0.0:
        raise ConfigError(blame(
            sources, "digitalfilter_initial",
            f"digitalfilter.initial cannot be less than 0, "
            f"got {values['digitalfilter_initial']:g}"))


def load_config(path: str | os.PathLike[str],
                case: str | None = None) -> Config:
    """读取并校验 JSON；错误信息包含具体字段路径。

    ``case`` 是显式命令行给出的算例名，用于 JSON 省略 ``case.name`` 的
    部分配置：适用范围按“最终生效的算例”判断。
    """
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise ConfigError(f"reading JSON config: {config_path}: config file not found")
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(
            f"reading JSON config: {config_path}: not valid UTF-8 JSON: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"reading JSON config: {config_path}: cannot read: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"reading JSON config: {config_path}: top level must be an object")
    return _checked_config(raw, config_path.resolve().parent, case, config_path)


def config_from_dict(raw: Any) -> Config:
    """校验一份直接给出的配置字典，结构和 ``input.json`` 相同，相对路径按当前目录解析。

    库的 ``oj.load`` 收字典时走这里，配置可以直接写在脚本里，不用另存一个 JSON 文件。
    校验和报错与读文件的是同一套。
    """
    if not isinstance(raw, dict):
        raise ConfigError(f"top level of the config dict must be an object, got "
                          f"{type(raw).__name__}")
    return _checked_config(raw, Path.cwd().resolve(), None, None)


def _checked_config(raw: dict[str, Any], directory: Path, case: str | None,
                    path: Path | None) -> Config:
    """校验 ``raw``（顶层已是对象）：逐字段查类型和取值域，路径按 ``directory`` 解析。"""
    values: dict[str, Any] = {}
    sources: dict[str, str] = {}
    declared: dict[str, str] = {}          # 参数名 → 先读到的 JSON 键；一个参数两个键时用

    allowed_top = set(_SCHEMA) | {"precision", "specificboundary"}
    unknown = sorted(set(raw) - allowed_top)
    if unknown:
        raise ConfigError(f"unknown top-level fields: {unknown}")

    # specificboundary 是顶层字符串（src/special_boundaries/ 下的脚本名，
    # 4.n 规格）：不走节→字段机制，单独解析。
    if "specificboundary" in raw:
        value = raw["specificboundary"]
        sources["specificboundary"] = "specificboundary"
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(blame(
                sources, "specificboundary",
                "specificboundary must be a string naming a script under src/special_boundaries/"))
        values["specificboundary"] = value.strip()

    # 先把每个字段登记成 (section, name, kind, dest, dotted, value)，查重后再校验值：
    # 一个参数有两个 JSON 键（inflow_profile），查重必须走在路径校验的前面，否则错键的
    # 值会先在路径解析时报错，把"两个键同时给了"这件事盖住。
    entries = []
    for section, spec in _SCHEMA.items():
        block = raw.get(section)
        if block is None:
            continue
        if not isinstance(block, dict):
            raise ConfigError(f"{section} needs an object, got {type(block).__name__}")
        unknown_fields = sorted(set(block) - set(spec))
        if unknown_fields:
            text = f"unknown fields: {[f'{section}.{u}' for u in unknown_fields]}"
            if section == "boundary" and "farfield" in unknown_fields:
                # 2026-11-27 起取消的字段：给出改法，免得照着旧 input.json 改半天。boundary.inflow 那时
                # 一起取消，Step 7 起这个名字改选入口的模式（给成对象时在取值校验里另报）。
                text += ("; boundary.farfield was removed, and boundary.inflow no longer holds the "
                         "inflow fields (it now selects the inlet mode); use boundary.aoa, "
                         "boundary.aoss and boundary.inflow_profile (README 1.3)")
            if section == "time" and "end_step" in unknown_fields:
                # 2026-12-02 起只看 end_time：老配置里的 end_step = N 换成 end_time = N·dt
                steps, dt, end_time = block.get("end_step"), block.get("dt"), block.get("end_time")
                numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool)
                              for v in (steps, dt)) and dt > 0
                if numbers:                # 原来时间先到的，停的还是那个时间
                    earlier = isinstance(end_time, (int, float)) and not isinstance(end_time, bool)
                    target = min(steps * dt, end_time) if earlier else steps * dt
                    how = f"replace end_step = {steps} by end_time = {target:.12g}"
                else:
                    how = "replace end_step = N by end_time = N * dt"
                text += ("; time.end_step was removed, the run stops at end_time only: "
                         + how)
            raise ConfigError(text)
        for name, value in block.items():
            kind, dest = spec[name]
            entries.append((section, name, kind, dest, f"{section}.{name}", value))

    for _section, _name, _kind, dest, dotted, _value in entries:
        if dest in declared:
            raise ConfigError(
                f"{where(dest)}: {declared[dest]} and {dotted} both give this parameter; give only "
                f"one")
        declared[dest] = dotted

    for section, name, kind, dest, dotted, value in entries:
        sources[dest] = dotted
        try:
            if dest == "boundary_inflow" and isinstance(value, dict):
                # 2026-11-27 以前 boundary.inflow 是来流的五个场，取消了；Step 7 起这个名字改选入口的
                # 模式。照着旧 input.json 写的，说清剖面文件的新去处。
                raise ConfigError(
                    "boundary.inflow no longer holds the inflow fields; it now selects the inlet "
                    "mode, \"profile\" or \"digital_filter\"; give the inflow profile file as "
                    "boundary.inflow_profile (README 1.3)")
            values[dest] = _validate_value(kind, value, dotted, directory)
        except ConfigError as exc:
            raise ConfigError(blame(sources, dest, str(exc))) from exc

    if "precision" in raw:
        precision = raw["precision"]
        if precision not in ("fp64", "fp32"):
            raise ConfigError(blame(
                {"fp32": "precision"}, "fp32",
                f"precision needs \"fp64\" or \"fp32\", got {precision!r}"))
        values["fp32"] = precision == "fp32"
        values["fp64"] = precision == "fp64"
        sources["fp32"] = sources["fp64"] = "precision"

    if "case" in values and values["case"] not in CASE_NAMES:
        raise ConfigError(blame(
            sources, "case",
            f"case.name must be one of {', '.join(CASE_NAMES)}, got {values['case']!r}"))

    _semantic_checks(values, sources, case or "sod")
    return Config(path=path, values=values, sources=sources)


def derive_prefix(mesh_file: str | None, case_name: str) -> str:
    """输出前缀：网格文件名去最后一个扩展名，否则算例名。"""
    if mesh_file:
        name = os.path.basename(str(mesh_file))
        prefix, _ = os.path.splitext(name)
        prefix = prefix.strip()
        if not prefix or prefix in (".", "..") or prefix.startswith(".") \
                or "/" in prefix or "\\" in prefix:
            raise ConfigError(f"cannot derive the output prefix from the mesh file name: "
                              f"{mesh_file!r}")
        return prefix
    if not case_name:
        raise ConfigError("a case name must be given as the output prefix when there is no mesh "
                          "file")
    return str(case_name)


def resolve_args(explicit: Mapping[str, Any], config: Config | None,
                 defaults: argparse.Namespace) -> argparse.Namespace:
    """合并 默认值 → JSON → 显式 CLI，并记录每个参数的来源。"""
    merged = dict(vars(defaults))
    sources = {key: "default" for key in merged}
    if config is not None:
        merged.update(config.values)
        sources.update({key: config.sources[key] for key in config.values})
    merged.update(explicit)
    sources.update({key: "cli" for key in explicit})

    # precision 是互斥开关：显式 --fp32/--fp64 必须压掉另一侧。
    if explicit.get("fp32"):
        merged["fp32"], merged["fp64"] = True, False
        sources["fp32"], sources["fp64"] = "cli", "cli"
    elif explicit.get("fp64"):
        merged["fp32"], merged["fp64"] = False, True
        sources["fp32"], sources["fp64"] = "cli", "cli"

    # 适用范围按"JSON 显式值 ∪ 命令行显式值"校验，纯 CLI 也执行：
    # explicit 只含用户真给过的参数（缺省值不在内），合并缺省值会把
    # p_grad=0.1 之类的缺省误判为越界。此前只在有 JSON 时校验且只查
    # config.values——`--case sod --outlet-ghost copy` 能通过解析（Astra
    # 第十轮）。
    given = {**(config.values if config is not None else {}), **explicit}
    _validate_applicability(given, merged.get("case", "sod"), sources)

    fmt = merged.get("mesh_format")
    if fmt is None:
        fmt = "cgns" if merged.get("mesh") else "builtin"
        merged["mesh_format"] = fmt
        sources["mesh_format"] = "mesh.format (inferred)"
    if fmt not in MESH_FORMATS:
        raise ConfigError(blame(
            sources, "mesh_format", f"mesh.format needs one of {MESH_FORMATS}, got {fmt!r}"))
    if merged.get("mesh") and fmt != "cgns":
        raise ConfigError(blame(sources, "mesh",
                                "mesh.file is only available when mesh.format=\"cgns\""))
    if fmt == "cgns" and not merged.get("mesh"):
        raise ConfigError(blame(sources, "mesh", "mesh.format=\"cgns\" needs mesh.file"))
    if fmt == "cgns" and merged.get("case", "sod") not in CGNS_CASES:
        raise ConfigError(blame(
            sources, "case",
            _cgns_only(merged.get("case", "sod"))))
    if fmt != "cgns" and merged.get("case") == "external_flow":
        raise ConfigError(blame(
            sources, "mesh", "external_flow requires a CGNS mesh: give mesh.file"))
    # outlet_ghost 只有 CGNS 装配分支消费。内置网格的 plate 显式给出时此前
    # 静默通过，用户会以为跑了零梯度出口（Astra 第十一轮）。
    if fmt != "cgns" and "boundary_outlet_ghost" in given:
        raise ConfigError(blame(
            sources, "boundary_outlet_ghost",
            "boundary.outlet_ghost only applies to external_flow with a CGNS mesh: the built-in "
            "mesh does not use this switch"))
    # farfield_band 同样只有 CGNS 装配分支消费（内置算例的带由 plate_dif_bound 给）。
    if fmt != "cgns" and "boundary_farfield_band" in given:
        raise ConfigError(blame(
            sources, "boundary_farfield_band",
            "boundary.farfield_band only applies to external_flow with a CGNS mesh: the built-in "
            "cases set their bands with plate_dif_bound"))
    # 滚动输出 plt 只有 CGNS 网格写得出来（每块带着坐标）。内置算例开了就报错，不悄悄跳过。
    if merged.get("rolling_plt") and fmt != "cgns":
        raise ConfigError(blame(
            sources, "rolling_plt",
            "output.rolling_plt only applies to a CGNS mesh: the built-in cases have no "
            "coordinates, there is nothing to write"))
    # time.resetmean 只在续算时有意义：没有检查点可续却给了它，多半是配置写错了
    if merged.get("resetmean") and not merged.get("restart"):
        raise ConfigError(blame(
            sources, "resetmean",
            "time.resetmean only applies to a restart: give time.restart"))
    # time.restart_allow_mismatch 同理
    if merged.get("restart_allow_mismatch") and not merged.get("restart"):
        raise ConfigError(blame(
            sources, "restart_allow_mismatch",
            "time.restart_allow_mismatch only applies to a restart: give time.restart"))

    # 网格尺寸只保留 i/j/k 入口。JSON 不提供维数（Step 3 口径），
    # 命令行与默认值必须给出正整数。
    for canonical in ("ni", "nj", "nk"):
        if merged[canonical] < 1:
            raise ConfigError(blame(
                sources, canonical,
                f"mesh size {canonical} must be a positive integer, got {merged[canonical]!r}"))

    if merged.get("case") == "plate":
        if merged["plate_x0"] >= merged["plate_x1"]:
            raise ConfigError(blame(
                sources, "plate_x0",
                f"plate_x0 must be less than plate_x1, got {merged['plate_x0']:g} "
                f"and {merged['plate_x1']:g}"))
        if merged["plate_h"] <= 0.0:
            raise ConfigError(blame(
                sources, "plate_h",
                f"plate_h must be a positive number, got {merged['plate_h']:g}"))
    if merged.get("plate_dif_bound") is not None:
        _check_dif_bound(merged["plate_dif_bound"], sources)

    case_name = merged.get("case", "sod")
    merged["out_prefix"] = derive_prefix(merged.get("mesh"), case_name)
    sources["out_prefix"] = "mesh.file" if merged.get("mesh") else "case.name"

    ns = argparse.Namespace(**merged)
    ns.config_path = str(config.path) if config is not None and config.path is not None else None
    ns.config_dict = config is not None and config.path is None
    ns.config_sources = sources
    return ns


def config_origin(args) -> str:
    """启动信息里 ``config=`` 那一项：配置文件的路径；配置是字典给的写 ``dict``；都没有
    （纯命令行）写 ``cli``。"""
    path = getattr(args, "config_path", None)
    return path or ("dict" if getattr(args, "config_dict", False) else "cli")
