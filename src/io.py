"""IO：npz 快速读写（自用缓存/存档）和检查点。

快速格式：未压缩 npz（numpy 原生、零依赖、顺序读取快）。度量缓存走这里。
检查点每个保存步一个 NPZ：每块一个数组 ``b{块号}``，形状 (5, nk, nj, ni)，第一根轴
依次是原始变量 ρ、u、v、w、T，只有内区，各块用自己的形状；另带 ``_meta``（JSON 的
UTF-8 字节存成 uint8 数组）和 ``_blocks``（块清单，编码与 ``_meta`` 相同）：多块记每块的名字和
尺寸，等价整块的顶点数、各块的起止下标要网格旁有旁记并且对得上才记（多块的 ``_meta.mesh``
只有格式和文件）；单块只有一项，记名字和尺寸。入口合并以前写的单块检查点没有 ``_blocks``，读入口
照样认。原码的 dat 文件（网格、场、in 文件）由 ``mesh.py``、``infile.py`` 读。
"""

import json
import math
import os
import re
import tempfile
import zipfile

import numpy as np


class CheckpointError(ValueError):
    """检查点读不了、不是检查点、块清单或数组与它对不上。"""


_BLOCK_KEY = re.compile(r"b(\d+)\Z")


def checkpoint_name(prefix: str, step: int) -> str:
    """返回八位步号的 NPZ 文件名：``<prefix>-istep-00000001.npz``。

    步号超过八位时自然扩展，不截断；负步号或非整数直接报错。
    """
    if isinstance(step, bool) or not isinstance(step, int):
        raise TypeError(f"step must be an integer, got {type(step).__name__}")
    if step < 0:
        raise ValueError(f"step cannot be negative, got {step}")
    return f"{prefix}-istep-{step:08d}.npz"


def time_to_save(step: int, kstep_save: int, finished: bool) -> bool:
    """保存条件：步号是保存间隔的整数倍，或者到达了终止时间。"""
    return step % kstep_save == 0 or finished


def steps_to_end(t: float, end_time: float, dt: float) -> int:
    """从时刻 ``t`` 走到 ``end_time`` 还要走的整步数：向上取整，最后一步可以截短。

    ``t`` 离 ``end_time`` 不到 1e-9（相对 ``end_time``）时返回 0，算已经到了：``t`` 是一步步加出来的，
    长算例的末尾会比 ``end_time`` 小一点（25 万步差 2e-11），不然从末步的检查点再续，会多走一个
    零长度的步。剩下的时间是 dt 的整数倍时，商会因为舍入差一位（2.9999999999999996 或
    3.0000000000000004），减去一个相对 1e-9 的容差再取整，两种情况都得到 3。推进只按步数判停。
    """
    left = end_time - t
    if left <= 1e-9 * max(1.0, abs(end_time)):
        return 0
    ratio = left / dt
    return math.ceil(ratio - 1e-9 * max(1.0, ratio))


def primitive_array(cons, phys):
    """内区的守恒量 (5, nk, nj, ni) 换成原始变量，交回显卡上的 (5, nk, nj, ni)：依次是 ρ、u、v、w、T。

    ``cons`` 在显卡上时整个换算不出显卡：逐 op 地算（:func:`boundary.primitive`），五份在显卡上
    ``jnp.stack`` 成一份，调用方一次取回。不整段 jit：融合会改运算的分组，逐位就不一样了。

    「FP32 状态 + 补偿阶段更新」（``config.state_fp32()``）下状态是 FP32，这里先升到 FP64 再换算：
    压力、温度和内能的恢复留 FP64（sol 第 39 轮的第一版保留精度）。别的策略下不升精度，行为不变。
    """
    import jax.numpy as jnp

    from . import config
    from .boundary import primitive
    value = jnp.asarray(cons)
    if config.state_fp32():
        value = value.astype(jnp.float64)
    rho, u, T = primitive(value, phys)
    return jnp.stack([rho, u[0], u[1], u[2], T])


def primitive_of(cons, phys):
    """内区的守恒量 (5, nk, nj, ni) 换成原始变量 (5, nk, nj, ni)：依次是 ρ、u、v、w、T。

    交回独立、可写的主机数组：换算在显卡上做完（:func:`primitive_array`），一次取回。
    """
    return np.array(primitive_array(cons, phys))


def primitive_field(cons, grid, phys):
    """存盘用的一块内区原始变量 (5, nk, nj, ni)。

    ``cons`` 在显卡上时先在显卡上切内区、换算，只取回一次；交回独立、可写的主机数组，和
    下一步要捐出去的场不共用内存。
    """
    return np.array(primitive_array(cons[grid.inner()], phys))


def conservative_of(field, phys):
    """读回用：原始变量 (5, nk, nj, ni) 换成守恒量，第一根轴依次是 ρ、ρu、ρv、ρw、ρE。"""
    from .cases import cons_from_state
    return cons_from_state(
        {"rho": field[0], "u": field[1], "v": field[2], "w": field[3], "T": field[4]}, phys)


def phys_from_meta(meta):
    """按检查点自己记的物性搭一个物性参数；换算只用到 Cv。"""
    from .viscous import PhysParams
    try:
        return PhysParams(gamma=meta["gamma"], Ama=meta["Ama"])
    except KeyError as exc:
        raise CheckpointError(
            f"the checkpoint's _meta has no {exc.args[0]!r}, cannot convert to primitive "
            f"variables") from exc


def save_checkpoint(path, fields, meta=None, blocks=None, extra=None, atomic=False):
    """检查点：fields 是 {b{块号}: 数组}；给了 ``blocks`` 就另写块清单 ``_blocks``，编码与 ``_meta`` 相同。

    ``extra`` 是别的数组（时间平均的累加状态 ``_mean0``、``_mean1``…，V1.0 计划 Step 6）；
    ``atomic=True`` 时先写临时文件、写完才替换（给 ``_FILEm.npz`` 用）。
    """
    arrays = dict(fields)
    if blocks is not None:
        arrays["_blocks"] = _json_array(blocks)
    if extra:
        arrays.update(extra)
    save_npz(path, arrays, meta, atomic=atomic)


def _json_array(value):
    return np.frombuffer(json.dumps(value).encode("utf-8"), dtype=np.uint8)


#: 检查点里时间平均的累加状态（V1.0 计划 Step 6）：每个块一个数组和，名字是 ``_mean`` 加块号
_MEAN_KEY = re.compile(r"_mean(\d+)")
#: 检查点里数字滤波入口的状态（V1.0 计划 Step 7）：三个 ``_df_`` 开头的数组也是附加数组
_DF_KEY = re.compile(r"_df_\w+")
#: 检查点里「FP32 状态 + 补偿阶段更新」的补偿项（V1.0 计划 Step 8 精度专项）：每块一个内区数组，
#: 名字是 ``_comp`` 加块号，形状与 ``b{块号}`` 相同
_COMP_KEY = re.compile(r"_comp(\d+)")
#: 补偿项键的前缀：带这个前缀的键都算补偿项（``_compX`` 这种连块号都不是的也算，:func:`load_comp`
#: 读的时候照样报；主场读取 :func:`load_checkpoint` 把这一组键排除在外）
_COMP_PREFIX = "_comp"


def load_comp(path):
    """检查点里的补偿项（:func:`config.state_fp32` 的策略写进去的）：按块号排的各个内区数组。

    没有这一项的检查点（别的精度策略写的、这一项加进来以前写的）返回 ``None``。读盘和解码出的错
    包成带路径的 ``CheckpointError``。

    键名必须是 ``_comp0``、``_comp1``…… 连续无缺号（``_comp00`` 这种写法是重复的块号），每个数组
    是 FP32 且全部有限；不合这些的报 ``CheckpointError``，不把别的块号的数组静默配给这一块
    （sol 第 42、43 轮）。``_comp`` 前缀的键都算补偿项：``_compX`` 这种连块号都不是，照样报。
    """
    try:
        with np.load(path) as data:
            names = [name for name in data.files if name.startswith(_COMP_PREFIX)]
            if not names:
                return None
            found = [(name, data[name]) for name in names]
    except (OSError, ValueError, KeyError, TypeError, EOFError,
            zipfile.BadZipFile) as exc:      # BadZipFile：写到一半中断的文件
        raise CheckpointError(f"{path} cannot be read: {type(exc).__name__}: {exc}") from exc
    # 校验放在读盘那一段以外：自己抛的 CheckpointError（ValueError 的子类）不要被再包一层
    def refuse():
        raise CheckpointError(
            f"{path} holds the compensation terms {sorted(names)}: the block numbers must be "
            "_comp0, _comp1, ... without gaps or repeats")

    if any(not _COMP_KEY.fullmatch(name) for name in names):
        refuse()                                   # _compX 这种：连块号都不是
    arrays = []
    for index, (name, array) in enumerate(
            sorted(found, key=lambda item: int(item[0][len(_COMP_PREFIX):]))):
        if name != f"_comp{index}":
            refuse()
        if array.dtype != np.float32:
            raise CheckpointError(
                f"{path}: the compensation term {name} is {array.dtype}, this build reads float32")
        if not np.isfinite(array).all():
            raise CheckpointError(f"{path}: the compensation term {name} holds non-finite values")
        arrays.append(array)
    return arrays


def load_mean(path):
    """检查点里时间平均的累加状态：(按块号排的各个和, ``_meta`` 里的 ``statistics`` 那一节)。

    没有这一项的检查点（没开统计的运行写的，或者 Step 6 以前写的）返回 ``None``。
    """
    with np.load(path) as data:
        keys = sorted((name for name in data.files if _MEAN_KEY.fullmatch(name)),
                      key=lambda name: int(name[len("_mean"):]))
        if not keys:
            return None
        meta = json.loads(data["_meta"].tobytes().decode("utf-8"))
        return [data[name] for name in keys], meta.get("statistics")


def has_mean(path) -> bool:
    """检查点里有没有时间平均的累加状态。只看键名、不读数组。"""
    with np.load(path) as data:
        return any(_MEAN_KEY.fullmatch(name) for name in data.files)


def has_comp(path) -> bool:
    """检查点里有没有补偿项（``_comp`` 前缀的键都算）。只看键名、不读数组。

    不用补偿项的策略续算时用它：那一路只提示丢掉，补偿项不合格（:func:`load_comp` 会报的那些）
    不该拦住那次续算。
    """
    with np.load(path) as data:
        return any(name.startswith(_COMP_PREFIX) for name in data.files)


def load_df(path):
    """检查点里数字滤波入口的状态（V1.0 计划 Step 7）：(三个 ``_df_`` 数组, ``_meta`` 的
    ``digitalfilter`` 一节)。

    只有 ``_meta`` 里没有 ``digitalfilter`` 这一节、三个 ``_df_`` 数组也都不在，才算旧文件，
    返回 ``(None, None)``；有数组却没有这一节、这一节不是字典、有这一节但缺数组，都是坏
    文件，抛 ``CheckpointError``。读盘和解码出的错包成带路径的 ``CheckpointError``。
    数组名见 ``digitalfilter.DF_ARRAYS``。"""
    from . import digitalfilter
    try:
        with np.load(path) as data:
            names = set(data.files)
            meta = json.loads(data["_meta"].tobytes().decode("utf-8"))
            arrays = {name: data[name] for name in digitalfilter.DF_ARRAYS if name in names}
    except (OSError, ValueError, KeyError, TypeError, EOFError,
            zipfile.BadZipFile) as exc:      # BadZipFile：写到一半中断的文件
        raise CheckpointError(f"{path} cannot be read: {type(exc).__name__}: {exc}") from exc
    if not isinstance(meta, dict):
        raise CheckpointError(f"{path}: the _meta of the checkpoint is not an object "
                              f"(got {type(meta).__name__})")
    df_prefixed = {k for k in names if k.startswith("_df_")}
    if "digitalfilter" not in meta:
        if df_prefixed:
            raise CheckpointError(
                f"{path}: the file holds the digital-filter array(s) {sorted(df_prefixed)} "
                f"but its _meta has no digitalfilter section; the file is damaged")
        return None, None
    info = meta["digitalfilter"]
    if not isinstance(info, dict):
        raise CheckpointError(f"{path}: the digitalfilter section in _meta is not an object "
                              f"(got {type(info).__name__})")
    unknown_df = df_prefixed - set(digitalfilter.DF_ARRAYS)
    if unknown_df:
        raise CheckpointError(
            f"{path}: the file holds unknown digital-filter array(s) {sorted(unknown_df)}")
    missing = [name for name in digitalfilter.DF_ARRAYS if name not in arrays]
    if missing:
        raise CheckpointError(
            f"{path}: the checkpoint records a digital-filter inlet state but is missing "
            f"the array(s) {missing}")
    return arrays, info


def load_checkpoint(path, phys=None, inner=None):
    """读回检查点，返回 (meta, 块清单, 各块的数组)。

    各块的数组是按块号排的列表，每项是那一块的 (5, nk, nj, ni) 原始变量；单块的列表
    只有一项。文件里没有块清单时（入口合并以前写的单块检查点），块清单是空字典；给了清单的，
    至少要有一块，块数和数组一样多，尺寸逐块对得上。
    更早的单块检查点（``cons_0`` 到 ``cons_4``）在这里
    换成原始变量：物性没给时，用它自己 ``_meta`` 里的 ``gamma`` 和 ``Ama`` 现搭一个。
    ``inner`` 给出时逐块核对形状，依次是各块内区的 (nk, nj, ni)；不同就报错，不做广播。
    """
    try:
        with np.load(path) as data:
            if "_meta" not in data.files:
                raise CheckpointError(f"{path} is missing _meta")
            meta = json.loads(data["_meta"].tobytes().decode("utf-8"))
            if not isinstance(meta, dict):
                raise CheckpointError(f"{path}: _meta is not an object")
            listed = "_blocks" in data.files
            keys = [name for name in data.files
                    if name not in ("_meta", "_blocks") and not _MEAN_KEY.fullmatch(name)
                    and not _DF_KEY.fullmatch(name) and not name.startswith(_COMP_PREFIX)]
            if keys and all(_BLOCK_KEY.fullmatch(name) for name in keys):
                order = sorted(keys, key=lambda name: int(name[1:]))
                if [int(name[1:]) for name in order] != list(range(len(order))):
                    raise CheckpointError(f"{path}: block numbers are not contiguous: "
                                          f"{sorted(keys)}")
                if not listed and len(order) != 1:
                    raise CheckpointError(
                        f"{path} has no block list but more than one array: {sorted(keys)}; "
                        "a single-block checkpoint can only have b0")
                fields = [data[name] for name in order]
            elif sorted(keys) == [f"cons_{i}" for i in range(5)] and not listed:
                cons = np.stack([data[f"cons_{i}"] for i in range(5)])
                # 换成文件自己的类型：换算在 float32 的运行里会降精度，续算要靠它提示
                fields = [primitive_of(cons, phys if phys is not None else phys_from_meta(meta))
                          .astype(cons.dtype)]
            else:
                raise CheckpointError(f"{path} is not a checkpoint: the arrays are named "
                                      f"{sorted(keys)}")
            blocks = (json.loads(data["_blocks"].tobytes().decode("utf-8")) if listed else {})
            if not isinstance(blocks, dict):
                raise CheckpointError(f"{path}: the block list is not an object")
            if listed and not (isinstance(blocks.get("blocks"), list) and blocks["blocks"]):
                # 给了清单却没有块：多块的续算会因此跳过块名和尺寸的核对（sol 第 13 轮）
                raise CheckpointError(f"{path}: the block list has no blocks")
    except CheckpointError:
        raise
    except (OSError, ValueError, KeyError, TypeError, EOFError,
            zipfile.BadZipFile) as exc:          # BadZipFile：写到一半中断的文件
        raise CheckpointError(f"{path} cannot be read: {type(exc).__name__}: {exc}") from exc
    _check_shapes(path, blocks, fields, inner)
    return meta, blocks, fields


def _check_shapes(path, blocks, fields, inner):
    """数组都是 (5, nk, nj, ni)；有块清单的逐块对照块数和尺寸；``inner`` 给出时与这一次的内区对照。"""
    shapes = []
    for index, field in enumerate(fields):
        if field.ndim != 4 or field.shape[0] != 5:
            raise CheckpointError(
                f"{path}: b{index} has shape {field.shape}, expected (5, nk, nj, ni)")
        shapes.append(tuple(int(value) for value in field.shape[1:]))
    entries = blocks.get("blocks", []) if blocks else []
    if blocks and (not isinstance(entries, list) or len(entries) != len(fields)):
        raise CheckpointError(f"{path}: the number of blocks in the block list does not match the "
                              f"number of arrays")
    for index, (entry, shape) in enumerate(zip(entries, shapes)):
        size = entry.get("size") if isinstance(entry, dict) else None
        if size != list(shape[::-1]):
            raise CheckpointError(
                f"{path}: block {index} in the block list records size={size!r}, "
                f"but the array interior (nk, nj, ni) is {shape}")
    if inner is not None:
        wanted = [tuple(int(value) for value in shape) for shape in inner]
        if wanted != shapes:
            raise CheckpointError(
                f"{path}: the block interiors (nk, nj, ni) have shapes {shapes}, "
                f"this run's mesh has {wanted}")


def block_window(entry, shift=0):
    """块清单里一块的范围在全局数组上的切片，轴序 (k, j, i)。起止是 (i, j, k)。"""
    k0, j0, i0 = (value + shift for value in entry["start"][::-1])
    k1, j1, i1 = (value + shift for value in entry["stop"][::-1])
    return (slice(k0, k1), slice(j0, j1), slice(i0, i1))


def assemble(note, pieces):
    """按块清单把各块内区的数组拼回等价单块的内区。

    ``pieces`` 是 {块名: 数组}，数组的最后三个轴是 (k, j, i)，长度是各块的内区；
    前面可以再带别的轴。切口那一层两块各有一份，后写的盖住先写的。块清单里没有
    位置时报错：那样的块清单拼不出全局场。
    """
    if ("global_vertices" not in note
            or any("start" not in entry or "stop" not in entry for entry in note["blocks"])):
        raise CheckpointError("the block list has no block positions, cannot assemble the global "
                              "field")
    nk, nj, ni = note["global_vertices"][::-1]
    first = next(iter(pieces.values()))
    lead = (slice(None),) * (first.ndim - 3)
    out = np.empty(first.shape[:-3] + (nk, nj, ni), dtype=first.dtype)
    for entry in note["blocks"]:
        window = block_window(entry)
        piece = pieces[entry["name"]]
        if tuple(piece.shape[-3:]) != tuple(s.stop - s.start for s in window):
            raise CheckpointError(
                f"{entry['name']!r} covers {entry['start']} to {entry['stop']} in the block list, "
                f"but the array interior (ni, nj, nk) is {piece.shape[-3:][::-1]}")
        out[lead + window] = piece
    return out


def restart_clock(meta) -> tuple[int, float]:
    """检查点 ``_meta`` 里的步号和时间。步号不是非负整数、时间不是有限数的报 ``CheckpointError``。"""
    step, t = meta.get("step"), meta.get("t")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise CheckpointError("step in _meta is not a non-negative integer")
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not np.isfinite(t):
        raise CheckpointError("t in _meta is not a finite number")
    return int(step), float(t)


def clobber_step(restart, out_dir, prefix, step):
    """续算的检查点会不会被这次运行写出的文件覆盖；会就返回那一步的步号，不会返回 None。

    会覆盖的情形：检查点在输出目录里，文件名是这次运行的前缀加一个比它记的步号大的
    步号，比如被改过名。文件名与记的步号一致时不会发生：以后的文件步号都更大。
    """
    name = os.path.basename(str(restart))
    head, marker, tail = name.rpartition("-istep-")
    if not marker or head != str(prefix) or not tail.endswith(".npz"):
        return None
    digits = tail[:-4]
    if not digits.isdigit() or int(digits) <= step:
        return None
    target = os.path.join(str(out_dir), name)
    if os.path.normcase(os.path.abspath(target)) != os.path.normcase(os.path.abspath(str(restart))):
        return None
    return int(digits)


def legacy_case_note(meta, case) -> str | None:
    """检查点是改名以前写的、算例名要按新名字认的时候，返回一句提示；其余返回 None。

    配 CGNS 网格的那条路（单块和多块）2026-11-27 起叫 ``external_flow``，以前叫
    ``plate``。改名以前写的检查点，算例名记的还是 plate，网格格式记的是 cgns：
    认作 external_flow。内置网格的 plate 检查点网格格式不是 cgns，不在其列。
    """
    mesh = meta.get("mesh")
    if (meta.get("case") == "plate" and case == "external_flow"
            and isinstance(mesh, dict) and mesh.get("format") == "cgns"):
        return (f"the checkpoint records the case name 'plate', the name the CGNS path had "
                f"before it was renamed; restarting as {case!r}")
    return None


def check_mesh(meta, case, zones, blocks=None) -> tuple[list, list]:
    """核对检查点记的网格与这一次的是不是同一个：算例名，以及每个 zone 的名字和顶点数。

    ``zones`` 是按文件顺序排的 [(zone 名或 None, (ni, nj, nk))]，内置网格的 zone 名是
    None。多块的检查点另给 ``blocks``（块清单里各项，含名字和尺寸）。只核对结构，不核对
    坐标：名字和顶点数都相同的两个网格算同一个。网格的格式不在这里核，由 :func:`restore_run`
    统一核。返回 (对不上的项, 没核对到的项)：检查点里记了的项就比，没记的列进第二样。
    """
    problems, unchecked = [], []
    if "case" in meta:
        if meta["case"] != case and legacy_case_note(meta, case) is None:
            problems.append(f"case name differs: the checkpoint has {meta['case']!r}, "
                            f"this run has {case!r}")
    else:
        unchecked.append("case name")
    if blocks is not None:
        found_names = [entry.get("name") for entry in blocks]
        found_sizes = [entry.get("size") for entry in blocks]
        if found_names != [zone for zone, _ in zones]:
            problems.append(f"block names differ: the checkpoint has {found_names}, "
                            f"this run has {[zone for zone, _ in zones]}")
        if found_sizes != [list(size) for _, size in zones]:
            problems.append(f"block sizes differ: the checkpoint has {found_sizes}, "
                            f"this run has {[list(size) for _, size in zones]}")
        return problems, unchecked
    zone, size = zones[0]
    mesh = meta.get("mesh")
    if isinstance(mesh, dict) and isinstance(mesh.get("size"), list):
        if mesh["size"] != list(size):
            problems.append(f"mesh size differs: the checkpoint has {mesh['size']}, "
                            f"this run has {list(size)}")
        name = mesh.get("zone")
        if zone is not None:
            if name:
                if name != zone:
                    problems.append(f"zone name differs: the checkpoint has {name!r}, this run has "
                                    f"{zone!r}")
            else:
                unchecked.append("zone names")
    elif "N" in meta:
        if meta["N"] != size[0]:
            problems.append(f"mesh size differs: the checkpoint has N={meta['N']}, "
                            f"this run has ni={size[0]}")
        unchecked.append("zone names and the other two dimensions" if zone is not None
                         else "the other two dimensions")
    else:
        unchecked.append("mesh size")
    return problems, unchecked


def _check_one_block(meta, case, block, listed):
    """多块的运行只有一块时，核单块检查点记的网格身份（V1.0 计划 Step 3.5）。

    带块清单的按清单核块名和尺寸；``_meta`` 里还记着 zone 和尺寸的（入口合并以后写的那一段单块
    检查点）两样都核，清单和 ``_meta`` 对不上先报文件自己不自洽。没有清单的（更早的单块检查点，
    或只有 ``cons_0..4``）按 ``_meta`` 里的网格核（或旧的 ``N``）。
    """
    from .errors import SetupError
    zone, size = block.name, (block.grid.ni, block.grid.nj, block.grid.nk)
    recorded = meta.get("mesh")
    old_style = isinstance(recorded, dict) and isinstance(recorded.get("size"), list)
    if not listed:
        return check_mesh(meta, case, [(zone, size)])
    name = listed["blocks"][0].get("name")
    meta_zone = recorded.get("zone") if old_style else None
    if meta_zone is not None and name != (meta_zone or "b0"):
        raise SetupError("cannot restart from the checkpoint: the block list names the block "
                         f"{name!r} but _meta records the zone {meta_zone!r}")
    problems, unchecked = check_mesh(meta, case, [(zone, size)], listed["blocks"])
    if old_style:
        more, missing = check_mesh(meta, case, [(zone, size)])
        problems += [item for item in more if item not in problems]
        unchecked += [item for item in missing if item not in unchecked]
    return problems, unchecked


def restore_run(args, blocks, params, *, single, mesh=None):
    """读检查点，核对网格，给出续算的起点、时间和步号。内置网格和 CGNS 网格共用。

    ``blocks`` 是这次运行有序的块（每块有 ``name``、``grid``、``cons0``）。``single`` 说明这次是内置网格
    的运行：检查点必须只有一个数组，按 ``_meta`` 里记的网格核对——``mesh`` 是这次的网格（格式、文件、
    zone、尺寸，内置网格的 zone 是空串）；清单里记了块名、``_meta`` 里记了 zone 名（内置网格是空串，清单里
    记 ``b0``）而对不上时，这张检查点是改坏的。多块运行的检查点不止一个数组，按块清单核对块名和尺寸。
    内置网格现在也写一块的清单，核对网格时不看它。文件里记了网格格式的，格式必须和这一次的运行一样
    （内置网格 ``builtin``、CGNS ``cgns``）；没记的旧文件不查。每块以自己的 ``cons0`` 为底，只把内区
    换成检查点的原始变量换算出的守恒量。

    多块的运行只有一块时（一块的 CGNS 网格走多块的装配，V1.0 计划 Step 3.5），单块检查点的新旧写法
    都能续，核对见 :func:`_check_one_block`。

    报错分两类。``ConfigError``：这一次的输出会覆盖这张检查点、网格对不上。``SetupError``：检查点
    读不了、给反了、自己前后不一致、场放不进这一次的内区。先核对网格，再看场放不放得进。返回
    ({块名: 起点}, t, step, 启动时要提示的事)。
    """
    from . import config, runtime_config
    from .errors import SetupError
    try:
        meta, listed, fields = load_checkpoint(args.restart, params)
        step, t = restart_clock(meta)
    except CheckpointError as exc:
        raise SetupError(f"cannot restart from the checkpoint: {exc}") from exc
    if len(fields) == 1 and len(blocks) > 1:
        raise SetupError("cannot restart from the checkpoint: it is a single-block checkpoint, "
                         "a multi-block run can only restart from a multi-block checkpoint")
    if len(fields) != 1 and len(blocks) == 1:
        raise SetupError("cannot restart from the checkpoint: it is a multi-block checkpoint, a "
                         "single-block run can only restart from a single-block checkpoint")
    prefix = getattr(args, "out_prefix", None) or args.case
    clash = clobber_step(args.restart, args.out_dir, prefix, step)
    if clash is not None:
        raise runtime_config.ConfigError(
            f"the restart checkpoint {args.restart} would be overwritten by the file this run "
            f"writes at step {clash}"
            " (the step number in its file name is larger than the one it records); use another "
            "output directory, or move the checkpoint away")
    sizes = [(block.grid.ni, block.grid.nj, block.grid.nk) for block in blocks]
    if single:
        zone = (mesh or {}).get("zone") or None
        recorded = meta.get("mesh")
        listed_name = listed["blocks"][0].get("name") if listed else None
        meta_zone = recorded.get("zone") if isinstance(recorded, dict) else None
        # 清单和网格身份都记了才比：内置网格的 zone 是空串，清单里记 b0；旧文件缺一样就不比
        if listed_name is not None and meta_zone is not None and listed_name != (meta_zone or "b0"):
            raise SetupError("cannot restart from the checkpoint: the block list names the block "
                             f"{listed_name!r} but _meta records the zone {meta_zone!r}")
        problems, unchecked = check_mesh(meta, args.case, [(zone, sizes[0])])
    elif len(blocks) == 1:
        problems, unchecked = _check_one_block(meta, args.case, blocks[0], listed)
    else:
        problems, unchecked = check_mesh(
            meta, args.case, [(block.name, size) for block, size in zip(blocks, sizes)],
            listed["blocks"])
    recorded = meta.get("mesh")           # 文件记了格式就得和这一次的一样；没记的旧文件不查
    if isinstance(recorded, dict) and "format" in recorded:
        if recorded["format"] != ("builtin" if single else "cgns"):
            problems.append(f"mesh format differs: the checkpoint has {recorded['format']!r}, "
                            f"this run has {'builtin' if single else 'cgns'!r}")
    if problems:
        raise runtime_config.ConfigError(
            "the restart checkpoint does not match the mesh of this run: " + "; ".join(problems))
    start, changed, dtype, field_dtype = {}, [], None, None
    # 「FP32 状态 + 补偿阶段更新」：续出来的起点按状态的表示存成 FP32；换算仍在 FP64 里做
    # （内能恢复留 FP64），算完再落到 FP32。别的策略下 dtype 就是 cons0 的精度，行为不变。
    state_fp32 = config.state_fp32()
    for block, field in zip(blocks, fields):
        dtype = np.float32 if state_fp32 else np.asarray(block.cons0).dtype
        field_dtype = field.dtype
        if single or len(blocks) == 1:
            inner = tuple(s.stop - s.start for s in block.grid.inner()[1:])
            if tuple(field.shape[1:]) != inner:
                raise SetupError(
                    "cannot restart from the checkpoint: the field does not fit the interior of "
                    "this run, the interior shapes differ, "
                    f"the checkpoint has {field.shape[1:]}, this run has {inner}")
        changed.append(field_dtype != dtype)
        own = np.array(block.cons0, dtype=dtype)
        source = field.astype(np.float64) if state_fp32 else field.astype(dtype)
        own[block.grid.inner()] = np.asarray(conservative_of(source, params), dtype=dtype)
        start[block.name] = own
    messages = []
    if unchecked:
        messages.append("checkpoint does not record these items; not checked: "
                        + ", ".join(unchecked))
    note = legacy_case_note(meta, args.case)
    if note:
        messages.append(note)
    recorded_plan = meta.get("precision_plan")
    plan_changed = recorded_plan is not None and recorded_plan != config.precision_plan()
    if plan_changed:
        # 检查点记了策略就必须和这一次的一样才对得上表示；不一样只提示，不静默改精度
        messages.append(f"precision plan changed: the checkpoint was written with "
                        f"{recorded_plan!r}, this run is {config.precision_plan()!r}; "
                        f"the restarted values will change accordingly")
    elif recorded_plan is None and state_fp32:
        # 旧检查点没记策略（它的策略未知）：这一次按 state-fp32-compensated 把读回来的场重建
        # 成 FP32 守恒状态，明说；缺补偿项的提示由 runner 按实际文件给
        messages.append("the checkpoint records no precision plan (its plan is unknown); this run "
                        "rebuilds the FP32 conservative state under state-fp32-compensated; for "
                        "full FP64 give numerics.precision_plan=\"fp64\" with x64 enabled")
    elif not state_fp32 and any(changed):
        messages.append(f"precision changed: the checkpoint is {field_dtype}, this run is {dtype}, "
                        f"the restarted values will change accordingly")
    recorded_state = meta.get("state_representation")
    if isinstance(recorded_state, dict):
        # 记下来的表示也核一遍：版本不是这一版读的那一版只提示；策略没变而表示变了
        # （记了表示、没记策略的检查点）同样提示
        mine = "fp32+comp-fp32" if state_fp32 else "fp64"
        if recorded_state.get("version") != 1:
            messages.append(f"state representation version {recorded_state.get('version')!r} in "
                            f"the checkpoint; this build reads version 1, the restarted values "
                            f"may differ")
        elif not plan_changed and recorded_state.get("state") not in (None, mine):
            messages.append(f"state representation changed: the checkpoint was written with "
                            f"{recorded_state.get('state')!r}, this run is {mine!r}; "
                            f"the restarted values will change accordingly")
    return start, float(t), int(step), messages


def checkpoint_meta(args, params, t, step, dt, viscous, mesh, ni=None):
    """检查点 ``_meta`` 的内容：原有的项不变，另加粘性开关、导数的阶数、精度和网格。
    单块给 ``ni``（记作 ``N``）；多块不给。

    精度策略和状态的表示版本也记在这里（V1.0 计划 Step 8 精度专项）：``precision_plan`` 是
    这次运行生效的策略名，``state_representation`` 记状态的表示（FP64，还是 FP32 状态加一份
    FP32 补偿项）和它的版本号；续算按记下来的表示恢复，不静默改精度。
    """
    from . import config
    meta = {"t": t, "step": step, "dt": dt, "case": args.case,
            "scheme": args.scheme, "gamma": params.gamma, "Re": params.Re,
            "Ama": params.Ama, "Ref_T": params.Ref_T, "Pr": params.Pr,
            "viscous": bool(viscous), "vis_order": args.vis_order,
            "precision": config.precision_name(), "precision_plan": config.precision_plan(),
            "state_representation": {
                "version": 1,
                "state": "fp32+comp-fp32" if config.state_fp32() else "fp64"},
            "mesh": mesh}
    if ni is not None:
        meta["N"] = ni
    return meta


def mesh_meta(grid):
    """检查点 ``_meta`` 里的网格一项（内置网格）：格式 builtin、没有文件、zone 是空串、尺寸。
    CGNS 网格的运行不走这里：``_meta`` 里只记格式和文件，块的名字和尺寸在块清单里。"""
    return {"format": "builtin", "file": "", "zone": "", "size": [grid.ni, grid.nj, grid.nk]}


def save_npz(path, fields: dict, meta: dict | None = None, *, atomic: bool = False):
    """未压缩 npz 存档。fields: {name: ndarray}; meta 任意可 json 化对象。

    ``atomic=True``（切片文件用）先在同一个目录里独占建一个临时文件，写完、关掉才替换 ``path``：
    写到一半出错时不留下正式名字的坏文件，原来的文件也不动；清不掉临时文件时把它作为附注带上
    （``__notes__``）。
    """
    arrays = {k: np.asarray(v) for k, v in fields.items()}
    if meta is not None:
        arrays["_meta"] = np.frombuffer(
            json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    if not atomic:
        np.savez(path, **arrays)
        return
    handle, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)),
                                   prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, path)
    except BaseException as exc:
        try:
            os.remove(tmp)
        except OSError as cleanup:       # 清不掉：留下它在哪，不盖住真正的原因
            exc.add_note(f"the temporary file {tmp} could not be removed: {cleanup}")
        raise


def load_npz(path) -> tuple[dict, dict | None]:
    """读 npz，返回 (fields, meta)。_meta 若存在则解析为 dict 并从 fields 剔除。"""
    data = np.load(path)
    fields = {}
    meta = None
    for k in data.files:
        if k == "_meta":
            meta = json.loads(data[k].tobytes().decode("utf-8"))
        else:
            fields[k] = data[k]
    return fields, meta
