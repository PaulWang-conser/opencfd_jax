"""切片保存（V1.0 计划 Step 5）。

配置组 ``collection``：``N_coll`` 种切片，每种一份块号和区间（``slices`` 列表，每项 ``iblk``、``ib``、
``ie``、``jb``、``je``、``kb``、``ke``）；到 ``time_coll`` 的第一个完成步取第一片，之后每 ``stridecoll``
步把每种各取一片，一直取到算完，没有总片数的上限。块号从 0 起（块的顺序），下标从 1 起的闭区间，只数内区
（jisen 2026-12-04 定）。

每片一个 npz：``<前缀>-slice-<种类号>-<八位步号>.npz``。``slice`` 是这一片内区的原始变量 (5, kj, ji, ii)，
精度跟着算例；``_meta`` 记步号、时间、步长、种类号、块号、块名和区间。取片的步按步号算，不另存状态，
续算时接着取（续算的步长要和上一段相同）。

配置本身的校验（四个键一起给、列表的项数等于 ``N_coll``、每项七个整数）在 :mod:`runtime_config`；
块号和区间要对着这一次的块才知道对不对，在 :func:`check`，启动时做。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import io, runtime_config


@dataclass(frozen=True)
class Window:
    """一种切片：``kind`` 是种类号（从 0 起），``block`` 是块号（从 0 起），其余是内区的下标，
    从 1 起的闭区间。"""

    kind: int
    block: int
    ib: int
    ie: int
    jb: int
    je: int
    kb: int
    ke: int


@dataclass(frozen=True)
class Plan:
    """这一次运行的取片计划：``first`` 是第一个取片的完成步，之后每 ``stride`` 步一片。"""

    first: int
    stride: int
    windows: tuple[Window, ...]


def plan_for(args) -> Plan | None:
    """从参数里读出取片计划；没配 ``collection`` 就是 ``None``。``args.dt`` 到这时已经核过是正的有限数。"""
    listed = getattr(args, "collection_slices", None)
    if listed is None:
        return None
    # 到 time_coll 的第一个完成步：第 s 步完成时 t = s·dt，所以是 ceil(time_coll/dt)。比值先舍到
    # 九位小数，免得 0.0007/0.0001 算成 7.000000000000001 多出一步；time_coll = 0 时是第一步。
    first = max(1, math.ceil(round(args.collection_time / args.dt, 9)))
    return Plan(first=first, stride=args.collection_stride,
                windows=tuple(Window(kind=index, block=item["iblk"],
                                    **{key: item[key] for key in ("ib", "ie", "jb", "je", "kb", "ke")})
                             for index, item in enumerate(listed)))


def due(plan, step) -> bool:
    """第 ``step`` 步（已经算完的）取不取片。"""
    return step >= plan.first and (step - plan.first) % plan.stride == 0


def check(plan, blocks, sources=None) -> None:
    """块号和区间对着这一次的块核一遍：块号要在块数以内，下标要落在那一块的内区里（从 1 起的闭区间）。"""
    for window in plan.windows:
        tag = f"collection.slices[{window.kind}]"
        if window.block >= len(blocks):
            raise runtime_config.ConfigError(runtime_config.blame(
                sources, "collection_slices",
                f"{tag}.iblk = {window.block} but this run has only {len(blocks)} block(s), "
                "numbered from 0"))
        grid = blocks[window.block].grid
        for name, low, high, size in (("i", window.ib, window.ie, grid.ni),
                                      ("j", window.jb, window.je, grid.nj),
                                      ("k", window.kb, window.ke, grid.nk)):
            if not 1 <= low <= high <= size:
                raise runtime_config.ConfigError(runtime_config.blame(
                    sources, "collection_slices",
                    f"{tag}: the {name} range {low}..{high} must lie within the interior 1..{size} "
                    f"of block {window.block} (indices start at 1, closed interval)"))


def save(out_dir, prefix, step, t, dt, cons, blocks, params, plan) -> list[str]:
    """到了取片的步：每一种切片各写一个文件，返回写了的路径。"""
    written = []
    for window in plan.windows:
        block = blocks[window.block]
        field = io.primitive_field(cons[block.name], block.grid, params)
        piece = field[:, window.kb - 1:window.ke, window.jb - 1:window.je, window.ib - 1:window.ie]
        path = f"{out_dir}/{prefix}-slice-{window.kind}-{step:08d}.npz"
        io.save_npz(path, {"slice": piece}, {
            "step": step, "t": t, "dt": dt, "kind": window.kind, "iblk": window.block,
            "block": block.name, "ib": window.ib, "ie": window.ie, "jb": window.jb,
            "je": window.je, "kb": window.kb, "ke": window.ke})
        written.append(path)
    return written
