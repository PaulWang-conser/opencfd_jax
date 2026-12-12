"""切片保存（V1.0 计划 Step 5）。

配置组 ``collection``：``N_coll`` 种切片，每种一份块号和区间（``slices`` 列表，每项 ``iblk``、``ib``、
``ie``、``jb``、``je``、``kb``、``ke``）。取片的目标时刻是 ``time_coll``、``time_coll + stridecoll·dt``、
``time_coll + 2·stridecoll·dt``……每一步算完，看这一步实际到达的时间越过了下一个目标没有，越过的那一步
把每种各取一片，一直取到算完，没有总片数的上限。按实际到达的时间判，不按步号：一段算到最后一步时步长会
按剩余时间截短，按步号算会提前取片、续算时错位（sol 第 20 轮）。不另存状态，续算时接着取。块号从 0 起
（块的顺序），下标从 1 起的闭区间，只数内区（jisen 2026-12-04 定）。

每片一个 npz：``<前缀>-slice-<种类号>-<八位步号>.npz``。``slice`` 是这一片内区的原始变量 (5, kj, ji, ii)，
精度跟着算例；``_meta`` 记步号、时间、步长、种类号、块号、块名和区间。先写临时文件、写完才替换成正式的
文件名。

配置本身的校验（四个键一起给、列表的项数等于 ``N_coll``、每项七个整数）在 :mod:`runtime_config`；
块号和区间要对着这一次的块才知道对不对，在 :func:`check`，启动时做。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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
    """这一次运行的取片计划：目标时刻是 ``start + k·stride·dt``（k = 0, 1, 2…）。"""

    start: float
    stride: int
    dt: float
    windows: tuple[Window, ...]


def plan_for(args) -> Plan | None:
    """从参数里读出取片计划；没配 ``collection`` 就是 ``None``。"""
    listed = getattr(args, "collection_slices", None)
    if listed is None:
        return None
    return Plan(start=args.collection_time, stride=args.collection_stride, dt=args.dt,
                windows=tuple(Window(kind=index, block=item["iblk"],
                                    **{key: item[key] for key in ("ib", "ie", "jb", "je", "kb", "ke")})
                             for index, item in enumerate(listed)))


def _reached(plan, t) -> int:
    """到时刻 ``t`` 为止已经越过的目标时刻的个数；0 就还没开始取片。"""
    period = plan.stride * plan.dt
    slack = 1e-8 * (abs(t) + period)    # 容差：累加步长的舍入不该让正好到点的那一步晚一步
    if t < plan.start - slack:
        return 0
    count = (t + slack - plan.start) / period + 1
    return 2 ** 53 if count > 2 ** 53 else int(count)


def due(plan, t, previous) -> bool:
    """这一步算完到达 ``t``（上一步到达的是 ``previous``）取不取片：越过了一个新的目标时刻就取。"""
    return _reached(plan, t) > _reached(plan, previous)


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


def window_field(cons, grid, window, params):
    """一块上这一片窗口的原始变量 (5, kj, ji, ii)：只把含鬼胞的守恒量里窗口那一块换成原始量，
    不换算整块（和整块换算再切窗口逐位相同）；窗口在设备上就切好、换算好，一次取回这一片。"""
    inner = grid.inner()
    window = tuple(slice(base.start + low - 1, base.start + high)
                   for base, low, high in zip(inner[1:], (window.kb, window.jb, window.ib),
                                               (window.ke, window.je, window.ie)))
    # 先切窗口再换算（都在显卡上），只把这一片传回主机，交回独立、可写的主机数组
    return np.array(io.primitive_array(cons[(slice(None),) + window], params))


def save(out_dir, prefix, step, t, dt, cons, blocks, params, plan, converted=None) -> list[str]:
    """到了取片的步：每一种切片各写一个文件，返回写了的路径。

    ``converted`` 是这一步存检查点时已经换算好的各块原始量（{块号: 数组}），给了就直接切窗口；
    没给就只换算窗口那一块（:func:`window_field`）。"""
    written = []
    for window in plan.windows:
        block = blocks[window.block]
        piece = (converted[window.block][:, window.kb - 1:window.ke, window.jb - 1:window.je,
                                        window.ib - 1:window.ie] if converted is not None else
                 window_field(cons[block.name], block.grid, window, params))
        path = f"{out_dir}/{prefix}-slice-{window.kind}-{step:08d}.npz"
        try:
            io.save_npz(path, {"slice": piece}, {
                "step": step, "t": t, "dt": dt, "kind": window.kind, "iblk": window.block,
                "block": block.name, "ib": window.ib, "ie": window.ie, "jb": window.jb,
                "je": window.je, "kb": window.kb, "ke": window.ke}, atomic=True)
        except Exception as exc:
            exc.add_note(f"while writing slice {window.kind} of block {window.block}: {path}")
            raise
        written.append(path)
    return written
