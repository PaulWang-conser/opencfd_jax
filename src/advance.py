"""推进循环：单块和多块共用的一份（V1.0 计划 Step 3、Step 3 之后的入口合并）。

判停、步长截短、计时、显示和存盘的节奏、运行期错误的包装、``done`` 行都在这里。
开了 ``output.rolling_plt`` 时，每个保存步存完 npz 顺手写一张 ``<前缀>-field.plt``（:mod:`tecplot`）。
``started`` 是启动函数的返回值，带着本次的 ``args``、有序的 ``blocks``、``params``、起点
``cons``（{块名: 数组}）、``t``、``step``、``total_steps``、``prefix``、``step_once(cons, dt)``
和检查点布局。单块的 ``step_once`` 在里面把数组拆开交给整步 jit，多块直接走
``solve_step``；这里只看见同一份块状态。

每算完一步交出 ``(step, t, cons)``：先更新时钟，再输出，再交场。命令行和库接口（``oj.run``、
``oj.steps``）走的都是这个循环。``cons`` 带鬼胞，到下一步开始以前有效：整步的 jit 可能把输入的
缓冲捐出去了。要留住这一步的流场，先拷走或者换成原始变量（库接口的 ``steps`` 就是这么做的）。
"""

from dataclasses import dataclass
import time
from typing import Any

from . import io, tecplot
from .ana import diagnostic_line
from .errors import RuntimeExecutionError


@dataclass(frozen=True)
class StartedRun:
    """一次运行在推进以前所需的东西，由启动函数装配。

    ``blocks`` 按输出和交换的顺序排；``cons`` 的键是块名。``diagnose_template`` 是每块诊断行的
    前缀，单块为空，多块为 ``"{name}: "``。检查点布局三项 ``checkpoint_mesh``、
    ``checkpoint_listing``、``checkpoint_ni`` 决定 ``_meta`` 和 ``_blocks`` 的写法；单块也写一块的
    清单，旧检查点由读入口兼容。
    """

    args: Any
    blocks: tuple
    params: Any
    cons: dict
    t: float
    step: int
    total_steps: int
    prefix: str
    step_once: Any
    diagnose_template: str
    checkpoint_mesh: dict
    checkpoint_listing: dict
    checkpoint_ni: int | None
    effective_viscous: bool
    where: str


def run(started: StartedRun):
    """推进循环，每算完一步交出 ``(step, t, cons)``。

    只按步数判停：``started.total_steps`` 是终点的步号（见 :func:`io.steps_to_end`）。交出的 ``cons``
    带鬼胞，到下一步开始以前有效。诊断和存盘在这里各只有一个调用点，单块和多块看的是同一份块状态。
    """
    args, blocks, params = started.args, started.blocks, started.params
    cons, t, step = started.cons, started.t, started.step
    t0 = time.time()
    while step < started.total_steps:
        dt = min(args.dt, args.end_time - t)
        try:
            cons = started.step_once(cons, dt)
        except Exception as exc:
            raise RuntimeExecutionError(
                "runtime error (time stepping): "
                f"case={args.case} step={step + 1} t={t} dt={dt} {started.where} "
                f"original exception={type(exc).__name__}: {exc}") from exc
        t += dt
        step += 1
        if step % args.kstep_show == 0:
            seconds = time.time() - t0
            for block in blocks:
                print(started.diagnose_template.format(name=block.name)
                      + diagnostic_line(cons[block.name], block.grid, t, step, seconds))
        if io.time_to_save(step, args.kstep_save, step >= started.total_steps):
            path = f"{args.out_dir}/{io.checkpoint_name(started.prefix, step)}"
            try:
                fields = {f"b{index}": io.primitive_field(cons[block.name], block.grid, params)
                          for index, block in enumerate(blocks)}
                meta = io.checkpoint_meta(
                    args, params, t, step, dt, viscous=started.effective_viscous,
                    mesh=started.checkpoint_mesh, ni=started.checkpoint_ni)
                io.save_checkpoint(path, fields, meta, blocks=started.checkpoint_listing)
            except Exception as exc:
                raise RuntimeExecutionError(
                    "runtime error (saving checkpoint): "
                    f"case={args.case} step={step} t={t} dt={dt} {started.where} "
                    f"output path={path} original exception={type(exc).__name__}: {exc}") from exc
            if getattr(args, "rolling_plt", False):
                # 存完 npz 顺手写一张 plt（jisen 2026-12-04 定）：一块一个 zone，一律 float32，
                # 每次替换同一个文件。写不成就停算：npz 已经写好，旧的 plt 原样不动。
                path = f"{args.out_dir}/{started.prefix}-field.plt"
                try:
                    zones = [tecplot.field_zone(block, fields[f"b{index}"], params, t, step)
                             for index, block in enumerate(blocks)]
                    tecplot.write_plt(f"{args.case} step {step} t={t:g}", tecplot.VARIABLES, zones,
                                      path, precision="float32")
                except Exception as exc:
                    raise RuntimeExecutionError(
                        "runtime error (saving plt): "
                        f"case={args.case} step={step} t={t} dt={dt} {started.where} "
                        f"output path={path} original exception={type(exc).__name__}: {exc}") from exc
        yield step, t, cons
    print(f"done: t={t:.4f}, steps={step}, wall={time.time() - t0:.2f}s")
