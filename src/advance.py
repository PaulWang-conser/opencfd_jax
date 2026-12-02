"""推进循环：单块和多块共用的一份（V1.0 计划 Step 3）。

判停、步长截短、计时、显示和存盘的节奏、运行期错误的包装、``done`` 行都在这里。两条路径各自给出三样东西，
数值上怎么走一步、怎么写检查点，由它们定：

``step_once(cons, dt)``                 走一步，返回新的 ``cons``（带鬼胞，到下一步开始以前有效）
``diagnose(cons, t, step, seconds)``    每个显示步打印诊断
``save(path, cons, t, step, dt)``       写一张检查点

``started`` 是 ``main.start`` 或 ``multiblock.start`` 的返回值，这里用到 ``args``、``cons``、``t``、``step``、
``prefix``、``total_steps`` 和 ``where``（运行期错误里说明是哪个网格或几块）。命令行和库接口（``oj.run``、
``oj.steps``）走的都是这个循环。每算完一步交出 ``(step, t, cons)``：先更新时钟，再输出，再交场。
"""

import time

from . import io
from .errors import RuntimeExecutionError


def run(started, *, step_once, diagnose, save):
    """推进循环，每算完一步交出 ``(step, t, cons)``。

    只按步数判停：``started.total_steps`` 是终点的步号（见 :func:`io.steps_to_end`）。交出的 ``cons`` 带鬼胞，
    到下一步开始以前有效：整步的 jit 可能把输入的缓冲捐出去了。要留住这一步的流场，先拷走或者换成原始变量
    （库接口的 ``steps`` 就是这么做的）。
    """
    args = started.args
    cons, t, step = started.cons, started.t, started.step
    t0 = time.time()
    while step < started.total_steps:
        dt = min(args.dt, args.end_time - t)
        try:
            cons = step_once(cons, dt)
        except Exception as exc:
            raise RuntimeExecutionError(
                "runtime error (time stepping): "
                f"case={args.case} step={step + 1} t={t} dt={dt} {started.where} "
                f"original exception={type(exc).__name__}: {exc}") from exc
        t += dt
        step += 1
        if step % args.kstep_show == 0:
            diagnose(cons, t, step, time.time() - t0)
        if io.time_to_save(step, args.kstep_save, step >= started.total_steps):
            path = f"{args.out_dir}/{io.checkpoint_name(started.prefix, step)}"
            try:
                save(path, cons, t, step, dt)
            except Exception as exc:
                raise RuntimeExecutionError(
                    "runtime error (saving checkpoint): "
                    f"case={args.case} step={step} t={t} dt={dt} {started.where} "
                    f"output path={path} original exception={type(exc).__name__}: {exc}") from exc
        yield step, t, cons
    print(f"done: t={t:.4f}, steps={step}, wall={time.time() - t0:.2f}s")
