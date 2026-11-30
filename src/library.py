"""库接口：``load``、``run``、``steps``。

jisen 2026-11-27 定的：在自己的 Python 里 ``import oj``，读 ``input.json`` 和网格，传一个自己写的
边界函数，算完把流场拿回来。2026-11-29 起配置也可以不写成文件，直接把同样结构的字典交给
``load``，整个流程都写在脚本里。单块和多块网格都能算，边界函数都能传（不带时间，签名固定
``boundary(q, info)``，时间以后加在 ``info.t`` 上，不用改用户写过的函数）；多块按块调用，
``run``/``steps`` 按 zone 名交出各块的流场。2026-11-30 起单块还可以传源项函数 ``source(q, info)``，
五个守恒变量的增量逐点加进右端项；多块暂不收（jisen 定，先只做单块）。精度按算例设、用完
就还：交出结果的间隙和抛错时，调用者的全局精度不变。

命令行和库共用同一段准备与推进（单块 ``main.start``/``main.advance``，多块
``multiblock.start``/``multiblock.advance``）：打印、存盘、续算都一样，所以边界函数和源项函数都
不传时，两边在同一台设备上逐位相同。配置错误和初始化错误的消息和命令行的一个字不改，只是不写
一行再退出，而是抛 ``ConfigError``、``SetupError``；运行期错误照旧是 ``RuntimeExecutionError``。
``oj.py`` 只从这儿转出 ``load``、``run``、``steps`` 三个名字。
"""

import os
from contextlib import contextmanager
from dataclasses import dataclass, replace

import jax.numpy as jnp
import numpy as np

from . import config, init, io, main, mesh_cgns, multiblock, runtime_config
from .boundary import MeshInfo
from .errors import SetupError


@dataclass(frozen=True)
class Case:
    """``load`` 的返回值：解析好的参数 ``args``、建好的算例 ``state``、网格信息 ``info``。

    多块网格：``state`` 和 ``info`` 都是 None，``setup`` 里是校验过的拓扑和参考尺度
    （``MultiSetup``），``run``/``steps`` 直接拿它算，也收边界函数（按块调用，权限见
    ``multiblock._rights``）。
    """

    args: object
    state: object
    info: object
    setup: object = None


@contextmanager
def _precision_for(args):
    """按算例设置全局精度，退出时恢复调用者原来的设置。

    精度是全局开关（``config.enable_x64`` / ``disable_x64``）。命令行一次进程只跑一个运行，
    用不着恢复；库里可以先后算多个算例，不恢复的话，上一个算例的精度会漏进调用者的代码。
    异常也要恢复：``run``/``load`` 半途抛错不能把调用者留在算例的精度里。
    """
    before = config.precision_name()

    def restore():
        if config.precision_name() != before:
            (config.enable_x64 if before == "float64" else config.disable_x64)()

    init.configure_precision(args)
    try:
        yield
    finally:
        restore()


def load(config, zone=None) -> Case:
    """读配置，连带读网格，返回一个可以拿去算的对象。

    ``config`` 是 ``input.json`` 的路径，或者一个结构和它相同的字典——配置直接写在脚本里，
    不用另存文件。字典里的相对路径按当前目录解析（文件按文件所在的目录）。

    多 zone 的文件走多块路径：``enter`` 的放行校验和拓扑校验与命令行同一套，``Case.setup``
    里带着拓扑。只算其中一个 zone 时给 ``zone``，和命令行的 ``--cgns-zone`` 一样走单块路径。
    配置有错时抛 ``ConfigError`` 或 ``SetupError``，消息和命令行的一样，带出处。
    """
    if isinstance(config, (str, os.PathLike)):       # 路径对象原样交给它：它按 __fspath__ 解析
        parsed = runtime_config.load_config(config)
    else:                                   # 其余一律当配置字典校验：传错了类型会点明
        parsed = runtime_config.config_from_dict(config)
    args = runtime_config.resolve_args({}, parsed, main.build_parser().parse_args([]))
    if zone is not None:
        args.cgns_zone = zone
    main._validate_input_paths(args)
    if not args.mesh:
        raise SetupError("the first version only handles CGNS meshes: input.json must give "
                         "mesh.file")
    setup = multiblock.enter(args)          # 入口判定与放行校验，和命令行同一套
    main._make_out_dir(args.out_dir)
    if setup is not None:
        return Case(args=args, state=None, info=None, setup=setup)
    with _precision_for(args):
        state = main.prepare_state(args)
    return Case(args=args, state=state, info=MeshInfo(state.desc.grid, state.desc.coords,
                                                      state.desc.faces))


def _with_boundary(case, boundary):
    """把库的边界函数装进边界执行器（常规的边界处理之后调用），返回带着它的算例状态。"""
    if boundary is None:
        return case.state
    if not callable(boundary):
        raise SetupError(f"boundary must be a function boundary(q, info), got {boundary!r}")
    if getattr(case.args, "specificboundary", None):
        raise SetupError("the special boundary script in the config and the library boundary "
                         "function cannot be used together: remove specificboundary, "
                         "or do not pass boundary")
    execution = replace(case.state.execution, callback=lambda q: boundary(q, case.info))
    return replace(case.state, execution=execution)


def _single_state(case, boundary, source):
    """单块的算例状态：先装边界函数，再装源项。

    两步都从上一级的结果出发（sol 第 6 轮）：从原始的 ``case.state`` 另起一份装源项，会把刚装
    的边界函数丢掉。源项装在 ``CaseSpec.source`` 上；公开的算例（``external_flow``、内置平板）
    自己不带这一项，``apply_forcing`` 的均匀体积力照常生效。

    用户的 ``source(q, info)`` 返回五个守恒变量的增量：形状必须和 ``q`` 相同，这里显式查——
    能广播的形状（比如 ``(5, 1, nj+8, 1)``）JAX 会不声不响地加上去。返回值归一到 ``q.dtype``：
    不让别的类型的数组把右端项提升精度，剖面在 FP32 算例里也按 FP32 加。形状不对在第一次
    取步、右端项预热时抛 ``ValueError``，外面套着 ``RuntimeExecutionError``。
    """
    state = _with_boundary(case, boundary)
    if source is None:
        return state
    if not callable(source):
        raise SetupError(f"source must be a function source(q, info), got {source!r}")
    info = case.info

    def adapted(q):
        got = jnp.asarray(source(q, info), dtype=q.dtype)
        if got.shape != q.shape:
            raise ValueError(
                f"source(q, info) must return the conservative increment with the shape of q "
                f"{tuple(q.shape)}, got {tuple(got.shape)}")
        return got

    return replace(state, case=replace(state.case, source=adapted))


def _single_only(case, source):
    """多块网格不收源项：``run`` 立刻报，``steps`` 在第一次取步时报。"""
    if source is not None and case.setup is not None:
        raise SetupError("source= is only supported on the single-block path")


def _primitive_blocks(started, cons):
    """多块的流场按 zone 名交出：每块的守恒量换成原始变量，只有内区。"""
    return {block.name: io.primitive_field(cons[block.name], block.grid, started.params)
            for block in started.built.blocks}


def run(case, boundary=None, *, source=None):
    """从头算到尾（``input.json`` 里给了 ``time.restart`` 就从那张检查点接着算），返回最终的流场。

    单块返回原始变量 ρ、u、v、w、T 的数组，形状 ``(5, nk, nj, ni)``；多块按 zone 名交出
    每块同样形状的数组（如 ``{"blk-4": …}``）。都只有内区，都是 NumPy 数组。检查点照
    ``input.json`` 的设置写。一步都没走（起点已经在终点）时返回起点的流场。

    ``source`` 见 :func:`steps`，只收单块。
    """
    with _precision_for(case.args):
        _single_only(case, source)
        if case.setup is not None:
            started = multiblock.start(case.args, case.setup, boundary=boundary)
            cons = started.cons
            for _, _, cons in multiblock.advance(started):
                pass
            return _primitive_blocks(started, cons)
        started = main.start(case.args, _single_state(case, boundary, source))
        cons = started.cons
        for _, _, cons in main.advance(started):
            pass
        return io.primitive_field(cons, started.grid, started.params)


def steps(case, boundary=None, *, source=None):
    """一步一步地算，每算完一步交出 ``(步号, 时间, 这一步的流场)``。

    流场同 :func:`run`：单块是一个数组，多块是 {zone 名: 流场}。交出去以前就换成了原始
    变量，所以留住它不受下一步的影响。

    ``source`` 是自己写的源项函数 ``source(q, info)``，单块专用（多块网格给了就抛
    ``SetupError``）。每个 RK 阶段在常规边界处理和无粘、黏性项算完以后调用一次；``q`` 是那时的
    守恒量（带鬼胞，形状 ``(5, nk+8, nj+8, ni+8)``，边界函数刚写的值读得到），``info`` 和边界
    函数拿到的相同。返回同样形状的数组，依次是 ρ、ρu、ρv、ρw、ρE 每单位无量纲时间的增量：
    逐点加在已经做完度量换算的右端项上，时间步长由 RK 自己乘；有量纲的数据先在脚本里换成
    这套无量纲。五个分量都要自己给：单位质量力 ``f`` 对应
    ``(0, ρfx, ρfy, ρfz, (ρu)fx+(ρv)fy+(ρw)fz)``，做功一项不能漏。函数里只能做数组的运算，
    和边界函数一样被编译进右端项；里面没有时间。常数（剖面）用 NumPy 保存，回调里
    ``jnp.asarray(profile, dtype=q.dtype)``：两次取步之间全局精度是调用者的，在 FP32 下先用
    JAX 建了剖面、再交给 FP64 的算例，舍掉的位数就找不回来了（库会把回调的返回值转成
    ``q.dtype``，加进右端项的源项精度由它管住）。换剖面要重新调用 ``steps``（重新准备、重新
    追踪一次，编译能不能复用没有保证），取步开始后改脚本里的变量不生效。源项不进检查点：要
    复现同一站的结果，续算时传等价的 ``source``；开新站可以换。返回形状不对在第一次取步时
    报 ``RuntimeExecutionError``（消息里有实得和期望的形状）。

    精度按算例设，但只在推进和换算时占着：每次 ``next`` 进来先记下调用者**当时**的全局
    精度、设成算例的，交出以前还原成刚记下的那个。调用者在两次取步之间改自己的精度，
    改动会被保留（不被生成器带回去）；生成器关闭或抛错时也还原到最近一次进入时的设置。
    """
    stream = primitive = None
    before = None

    def _restore():
        if before is not None and config.precision_name() != before:
            (config.enable_x64 if before == "float64" else config.disable_x64)()

    try:
        while True:
            before = config.precision_name()      # 调用者当次进入时的精度
            init.configure_precision(case.args)
            if stream is None:                    # 第一次进来：建算例、准备推进
                _single_only(case, source)
                if case.setup is not None:
                    started = multiblock.start(case.args, case.setup, boundary=boundary)
                    stream = multiblock.advance(started)
                    primitive = lambda cons, s=started: _primitive_blocks(s, cons)
                else:
                    started = main.start(case.args, _single_state(case, boundary, source))
                    stream = main.advance(started)
                    primitive = lambda cons, s=started: io.primitive_field(
                        cons, s.grid, s.params)
            try:
                step, t, cons = next(stream)
            except StopIteration:
                return                          # done 行已在 advance 里打印；finally 还原
            field = primitive(cons)
            _restore()
            yield step, t, field
    finally:
        _restore()
