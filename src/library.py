"""库接口：``load``、``run``、``steps``。

jisen 2026-11-27 定的：在自己的 Python 里 ``import oj``，读 ``input.json`` 和网格，传一个自己写的
边界函数，算完把流场拿回来。2026-11-29 起配置也可以不写成文件，直接把同样结构的字典交给
``load``，整个流程都写在脚本里。单块和多块网格都能算，边界函数都能传（不带时间，签名固定
``boundary(q, info)``，时间以后加在 ``info.t`` 上，不用改用户写过的函数）；多块按块调用，
``run``/``steps`` 交出 ``{"iblk0": 流场, "iblk1": 流场, …}``，按块的顺序，单块、多块一样。
2026-11-30 起单块还可以传源项函数 ``source(q, info)``，
五个守恒变量的增量逐点加进右端项；只有一块的 CGNS 网格能传（多块不收，jisen 定）。精度按算例设、用完
就还：交出结果的间隙和抛错时，调用者的全局精度不变。

命令行和库共用同一段准备与推进（``runner.prepare``、``runner.start``、``runner.advance``）：打印、
存盘、续算都一样，所以边界函数和源项函数都不传时，两边在同一台设备上逐位相同。配置错误和
初始化错误的消息和命令行的一个字不改，只是不写一行再退出，而是抛 ``ConfigError``、
``SetupError``；运行期错误照旧是 ``RuntimeExecutionError``。``oj.py`` 只从这儿转出 ``load``、
``run``、``steps`` 三个名字。
"""

import os
from contextlib import contextmanager

from . import config, init, io, main, runner, runtime_config
from .errors import SetupError


@contextmanager
def _precision_for(args):
    """按算例设置全局精度，退出时恢复调用者原来的设置。

    精度是全局开关（``config.enable_x64`` / ``disable_x64``）。命令行一次进程只跑一个运行，
    用不着恢复；库里可以先后算多个算例，不恢复的话，上一个算例的精度会漏进调用者的代码。
    异常也要恢复：``run``/``load`` 半途抛错不能把调用者留在算例的精度里。
    混合精度的两个开关（``config.set_flux_fp32`` / ``set_state_fp32``，由
    ``init.configure_runtime`` 按 ``numerics.precision_plan`` 设）同样是全局的，一起还回去。
    """
    before = config.precision_name()
    before_plan = (config.flux_fp32(), config.state_fp32())

    def restore():
        if config.precision_name() != before:
            (config.enable_x64 if before == "float64" else config.disable_x64)()
        config.set_flux_fp32(before_plan[0])
        config.set_state_fp32(before_plan[1])

    try:
        init.configure_runtime(args)      # 在恢复保护范围以内：初始化抛错也要把精度还回去
        yield
    finally:
        restore()


def load(config, zone=None):
    """读配置，连带读网格，返回一个可以拿去算的对象。

    ``config`` 是 ``input.json`` 的路径，或者一个结构和它相同的字典——配置直接写在脚本里，
    不用另存文件。字典里的相对路径按当前目录解析（文件按文件所在的目录）。

    CGNS 网格（一个 zone 或多个）都走同一个入口（:func:`runner.select_mesh`）：放行校验和拓扑
    校验与命令行同一套，都只认 ``external_flow``，都要给参考尺度（``numerics.flux_scale``）和 JSON
    里的壁温；``case.setup`` 里带着拓扑。只算其中一个 zone 时给 ``zone``：只读名字对得上的那一个，
    按一块的网格走。配置有错时抛 ``ConfigError`` 或 ``SetupError``，消息和命令行的一样，带出处。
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
    selection = runner.select_mesh(args)    # 入口判定与放行校验，和命令行同一套
    main._make_out_dir(args.out_dir)
    if selection is not None:
        return runner.prepare(args, selection)
    with _precision_for(args):
        return runner.prepare(args, selection)


def _field(started, cons):
    """交出去的流场：``{"iblk0": 数组, "iblk1": 数组, …}``，按块的顺序，单块、多块一样（jisen 2026-12-03
    定）。每块是只有内区的原始变量 ρ、u、v、w、T，形状 ``(5, nk, nj, ni)``。"""
    return {f"iblk{index}": io.primitive_field(cons[block.name], block.grid, started.params)
            for index, block in enumerate(started.blocks)}


def run(case, boundary=None, *, source=None):
    """从头算到尾（``input.json`` 里给了 ``time.restart`` 就从那张检查点接着算），返回最终的流场。

    流场是 ``{"iblk0": 数组, "iblk1": 数组, …}``，按块的顺序，单块、多块一样。每块是原始变量
    ρ、u、v、w、T 的数组，形状 ``(5, nk, nj, ni)``，只有内区，是 NumPy 数组。检查点照
    ``input.json`` 的设置写。一步都没走（起点已经在终点）时返回起点的流场。

    ``source`` 见 :func:`steps`，只收只有一块的网格。
    """
    with _precision_for(case.args):
        started = runner.start(case, boundary=boundary, source=source)
        cons = started.cons
        final = None

        def keep(converted):
            # 存盘步推进循环在 npz、plt、切片写完以后交出的主机数组（末步一定存盘，最后一存
            # 的就是末态）：接住它当返回值，循环完了不再换算一次。数组是取回主机的新内存，
            # 调用的人怎么改都不影响推进（下一步捐出去的场是另一份）。
            nonlocal final
            final = {f"iblk{index}": field for index, field in converted.items()}

        for _, _, cons in runner.advance(started, converted_sink=keep):
            pass
        if final is None:                # 一步都没走：起点已经在终点，照旧换算起点的场
            return _field(started, cons)
        return final


def steps(case, boundary=None, *, source=None):
    """一步一步地算，每算完一步交出 ``(步号, 时间, 这一步的流场)``。

    流场同 :func:`run`：``{"iblk0": 流场, "iblk1": 流场, …}``，按块的顺序。交出去以前就换成了
    原始变量，所以留住它不受下一步的影响。

    ``source`` 是自己写的源项函数 ``source(q, info)``，只有一块的网格能用（内置网格没有坐标，
    不收；多块的 CGNS 网格给了就抛 ``SetupError``）。每个 RK 阶段在常规边界处理和无粘、黏性项算完以后调用一次；``q`` 是那时的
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
    精度、设成算例的，交出以前还原成刚记下的那个。混合精度的两个开关
    （``numerics.precision_plan``）同样记下、同样还回去。调用者在两次取步之间改自己的精度，
    改动会被保留（不被生成器带回去）；取步中途抛错时还原到当次进入时的设置；交出以后调用者
    再改的设置，关闭生成器时也不动（交出那一刻已经还清了）。
    """
    stream = before = None
    before_plan = None               # 调用者当次进入时的混合精度开关，和 before 一起还回去
    saved = None                     # 存盘步接住的主机数组：推进循环已经换算好的那一份

    def _keep(converted):
        # 存盘的那一步，推进循环在 npz、plt、切片写完以后交出的主机数组：这一步直接交出去，
        # 不再换算第二次。存盘交出去的就是推进循环存 npz 用的那一份，而它在 yield 以前已经
        # 用完了（npz、plt、切片都做完了），调用的人拿去怎么改都不影响推进；数组是取回主机
        # 的新内存，到下一步开始以前有效。
        nonlocal saved
        saved = converted

    def _restore():
        if before is not None:
            if config.precision_name() != before:
                (config.enable_x64 if before == "float64" else config.disable_x64)()
            config.set_flux_fp32(before_plan[0])
            config.set_state_fp32(before_plan[1])

    try:
        while True:
            before = config.precision_name()      # 调用者当次进入时的精度
            before_plan = (config.flux_fp32(), config.state_fp32())
            init.configure_runtime(case.args)
            if stream is None:                    # 第一次进来：建算例、准备推进
                started = runner.start(case, boundary=boundary, source=source)
                stream = runner.advance(started, converted_sink=_keep)
                primitive = lambda cons, s=started: _field(s, cons)
            try:
                step, t, cons = next(stream)
            except StopIteration:
                return                          # done 行已在 advance 里打印；finally 还原
            if saved is not None:               # 这一步存了盘：交出的就是存检查点用的那一份
                field = {f"iblk{index}": piece for index, piece in saved.items()}
                saved = None
            else:                               # 不存盘的步：照旧换算，只取回一次
                field = primitive(cons)
            _restore()
            # 这一步已经还清了：交出以后调用者再改自己的设置，关闭时不要拿旧快照盖掉它
            before = before_plan = None
            yield step, t, field
    finally:
        _restore()
