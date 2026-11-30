"""openjaxYUM 的入口：``import oj`` 以后用 ``load``、``run``、``steps``。

    case = oj.load("input.json")    # 读配置文件，连带网格；也接受同样结构的配置字典
    field = oj.run(case)            # 算到尾，返回原始变量 ρ、u、v、w、T
    for step, t, field in oj.steps(case, boundary=my_boundary):
        ...                         # 每算完一步交出一次，可以带自己写的边界函数

流场只有内区：单块是一个数组，形状 ``(5, nk, nj, ni)``；多块是 ``{zone 名: 数组}``，每块
同样形状。配置字典的相对路径按当前目录解析。``boundary`` 是自己写的函数
``my_boundary(q, info)``，可以不给。用法和例子见 ``src/README.md`` 的“当库用”。实现都在
``opencfd_jax.src.library`` 里，这里只转出三个名字。
"""

from opencfd_jax.src.library import load, run, steps

__all__ = ["load", "run", "steps"]
