"""openjaxYUM 的入口：``import oj`` 以后用 ``load``、``run``、``steps``。

    case = oj.load("input.json")    # 读配置文件，连带网格；也接受同样结构的配置字典
    fields = oj.run(case)           # 算到尾，交回 {"iblk0": 流场, "iblk1": 流场, …}，按块的顺序
    for step, t, fields in oj.steps(case, boundary=my_boundary, source=my_source):
        ...                         # 每算完一步交出一次，可以带自己写的边界函数和源项函数

流场只有内区，每块是原始变量 ρ、u、v、w、T 的数组，形状 ``(5, nk, nj, ni)``。单块、多块都交
``{"iblk0": 数组, "iblk1": 数组, …}``，按块的顺序。配置字典的相对路径按当前目录解析。``boundary`` 是自己写的函数
``my_boundary(q, info)``，可以不给；``source`` 是自己写的 ``my_source(q, info)``，返回五个
守恒量每单位无量纲时间的增量（带鬼胞，形状同 ``q``），只能用关键字传，只收单块。交回来的
流场是原始变量，交给源项的 ``q`` 是守恒量。用法和例子见 ``src/README.md`` 的“当库用”。实现
都在 ``opencfd_jax.src.library`` 里，这里只转出三个名字。
"""

from opencfd_jax.src.library import load, run, steps

__all__ = ["load", "run", "steps"]
