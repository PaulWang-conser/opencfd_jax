"""openjaxYUM 的入口：``import oj`` 以后用 ``load``、``run``、``steps``。

    case = oj.load("input.json")                # 读配置，连带网格
    field = oj.run(case, boundary=my_boundary)  # 算到尾，返回原始变量 ρ、u、v、w、T，(5, nk, nj, ni)
    for step, t, field in oj.steps(case, boundary=my_boundary):
        ...                                     # 每算完一步交出一次

``boundary`` 是自己写的函数，``my_boundary(q, info)``，可以不给。用法和例子见
``src/README.md`` 的“当库用”。实现都在 ``opencfd_jax.src.library`` 里，这里只转出三个名字。
"""

from opencfd_jax.src.library import load, run, steps

__all__ = ["load", "run", "steps"]
