"""pytest 的共用夹具：每条测试开始以前，把混合精度的两个全局开关放回「关」。

缺省精度策略从 fp64 换成 state-fp32-compensated 以后（2026-12-11），凡是走正式入口
（``init.prepare``、``runner.start``、``main.run``）的测试跑完都会把这两个开关留在「开」上
（命令行一次进程只跑一个算例，用不着恢复；库接口 ``oj.load`` / ``oj.run`` / ``oj.steps`` 自己会
还回去）。同一个进程里后面直接调内核、直接调 ``io.primitive_array`` 的测试看到的就是混合精度的
口径，结果随测试的先后顺序变。

两个夹具做的是同一件事，作用域不同：模块级的那一个在模块夹具（``scope="module"`` 的参考链）
以前跑，函数级的那一个在每条测试以前跑。每条测试从同一个起点出发。
"""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from opencfd_jax.src import config  # noqa: E402


def _plan_switches_off() -> None:
    config.set_flux_fp32(False)
    config.set_state_fp32(False)


@pytest.fixture(autouse=True, scope="module")
def _plan_switches_off_for_the_module():
    _plan_switches_off()


@pytest.fixture(autouse=True)
def _plan_switches_off_for_the_test():
    _plan_switches_off()
