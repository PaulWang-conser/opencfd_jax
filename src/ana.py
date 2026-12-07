"""诊断分析（对应 OCFD_ana.cu 的常用子集）。

- total_energy / residual：对应 ana_residual（ρE 内区平均，规约后除全局
  cell 数；主循环里 E0_d 直接指向 pf 的第 5 分量，即 rho*E）。
- check_nan：对应 ana_NAN_and_NT 的 NAN 检查部分。
"""

import numpy as np


def total_energy(cons, grid):
    """平均总能量 = mean(rho*E)（内区）。对应 ana_residual。在显卡上归约，只取回一个数；
    归约的顺序和主机上不一样，末位可能差，逐位的输出用 :func:`total_energy_host`。"""
    import jax.numpy as jnp
    return float(jnp.asarray(cons[grid.inner()])[4].mean())


def total_energy_host(cons, grid):
    """平均总能量的主机算法（原来的写法）：内区取回主机再求平均，作逐位输出的退路。"""
    return float(np.asarray(cons[grid.inner()])[4].mean())


def check_nan(cons):
    """全场（含鬼胞）NaN 检查。返回 True 表示出现 NaN。在显卡上算，只取回一个布尔值。"""
    import jax.numpy as jnp
    return bool(jnp.isnan(jnp.asarray(cons)).any())


def diagnostic_line(cons, grid, t, step, seconds_per_step):
    """对齐原码主循环打印的一行诊断（t、步数、平均能量）。``seconds_per_step`` 是到这一条显示行为止
    平均每步走的时间，打成单步时间 ``istep_time``，单位毫秒（jisen 2026-12-04 定）。"""
    e0 = total_energy(cons, grid)
    return (f"{t:.6f} of ( step {step} ), istep_time {seconds_per_step * 1e3:.1f}ms, "
            f"avg(rho*E) = {e0:.10e}, nan = {check_nan(cons)}")
