"""诊断分析（对应 OCFD_ana.cu 的常用子集）。

- total_energy / residual：对应 ana_residual（ρE 内区平均，规约后除全局
  cell 数；主循环里 E0_d 直接指向 pf 的第 5 分量，即 rho*E）。
- check_nan：对应 ana_NAN_and_NT 的 NAN 检查部分。
"""

import numpy as np


def total_energy(cons, grid):
    """平均总能量 = mean(rho*E)（内区）。对应 ana_residual。在显卡上归约，只取回一个数；
    归约的顺序和主机上不一样，末位可能差，逐位的输出用 :func:`total_energy_host`。

    「FP32 状态 + 补偿阶段更新」下状态是 FP32，这里先升到 FP64 再归约（全域诊断留 FP64）；
    别的策略下不升精度，行为不变。"""
    import jax.numpy as jnp

    from . import config
    field = jnp.asarray(cons[grid.inner()])
    if config.state_fp32():
        field = field.astype(jnp.float64)
    return float(field[4].mean())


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


# ---------------------------------------------------------------------------
# 壁面诊断（V1.0 计划 Step 8 精度专项，M5/M10 的壁压和壁面摩擦系数阈值要用）
# ---------------------------------------------------------------------------
# 壁面点在 cons 里的位置：下壁（``side="j-"``）是内区第一行 ``j = LAP``，上壁（``side="j+"``）是
# 内区最后一行 ``j = LAP + nj - 1``（顶点即离散点，见 ``boundary._write_wall_point`` 与
# ``apply_plate_bc``：动量清零、``ρE = ρ·Cv·Tw``）。所以壁压不必外推，直接读壁面点那一行。

def _wall_rows(grid, side):
    """返回 ``(壁面点的 j 下标, 第一个离壁点的 j 下标, k 向内区 slice, i 向内区 slice)``。

    ``cons`` 的空间轴顺序是 ``(k, j, i)``，取一行壁面要用 ``field[:, j, :]`` 再收横向内区。
    """
    from .boundary import LAP
    if side == "j-":
        j_wall, j_next = LAP, LAP + 1
    elif side == "j+":
        j_wall, j_next = LAP + grid.nj - 1, LAP + grid.nj - 2
    else:
        raise ValueError(f"wall side must be 'j-' or 'j+', got {side!r}")
    return j_wall, j_next, slice(LAP, LAP + grid.nk), slice(LAP, LAP + grid.ni)


def wall_pressure(cons, grid, params, side="j-"):
    """壁压 ``p_w = ρ_w·T_w/(γ·Ama²)``，形状 ``(nk, ni)``。

    壁面点处动量已被边界写成零，所以 ``T_w = ρE/(ρ·Cv)`` 就是壁温；压力按生产的恢复式
    （``p = ρ·T/(γ·Ama²)``，``src/advance.py``、``src/channel.py``）算，不另立口径。
    """
    import jax.numpy as jnp

    from . import config
    j_wall, _, k_slice, i_slice = _wall_rows(grid, side)
    field = jnp.asarray(cons)
    if config.state_fp32():
        field = field.astype(jnp.float64)        # 压力、温度的恢复留 FP64
    rho = field[0][k_slice, j_wall, i_slice]
    rho_e = field[4][k_slice, j_wall, i_slice]
    temp = rho_e / (rho * params.Cv)
    return rho * temp / (params.gamma * params.Ama ** 2)


def skin_friction(cons, grid, params, spacing, side="j-", q_inf=0.5):
    """壁面摩擦系数 ``Cf = τ_w / q_inf``，返回 ``(Cf_x, Cf_z)``，形状都是 ``(nk, ni)``。

    ``τ_w = μ_w·(∂u_t/∂n)``：``u_t`` 是壁面切向速度（壁面沿计算 j，所以切向是 i、k 两个方向），
    ``μ_w`` 用壁温按 Sutherland 算（``μ = amu_C0·T^1.5/(Tsb + T)``，同 ``src/viscous.py``）。
    壁面点速度为零，法向梯度取一阶差分 ``(u_1 − 0)/spacing``。

    ``spacing`` 是**壁面点到第一个离壁点的法向距离**：直角网格给 ``dy``（标量），拉伸网格给
    ``(nk, ni)`` 的数组（按壁面法向的实际坐标差算）。``q_inf`` 缺省 ``½``（无量纲口径
    ρ∞ = U∞ = 1）。网格拉伸时一阶差分的误差随间距比增大，长跑阈值要按这个口径一起看。
    """
    import jax.numpy as jnp

    j_wall, j_next, k_slice, i_slice = _wall_rows(grid, side)
    field = jnp.asarray(cons)
    rho_w = field[0][k_slice, j_wall, i_slice]
    rho_e = field[4][k_slice, j_wall, i_slice]
    temp_w = rho_e / (rho_w * params.Cv)
    mu_w = params.amu_C0 * temp_w ** 1.5 / (params.Tsb + temp_w)

    rho_1 = field[0][k_slice, j_next, i_slice]
    u_1 = field[1][k_slice, j_next, i_slice] / rho_1
    w_1 = field[3][k_slice, j_next, i_slice] / rho_1
    spacing = jnp.asarray(spacing, dtype=u_1.dtype)
    return mu_w * (u_1 / spacing) / q_inf, mu_w * (w_1 / spacing) / q_inf
