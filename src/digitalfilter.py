"""数字滤波湍流入口的生成器（V1.0 计划 Step 7）。

可压 NS 求解器要在入口面上叠加随时间变化的湍流脉动：做法照 STREAmS 的数字滤波（``bcdf.F90``，
只看方法，代码自己写）。每个时刻在入口面上生成一份新的正态随机场，先沿法向（j，非周期，域外
当随机延拓）、再沿展向（k，周期 ``nk`` 个点）各卷积一次，然后做时间上的一阶自回归递推，最后乘
每一行一个的 Cholesky 矩阵，得到满足给定雷诺应力的速度脉动。本模块只负责"生成"一份入口面
（:func:`advance` 一次做完全部五步），怎么接进求解器是下一步的事。

* 卷积核是 ``b[n] = exp(-pi * |n| * 间距 / 长度尺度)``，归一化到平方和为 1，所以空间滤波不改变
  方差；半宽 ``half`` 按截断误差自适应：核尾（``|n| > half``）的平方和占全部平方和的比例不超过
  ``tail``（默认 1e-6），所有行、两个方向里取需要的最大值。
* 展向要**先按周期下标合并、再归一化**（``q = n mod nk``）：展向点数少、相关长度长时半宽会
  超过周期，很多个 ``n`` 落到同一个 ``q`` 上；不合并、直接拿 ``|n| <= half`` 的核去卷周期数据，
  同一个数据点被同一个核加好几次，方差明显不是 1（``nk = 10``、``Lz/dz = 20`` 时约 2.5）；
  先合并再归一化，方差才回到 1。
* 时间上的递推是 ``vf_new = a * vf_old + c * f``，``a = exp(-pi*dt/(2*tau))``、
  ``c = sqrt(-expm1(-pi*dt/tau))``、``tau = Lx/u0``。``a**2 + c**2 == 1``，所以单位方差的场经过
  递推还是单位方差，平稳分布就是单位方差（起步直接从一份空间滤波的结果开始，不从零长大）。
  ``c`` 必须用 :func:`jax.numpy.expm1` 算：``c**2 = 1 - exp(-pi*dt/tau)``，``dt/tau`` 小的时候
  两个数几乎相等，直接相减在 FP32 下会丢成 0，``c`` 是 0 的话脉动就不随时间更新了；
  ``expm1`` 保住低位。
* 应力矩阵 ``R`` 半正定即可（允许整行全 0，壁面那一行），逐列做 Cholesky 得下三角 ``A``，
  ``A @ A.T == R``；单位方差、互不相干的三个分量乘完 ``A`` 以后，协方差就是 ``R``。

鬼胞历史的搬运（``advance`` 的第五步）：入口外侧四层鬼胞沿法向往**里**挪一层，信息从外往里
传：本次的入口面写到最外面一层，里面各层从它外面那一层取一部分——速度和温度在原始量之间按
``frac = u0*dt/gaps`` 线性插值，密度不插值、由这一行的均值压力反算（``rho = rho_mean*T_mean/T``），
所以每一层的行压力 ``rho*T`` 都不变（新的入口面本来也是 ``rho*T == rho_mean*T_mean``）。
``frac <= 1`` 由调用方在启动时核，这里不查。``history[:, 0]`` 是最外面一层，``[:, 3]`` 是最里面
一层。

精度口径：计划（核、Cholesky 矩阵、时间常数）在主机上是 numpy float64；:func:`advance` 里用
``jnp.asarray(..., dtype=state.vf.dtype)`` 换成算例的精度再进显卡，FP32 的算例就按 FP32 跑。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .boundary import LAP
from .errors import SetupError


@dataclass(frozen=True)
class Target:
    """入口的目标剖面（主机上，numpy float64）：每一行一个 y、雷诺应力、长度尺度和 Cholesky 矩阵。"""

    y: Any            # (nj,) 每一行的高度
    stress: Any       # (3, 3, nj) 雷诺应力张量 R（速度单位的平方）
    length: Any       # (3, nj) 积分长度尺度，依次是 Lx、Ly、Lz
    amat: Any         # (3, 3, nj) R 的 Cholesky 下三角，A @ A.T == R


@dataclass(frozen=True)
class Plan:
    """滤波计划（主机上，numpy float64）：核、Cholesky 矩阵、时间常数；``gaps`` 由调用方填。"""

    by: Any           # (3, nj, nj + 2*half) 法向核，非周期，输入两端各多 half 个点
    bz: Any           # (3, nj, nk) 展向核，已按周期下标合并
    amat: Any         # (3, 3, nj) Cholesky 下三角
    tau: Any          # (nj,) 时间常数 Lx/u0
    half: int         # 卷积半宽
    gaps: Any         # (3,) 鬼胞间距，gaps[g] 是第 g 层到第 g+1 层；调用方用 replace 填
    nj: int
    nk: int
    u0: float


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class State:
    """入口在一个时刻上的状态：上一次的滤波结果、随机器的 key 和四层鬼胞的历史。

    注册成 pytree（vf、key、history 是叶子）：整步的 jit（``multiblock.whole_step``）把它
    直接当参数传，推进返回新的一份。
    """

    vf: Any           # (3, nj, nk) 上一次的滤波结果（乘 Cholesky 矩阵以前的），在显卡上
    key: Any          # jax.random 的 key
    history: Any      # (5, LAP, nj, nk) 入口外侧四层鬼胞的守恒量；[:, 0] 最外、[:, 3] 最内


@dataclass(frozen=True)
class Inlet:
    """入口的固定参数：滤波计划、均值剖面和温度脉动的系数。"""

    plan: Plan
    mean: Any             # (5, nj) 每一行的均值原始量 rho、u、v、w、T（在显卡上）
    gamma: float
    ama: float
    temperature: float    # chi，温度脉动的系数

    @property
    def cv(self) -> float:
        """无量纲比热：``1 / (gamma * (gamma - 1) * ama**2)``，同 ``viscous.PhysParams.Cv``。"""
        return 1.0 / (self.gamma * (self.gamma - 1.0) * self.ama ** 2)


def _cholesky_column(stress, where):
    """一个 (3, 3) 雷诺应力矩阵的 Cholesky：下三角 ``A`` 满足 ``A @ A.T == R``。

    半正定即可，允许整行全是 0（壁面那一行）；主元是 0 的行，同列的次对角元取 0。
    主元小于 ``-1e-10 * max(1, 该行所有应力分量的最大绝对值)`` 说明不是半正定，
    报 ``SetupError``（``where`` 里带文件名和行号）。
    """
    scale = max(1.0, float(np.max(np.abs(stress))))
    a = np.zeros((3, 3))
    for i in range(3):
        d = float(stress[i, i] - a[i, :i] @ a[i, :i])
        if d < -1e-10 * scale:
            raise SetupError(f"{where}: the Reynolds stress matrix is not positive semidefinite "
                             f"(pivot {d:.6g} is negative)")
        a[i, i] = math.sqrt(max(d, 0.0))
        for j in range(i + 1, 3):
            a[j, i] = 0.0 if a[i, i] == 0.0 else (stress[j, i] - a[j, :i] @ a[i, :i]) / a[i, i]
    return a


def read_target(path, nj) -> Target:
    """读入口湍流目标文件，返回 :class:`Target`；行数必须等于 ``nj``，不插值。

    第一行无条件当表头跳过，其后每个非空行 10 个数（逗号当空格）：
    ``y uu uv uw vv vw ww Lx Ly Lz``。六个应力是雷诺应力张量的六个分量（速度单位的平方），
    ``Lx Ly Lz`` 是流向、法向、展向的积分长度尺度；每一行对应入口 j 方向的一个格点。
    """
    p = Path(path)
    if not p.is_file():
        raise SetupError(f"turbulence target file does not exist: {p}")
    rows, linenos = [], []
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, start=1):
            if lineno == 1:
                continue                    # 第一行无条件当表头跳过
            text = line.strip()
            if not text:
                continue
            parts = text.replace(",", " ").split()
            if len(parts) != 10:
                raise SetupError(
                    f"turbulence target {p} line {lineno} needs 10 columns "
                    f"(y uu uv uw vv vw ww Lx Ly Lz), got {len(parts)}")
            try:
                rows.append([float(t) for t in parts])
                linenos.append(lineno)
            except ValueError as exc:
                raise SetupError(
                    f"turbulence target {p} line {lineno} cannot be parsed as floating point "
                    f"numbers: {text}") from exc
    if not rows:
        raise SetupError(f"turbulence target {p} has no data rows (the first line is the header)")
    data = np.asarray(rows, dtype=np.float64)
    if data.shape[0] != int(nj):
        raise SetupError(
            f"turbulence target {p} has {data.shape[0]} points, the mesh has {int(nj)} points "
            "along j; the profile must match the grid points one for one "
            "(the program does not interpolate)")
    if not np.all(np.isfinite(data)):
        raise SetupError(f"turbulence target {p} contains non-finite values")
    if np.any(data[:, 7:10] <= 0.0):
        raise SetupError(
            f"the length scales Lx Ly Lz in the turbulence target {p} must be positive")
    stress = np.empty((3, 3, data.shape[0]))
    amat = np.empty((3, 3, data.shape[0]))
    for col in range(data.shape[0]):
        uu, uv, uw, vv, vw, ww = data[col, 1:7]
        stress[:, :, col] = [[uu, uv, uw], [uv, vv, vw], [uw, vw, ww]]
        amat[:, :, col] = _cholesky_column(
            np.ascontiguousarray(stress[:, :, col]),
            f"turbulence target {p} line {linenos[col]}")
    return Target(y=data[:, 0].copy(), stress=stress, length=data[:, 7:10].T.copy(), amat=amat)


def _half_for(ratio, tail):
    """一个方向的半宽：核尾（``|n| > half``）的平方和占全部平方和的比例不超过 ``tail``。

    核 ``b[n] = exp(-pi*|n|*ratio)``（``ratio`` 是间距/长度尺度）：全部平方和是 ``(1+q)/(1-q)``、
    尾巴是 ``2*q**(half+1)/(1-q)``（``q = exp(-2*pi*ratio)``），比例 ``2*q**(half+1)/(1+q)``，
    解出最小的 ``half``，至少是 1。
    """
    s = 2.0 * math.pi * ratio
    q = math.exp(-s)
    return max(1, math.ceil(math.log(tail * (1.0 + q) / 2.0) / -s) - 1)


def build_plan(target: Target, dy, dz, nk, u0, tail=1e-6) -> Plan:
    """由目标剖面和网格间距组装滤波计划 :class:`Plan`。

    ``dy (nj,)`` 是每一行自己的法向间距，``dz`` 是展向间距（标量，等距），``nk`` 是展向的点数，
    ``u0`` 是正数（来流速度，只用来把长度尺度换成时间尺度）；三个速度分量共用一行的那一组
    ``Lx Ly Lz``。半宽 ``half`` 对每一行、法向和展向两个方向按 ``tail`` 自适应，取最大值。
    """
    nj = int(target.amat.shape[2])
    nk = int(nk)
    dy = np.asarray(dy, dtype=np.float64)
    ly = target.length[1]
    lz = target.length[2]
    half = 1
    for j in range(nj):
        half = max(half, _half_for(float(dy[j]) / float(ly[j]), tail),
                   _half_for(float(dz) / float(lz[j]), tail))
    # 法向核：非周期，输出第 j 行只和输入的第 j .. j + 2*half 个点相乘。
    n = np.arange(-half, half + 1)
    by = np.zeros((3, nj, nj + 2 * half))
    for j in range(nj):
        b = np.exp(-math.pi * np.abs(n) * dy[j] / ly[j])
        b /= np.sqrt(np.sum(b * b))
        by[:, j, j + half + n] = b
    # 展向核：周期 nk 个点，先算同样的核，再按周期下标合并（q = n mod nk）、归一化。
    bz = np.empty((3, nj, nk))
    for j in range(nj):
        b = np.exp(-math.pi * np.abs(n) * dz / lz[j])
        w = np.zeros(nk)
        np.add.at(w, n % nk, b)
        w /= np.sqrt(np.sum(w * w))
        bz[:, j, :] = w
    tau = target.length[0] / u0
    return Plan(by=by, bz=bz, amat=target.amat, tau=tau, half=int(half), gaps=None,
                nj=nj, nk=nk, u0=float(u0))


def _spatial_filter(rf, by, bz, nk):
    """空间滤波：法向一次（``einsum("mji,mik->mjk")``），展向一次周期卷积。

    展向对 q 用 :func:`jax.lax.scan` 循环（不能展开成 nk 次 Python 循环，也不用 fft），
    每一轮 ``jnp.roll(rfy, -q, axis=-1)`` 乘上 ``bz[:, :, q]`` 累加。
    """
    rfy = jnp.einsum("mji,mik->mjk", by, rf)

    def body(acc, q):
        return acc + bz[:, :, q, None] * jnp.roll(rfy, -q, axis=-1), None

    return jax.lax.scan(body, jnp.zeros_like(rfy), jnp.arange(nk))[0]


def _time_coeffs(dt, tau):
    """时间递推的系数：``a = exp(-pi*dt/(2*tau))``、``c = sqrt(-expm1(-pi*dt/tau))``。

    ``c`` 用 ``expm1`` 算，FP32 下 ``dt/tau`` 很小时也不会丢成 0；``a**2 + c**2 == 1``。
    """
    return jnp.exp(-jnp.pi * dt / (2.0 * tau)), jnp.sqrt(-jnp.expm1(-jnp.pi * dt / tau))


def initial_state(inlet: Inlet, seed) -> State:
    """起步的 :class:`State`：``vf`` 取一份空间滤波的结果（单位方差，不从零起步），四层鬼胞历史
    都用均值剖面填满；数组精度跟着 ``inlet.mean`` 的 dtype。"""
    plan = inlet.plan
    mean = jnp.asarray(inlet.mean)
    dtype = mean.dtype
    rho, u, v, w, t = (mean[index] for index in range(5))
    cv = inlet.cv
    # history 存的是守恒量：均值剖面先换成守恒量再沿 k 铺开。
    cons = jnp.stack([rho, rho * u, rho * v, rho * w,
                      rho * (cv * t + 0.5 * (u * u + v * v + w * w))])
    key, subkey = jax.random.split(jax.random.key(seed))
    rf = jax.random.normal(subkey, (3, plan.nj + 2 * plan.half, plan.nk), dtype)
    vf = _spatial_filter(rf, jnp.asarray(plan.by, dtype), jnp.asarray(plan.bz, dtype), plan.nk)
    history = jnp.broadcast_to(cons[:, None, :, None], (5, LAP, plan.nj, plan.nk))
    return State(vf=vf, key=key, history=history)


def advance(inlet: Inlet, state: State, dt):
    """推进一个时刻，返回 ``(新的 State, plane, t_row_min)``。

    一次做完五件事：新随机场、空间滤波（法向 + 展向）、时间递推、速度脉动和新的入口面、
    搬鬼胞历史。``plane (5, nj, nk)`` 是新的入口面的守恒量（依次 rho、rho*u、rho*v、rho*w、
    rhoE），``t_row_min (nj,)`` 是新入口面每一行沿 k 的最小温度（给调用方在 ``chi`` 不为 0 时查
    ``T <= 0`` 用）。全是 jnp 运算，能被 ``jax.jit`` 整个编起来。
    """
    plan = inlet.plan
    if plan.gaps is None:
        raise ValueError("plan.gaps is not filled; use dataclasses.replace(plan, gaps=...) "
                         "before calling advance")
    dtype = state.vf.dtype
    by = jnp.asarray(plan.by, dtype)
    bz = jnp.asarray(plan.bz, dtype)
    amat = jnp.asarray(plan.amat, dtype)
    tau = jnp.asarray(plan.tau, dtype)
    gaps = jnp.asarray(plan.gaps, dtype)
    mean = jnp.asarray(inlet.mean)
    # 均值剖面每一行沿 k 广播成 (nj, 1)，和入口面的 (nj, nk) 对齐。
    rho_m, u_m, v_m, w_m, t_m = (mean[index][:, None] for index in range(5))
    cv = inlet.cv
    # 1. 新随机场。
    key, subkey = jax.random.split(state.key)
    rf = jax.random.normal(subkey, (3, plan.nj + 2 * plan.half, plan.nk), dtype)
    # 2. 空间滤波。
    f = _spatial_filter(rf, by, bz, plan.nk)
    # 3. 时间上的递推（在 vf 上做，和 Cholesky 矩阵无关）。
    a, c = _time_coeffs(dt, tau)
    vf = a[None, :, None] * state.vf + c[None, :, None] * f
    # 4. 速度脉动和新的入口面。
    uf = jnp.einsum("mlj,ljk->mjk", amat, vf)
    u = u_m + uf[0]
    v = v_m + uf[1]
    w = w_m + uf[2]
    t = t_m - inlet.temperature * (inlet.gamma - 1.0) * inlet.ama ** 2 * u_m * uf[0]
    rho = rho_m * t_m / t
    plane = jnp.stack([rho, rho * u, rho * v, rho * w,
                       rho * (cv * t + 0.5 * (u * u + v * v + w * w))])
    t_row_min = jnp.min(t, axis=-1)
    # 5. 搬鬼胞历史：往里挪一层，速度和温度线性插值，密度由行压力反算（每一层的 rho*T 都不变），
    #    插值完第 1..3 层换回守恒量。
    old = state.history
    old_vel = old[1:4] / old[0]
    old_t = (old[4] / old[0] - 0.5 * jnp.sum(old_vel ** 2, axis=0)) / cv
    fracs = jnp.asarray(plan.u0, dtype) * dt / gaps
    layers = [jnp.stack([rho, u, v, w, t])]
    for g in (1, 2, 3):
        frac = fracs[g - 1]
        vel_g = old_vel[:, g] + frac * (old_vel[:, g - 1] - old_vel[:, g])
        t_layer = old_t[g] + frac * (old_t[g - 1] - old_t[g])
        layers.append(jnp.stack([rho_m * t_m / t_layer,
                                 vel_g[0], vel_g[1], vel_g[2], t_layer]))
    new_pr = jnp.stack(layers[1:], axis=1)                  # (5, LAP - 1, nj, nk) 第 1..3 层
    vel = new_pr[1:4]
    shifted = jnp.stack([new_pr[0], new_pr[0] * vel[0], new_pr[0] * vel[1], new_pr[0] * vel[2],
                         new_pr[0] * (cv * new_pr[4] + 0.5 * jnp.sum(vel ** 2, axis=0))])
    history = jnp.concatenate([plane[:, None], shifted], axis=1)
    return State(vf=vf, key=key, history=history), plane, t_row_min


def key_data(key) -> np.ndarray:
    """:func:`jax.random.key_data`：key 的原始数据（uint32 数组），比较两个 key 或存盘用。"""
    return np.asarray(jax.random.key_data(key))


def key_from(data, impl):
    """:func:`jax.random.wrap_key_data`：从原始数据复原一个 key（``impl`` 取 ``key.impl``）。"""
    return jax.random.wrap_key_data(data, impl=impl)


#: 检查点里数字滤波状态的三个附加数组（``src/io.py`` 也认 ``_df_`` 开头的名字）
DF_ARRAYS = ("_df_vf", "_df_history", "_df_key")


def to_checkpoint(state: State, inlet: Inlet):
    """给检查点的两样：附加数组 {``_df_vf``、``_df_history``、``_df_key``}（取回主机的 numpy）和
    ``_meta`` 的 ``digitalfilter`` 一节（布局、精度和决定滤波行为的参数；PRNG 实现记名字，
    读回用 :func:`key_from` 复原）。"""
    return ({"_df_vf": np.asarray(state.vf), "_df_history": np.asarray(state.history),
             "_df_key": key_data(state.key)},
            {"nj": int(inlet.plan.nj), "nk": int(inlet.plan.nk), "half": int(inlet.plan.half),
             "u0": float(inlet.plan.u0), "temperature": float(inlet.temperature),
             "dtype": str(np.asarray(state.vf).dtype), "impl": jax.random.key_impl(state.key)})


def restore(arrays, info, inlet: Inlet) -> State:
    """从检查点读回入口的状态；和这一次的 :class:`Inlet` 对不上时报 ``ConfigError``。

    核对 ``_df_vf``、``_df_history`` 的形状和精度（跟着算例），以及 ``info`` 里记的半宽，
    和 ``inlet.plan`` 对不上就报：原因里写 restart，提示用 ``time.restart`` 换一张检查点
    或者从头算。key 用 ``info["impl"]`` 记的 PRNG 实现复原。"""
    from . import runtime_config
    plan = inlet.plan
    dtype = np.asarray(inlet.mean).dtype
    problems = []
    for name, shape in (("_df_vf", (3, plan.nj, plan.nk)),
                        ("_df_history", (5, LAP, plan.nj, plan.nk))):
        array = np.asarray(arrays[name])
        if array.shape != shape:
            problems.append(f"{name} has shape {array.shape}, this run needs {shape}")
        if array.dtype != dtype:
            problems.append(f"{name} holds {array.dtype} arrays, this run is {dtype}")
    if int(info.get("half", plan.half)) != int(plan.half):
        problems.append(f"the checkpoint was written with half={info.get('half')!r}, "
                        f"this run has half={plan.half}")
    if problems:
        raise runtime_config.ConfigError(runtime_config.blame(
            None, "boundary_inflow",
            "the digital-filter inlet state in the restart checkpoint does not match this run: "
            + "; ".join(problems)
            + "; use time.restart to pick another checkpoint, or start the run anew"))
    return State(vf=jnp.asarray(arrays["_df_vf"], dtype=dtype),
                 key=key_from(arrays["_df_key"], info.get("impl")),
                 history=jnp.asarray(arrays["_df_history"], dtype=dtype))
