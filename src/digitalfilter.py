"""数字滤波湍流入口的生成器（V1.0 计划 Step 7）。

可压 NS 求解器要在入口面上叠加随时间变化的湍流脉动：做法照 STREAmS 的数字滤波（``bcdf.F90``，
只看方法，代码自己写）。每个时刻在入口面上生成一份新的正态随机场，先沿法向（j，非周期，域外
当随机延拓）、再沿展向（k，周期 ``nk`` 个点）各卷积一次，然后做时间上的一阶自回归递推，最后乘
每一行一个的 Cholesky 矩阵，得到满足给定雷诺应力的速度脉动。本模块只负责"生成"一份入口面
（:func:`advance` 一次做完全部五步），怎么接进求解器是下一步的事。

* 几何逐点取（V1.0 计划 Step 7，sol 第 23 轮第 2 条）：法向间距 ``dn[j, k]``、沿展向的累计
  弧长 ``arc[j, k]``、展向周期 ``period[j]``、鬼胞间距 ``gap[g][j, k]`` 都从补了鬼胞的坐标里
  逐点算——曲线入口、间距沿展向变化的入口都照实际的几何走。核在 jit 里按点现算，不存大的数组。
* 法向（j，非周期）的核是 ``b_n = exp(-pi*dist_n/ly)/sqrt(S)``，``dist_n`` 是到抽头 ``n`` 的
  实际距离（沿 j 的累计弧长；抽头落在域外时按首、末行的间距往外延拓），归一化到平方和为 1，
  所以空间滤波不改变方差；半宽 ``half`` 只由法向定：同样按实际距离算，截掉的核尾
  （``|n| > half``）的平方和占比不超过 ``tail``（默认 1e-6），所有点里取最大的，到 5000 还
  达不到就报 ``SetupError``。
* 展向（k，周期）的核把所有周期镜像用闭式加满：行 ``j`` 上 ``k`` 和 ``k'`` 的圆弧距离取短的
  一段 ``d``，权重 ``exp(-pi*d/lz)*(1+q)/(1-q)``（``q = exp(-pi*period/lz)``——等价于把
  ``exp(-pi*|n|*dz/Lz)`` 按 ``n mod nk`` 合并、半宽取到无穷），再按 ``k`` 归一化到平方和为 1。
  不截断就没有“半宽小于周期时方差不是 1”的问题。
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
``frac[g][j,k] = u0*dt/gap[g][j,k]`` 逐点线性插值，密度不插值、由这一行的均值压力反算
（``rho = rho_mean*T_mean/T``），
所以每一层的行压力 ``rho*T`` 都不变（新的入口面本来也是 ``rho*T == rho_mean*T_mean``）。
``frac <= 1`` 由调用方在启动时核，这里不查。``history[:, 0]`` 是最外面一层，``[:, 3]`` 是最里面
一层。

精度口径：计划（核、Cholesky 矩阵、时间常数）在主机上是 numpy float64；:func:`advance` 里用
``jnp.asarray(..., dtype=state.vf.dtype)`` 换成算例的精度再进显卡，FP32 的算例就按 FP32 跑。
"""

from __future__ import annotations

import hashlib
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
    """滤波计划（主机上，numpy float64）：逐点的入口几何、Cholesky 矩阵、时间常数。

    核在 jit 里按点现算（V1.0 计划 Step 7，sol 第 23 轮第 2 条），计划里只存逐点的几何：
    ``dn (nj, nk)`` 法向（j 方向）的当地间距、``ly (nj,)`` 法向积分长度尺度（目标文件的 Ly）、
    ``arc (nj, nk)`` 沿展向的累计弧长、``period (nj,)`` 展向周期、``lz (nj,)`` 展向积分长度
    尺度（目标文件的 Lz）、``gap (3, nj, nk)`` 鬼胞间距（gap[g] 是第 g 层到第 g+1 层）。
    """

    dn: Any           # (nj, nk) 法向（j 方向）的当地间距
    s: Any            # (nj, nk) 沿 j 的累计弧长（s[0,k]=0，用来逐点算到抽头的实际距离）
    ly: Any           # (nj,) 法向积分长度尺度（目标文件的 Ly）
    arc: Any          # (nj, nk) 沿展向的累计弧长
    period: Any       # (nj,) 展向周期
    lz: Any           # (nj,) 展向积分长度尺度（目标文件的 Lz）
    gap: Any          # (3, nj, nk) 鬼胞间距，gap[g] 是第 g 层到第 g+1 层
    amat: Any         # (3, 3, nj) Cholesky 下三角
    tau: Any          # (nj,) 时间常数 Lx/u0
    half: int         # 法向卷积的半宽（展向不截断）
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
    # 三段指纹（kernel/mean/params，sha256 的十六进制字符串）：续算时核对均值剖面、目标文件、
    # 网格、u0、温度系数和物性没换（V1.0 计划 Step 7）。
    identity: Any = None

    @property
    def cv(self) -> float:
        """无量纲比热：``1 / (gamma * (gamma - 1) * ama**2)``，同 ``viscous.PhysParams.Cv``。"""
        return 1.0 / (self.gamma * (self.gamma - 1.0) * self.ama ** 2)


def _cholesky_column(stress, where):
    """一个 (3, 3) 雷诺应力矩阵的 Cholesky：下三角 ``A`` 满足 ``A @ A.T == R``。

    半正定即可，允许整行全是 0（壁面那一行）和秩亏的合法行（比如 ww=0 且 uw=vw=0）；
    主元为 0 的那一列不允许再剩交叉分量——剩下的次对角元必须是舍入级的小量，否则说明
    矩阵不是半正定（比如 uu=0、uv=1，有负特征值），报 ``SetupError``（``where`` 里带
    文件名和行号）。容差按这一行自己的量级定：``scale`` 是这一行所有应力分量的最大绝对值，
    不垫下限——同一个非法矩阵整体缩小多少倍，都照样报错。全零行没有要核的量，直接放行。
    """
    scale = float(np.max(np.abs(stress)))
    a = np.zeros((3, 3))
    for i in range(3):
        d = float(stress[i, i] - a[i, :i] @ a[i, :i])
        if d < -1e-10 * scale:
            raise SetupError(f"{where}: the Reynolds stress matrix is not positive semidefinite "
                             f"(pivot {d:.6g} is negative)")
        a[i, i] = math.sqrt(max(d, 0.0))
        for j in range(i + 1, 3):
            residual = float(stress[j, i] - a[j, :i] @ a[i, :i])
            if d <= 0.0:
                if scale > 0.0 and abs(residual) > 1e-10 * scale:
                    raise SetupError(
                        f"{where}: the Reynolds stress matrix is not positive semidefinite "
                        f"(the pivot of column {i} is zero but the cross term "
                        f"stress[{j},{i}] = {stress[j, i]:.6g} remains)")
                a[j, i] = 0.0
            else:
                a[j, i] = residual / a[i, i]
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


def _normal_distance(s, dn, n):
    """法向核里每个 ``(j, k)`` 点到抽头 ``j+n`` 的实际距离（主机上，numpy）：抽头在域内取
    ``|s[j+n,k] - s[j,k]|``；落在首行以外时按首行的间距 ``dn[0]`` 往外线性延拓，落在末行以外时按
    末行的间距 ``dn[nj-1]``。和 :func:`_spatial_filter` 里的是同一个式子。"""
    nj = s.shape[0]
    tap = np.arange(nj) + n
    dist = np.empty_like(s)
    below, above = tap < 0, tap > nj - 1
    inside = ~(below | above)
    dist[inside] = np.abs(s[tap[inside]] - s[inside])
    dist[below] = s[below] - s[0] + (-tap[below])[:, None] * dn[0]
    dist[above] = s[nj - 1] - s[above] + (tap[above] - (nj - 1))[:, None] * dn[nj - 1]
    return dist


def _half_width(s, dn, ly, tail, limit=5000):
    """法向核的半宽：权重按实际距离算（:func:`_normal_distance`），截掉的核尾（``|n| > half``）
    的平方和占整个核的平方和不超过 ``tail``，所有点里取最大的。

    整个核的平方和里，域内的抽头逐个加，域外两侧各是一条几何级数（每往外走一步，权重的平方按
    ``exp(-2·pi·dn/ly)`` 缩小）。拉伸的网格上，粗格子那一头的点到域外细格子的延拓段衰减得很慢，
    按每个点自己的局部间距当等距核估会截早了（相邻两步之比 1.3 的 16 行网格上差到 5% 的核
    平方和），所以这里按实际距离逐个抽头算。至少是 1；到 ``limit`` 还有哪个点没达标，抛
    ``SetupError``。
    """
    nj = s.shape[0]
    lj = ly[:, None]
    ratio_down = np.exp(-2.0 * np.pi * dn[0] / lj)                # (1, nk) 域外两侧几何级数的公比
    ratio_up = np.exp(-2.0 * np.pi * dn[nj - 1] / lj)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        below = s - s[0] + dn[0]                                 # 首行以外的第一个抽头
        above = s[nj - 1] - s + dn[nj - 1]                       # 末行以外的第一个抽头
        total = (np.exp(-2.0 * np.pi * below / lj) / (1.0 - ratio_down)
                 + np.exp(-2.0 * np.pi * above / lj) / (1.0 - ratio_up))
        for n in range(-(nj - 1), nj):                           # 域内的抽头
            weights = np.exp(-2.0 * np.pi * _normal_distance(s, dn, n) / lj)
            tap = np.arange(nj) + n
            weights[((tap < 0) | (tap > nj - 1)), :] = 0.0
            total += weights
        kept = np.ones(s.shape)
        done = np.zeros(s.shape, dtype=bool)
        width = np.zeros(s.shape, dtype=np.int64)
        for half in range(1, limit + 1):
            if done.all():
                break
            fresh = ~done & (1.0 - kept / total <= tail)
            width[fresh] = half - 1
            done |= fresh
            kept += np.exp(-2.0 * np.pi * _normal_distance(s, dn, half) / lj)
            kept += np.exp(-2.0 * np.pi * _normal_distance(s, dn, -half) / lj)
        # 上面每一轮判的都是“加上这一圈以前”：恰好要 ``limit`` 的核到这里才达标，出来再判一次
        fresh = ~done & (1.0 - kept / total <= tail)
        width[fresh] = limit
        done |= fresh
    if not done.all():
        raise SetupError(
            f"the digital filter's normal kernel needs a half width of {limit} or more on this "
            f"grid: the length scales in the target file are too large for the grid spacing; "
            f"reduce the length scales or coarsen the grid")
    return max(1, int(width.max()))


def build_plan(target: Target, dn, s, arc, period, gap, nk, u0, tail=1e-6) -> Plan:
    """由目标剖面和逐点的入口几何组装滤波计划 :class:`Plan`。

    ``dn (nj, nk)``、``s (nj, nk)``（沿 j 的累计弧长）、``arc (nj, nk)``、
    ``period (nj,)``、``gap (3, nj, nk)`` 是从补了鬼胞的坐标里逐点取的入口几何；
    ``ly = target.length[1]``、``lz = target.length[2]``。半宽只由法向定：按实际距离算出来的核尾
    平方和占比不超过 ``tail``（:func:`_half_width`），所有点里取最大的；要 5000 以上说明目标文件里
    的长度尺度相对网格间距太大，抛 ``SetupError``。展向的核不截断。
    """
    nj = int(target.amat.shape[2])
    nk = int(nk)
    dn = np.asarray(dn, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    arc = np.asarray(arc, dtype=np.float64)
    period = np.asarray(period, dtype=np.float64)
    gap = np.asarray(gap, dtype=np.float64)
    for name, arr in (("dn", dn), ("s", s), ("arc", arc), ("period", period), ("gap", gap)):
        if not np.all(np.isfinite(arr)):
            raise SetupError(f"the inlet geometry ({name}) contains non-finite values")
    ly = target.length[1]
    lz = target.length[2]
    half = _half_width(s, dn, ly, tail)
    tau = target.length[0] / u0
    return Plan(dn=dn, s=s, ly=ly, arc=arc, period=period, lz=lz, gap=gap,
                amat=target.amat, tau=tau, half=int(half), nj=nj, nk=nk, u0=float(u0))


def _spatial_filter(rf, s, dn, ly, arc, period, lz, half):
    """空间滤波：法向和展向的核都在 jit 里按点现算，不存大的数组。

    法向（j，非周期）：到抽头 ``n`` 的权重按**实际距离**算，不再把每个点周围当局部等距。
    距离取沿 j 的累计弧长 ``s``：抽头在域内是 ``|s[j+n,k] - s[j,k]|``；抽头落在域外
    （随机延拓的那 ``half`` 行）时，按首行（往下）或末行（往上）的间距 ``dn`` 往外线性延拓。
    权重 ``exp(-pi*dist/ly[j])``，逐点归一化到平方和为 1：一遍 :func:`jax.lax.scan` 对 ``n``
    循环，同时累加 ``Σ w_n·行`` 和 ``Σ w_n²``，最后相除。

    展向（k，周期）：行 ``j`` 上 ``k`` 和 ``k'`` 的圆弧距离取短的那一段 ``d``；所有周期镜像
    加满的核是 ``(exp(-pi*d/lz) + exp(-pi*(period-d)/lz)) / (1 - q)``，常数因子在归一化时
    被吃掉，所以只留分子两项。按 ``k`` 归一化到平方和为 1，再和这一行的场做矩阵乘；对 ``j``
    用 :func:`jax.lax.scan` 循环，每行现算一个 ``(nk, nk)`` 的矩阵，不存 ``(nj, nk, nk)``
    整份。
    """
    nj = rf.shape[1] - 2 * half
    j_idx = jnp.arange(nj)

    def normal_body(acc, n):
        # n 是抽头的偏移（整数，-half..half）；从点 (j,k) 到抽头 (j+n,k) 沿 j 的实际距离
        tap_j = j_idx + n
        tap_clamped = jnp.clip(tap_j, 0, nj - 1)
        dist_in = jnp.abs(s[tap_clamped] - s)                        # (nj, nk) 抽头在域内
        dist_below = s - s[0:1] + (-tap_j[:, None]) * dn[0:1]        # 抽头在首行以外，按首行间距延拓
        dist_above = s[nj - 1:nj] - s + (tap_j[:, None] - (nj - 1)) * dn[nj - 1:nj]
        dist = jnp.where(tap_j[:, None] < 0, dist_below,
                         jnp.where(tap_j[:, None] > nj - 1, dist_above, dist_in))
        weight = jnp.exp(-jnp.pi * dist / ly[:, None])               # (nj, nk)，ly 是每一行的
        rows = jnp.take(rf, j_idx + half + n, axis=1)                # rf 的第 j+half+n 行
        return (acc[0] + weight * rows, acc[1] + weight ** 2), None

    zeros = jnp.zeros((rf.shape[0], nj, rf.shape[2]))
    (sum_wr, sum_wsq), _ = jax.lax.scan(normal_body, (zeros, zeros), jnp.arange(-half, half + 1))
    rfy = sum_wr / jnp.sqrt(sum_wsq)

    def span_body(_, j):
        # 分子的两项就是所有周期镜像的和；常数因子在按 k 归一化时被吃掉。
        d = jnp.abs(arc[j][None, :] - arc[j][:, None])
        d = jnp.minimum(d, period[j] - d)
        w = jnp.exp(-jnp.pi * d / lz[j]) + jnp.exp(-jnp.pi * (period[j] - d) / lz[j])
        w = w / jnp.sqrt(jnp.sum(w ** 2, axis=1, keepdims=True))
        return None, rfy[:, j, :] @ w.T

    _, rows = jax.lax.scan(span_body, None, jnp.arange(nj))
    return jnp.swapaxes(rows, 0, 1)                                # (m, nj, nk)


def _time_coeffs(dt, tau):
    """时间递推的系数：``a = exp(-pi*dt/(2*tau))``、``c = sqrt(-expm1(-pi*dt/tau))``。

    ``c`` 用 ``expm1`` 算，FP32 下 ``dt/tau`` 很小时也不会丢成 0；``a**2 + c**2 == 1``。
    """
    return jnp.exp(-jnp.pi * dt / (2.0 * tau)), jnp.sqrt(-jnp.expm1(-jnp.pi * dt / tau))


def history_primitives(history, cv):
    """四层鬼胞的历史（守恒量 ``(5, LAP, nj, nk)``）换回原始量里的速度和温度——搬历史时插值的
    就是这两样（:func:`advance` 第五步）。读回的检查（:func:`restore`）和推进共用这一段，
    在设备上算，两边换算的口径不会走样。"""
    velocity = history[1:4] / history[0]
    temperature = (history[4] / history[0] - 0.5 * jnp.sum(velocity ** 2, axis=0)) / cv
    return velocity, temperature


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
    key, subkey = jax.random.split(jax.random.key(seed, impl="threefry2x32"))
    rf = jax.random.normal(subkey, (3, plan.nj + 2 * plan.half, plan.nk), dtype)
    vf = _spatial_filter(rf, jnp.asarray(plan.s, dtype), jnp.asarray(plan.dn, dtype),
                         jnp.asarray(plan.ly, dtype), jnp.asarray(plan.arc, dtype),
                         jnp.asarray(plan.period, dtype), jnp.asarray(plan.lz, dtype),
                         plan.half)
    history = jnp.broadcast_to(cons[:, None, :, None], (5, LAP, plan.nj, plan.nk))
    return State(vf=vf, key=key, history=history)


def advance(inlet: Inlet, state: State, dt):
    """推进一个时刻，返回 ``(新的 State, plane, bad)``。

    一次做完五件事：新随机场、空间滤波（法向 + 展向）、时间递推、速度脉动和新的入口面、
    搬鬼胞历史。``plane (5, nj, nk)`` 是新的入口面的守恒量（依次 rho、rho*u、rho*v、rho*w、
    rhoE）。``bad (nj, nk)`` 是新入口面上温度非法（不大于 0 或不是有限数）的点的标记，给调用
    方在 χ 不为 0 时逐点判、再归约用。全是 jnp 运算，能被 ``jax.jit`` 整个编起来。
    """
    plan = inlet.plan
    dtype = state.vf.dtype
    s = jnp.asarray(plan.s, dtype)
    dn = jnp.asarray(plan.dn, dtype)
    ly = jnp.asarray(plan.ly, dtype)
    arc = jnp.asarray(plan.arc, dtype)
    period = jnp.asarray(plan.period, dtype)
    lz = jnp.asarray(plan.lz, dtype)
    amat = jnp.asarray(plan.amat, dtype)
    tau = jnp.asarray(plan.tau, dtype)
    gap = jnp.asarray(plan.gap, dtype)
    mean = jnp.asarray(inlet.mean)
    # 均值剖面每一行沿 k 广播成 (nj, 1)，和入口面的 (nj, nk) 对齐。
    rho_m, u_m, v_m, w_m, t_m = (mean[index][:, None] for index in range(5))
    cv = inlet.cv
    # 1. 新随机场。
    key, subkey = jax.random.split(state.key)
    rf = jax.random.normal(subkey, (3, plan.nj + 2 * plan.half, plan.nk), dtype)
    # 2. 空间滤波。
    f = _spatial_filter(rf, s, dn, ly, arc, period, lz, plan.half)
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
    # 温度逐点判：不大于 0 或不是有限数都算非法（NaN 和 ±inf 的比较不牢靠，先判有限）
    bad = (~jnp.isfinite(t)) | (t <= 0.0)
    # 5. 搬鬼胞历史：往里挪一层，速度和温度线性插值，密度由行压力反算（每一层的 rho*T 都不变），
    #    插值完第 1..3 层换回守恒量。
    old_vel, old_t = history_primitives(state.history, cv)
    fracs = jnp.asarray(plan.u0, dtype) * dt / gap      # (3, nj, nk) 逐点的搬运比例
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
    return State(vf=vf, key=key, history=history), plane, bad


def key_data(key) -> np.ndarray:
    """:func:`jax.random.key_data`：key 的原始数据（uint32 数组），比较两个 key 或存盘用。"""
    return np.asarray(jax.random.key_data(key))


def key_from(data, impl):
    """:func:`jax.random.wrap_key_data`：从原始数据复原一个 key（``impl`` 取 ``key.impl``）。"""
    return jax.random.wrap_key_data(data, impl=impl)


def fingerprint(*pieces) -> str:
    """把数组、整数和标量哈希成十六进制指纹（sha256），续算时核对入口的参数没换。

    数组先转成 float64 的连续数组再取字节：FP32 和 FP64 的运行算出同一个指纹；
    整数按 int64、其余标量按 float64 取字节。"""
    hasher = hashlib.sha256()
    for piece in pieces:
        if isinstance(piece, (int, np.integer)):
            hasher.update(np.asarray(piece, dtype=np.int64).tobytes())
        elif isinstance(piece, (float, np.floating)):
            hasher.update(np.asarray(piece, dtype=np.float64).tobytes())
        else:
            hasher.update(np.ascontiguousarray(np.asarray(piece, dtype=np.float64)).tobytes())
    return hasher.hexdigest()


#: 检查点里数字滤波状态的三个附加数组（``src/io.py`` 也认 ``_df_`` 开头的名字）
DF_ARRAYS = ("_df_vf", "_df_history", "_df_key")


def to_checkpoint(state: State, inlet: Inlet):
    """给检查点的两样：附加数组 {``_df_vf``、``_df_history``、``_df_key``}（取回主机的 numpy）和
    ``_meta`` 的 ``digitalfilter`` 一节（版本号、三段参数指纹、布局、精度和决定滤波行为的
    参数；PRNG 实现记名字，读回用 :func:`key_from` 复原）。"""
    return ({"_df_vf": np.asarray(state.vf), "_df_history": np.asarray(state.history),
             "_df_key": key_data(state.key)},
            {"version": 1, **(inlet.identity or {}),
             "nj": int(inlet.plan.nj), "nk": int(inlet.plan.nk), "half": int(inlet.plan.half),
             "u0": float(inlet.plan.u0), "temperature": float(inlet.temperature),
             "dtype": str(np.asarray(state.vf).dtype), "impl": jax.random.key_impl(state.key)})


def _is_integer(value) -> bool:
    """``value`` 是不是真正的整数：Python 或 NumPy 的整数类型。``True`` 不算（``True == 1``），
    ``1.0`` 也不算——程序写进检查点的本来就是整数，出来别的类型说明文件被改过。"""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def temperature_count(bad_mid, bad_end):
    """把中点和终点两份入口面上的温度标记 ``(2, nj, nk)`` 归成两个标量：非法点的个数、第一个
    非法点在这两份里展平的位置（个数为 0 时位置没有意义）。在 jit 里做，推进循环拿到以后
    由 ``advance.temperature_violation`` 解出阶段和行。用 int32：个数最多 ``2·nj·nk``，
    展平位置也是这个量级，关着 x64 跑 FP32 的算例时不用把 int64 降精度。"""
    flat = jnp.stack([bad_mid, bad_end]).astype(jnp.int32).ravel()
    return jnp.sum(flat), jnp.argmax(flat)


def restore(arrays, info, inlet: Inlet) -> State:
    """从检查点读回入口的状态；和这一次的 :class:`Inlet` 对不上、或者状态本身坏了，
    报 ``ConfigError``。

    核对三段指纹（kernel/mean/params：均值剖面、目标文件、网格、u0、温度系数和物性换了
    任何一样都对不上）、这一节的版本号和半宽是整数（半宽还要等于这一次的）、
    ``_df_vf``/``_df_history`` 的形状和精度（是浮点数组才查有限值）、key 的形状和类型；
    历史里不许有次正规数，换回原始量（:func:`history_primitives`，和推进共用、在设备上按
    运行精度算）以后速度和温度要是有限数、密度和温度要是正的。对不上就报：原因里写
    restart，提示用 ``time.restart`` 换一张检查点或者从头算。key 用 ``info["impl"]`` 记的
    PRNG 实现的名字复原（名字不认识也报同样的错）。"""
    from . import runtime_config
    plan = inlet.plan
    dtype = np.asarray(inlet.mean).dtype
    identity = inlet.identity or {}
    mismatched = [section for section in ("kernel", "mean", "params")
                  if info.get(section) != identity.get(section)]
    if mismatched:
        raise runtime_config.ConfigError(runtime_config.blame(
            None, "boundary_inflow",
            "the digital-filter inlet state in the restart checkpoint was computed with another "
            "set of parameters; these fingerprints differ: " + ", ".join(mismatched)
            + "; a restart needs the same mean profile, target file, mesh, u0, temperature "
            "coefficient and physics as the run that wrote the checkpoint, or drop time.restart "
            "to start the inlet anew"))
    problems = []
    version = info.get("version")
    if not _is_integer(version) or version != 1:
        problems.append(f"the checkpoint's digitalfilter section has version {version!r}, "
                        "this program expects version 1")
    impl = info.get("impl")
    if impl != "threefry2x32":
        problems.append(f"the checkpoint's PRNG implementation is {impl!r}, this program "
                        "expects 'threefry2x32'")
    for name, shape in (("_df_vf", (3, plan.nj, plan.nk)),
                        ("_df_history", (5, LAP, plan.nj, plan.nk))):
        array = np.asarray(arrays[name])
        if array.shape != shape:
            problems.append(f"{name} has shape {array.shape}, this run needs {shape}")
        if array.dtype != dtype:
            problems.append(f"{name} holds {array.dtype} arrays, this run is {dtype}")
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            problems.append(f"{name} holds NaN or infinity")
    key_array = np.asarray(arrays["_df_key"])
    if key_array.shape != (2,) or key_array.dtype != np.uint32:
        problems.append(f"_df_key has shape {key_array.shape} and dtype {key_array.dtype}, "
                        "this run needs shape (2,) with dtype uint32")
    half_raw = info.get("half")
    if not _is_integer(half_raw) or half_raw != int(plan.half):
        problems.append(f"the checkpoint was written with half={half_raw!r}, "
                        f"this run has half={plan.half}")
    history = np.asarray(arrays["_df_history"])
    if not problems:
        # 次正规数（非零、绝对值小于这个精度最小的正规数）直接拒。正常的历史是 O(1) 的量，只可能来自坏
        # 文件；而各后端对它们的处理不一致——有的运算把它当零，推进时 rho*u/rho 成了 0/0，这里不管
        # 怎么算都看不出来。
        smallest = np.finfo(dtype).tiny
        if np.any((history != 0.0) & (np.abs(history) < smallest)):
            problems.append(f"_df_history holds subnormal numbers (non-zero with a magnitude below "
                            f"{smallest:.6g}, the smallest normal number of {dtype}), which some "
                            "devices treat as zero")
    if not problems:
        # 历史换回原始量：和推进共用 history_primitives，在设备上、按运行精度算（FP64 下过得去、FP32
        # 推进却溢出的历史在这里露馅）。
        velocity, temperature = history_primitives(jnp.asarray(history, dtype=dtype), inlet.cv)
        velocity, temperature = np.asarray(velocity), np.asarray(temperature)
        rho = history[0]
        if np.any(rho <= 0.0) or np.any(temperature <= 0.0):
            problems.append("the saved history converts to non-positive density or temperature")
        if not np.all(np.isfinite(velocity)) or not np.all(np.isfinite(temperature)):
            problems.append("the saved history converts to non-finite velocity or temperature")
    if problems:
        raise runtime_config.ConfigError(runtime_config.blame(
            None, "boundary_inflow",
            "the digital-filter inlet state in the restart checkpoint does not match this run: "
            + "; ".join(problems)
            + "; use time.restart to pick another checkpoint, or start the run anew"))
    try:
        key = key_from(arrays["_df_key"], impl)
    except (ValueError, TypeError) as exc:
        raise runtime_config.ConfigError(runtime_config.blame(
            None, "boundary_inflow",
            "the digital-filter inlet state in the restart checkpoint cannot be restored: the "
            f"PRNG implementation recorded in the checkpoint ({impl!r}) is not known "
            f"to this jax ({exc}); use time.restart to pick another checkpoint, or start the "
            "run anew")) from exc
    return State(vf=jnp.asarray(arrays["_df_vf"], dtype=dtype),
                 key=key,
                 history=jnp.asarray(arrays["_df_history"], dtype=dtype))
