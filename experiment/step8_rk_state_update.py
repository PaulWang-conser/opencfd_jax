"""Step 8 精度专项的试验二：同一份 RHS 下的几种 RK3 状态更新（不动生产路径）。

做法（Astra 第 37 轮的建议）：模型问题 ``q' = -λ(q - q∞)``，解析解 ``q∞ + (q0-q∞)·e^{-λt}``；
推进用生产的 SSP-RK3 系数（``src/solver.py`` 的 ``rk3_q1/q2/q3``：``q + dt·L``、
``0.75q + 0.25(q1 + dt·L)``、``q/3 + (2/3)(q2 + dt·L)``）。**RHS 固定成同一份**（先在 FP64 里
算好再舍到 FP32），只换状态和阶段组合怎么存、怎么加：

    fp64            状态和组合都在 FP64 里，RHS 不舍（参照）
    fp64+fp32rhs    状态和组合 FP64，RHS 舍到 FP32（Astra 的首个生产候选）
    fp32            状态和组合 FP32，RHS 在 FP32 里从 FP32 状态算（现在的 FP32 档）
    kahan           FP64 状态，改写成真正的增量形式并做补偿求和
    twofloat        状态存成两个 FP32 的未求和形式 (hi, lo)，RHS 只读 hi，组合用无误差变换

两项测量：
  1. ``L = 0`` 时常状态能不能长期保持（增量被吞掉没有）；
  2. 扫 ``|dt·L| / ulp(q)`` = 0.1、1、10、100、1000，看各方案对解析解的相对误差随步数怎么长。

用法（CPU 就够，不占显卡）：
    JAX_PLATFORMS=cpu ~/venv-jax/bin/python experiment/step8_rk_state_update.py
    可选：--steps 1000,10000  --ratios 0.1,1,10,100,1000  --q0 1.0  --lam-dt 0.01
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np

F32 = np.float32
F64 = np.float64

# ---------------------------------------------------------------- 无误差变换（FP32）
_SPLIT32 = F32(4097.0)                      # 2^12 + 1：FP32 的 Dekker 分裂常数


def two_sum(a, b):
    """a + b = s + e，精确（Knuth）。"""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def fast_two_sum(a, b):
    """要求 |a| >= |b|：a + b = s + e，精确（Dekker）。"""
    s = a + b
    return s, b - (s - a)


def split(a):
    """FP32 分裂成高 12 位和低 12 位（用于精确乘积）。"""
    c = _SPLIT32 * a
    hi = c - (c - a)
    return hi, a - hi


def two_prod(a, b):
    """a·b = p + e，精确。"""
    p = a * b
    ah, al = split(a)
    bh, bl = split(b)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def df_add(ah, al, bh, bl):
    sh, sl = two_sum(ah, bh)
    sl = sl + (al + bl)
    return fast_two_sum(sh, sl)


def df_mul(ah, al, bh, bl):
    ph, pl = two_prod(ah, bh)
    pl = pl + (ah * bl + al * bh)
    return fast_two_sum(ph, pl)


def df_const(value):
    """一个 FP64 常数拆成 (hi, lo) 两个 FP32。"""
    hi = F32(value)
    return hi, F32(value - float(hi))


def df_from(x):
    """FP32 数 → (hi, 0)。"""
    return F32(x), F32(0.0)


def df_to64(hi, lo):
    return np.float64(hi) + np.float64(lo)


# ---------------------------------------------------------------- 几种推进
def make_rhs(lam, qinf, mode):
    """RHS：``-λ(q - q∞)``。mode = 'fp64' / 'fp32'（从 FP32 状态在 FP32 里算）。"""

    def rhs64(q):
        return -lam * (q - qinf)

    def rhs32_from32(q32):
        return F32(-lam) * (q32 - F32(qinf))

    return rhs64, rhs32_from32


def step_fp64(q, dt, rhs64, round_rhs):
    du1 = rhs64(q)
    if round_rhs:
        du1 = F64(F32(du1))
    q1 = q + dt * du1
    du2 = rhs64(q1)
    if round_rhs:
        du2 = F64(F32(du2))
    q2 = 0.75 * q + 0.25 * (q1 + dt * du2)
    du3 = rhs64(q2)
    if round_rhs:
        du3 = F64(F32(du3))
    return q / 3.0 + (2.0 / 3.0) * (q2 + dt * du3)


def step_fp32(q32, dt, rhs32_from32):
    dt32 = F32(dt)
    q1 = q32 + dt32 * rhs32_from32(q32)
    q2 = F32(0.75) * q32 + F32(0.25) * (q1 + dt32 * rhs32_from32(q1))
    return q32 / F32(3.0) + F32(2.0 / 3.0) * (q2 + dt32 * rhs32_from32(q2))


def step_kahan(q, comp, dt, rhs64, round_rhs):
    """FP64 状态 + 补偿求和。三个阶段都改写成 ``q + Δ`` 的增量形式，只在最后那个加号上补偿。"""
    def add(q, comp, delta):
        y = delta - comp
        t = q + y
        return t, (t - q) - y

    du1 = rhs64(q)
    if round_rhs:
        du1 = F64(F32(du1))
    q1, comp = add(q, comp, dt * du1)
    du2 = rhs64(q1)
    if round_rhs:
        du2 = F64(F32(du2))
    q2, comp = add(q, comp, 0.25 * ((q1 + dt * du2) - q))
    du3 = rhs64(q2)
    if round_rhs:
        du3 = F64(F32(du3))
    q3, comp = add(q, comp, (2.0 / 3.0) * ((q2 + dt * du3) - q))
    return q3, comp


def step_twofloat(state, dt, rhs64, rhs32_from32, rhs_mode="hi"):
    """状态是 (hi, lo) 两个 FP32；组合用无误差变换。

    rhs_mode = "hi"：RHS 只读 hi 并在 FP32 里算（Barad 的做法）；
    rhs_mode = "hi+lo"：RHS 用 (hi, lo) 合成 FP64 算完再舍到 FP32——用来验证"只读 hi"
    是不是把精度卡在 FP32 分辨率上的原因。
    """
    qh, ql = state
    dth, dtl = df_const(dt)
    c34h, c34l = df_const(0.75)
    c14h, c14l = df_const(0.25)
    c13h, c13l = df_const(1.0 / 3.0)
    c23h, c23l = df_const(2.0 / 3.0)

    def rhs_df(h, l):
        if rhs_mode == "hi":
            r = rhs32_from32(h)                   # 只读 hi
        else:
            r = F32(rhs64(df_to64(h, l)))         # 用上 lo，再舍到 FP32
        rh, rl = df_from(r)
        return df_mul(rh, rl, dth, dtl)

    d1h, d1l = rhs_df(qh, ql)
    s1h, s1l = df_add(qh, ql, d1h, d1l)                       # q1 = q + dt·L1
    d2h, d2l = rhs_df(s1h, s1l)
    t2h, t2l = df_add(s1h, s1l, d2h, d2l)                     # q1 + dt·L2
    a2h, a2l = df_mul(qh, ql, c34h, c34l)                     # 0.75·q
    b2h, b2l = df_mul(t2h, t2l, c14h, c14l)                   # 0.25·(…)
    s2h, s2l = df_add(a2h, a2l, b2h, b2l)                     # q2
    d3h, d3l = rhs_df(s2h, s2l)
    t3h, t3l = df_add(s2h, s2l, d3h, d3l)                     # q2 + dt·L3
    a3h, a3l = df_mul(qh, ql, c13h, c13l)                     # (1/3)·q
    b3h, b3l = df_mul(t3h, t3l, c23h, c23l)                   # (2/3)·(…)
    return df_add(a3h, a3l, b3h, b3l)                         # q3


# ---------------------------------------------------------------- 自检：双浮点算术对 FP64
def self_check():
    rng = np.random.default_rng(20261209)
    worst_add = worst_mul = 0.0
    for _ in range(20000):
        a = F32(rng.standard_normal() * 10 ** rng.uniform(-3, 3))
        b = F32(rng.standard_normal() * 10 ** rng.uniform(-3, 3))
        ah, al = df_from(a)
        bh, bl = df_from(b)
        sh, sl = df_add(ah, al, bh, bl)
        exact = np.float64(a) + np.float64(b)
        worst_add = max(worst_add, abs(df_to64(sh, sl) - exact) / max(abs(exact), 1e-300))
        ph, pl = df_mul(ah, al, bh, bl)
        exact = np.float64(a) * np.float64(b)
        worst_mul = max(worst_mul, abs(df_to64(ph, pl) - exact) / max(abs(exact), 1e-300))
    assert worst_add < 1e-6 and worst_mul < 1e-6, (worst_add, worst_mul)
    return worst_add, worst_mul


def run(scheme, q0, qinf, lam, dt, steps, round_rhs=True):
    """返回 (末态的 FP64 值, 逐步最大相对误差, 被吞掉的增量次数)。"""
    rhs64, rhs32 = make_rhs(lam, qinf, scheme)
    exact_final = qinf + (q0 - qinf) * math.exp(-lam * dt * steps)
    swallowed = 0
    if scheme in ("fp64", "fp64+fp32rhs"):
        q = np.float64(q0)
        for _ in range(steps):
            new = step_fp64(q, dt, rhs64, round_rhs=(scheme == "fp64+fp32rhs"))
            if new == q:
                swallowed += 1
            q = new
        return float(q), abs(q - exact_final) / abs(exact_final), swallowed
    if scheme == "fp32":
        q = F32(q0)
        for _ in range(steps):
            new = step_fp32(q, dt, rhs32)
            if new == q:
                swallowed += 1
            q = new
        return float(q), abs(float(q) - exact_final) / abs(exact_final), swallowed
    if scheme == "kahan":
        q, comp = np.float64(q0), np.float64(0.0)
        for _ in range(steps):
            new, comp = step_kahan(q, comp, dt, rhs64, round_rhs)
            if new == q:
                swallowed += 1
            q = new
        return float(q), abs(q - exact_final) / abs(exact_final), swallowed
    if scheme in ("twofloat", "twofloat-rhs64"):
        state = df_from(q0)
        mode = "hi" if scheme == "twofloat" else "hi+lo"
        for _ in range(steps):
            new = step_twofloat(state, dt, rhs64, rhs32, mode)
            if df_to64(*new) == df_to64(*state):
                swallowed += 1
            state = new
        value = df_to64(*state)
        return value, abs(value - exact_final) / abs(exact_final), swallowed
    raise ValueError(scheme)


def constant_test(q0, steps):
    """L = 0：常状态能不能长期保持。返回各方案的 |q - q0|。"""
    out = {}
    for scheme in SCHEMES:
        rhs64, rhs32 = make_rhs(0.0, np.float64(q0), scheme)
        if scheme in ("fp64", "fp64+fp32rhs"):
            q = np.float64(q0)
            for _ in range(steps):
                q = step_fp64(q, 1e-4, rhs64, round_rhs=(scheme == "fp64+fp32rhs"))
            out[scheme] = abs(q - q0)
        elif scheme == "fp32":
            q = F32(q0)
            for _ in range(steps):
                q = step_fp32(q, 1e-4, rhs32)
            out[scheme] = abs(float(q) - q0)
        elif scheme == "kahan":
            q, comp = np.float64(q0), np.float64(0.0)
            for _ in range(steps):
                q, comp = step_kahan(q, comp, 1e-4, rhs64, True)
            out[scheme] = abs(q - q0)
        else:
            mode = "hi" if scheme == "twofloat" else "hi+lo"
            state = df_from(q0)
            for _ in range(steps):
                state = step_twofloat(state, 1e-4, rhs64, rhs32, mode)
            out[scheme] = abs(df_to64(*state) - q0)
    return out


SCHEMES = ("fp64", "fp64+fp32rhs", "fp32", "kahan", "twofloat", "twofloat-rhs64")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="同一份 RHS 下的几种 RK3 状态更新（CPU 模型问题）")
    p.add_argument("--steps", default="1000,10000")
    p.add_argument("--ratios", default="0.1,1,10,100,1000")
    p.add_argument("--q0", type=float, default=1.0)
    p.add_argument("--lam-dt", type=float, default=0.01, help="λ·dt（每步把偏差缩掉的比例）")
    args = p.parse_args(argv)
    steps_list = [int(item) for item in args.steps.split(",") if item]
    ratios = [float(item) for item in args.ratios.split(",") if item]

    worst_add, worst_mul = self_check()
    print(f"自检通过：双浮点加/乘对 FP64 的最大相对误差 {worst_add:.2e} / {worst_mul:.2e}")

    print()
    print("一、L = 0：常状态保持（|q - q0|；q0 取几个不凑巧的值，FP32 的 0.75q+0.25q、q/3+2q/3 才显形）")
    for q0 in (1.0, 1.1, 0.00714):
        for steps in steps_list:
            drift = constant_test(q0, steps)
            print(f"  q0={q0:<8g} {steps:>6} 步：" +
                  "  ".join(f"{name}={drift[name]:.3e}" for name in SCHEMES))

    print()
    print("二、扫 |dt·L| / ulp(q)：末态对解析解的相对误差（括号里是被吞掉的增量次数）")
    ulp = float(np.spacing(F32(args.q0)))
    dt = 1e-4
    lam = args.lam_dt / dt
    for steps in steps_list:
        print(f"  —— {steps} 步 ——")
        head = f"  {'比值':>8}" + "".join(f"{name:>22}" for name in SCHEMES)
        print(head)
        for ratio in ratios:
            # dt·L = λ·dt·(q∞ - q0) = ratio·ulp  ⇒  q∞ = q0 + ratio·ulp/λ·dt
            qinf = args.q0 + ratio * ulp / (lam * dt)
            cells = []
            for scheme in SCHEMES:
                _, err, swallowed = run(scheme, args.q0, qinf, lam, dt, steps)
                cells.append(f"{err:.2e}({swallowed})")
            print(f"  {ratio:>8g}" + "".join(f"{cell:>22}" for cell in cells))
    print()
    print("说明：fp64 是参照；fp64+fp32rhs 是 Astra 的首个生产候选（只保护状态更新）；fp32 是现在的 FP32 档；")
    print("      kahan 只在最后那个加号上补偿；twofloat 的状态是两个 FP32、RHS 只读 hi；")
    print("      twofloat-rhs64 的 RHS 用 (hi, lo) 合成 FP64 算完再舍到 FP32（验证只读 hi 的代价）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
