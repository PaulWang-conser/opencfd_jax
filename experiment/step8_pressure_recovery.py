"""Step 8 精度专项的试验四：从守恒量恢复压力／温度时，FP32 的误差底有多大（不动生产路径）。

jisen 2026-12-09 定的口径里最要紧的一条是"物理量误差主要看压力，高 Mach 下量级很小，以及从总能量
算压力、速度大的时候内能量级小"。这里按生产的恢复式（``src/viscous.py:196-205``：
``u = ρu/ρ``、``E_int = ρE/ρ - ½(u²+v²+w²)``、``T = E_int/Cv``，压力 ``p = ρ·R·T``，
``R = Cp - Cv = 1/(γ·Ama²)``）把这件事单独量出来。

四种"状态怎么存 × 恢复那一步用什么精度"：

    fp64 / fp64      状态 FP64，恢复 FP64（参照）
    fp32 / fp32      状态 FP32，恢复 FP32（现在的 FP32 档）
    fp32 / fp64      状态 FP32，恢复 FP64（只把恢复那一步提到 FP64）
    twofloat / fp64  状态存成两个 FP32（hi + lo），恢复用 FP64 合成

无量纲口径和代码一致：ρ∞ = U∞ = T∞ = 1，``Cv = 1/(γ(γ−1)Ama²)``、``Cp = 1/((γ−1)Ama²)``，
所以来流压力 ``p∞ = 1/(γ·Ama²)``、来流内能 ``e∞ = 1/(γ(γ−1)Ama²)``、动能 ``½``。

用法（CPU 就够）：
    ~/venv-jax/bin/python experiment/step8_pressure_recovery.py
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

F32 = np.float32
F64 = np.float64
GAMMA = 1.4

# (名字, ρ, u, v, w, T)：来流、冷却的壁面附近、被加热的、带回流分量的
STATES = (
    ("来流",        1.00, 1.00, 0.00, 0.00, 1.00),
    ("冷却 T=0.5",  1.00, 0.80, 0.00, 0.00, 0.50),
    ("加热 T=2.0",  1.00, 1.20, 0.00, 0.00, 2.00),
    ("有横向分量",  0.90, 0.95, 0.30, 0.20, 0.80),
)


def exact(ama, rho, u, v, w, T):
    """FP64 里按定义算出的守恒量和压力。"""
    cv = 1.0 / (GAMMA * (GAMMA - 1.0) * ama * ama)
    r = 1.0 / (GAMMA * ama * ama)
    rhoE = rho * (cv * T + 0.5 * (u * u + v * v + w * w))
    p = rho * r * T
    return cv, r, rhoE, p


def stored(cons, mode):
    """把守恒量按 mode 存一遍，返回恢复时要用的那五个数（FP64）。"""
    if mode == "fp64":
        return [F64(value) for value in cons]
    if mode == "fp32":
        return [F64(F32(value)) for value in cons]
    if mode == "twofloat":
        out = []
        for value in cons:
            hi = F32(value)
            lo = F32(value - float(hi))                 # 残差再舍一次：整体约 2^-48 相对精度
            out.append(F64(hi) + F64(lo))
        return out
    raise ValueError(mode)


def recover(values, ama, recover_dtype):
    """按生产的式子恢复压力。"""
    cv = recover_dtype(1.0 / (GAMMA * (GAMMA - 1.0) * ama * ama))
    r = recover_dtype(1.0 / (GAMMA * ama * ama))
    d, rhou, rhov, rhow, rhoE = (recover_dtype(value) for value in values)
    u = rhou / d
    v = rhov / d
    w = rhow / d
    e_int = rhoE / d - 0.5 * (u * u + v * v + w * w)
    T = e_int / cv
    return d * r * T


VARIANTS = (
    ("fp64/fp64", "fp64", F64),
    ("fp32/fp32", "fp32", F32),
    ("fp32/fp64", "fp32", F64),
    ("twofloat/fp64", "twofloat", F64),
)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="从守恒量恢复压力的 FP32 误差底（CPU）")
    p.add_argument("--amas", default="2,5,10")
    args = p.parse_args(argv)
    amas = [float(item) for item in args.amas.split(",") if item]

    print("压力的相对误差 |p_rec - p| / p；κ = 1 + γ(γ−1)Ama²，预测底 ≈ 6e-8·κ")
    print()
    for ama in amas:
        kappa = 1.0 + GAMMA * (GAMMA - 1.0) * ama * ama
        p_inf = 1.0 / (GAMMA * ama * ama)
        e_inf = 1.0 / (GAMMA * (GAMMA - 1.0) * ama * ama)
        print(f"—— Ama = {ama:g}：p∞ = {p_inf:.5g}，e∞ = {e_inf:.5g}，κ = {kappa:.3g}，"
              f"预测底 {6e-8 * kappa:.2e} ——")
        head = f"  {'状态':<12}" + "".join(f"{name:>16}" for name, _, _ in VARIANTS) + f"{'内能占比':>12}"
        print(head)
        for label, rho, u, v, w, T in STATES:
            cv, r, rhoE, p = exact(ama, rho, u, v, w, T)
            cons = (rho, rho * u, rho * v, rho * w, rhoE)
            cells = []
            for _, mode, recover_dtype in VARIANTS:
                got = float(recover(stored(cons, mode), ama, recover_dtype))
                cells.append(abs(got - p) / abs(p))
            share = (cv * T) / (cv * T + 0.5 * (u * u + v * v + w * w))
            print(f"  {label:<12}" + "".join(f"{cell:>16.2e}" for cell in cells) +
                  f"{share:>12.3f}")
        print()
    print("读法：内能占比 = e/(e+½u²)，越小相减越吃亏。fp32/fp64 和 fp32/fp32 基本一样——把恢复那一步")
    print("      提到 FP64 没有用：误差来自状态本身的舍入（ρE 和 ρu 各带约 6e-8 的相对误差，相减后放大")
    print("      κ 倍）。只有把状态存得比 FP32 准才压得下去（fp64 或 twofloat 那一列）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
