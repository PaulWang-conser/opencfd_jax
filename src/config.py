"""精度开关。

决策（2026-11-15 起）：默认 **FP64**。理由：这套代码的现状是"逐点对拍、判定线
1e-12"，FP32 下舍入噪声就把误差锁在 1e-6 量级，任何对拍都无意义；性能要单独
用 FP32 档位（`--fp32`）去测，不要拿它当默认。

本模块必须在入口文件第一行 import——任何数组创建之前。
"""

import jax

# 默认 FP64
jax.config.update("jax_enable_x64", True)


def enable_x64():
    """切到 FP64（缺省档位，保留此函数给显式调用）。"""
    jax.config.update("jax_enable_x64", True)


def disable_x64():
    """切到 FP32（仅性能基准用）。"""
    jax.config.update("jax_enable_x64", False)


def precision_name():
    """返回当前 JAX 浮点精度名称，供启动日志显示。"""
    return "float64" if jax.config.jax_enable_x64 else "float32"


# 混合精度（V1.0 计划 Step 8 精度专项）：状态、RK 阶段组合、增量、时间和统计保持当前精度，
# 只有通量链（分裂通量 → 界面重构 → 面差分 → 黏性通量 → 散度）降到 FP32。缺省关。
_FLUX_FP32 = False

# 第二个候选（sol 第 39 轮顺序里的 ②「FP32 状态、补偿阶段更新」）：状态本身也存 FP32，
# RK 阶段组合改成增量形式并带一份补偿。状态是 (q, c) 两个 FP32 数组，表示值 q + c，
# 右端项只读 q。打开它时通量链也必须是 FP32（:func:`init.configure_runtime` 两个一起设）。缺省关。
_STATE_FP32 = False


def set_flux_fp32(flag):
    """通量链是否降到 FP32（状态和 RK 组合不动）。"""
    global _FLUX_FP32
    _FLUX_FP32 = bool(flag)


def flux_fp32():
    """当前通量链是否走 FP32。"""
    return _FLUX_FP32


def set_state_fp32(flag):
    """状态是否以 FP32 存储和推进（带一份 FP32 的补偿项，见 :func:`solver.rk3_q3_delta`）。"""
    global _STATE_FP32
    _STATE_FP32 = bool(flag)


def state_fp32():
    """当前状态是否走「FP32 + 补偿」。"""
    return _STATE_FP32


def precision_plan():
    """当前生效的精度策略名（启动信息和检查点用）。"""
    if _STATE_FP32:
        return "state-fp32-compensated"
    return "flux-fp32" if _FLUX_FP32 else "fp64"


# 手写算子第一刀（V1.0 计划 Step 8）：WENO7 面重构是否走 typed XLA FFI 的手写 FP64 核
# （src/weno7_ffi.py）。缺省关——关着的时候整条链都是 JAX，结果逐位不变。打开以后需要 GPU、
# CuPy 和 gcc；跑不了就报错，不悄悄退回 JAX。
_WENO7_FFI = False


def set_weno7_ffi(flag):
    """WENO7 面重构是否走手写 FP64 核。"""
    global _WENO7_FFI
    _WENO7_FFI = bool(flag)


def weno7_ffi():
    """当前 WENO7 面重构是否走手写核。"""
    return _WENO7_FFI
