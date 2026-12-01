"""体积力口径：动量源与能量源（原码 channel_flow.cu:110-120 只做动量源）。

槽道算例（channel_case_iiA）原码的 channel_body_force_kernel：
    pdu_d[1] += F * rho            （只有动量源，没有做功项）
JAX 的 apply_forcing 缺省按可压 NS 标准源项再加一条 rho*u*G。两者对拍时必须选
同一档，否则 du[4] 差 rho*u*G（F=1、u_b≈16 时不是小量）。

这里锁两件事：
1. forcing_work=False 只写 du[1]，与原码逐项一致；
2. forcing_work=True（物理缺省）两条都写，且 G 的量级正确。
"""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opencfd_jax.src import config  # noqa: E402
config.enable_x64()

import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from opencfd_jax.src.cases import apply_forcing, build_case  # noqa: E402


def _case(forcing_work):
    args = types.SimpleNamespace(case="poiseuille", ni=8, nj=8, Re=100.0,
                                 Ama=0.1, p_grad=1.0, scheme="UP7",
                                 viscous=True, forcing_work=forcing_work)
    return build_case(args)


def test_forcing_switch_matches_original_channel_module():
    case_off = _case("off")
    case_on = _case("on")
    assert case_off["forcing_work"] is False
    assert case_on["forcing_work"] is True

    q = case_off["cons0"]
    du_off = np.asarray(apply_forcing(case_off, q))
    du_on = np.asarray(apply_forcing(case_on, q))

    G = case_off["forcing"][1]
    rho = np.asarray(q[0])
    u = np.asarray(q[1]) / rho

    # 动量源两侧相同：du[1] = rho*G
    assert np.allclose(du_off[1], rho * G)
    assert np.allclose(du_on[1], rho * G)
    # 原码那一档没有能量源
    assert np.allclose(du_off[4], 0.0)
    # 物理缺省档有 rho*u*G
    assert np.allclose(du_on[4], rho * u * G)
