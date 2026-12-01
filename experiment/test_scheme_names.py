"""格式名映射：in 文件的 SCHEME_INVIS 名字 ↔ 本模块 SOLVE_SCHEMES 的键。

原码 OCFD_Schemes_Choose.cu:128-138 把 ID 307/308/309 分别传
OMP6_FLAG = 0 / 1 / 2；OCFD_Schemes.cu:941-947 里 FLAG=1 → (m=0.001,n=0)、
FLAG=2 → (0,n=-1/140)、其余（含 FLAG=0）→ (m=0.015,n=0)。
本模块的 "OMP6-k" 直接用旗标号，所以：

    OMP6_HR  (307, FLAG 0)  ==  OMP6-3
    OMP6_LD  (308, FLAG 1)  ==  OMP6-1
    OMP6_CD8 (309, FLAG 2)  ==  OMP6-2    ← channel_case_iiA 用的就是这个

槽道算例 in 文件写的是 OMP6_CD8；若照抄成 --scheme OMP6-3 会用错限制器参数
（两者的 m 是 0 与 0.015 的差别）。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opencfd_jax.src import config  # noqa: E402
config.enable_x64()

import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from opencfd_jax.src.schemes import (  # noqa: E402
    SOLVE_SCHEMES, _omp6_face_M, _omp6_face_P)

ALIASES = {"OMP6_HR": "OMP6-3", "OMP6_LD": "OMP6-1", "OMP6_CD8": "OMP6-2"}


def test_aliases_registered_and_point_to_correct_flag():
    for alias, key in ALIASES.items():
        assert alias in SOLVE_SCHEMES, f"缺别名 {alias}"
        assert SOLVE_SCHEMES[alias] is SOLVE_SCHEMES[key], \
            f"{alias} 应等价于 {key}"


def test_omp6_flag_semantics():
    """旗标 0/1/2 给三个不同的面值；旗标 3 落 else 分支，与 0 完全相同。"""
    rng = np.random.default_rng(7)
    g = jnp.asarray(rng.standard_normal((8, 8, 8)))
    p0 = np.asarray(_omp6_face_P(g, 0))
    p1 = np.asarray(_omp6_face_P(g, 1))
    p2 = np.asarray(_omp6_face_P(g, 2))
    p3 = np.asarray(_omp6_face_P(g, 3))

    assert not np.allclose(p0, p1)
    assert not np.allclose(p0, p2)
    assert not np.allclose(p1, p2)
    # "OMP6-3" 走 else 分支 → 等价于 OMP6_HR（旗标 0）
    assert np.array_equal(p0, p3)

    m0 = np.asarray(_omp6_face_M(g, 0))
    m3 = np.asarray(_omp6_face_M(g, 3))
    assert np.array_equal(m0, m3)
