"""网格维数可设：cases 里不再把 k 向（展向）写死 4。

背景：三个算例构造器原来都写 `Grid(N, ny, 4)`，所以 in 文件的第三个数
（96、4、32…）根本没接进来——这正是 channel 算例对不上的第一处结构性缺口。
现在 `--nk` 贯通 run / compare / cases，形状校验也会拿它跟 dump 的
(nk, nj, ni) 比。
"""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opencfd_jax.src import config  # noqa: E402
config.enable_x64()

from opencfd_jax.src.cases import build_case  # noqa: E402


def _args(**kw):
    base = dict(case="poiseuille", ni=8, nj=8, nk=6, Re=100.0, Ama=0.1,
                p_grad=1.0, scheme="UP7", viscous=True,
                ref_t=300.0, pr=0.7)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_nk_reaches_grid_for_all_cases():
    for case in ("sod", "tg", "poiseuille"):
        grid = build_case(_args(case=case))["grid"]
        assert grid.nk == 6, f"{case}: nk 没接进 Grid"
        # 全场维度 = nk + 2*LAP
        assert grid.shape[1] == 6 + 8

    # nj 也照旧可设（sod 以往固定 4）
    g = build_case(_args(case="sod", nj=5))["grid"]
    assert (g.ni, g.nj, g.nk) == (8, 5, 6)


def test_nk_default_is_backward_compatible():
    a = _args()
    del a.nk
    assert build_case(a)["grid"].nk == 4
