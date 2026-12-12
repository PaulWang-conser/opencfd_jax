"""初场扰动（V1.0 计划 Step 7.5）的测试。

样本 ``step7_digitalfilter_samples.npz`` 是 Step 7 定稿（还没有初场扰动）在参考网格上开着
数字滤波跑 3 步存下来的（``_info`` 里记着种子、目标文件参数、设备和 JAX 版本）。真用到参考
网格的测试挂 ``_NEEDS_MESH``，其中还读样本的两条挂 ``_NEEDS_SAMPLES``（网格和样本都要在）
——文件不在就只跳那几条；用合成几何的单元测试不依赖它们，照常跑。锁这些事（网格、配置的
辅助函数照 test_digitalfilter_run；比较用 step6_support 的 same_bits 和 compare——对着样本时
按样本 ``_info`` 里记的生成设备和 JAX 版本选：都一致才逐位，否则按验收阈值；``_df_key``、
``initial_key`` 是整数，永远逐位）：
  1. 关着不变：缺省 ``initial``、显式 ``initial=0`` 各启动一次，started.cons、入口的三个数组
     两次逐位相同、和样本的 initial_* 一致；各跑 3 步，第 3 步检查点和样本的 final_* 一致；
  2. 入口的随机流不受初场扰动影响：initial=0 和 initial=1 各跑 3 步，两次运行起点的 _df_*
     和第 3 步检查点里的 _df_* 逐位相同；和样本的比较照旧；初场的 key 核对生产代码实际
     交给 jax.random.normal 的那把（等于 fold_in(key(seed), INITIAL_TAG)、不等于入口第一次
     抽样的 key；``fold_in(key, 1)`` 恰恰会撞车，限缺省的 threefry 分裂模式）；
  3. 核对着 NumPy：ni、nj、nk 互不相同（5、4、3）、流向拉伸、Lx 随 j 变的小几何上，jit 的
     三遍卷积和照定义写的参考实现一致（抓“轴用错”）；``_line_distance`` 在二维用法上和
     ``_normal_distance`` 一致；
  4. 沿展向每一列零均值、单位方差（乘 Cholesky 以前）；壁面那一行全 0；
  5. 均方根退化：Lz 远大于周期（核沿展向几乎是常数）时报配置错误，消息先说观察到的是什么
     （均方根不是有限数、是 0、还是落到舍入量级），再列可能的原因，说得出分量和 (i, j)；
     全零的随机场也是退化（rms <= 0 这一腿，比值那条拦不住两个零）；合法的秩亏行
     （ww=0、uw=vw=0：amat 的第 3 列在这行整列是 0）豁免——它的退化不报、ran 置 0，
     那个分量里直接注入 NaN 也不会漏进乘 Cholesky 的结果；
  6. 统计：跨 400 个种子把初场速度脉动的协方差累加起来，对着目标应力（离壁面远的行；容差
     照 test_digitalfilter.py 的统计测试）；压力 ρT 叠以前叠以后不变；χ=0 时密度逐位不变、
     温度原样，χ=0.3 时温度是公式值（幅度也进温度公式）；幅度 0.5 的脉动是幅度 1 的一半；
  7. 配置的错：负数、NaN、无穷大、10**400 这种转不成 float 的合法整数、开着初场扰动但壁面行的
     目标不是 0（j−、j+ 两个面各查各的那一行），各报各的错；profile 模式给这一组（含
     ``initial``）不报错、按层流跑；前几条是纯配置的检查，用手写的占位文件，不碰网格；
  8. 求解器：``initial=1`` 跑 3 步场有限；从第 2 步续算到第 4 步和一口气 4 步比，入口三个
     数组逐位相同、流场按现有容差；同一张检查点分别用 ``initial=0`` 和 ``initial=1`` 续算，
     起点和结果逐位相同（续算不叠）；带壁面的短跑把第一个内点附近压力和节点 ρu 之和的
     变化记下来（断言有限，不设硬阈值）；
  9. FP32：``precision=fp32``、``initial=1`` 跑 2 步，场是 float32、有限；FP32 的反例
     （χ=0、幅度 3e4 和 1e5：守恒量全有限、内能在舍入里丢了）由对实际交出去的场的检查
     拦下，幅度 1 正常返回；FP32、窄核（Lz 小）的正常用例直接传 float32 的守恒量，
     不报退化、场有限；
 10. 启动信息里有 ``initial=1.0``。
"""

import dataclasses
import json
import re
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import advance, digitalfilter, io, main, runner  # noqa: E402
from opencfd_jax.src import runtime_config  # noqa: E402
from opencfd_jax.src.boundary import LAP  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402
from test_digitalfilter_run import (DT, SOURCE, _args, _checkpoint, _digital,  # noqa: E402
                                    _inlet_heights, _prepare, _target)
from test_digitalfilter_solver import _solver_args  # noqa: E402

SAMPLES = REPO / "experiment" / "step7_digitalfilter_samples.npz"   # Step 7 定稿的样本
PREFIX = Path(SOURCE).stem

#: 真用到参考网格的测试挂 _NEEDS_MESH；还读样本的两条挂 _NEEDS_SAMPLES（网格和样本都要在）。
#: 合成几何的单元测试不挂，文件不在也照常跑。
_NEEDS_MESH = pytest.mark.skipif(not SOURCE.exists(), reason="reference mesh missing")
_NEEDS_SAMPLES = pytest.mark.skipif(not SOURCE.exists() or not SAMPLES.exists(),
                                    reason="reference mesh or step7 samples missing")

_SAMPLE_INFO = None                     # 样本 _info 里记的环境（第一次用的时候读，缓存）


def _sample_info():
    """样本 ``_info`` 里记的生成环境：``device``（device_kind）和 ``jax``（版本号）。"""
    global _SAMPLE_INFO
    if _SAMPLE_INFO is None:
        with np.load(SAMPLES) as sample:
            _SAMPLE_INFO = json.loads(sample["_info"].tobytes().decode("utf-8"))
    return _SAMPLE_INFO


def _against_sample(got, want, label):
    """和存下来的样本比：生成样本的设备和 JAX 版本（``_info`` 里的 ``device`` 和 ``jax``）
    和现在都一致才逐位比（same_bits），否则按验收阈值比（support.compare，参考在前；count
    取第一根轴的分量个数）。key 是整数，不走这里。"""
    got = np.asarray(got)
    info = _sample_info()
    if info["device"] == jax.devices()[0].device_kind and info["jax"] == jax.__version__:
        support.same_bits(got, want, label)
    else:
        support.compare(want, got, label, count=int(want.shape[0]))


# ---- 合成的小几何（核、统计、叠加的单元测试用，不接求解器） ----

def _stress_matrix(rng, scale):
    """一个随机的对称正定应力矩阵：tril 的乘积加对角（照 test_digitalfilter.py）。"""
    lower = np.tril(rng.normal(size=(3, 3))) * scale
    return lower @ lower.T + 0.5 * np.eye(3)


def _synthetic_case(tmp_path, ni=5, nj=4, nk=3, wall_zero=False, lz=0.6,
                    stress_scale=0.3, lx_base=0.5, u0=2.0, seed=5,
                    dead_w_row=None, lz_huge_row=None):
    """合成的小几何：入口面 j、k 等距（dy=0.3、dz=0.2），流向拉伸（x = 0, 0.1, 0.3, 0.6, 1.0，
    首步 0.1、末步 0.4），目标文件每行一个 Lx（随 j 变）——ni、nj、nk 互不相同、流向拉伸、
    Lx 随 j 变，专门抓“轴用错”。``wall_zero`` 时第 0 行应力全 0（壁面行）；``dead_w_row``
    是 w 分量没有贡献的合法秩亏行（ww=uw=vw=0，amat 的第 3 列在这一行整列是 0）；
    ``lz_huge_row`` 是 Lz 取到 1e18（展向核退化）的行。交回 ``(inlet, stress_rows)``——inlet
    带 stream，流向几何和半宽按 ``_initial_stream`` 同样的式子从几何现算；
    stress_rows (nj, 3, 3) 是每行的目标应力。"""
    rng = np.random.default_rng(seed)
    lines = ["y uu uv uw vv vw ww Lx Ly Lz"]
    stresses = []
    x = np.array([0.0, 0.1, 0.3, 0.6, 1.0])
    assert len(x) == ni
    for j in range(nj):
        stress = (np.zeros((3, 3)) if (j == 0 and wall_zero)
                  else _stress_matrix(rng, stress_scale))
        if j == dead_w_row:
            stress = stress.copy()                       # 合法的秩亏行：w 分量整列没有贡献
            stress[0, 2] = stress[2, 0] = 0.0            # uw
            stress[1, 2] = stress[2, 1] = 0.0            # vw
            stress[2, 2] = 0.0                           # ww
        stresses.append(stress)
        uu, uv, uw = stress[0, 0], stress[0, 1], stress[0, 2]
        vv, vw, ww = stress[1, 1], stress[1, 2], stress[2, 2]
        row_lz = 1.0e18 if j == lz_huge_row else lz      # 这一行的 Lz 使展向核退化
        rows = [0.3 * j, uu, uv, uw, vv, vw, ww, lx_base + 0.2 * j, 0.4, row_lz]
        lines.append(", ".join(repr(float(v)) for v in rows))
    path = tmp_path / f"target-{ni}-{nj}-{nk}-{lz:g}.dat"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    target = digitalfilter.read_target(path, nj)
    dy, dz = 0.3, 0.2
    dn = np.full((nj, nk), dy)
    s = np.broadcast_to(np.arange(nj)[:, None] * dy, (nj, nk)).copy()
    arc = np.tile(np.arange(nk) * dz, (nj, 1))
    period = np.full(nj, nk * dz)
    gap = np.full((3, nj, nk), dz)
    plan = digitalfilter.build_plan(target, dn, s, arc, period, gap, nk, u0)
    # 流向的几何（和 multiblock._initial_stream 同一套式子）
    pts = np.stack([np.broadcast_to(x[:, None, None], (ni, nj, nk)),
                    np.broadcast_to(np.arange(nj)[None, :, None] * dy, (ni, nj, nk)),
                    np.broadcast_to(np.arange(nk)[None, None, :] * dz, (ni, nj, nk))], axis=-1)
    steps = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
    s_x = np.zeros((ni, nj, nk))
    s_x[1:] = np.cumsum(steps, axis=0)
    lx = np.asarray(plan.tau) * plan.u0
    half_x = digitalfilter._half_width_lines(s_x, steps[0], steps[-1], lx[:, None], 1e-6)
    stream = digitalfilter.Stream(s_x=s_x, dx0=steps[0], dx1=steps[-1], half_x=int(half_x))
    mean = np.zeros((5, nj))
    mean[0] = 1.0
    mean[1] = 1.0
    mean[4] = 1.0
    inlet = digitalfilter.Inlet(plan=plan, mean=jnp.asarray(mean), gamma=1.4, ama=0.1,
                                temperature=0.0, stream=stream)
    return inlet, np.asarray(target.stress.transpose(2, 0, 1))


def _filter_args(inlet):
    """:func:`digitalfilter._initial_filter` 的实参（rf 除外），按算例精度换到设备。"""
    plan, stream = inlet.plan, inlet.stream
    lx = np.asarray(plan.tau) * plan.u0
    return (jnp.asarray(plan.s), jnp.asarray(plan.dn), jnp.asarray(plan.ly),
            jnp.asarray(plan.arc), jnp.asarray(plan.period), jnp.asarray(plan.lz), plan.half,
            jnp.asarray(stream.s_x), jnp.asarray(stream.dx0), jnp.asarray(stream.dx1),
            jnp.asarray(lx), stream.half_x, jnp.asarray(plan.amat))


def _initial_key(seed):
    """初场扰动用的 key（和 initial_fluctuation 里同一把）：fold_in 进种子的 INITIAL_TAG。"""
    return jax.random.fold_in(jax.random.key(seed, impl="threefry2x32"), digitalfilter.INITIAL_TAG)


def _reference_initial(rf, plan, stream):
    """初场扰动的 NumPy 参考：三遍卷积照定义（j 带延拓、i 带延拓、k 是周期镜像和），
    然后沿 k 减均值、除以中心化以后的均方根，最后乘 Cholesky。三重循环，慢但老实。"""
    ni, nj, nk = stream.s_x.shape
    half, half_x = plan.half, stream.half_x
    s = np.asarray(plan.s)
    dn = np.asarray(plan.dn)
    ly = np.asarray(plan.ly)
    arc = np.asarray(plan.arc)
    period = np.asarray(plan.period)
    lz = np.asarray(plan.lz)
    amat = np.asarray(plan.amat)
    s_x = np.asarray(stream.s_x)
    dx0 = np.asarray(stream.dx0)
    dx1 = np.asarray(stream.dx1)
    lx = np.asarray(plan.tau) * plan.u0
    rfy = np.zeros((3, ni + 2 * half_x, nj, nk))
    norm = np.zeros((nj, nk))
    for n in range(-half, half + 1):                       # 法向（j）：域外按首、末行的间距延
        weight = np.empty((nj, nk))
        for j in range(nj):
            tap = j + n
            if tap < 0:
                weight[j] = np.exp(-np.pi * ((s[j] - s[0]) + (-tap) * dn[0]) / ly[j])
            elif tap > nj - 1:
                weight[j] = np.exp(-np.pi * ((s[nj - 1] - s[j])
                                             + (tap - (nj - 1)) * dn[nj - 1]) / ly[j])
            else:
                weight[j] = np.exp(-np.pi * np.abs(s[tap] - s[j]) / ly[j])
        rfy += weight[None, None] * rf[:, :, np.arange(nj) + half + n, :]
        norm += weight ** 2
    rfy /= np.sqrt(norm)[None, None]
    fx = np.zeros((3, ni, nj, nk))
    norm_x = np.zeros((ni, nj, nk))
    for n in range(-half_x, half_x + 1):                   # 流向（i）：域外按首、末面的间距延
        weight = np.empty((ni, nj, nk))
        for i in range(ni):
            tap = i + n
            if tap < 0:
                weight[i] = np.exp(-np.pi * ((s_x[i] - s_x[0]) + (-tap) * dx0) / lx[:, None])
            elif tap > ni - 1:
                weight[i] = np.exp(-np.pi * ((s_x[ni - 1] - s_x[i])
                                             + (tap - (ni - 1)) * dx1) / lx[:, None])
            else:
                weight[i] = np.exp(-np.pi * np.abs(s_x[tap] - s_x[i]) / lx[:, None])
        fx += weight[None] * rfy[:, np.arange(ni) + half_x + n]
        norm_x += weight ** 2
    fx /= np.sqrt(norm_x)[None]
    f = np.zeros((3, ni, nj, nk))
    for j in range(nj):                                    # 展向（k）：周期镜像两项和的核
        d = np.abs(arc[j][None, :] - arc[j][:, None])
        d = np.minimum(d, period[j] - d)
        w = np.exp(-np.pi * d / lz[j]) + np.exp(-np.pi * (period[j] - d) / lz[j])
        w = w / np.sqrt(np.sum(w ** 2, axis=1, keepdims=True))
        f[:, :, j] = np.einsum("qp,mip->miq", w, fx[:, :, j])
    ran = f - f.mean(axis=-1, keepdims=True)               # 沿 k 减均值、归一化
    rms = np.sqrt(np.mean(ran ** 2, axis=-1))
    ran = ran / rms[..., None]
    return ran, np.einsum("mlj,lijk->mijk", amat, ran)     # 乘 Cholesky


def _uniform_cons(ni, nj, nk, cv):
    """带鬼胞的均匀守恒量（rho=1、u=1.5、v=0.2、w=−0.1、T=0.9）和内区的原始量。"""
    pr = np.zeros((5, nk, nj, ni))
    pr[0] = 1.0
    pr[1] = 1.5
    pr[2] = 0.2
    pr[3] = -0.1
    pr[4] = 0.9
    cons = np.zeros((5, nk + 2 * LAP, nj + 2 * LAP, ni + 2 * LAP))
    cons[:, LAP:-LAP, LAP:-LAP, LAP:-LAP] = np.stack([
        pr[0], pr[0] * pr[1], pr[0] * pr[2], pr[0] * pr[3],
        pr[0] * (cv * pr[4] + 0.5 * (pr[1] ** 2 + pr[2] ** 2 + pr[3] ** 2))])
    return cons, pr


def _primitives_of(cons_inner, cv):
    """守恒量内区 (5, nk, nj, ni) 换原始量（和 history_primitives 同一套式子，numpy）。"""
    rho = cons_inner[0]
    vel = cons_inner[1:4] / rho
    t = (cons_inner[4] / rho - 0.5 * np.sum(vel ** 2, axis=0)) / cv
    return vel, t


# ---- 1. 关着不变 ----

@_NEEDS_SAMPLES
def test_closed_by_default_is_bit_identical(tmp_path):
    with np.load(SAMPLES) as sample:
        runs = []
        for name, changes in (("default", _digital(_target(tmp_path))),
                              ("zero", _digital(_target(tmp_path), initial=0))):
            out = tmp_path / f"out-{name}"
            out.mkdir()
            # 和存下的 FP64 样本逐位比：显式钉 fp64（缺省策略下状态是 FP32，样本是 FP64 的）
            started = runner.start(_prepare(_args(
                out, 3, **changes, numerics={"precision_plan": "fp64"})))
            [blk] = started.blocks
            field = np.asarray(started.cons[blk.name])   # 推进会把缓冲捐掉，先拷回主机
            for _ in advance.run(started):
                pass
            runs.append((out, blk, field, started.inlet))
        (out_a, blk_a, field_a, inlet_a), (out_b, blk_b, field_b, inlet_b) = runs
        # 两次的 started.cons、started.inlet 的三个数组逐位相同
        support.same_bits(field_a, field_b, "started.cons")
        support.same_bits(np.asarray(inlet_a.vf), np.asarray(inlet_b.vf), "inlet vf")
        support.same_bits(np.asarray(inlet_a.history), np.asarray(inlet_b.history), "inlet history")
        support.same_bits(digitalfilter.key_data(inlet_a.key),
                          digitalfilter.key_data(inlet_b.key), "inlet key")
        # 和样本比（_against_sample：生成样本的设备变了就按阈值比；key 是整数，永远逐位）
        _against_sample(field_a, sample["initial_cons"], "initial_cons")
        _against_sample(inlet_a.vf, sample["initial_vf"], "initial_vf")
        _against_sample(inlet_a.history, sample["initial_history"], "initial_history")
        support.exact(digitalfilter.key_data(inlet_a.key), sample["initial_key"], "initial_key")
        # 各跑 3 步，第 3 步检查点里的四个数组和样本的 final_* 比
        for out, _, _, inlet in runs:
            with np.load(_checkpoint(out, PREFIX, 3)) as data:
                _against_sample(data["b0"], sample["final_b0"], "final_b0")
                _against_sample(data["_df_vf"], sample["final__df_vf"], "final__df_vf")
                _against_sample(data["_df_history"], sample["final__df_history"], "final__df_history")
                support.exact(data["_df_key"], sample["final__df_key"], "final__df_key")


# ---- 2. 入口的随机流不受初场扰动影响 ----

@_NEEDS_SAMPLES
def test_inlet_random_stream_is_unaffected(tmp_path):
    """开关初场扰动，入口的随机流不受影响：initial=0 和 initial=1 各跑 3 步，两次运行
    起点的入口状态和第 3 步检查点里的 _df_* 逐位相同（同一台设备上现算的）；和样本的
    比较照旧。初场的 key 走生产调用的核对，见
    test_the_initial_key_comes_from_the_production_call。"""
    with np.load(SAMPLES) as sample:
        runs = []
        for name, changes in (("zero", _digital(_target(tmp_path), initial=0)),
                              ("one", _digital(_target(tmp_path), initial=1))):
            out = tmp_path / f"out-{name}"
            out.mkdir()
            started = runner.start(_prepare(_args(out, 3, **changes)))
            [blk] = started.blocks
            field = np.asarray(started.cons[blk.name])   # 推进会把缓冲捐掉，先拷回主机
            inlet0 = (np.asarray(started.inlet.vf), np.asarray(started.inlet.history),
                      digitalfilter.key_data(started.inlet.key))
            for _ in advance.run(started):
                pass
            runs.append((out, field, inlet0))
        (out0, field0, start0), (out1, field1, start1) = runs
        # 两次运行互比：起点的入口三个数组和第 3 步检查点里的 _df_* 逐位相同
        for name, a, b in zip(("vf", "history", "key"), start0, start1):
            support.same_bits(a, b, f"started inlet {name}")
        # 初场确实动了（和样本里没扰动的初场不是同一份）
        assert field1.tobytes() != np.asarray(sample["initial_cons"]).tobytes()
        # 第 3 步检查点里的 _df_* 两次运行逐位相同；和样本的比较照旧（key 是整数，永远逐位）
        with np.load(_checkpoint(out0, PREFIX, 3)) as da, \
                np.load(_checkpoint(out1, PREFIX, 3)) as db:
            for key in ("_df_vf", "_df_history", "_df_key"):
                support.same_bits(da[key], db[key], key)
            _against_sample(da["_df_vf"], sample["final__df_vf"], "_df_vf")
            _against_sample(da["_df_history"], sample["final__df_history"], "_df_history")
            support.same_bits(da["_df_key"], sample["final__df_key"], "_df_key")


def test_the_initial_key_comes_from_the_production_call(tmp_path, monkeypatch):
    """初场的 key 核对生产代码实际交给 jax.random.normal 的那把：把 normal 包一层记下
    调用时的 key（生成在 jit 里，用 jax.disable_jit() 让它带着具体值跑），它要等于
    fold_in(key(seed), INITIAL_TAG)，并且不等于入口第一次抽样的 key；fold_in(key, 1) 恰恰
    就是入口那把——只在 JAX 缺省的 threefry 分裂模式下成立，在那一种模式下才比。"""
    inlet, _ = _synthetic_case(tmp_path, wall_zero=True, lz=0.2)
    plan = inlet.plan
    cons, _ = _uniform_cons(5, plan.nj, plan.nk, inlet.cv)
    seen = []
    real_normal = jax.random.normal

    def spy(key, shape, dtype=None):
        seen.append(np.asarray(jax.random.key_data(key)))   # disable_jit 下 key 是具体值
        return real_normal(key, shape, dtype)

    monkeypatch.setattr(jax.random, "normal", spy)
    with jax.disable_jit():
        digitalfilter.initial_fluctuation(inlet, cons.astype(np.float32), seed=123,
                                          amplitude=1.0, case="key-spy")
    assert len(seen) == 1                                   # 生成只抽一次随机场
    seed_key = jax.random.key(123, impl="threefry2x32")
    support.same_bits(seen[0], digitalfilter.key_data(
        jax.random.fold_in(seed_key, digitalfilter.INITIAL_TAG)), "the production key")
    first_sample = jax.random.split(seed_key)[1]
    assert (seen[0] != digitalfilter.key_data(first_sample)).any()   # 不和入口撞车
    if jax.config.jax_threefry_partitionable:               # 缺省模式下 fold_in(key, 1) 恰是入口那把
        support.same_bits(digitalfilter.key_data(jax.random.fold_in(seed_key, 1)),
                          digitalfilter.key_data(first_sample),
                          "fold_in(key, 1) is the inlet's first sampling key")


# ---- 3. 核对着 NumPy ----

def test_line_distance_agrees_with_normal_distance():
    """推广的距离函数在二维用法上和 _normal_distance 一致（同一段式子的两种写法）。"""
    rng = np.random.default_rng(9)
    nj, nk = 7, 3
    s = np.concatenate([np.zeros((1, nk)),
                        np.cumsum(rng.uniform(0.1, 0.5, (nj - 1, nk)), axis=0)])
    dn = np.gradient(s, axis=0) + 0.01
    for n in range(-(nj - 1), nj):
        np.testing.assert_allclose(
            digitalfilter._line_distance(s, dn[0], dn[-1], n),
            digitalfilter._normal_distance(s, dn, n), rtol=1e-15, atol=1e-15)


def test_initial_kernel_matches_numpy(tmp_path):
    """ni、nj、nk 互不相同（5、4、3）、流向拉伸、Lx 随 j 变：jit 的三遍卷积（j 带延拓、
    i 带延拓、k 周期镜像和，然后沿 k 减均值归一化、乘 Cholesky）和照定义写的 NumPy 参考
    实现一致。轴切错了在这张几何上立刻露馅。"""
    inlet, _ = _synthetic_case(tmp_path)
    plan, stream = inlet.plan, inlet.stream
    rf = jax.random.normal(_initial_key(1234),
                           (3, 5 + 2 * stream.half_x, plan.nj + 2 * plan.half, plan.nk))
    filter_jit = jax.jit(lambda r: digitalfilter._initial_filter(r, *_filter_args(inlet)))
    ran = np.asarray(filter_jit(rf)[0])
    ran_ref, uf_ref = _reference_initial(np.asarray(rf), plan, stream)
    np.testing.assert_allclose(ran, ran_ref, rtol=1e-10)
    uf = np.einsum("mlj,lijk->mijk", np.asarray(plan.amat), ran)
    np.testing.assert_allclose(uf, uf_ref, rtol=1e-10)


# ---- 4. 沿展向每一列零均值、单位方差；壁面那一行全 0 ----

def test_spanwise_centering_and_wall_row(tmp_path):
    inlet, _ = _synthetic_case(tmp_path, wall_zero=True)
    plan, stream = inlet.plan, inlet.stream
    rf = jax.random.normal(_initial_key(99),
                           (3, 5 + 2 * stream.half_x, plan.nj + 2 * plan.half, plan.nk))
    filter_jit = jax.jit(lambda r: digitalfilter._initial_filter(r, *_filter_args(inlet)))
    ran = np.asarray(filter_jit(rf)[0])                    # (3, ni, nj, nk) 乘 Cholesky 以前
    center = ran.mean(axis=-1)
    rms = np.sqrt(np.mean(ran ** 2, axis=-1))
    assert np.abs(center[:, :, 1:]).max() < 1e-13          # 每一列沿展向零均值
    assert np.abs(rms[:, :, 1:] - 1.0).max() < 1e-12       # 单位方差
    assert np.all(ran[:, :, 0, :] == 0.0)                  # 壁面那一行全 0


# ---- 5. 均方根退化 ----

def test_degenerate_rms_is_a_config_error(tmp_path):
    """Lz 远大于展向周期：核沿展向几乎是常数，减完均值一除就是 NaN/舍入量级，
    报配置错误，消息里有分量和 (i, j)。"""
    inlet, _ = _synthetic_case(tmp_path, wall_zero=True, lz=1e18)
    plan = inlet.plan
    cons, _ = _uniform_cons(5, plan.nj, plan.nk, inlet.cv)
    with pytest.raises(runtime_config.ConfigError,
                       match=r"degenerate at component [uvw] and \(i, j\) = \(\d+, \d+\)"):
        digitalfilter.initial_fluctuation(inlet, cons, seed=7, amplitude=1.0, case="degenerate")


def test_an_all_zero_random_field_is_flagged_degenerate(tmp_path):
    """全零的随机场：每列减均值以前、以后都是 0，两个均方根都是 0——64·eps 的比值那条
    拦不住（0 < 0 是假），rms <= 0 这一腿把参与扰动的列全部标成退化；壁面那一行照旧豁免。"""
    inlet, _ = _synthetic_case(tmp_path, wall_zero=True)
    plan, stream = inlet.plan, inlet.stream
    rf = jnp.zeros((3, 5 + 2 * stream.half_x, plan.nj + 2 * plan.half, plan.nk))
    filter_jit = jax.jit(lambda r: digitalfilter._initial_filter(r, *_filter_args(inlet)))
    ran, flags, _ = filter_jit(rf)
    flags = np.asarray(flags)
    assert np.all(flags[:, :, 1:])                         # 参与扰动的列全部标成退化
    assert not np.any(flags[:, :, 0])                      # 壁面那一行不标
    assert np.all(np.asarray(ran)[:, :, 0, :] == 0.0)


def test_a_dead_column_is_exempt_and_leaves_no_nan(tmp_path):
    """合法的秩亏行：一行 ww=0、uw=vw=0（amat 的第 3 列在这一行整列是 0，这个分量的
    随机场乘不出任何输出分量）。这一行的 Lz 取到使整行退化时，豁免的第 3 分量不标
    （同行活的两个分量照标——退化是核定的，同行各分量一起退化）；ran 在豁免列上置 0，
    乘出来的脉动有限、和没有那个退化分量时逐位一样。"""
    inlet, _ = _synthetic_case(tmp_path, dead_w_row=1, lz_huge_row=1, seed=7)
    plan, stream = inlet.plan, inlet.stream
    amat = np.asarray(plan.amat)
    # Cholesky 的列是下三角（上头两个是结构零），第 3 列是否整列是 0 看最后一个元 a22：
    assert np.all(amat[:, 2, 1] == 0.0)                    # 这一行的第 3 列整列是 0（ww=0）
    assert amat[2, 2, 2] != 0.0                            # 别的行这一列有贡献
    rf = jax.random.normal(_initial_key(42),
                           (3, 5 + 2 * stream.half_x, plan.nj + 2 * plan.half, plan.nk))
    filter_jit = jax.jit(lambda r: digitalfilter._initial_filter(r, *_filter_args(inlet)))
    ran, flags, _ = filter_jit(rf)
    ran, flags = np.asarray(ran), np.asarray(flags)
    assert not np.any(flags[2, :, 1])                      # 豁免的第 3 分量不标
    assert np.all(flags[:2, :, 1])                         # 同行活的两个分量照标
    assert not np.any(flags[:, :, [0, 2, 3]])              # 别的行正常
    assert np.all(ran[2, :, 1, :] == 0.0)                  # 豁免列的 ran 置 0
    uf = np.einsum("mlj,lijk->mijk", amat, ran)
    assert np.all(np.isfinite(uf))                         # NaN 没有漏进来
    live = np.einsum("ml,lik->mik", amat[:, :2, 1], ran[:2, :, 1, :])      # 只用活的两个分量
    np.testing.assert_array_equal(uf[:, :, 1, :], live)                    # 和没有退化分量时逐位一样


def test_a_nan_in_a_dead_column_is_zeroed_before_the_cholesky(tmp_path):
    """验证“死列置 0 能挡住 NaN”这道保护：给没有贡献的那个分量直接注入 NaN（随机场的第
    3 分量全部置 NaN，它经法向卷积传到每一行）——豁免的行上 ran 被置回 0，乘 Cholesky
    的结果逐位等于只用活的两个分量的结果；有贡献的行照标（均方根不是有限数），NaN 留在
    那里等主机报错，不该由置 0 掩盖。"""
    inlet, _ = _synthetic_case(tmp_path, dead_w_row=1, seed=7)
    plan, stream = inlet.plan, inlet.stream
    amat = np.asarray(plan.amat)
    rf = jax.random.normal(_initial_key(42),
                           (3, 5 + 2 * stream.half_x, plan.nj + 2 * plan.half, plan.nk))
    rf = rf.at[2].set(np.nan)
    filter_jit = jax.jit(lambda r: digitalfilter._initial_filter(r, *_filter_args(inlet)))
    ran, flags, kind = filter_jit(rf)
    ran, flags, kind = np.asarray(ran), np.asarray(flags), np.asarray(kind)
    assert not np.any(flags[2, :, 1])                      # 豁免的行不标
    assert np.all(flags[2, :, [0, 2, 3]])                  # 有贡献的行照标
    assert np.all(kind[2, :, [0, 2, 3]] == 1)              # 观察到的是“不是有限数”
    assert np.all(ran[2, :, 1, :] == 0.0)                  # NaN 被置回 0
    uf = np.einsum("mlj,lijk->mijk", amat, ran)
    live = np.einsum("ml,lik->mik", amat[:, :2, 1], ran[:2, :, 1, :])
    np.testing.assert_array_equal(uf[:, :, 1, :], live)    # 乘 Cholesky 没有把 NaN 带进来
    assert np.all(np.isfinite(uf[:, :, 1, :]))


# ---- 6. 统计 ----

def test_covariance_over_seeds(tmp_path):
    """跨 400 个种子把初场速度脉动的协方差累加起来，对着目标应力（离壁面远的行；容差照
    test_digitalfilter.py 的统计测试：相对 10%、最大对角元的 5%）；壁面那一行全 0。"""
    seeds, ni, nk = 400, 5, 32
    inlet, stress_rows = _synthetic_case(tmp_path, ni=ni, nj=8, nk=nk, wall_zero=True,
                                         lz=0.5, stress_scale=0.5, seed=2026)
    plan, stream = inlet.plan, inlet.stream
    shape = (3, ni + 2 * stream.half_x, plan.nj + 2 * plan.half, nk)
    filter_jit = jax.jit(lambda rf: digitalfilter._initial_filter(rf, *_filter_args(inlet)))
    amat = np.asarray(plan.amat)
    total = np.zeros((3, 3, plan.nj))
    for seed in range(seeds):
        rf = jax.random.normal(_initial_key(seed), shape)
        ran = np.asarray(filter_jit(rf)[0])
        uf = np.einsum("mlj,lijk->mijk", amat, ran)
        total += np.einsum("mijk,nijk->mnj", uf, uf)
    cov = total / (seeds * ni * nk)
    for j in range(2, plan.nj):                            # 离壁面远的行
        stress = stress_rows[j]
        maxdiag = float(np.max(np.diag(stress)))
        for m in range(3):
            for n in range(3):
                tol = max(0.10 * abs(stress[m, n]), 0.05 * maxdiag)
                assert abs(cov[m, n, j] - stress[m, n]) <= tol, (j, m, n)
    assert np.all(cov[:, :, 0] == 0.0)                     # 壁面那一行


def test_overlay_keeps_pressure_and_zero_chi_untouched(tmp_path):
    """压力 ρT 叠以前叠以后不变；χ=0 时密度逐位不变、温度原样（幅度太大也只在动量和能量上
    溢出）；χ=0.3 时温度是公式值；幅度 0.5 的脉动是幅度 1 的一半。"""
    inlet, _ = _synthetic_case(tmp_path, ni=5, nj=8, nk=32, wall_zero=True, lz=0.5, seed=2026)
    cv, gamma, ama = inlet.cv, inlet.gamma, inlet.ama
    cons, pr = _uniform_cons(5, 8, 32, cv)
    inner = np.s_[:, LAP:-LAP, LAP:-LAP, LAP:-LAP]
    # χ=0、幅度 1：密度逐位不变；温度原样（从守恒量恢复出来只差舍入）；压力不变
    new0 = np.asarray(digitalfilter.initial_fluctuation(inlet, cons, seed=11, amplitude=1.0))
    support.same_bits(new0[inner][0], cons[inner][0], "rho with chi=0")
    vel0, t0 = _primitives_of(cons[inner], cv)
    vel0_new, t0_new = _primitives_of(new0[inner], cv)
    np.testing.assert_allclose(t0_new, t0, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(new0[inner][0] * t0_new, cons[inner][0] * t0,
                               rtol=1e-13, atol=1e-14)
    # χ=0.3：温度是公式值（T̄ − χ(γ−1)Ma²·ū·u′），压力仍是 ρ̄T̄
    hot = dataclasses.replace(inlet, temperature=0.3)
    new3 = np.asarray(digitalfilter.initial_fluctuation(hot, cons, seed=11, amplitude=1.0))
    _, t3 = _primitives_of(new3[inner], cv)
    fluctuation = vel0_new[0] - pr[1]                      # a·u′（同一个种子，uf 相同）
    expected = t0 - 0.3 * (gamma - 1.0) * ama ** 2 * pr[1] * fluctuation
    np.testing.assert_allclose(t3, expected, rtol=1e-10)
    np.testing.assert_allclose(new3[inner][0] * t3, cons[inner][0] * t0,
                               rtol=1e-12, atol=1e-14)
    # 幅度 0.5：脉动是幅度 1 的一半（×0.5 精确，加减各带一次舍入）
    new_half = np.asarray(digitalfilter.initial_fluctuation(inlet, cons, seed=11, amplitude=0.5))
    vel_half, _ = _primitives_of(new_half[inner], cv)
    np.testing.assert_allclose(vel_half[0] - pr[1], 0.5 * fluctuation, rtol=1e-12, atol=1e-15)
    # 幅度 0.5、χ=0.3：温度公式里的脉动也带幅度（幅度不进 T 的话这里会差一半）
    new3h = np.asarray(digitalfilter.initial_fluctuation(hot, cons, seed=11, amplitude=0.5))
    _, t3h = _primitives_of(new3h[inner], cv)
    np.testing.assert_allclose(
        t3h, t0 - 0.3 * (gamma - 1.0) * ama ** 2 * pr[1] * 0.5 * fluctuation, rtol=1e-10)


# ---- 6b. FP32 的单元测试（不经过配置：精度跟 cons 的 dtype，直接传 float32 的守恒量） ----

@pytest.mark.parametrize("amplitude", [3.0e4, 1.0e5])
def test_fp32_huge_amplitude_is_caught_by_the_recovered_temperature(tmp_path, amplitude):
    """FP32 的反例（sol 的探针）：χ=0、合成均匀初场、幅度大到内能被 float32 的舍入吃掉
    （3e4 最低、1e5 更不必说；1e4 最低温度 0.72 是正常的，中间这一段才是漏网的）——
    守恒量全有限、生成时的检查拦不住，对实际交出去的场单独做的那遍检查（另起一个 jit，
    照 boundary.primitive 的口径恢复温度）报 ConfigError 说温度不正/不是有限数。"""
    inlet, _ = _synthetic_case(tmp_path, ni=5, nj=8, nk=32, wall_zero=True, lz=0.5, seed=2026)
    cons, _ = _uniform_cons(5, 8, 32, inlet.cv)
    with pytest.raises(runtime_config.ConfigError, match=r"T is not (positive|finite)"):
        digitalfilter.initial_fluctuation(inlet, cons.astype(np.float32), seed=7,
                                          amplitude=amplitude, case="fp32-probe")


def test_fp32_small_amplitude_returns_cleanly(tmp_path):
    """同一个几何、幅度 1：FP32 正常返回，场有限（该拦的是大面积的坏点，正常幅度不误伤）。"""
    inlet, _ = _synthetic_case(tmp_path, ni=5, nj=8, nk=32, wall_zero=True, lz=0.5, seed=2026)
    cons, _ = _uniform_cons(5, 8, 32, inlet.cv)
    new = digitalfilter.initial_fluctuation(inlet, cons.astype(np.float32), seed=7,
                                            amplitude=1.0, case="fp32-small")
    inner = np.asarray(new)[:, LAP:-LAP, LAP:-LAP, LAP:-LAP]
    assert np.all(np.isfinite(inner))


def test_fp32_narrow_kernel_returns_cleanly(tmp_path):
    """FP32、窄核（Lz 小）：initial_fluctuation 正常返回，不报退化；精度跟 cons 的
    dtype（float32），场有限。"""
    inlet, _ = _synthetic_case(tmp_path, wall_zero=True, lz=0.2)
    plan = inlet.plan
    cons, _ = _uniform_cons(5, plan.nj, plan.nk, inlet.cv)
    new = digitalfilter.initial_fluctuation(inlet, cons.astype(np.float32), seed=3,
                                            amplitude=1.0, case="fp32-narrow")
    assert new.dtype == jnp.float32
    inner = np.asarray(new)[:, LAP:-LAP, LAP:-LAP, LAP:-LAP]
    assert np.all(np.isfinite(inner))


# ---- 7. 配置的错 ----

def _wall_stress_target(tmp_path, stress=1.0e-4, heights=None):
    """壁面行的应力不是 0 的目标文件（缺省用参考网格的高度）：开着初场扰动要报错。"""
    heights = _inlet_heights() if heights is None else np.asarray(heights)
    lines = ["y uu uv uw vv vw ww Lx Ly Lz"]
    for h in heights:
        rows = [float(h), stress, 0.0, 0.0, stress, 0.0, stress, 0.1, 0.1, 0.1]
        lines.append(", ".join(repr(float(v)) for v in rows))
    path = tmp_path / "wall-stress-target.dat"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_configuration_errors(tmp_path):
    """纯配置的检查不打开网格：mesh.file、digitalfilter.target、inflow_profile 只查存在，
    各给一个手写的占位文件，不碰参考网格。"""
    lines = ["y uu uv uw vv vw ww Lx Ly Lz"] + [
        ", ".join(repr(float(v)) for v in [0.1 * j, 1e-4, 0.0, 0.0, 1e-4, 0.0, 1e-4, 0.1, 0.1, 0.1])
        for j in range(4)]
    target = tmp_path / "config-target.dat"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dummy_mesh = tmp_path / "dummy.cgns"
    dummy_mesh.touch()                                     # 只查存在，不打开
    profile = tmp_path / "config-profile.dat"
    profile.write_text("y rho u v T\n0.0 1.0 1.0 0.0 1.0\n", encoding="utf-8")
    df = {"target": str(target), "seed": 2026}

    def bad(changes, text):
        raw = {
            "case": {"name": "external_flow"},
            "mesh": {"format": "cgns", "file": str(dummy_mesh)},
            "boundary": {"wall_temperature": 1.0, "inflow_profile": str(profile)},
            "time": {"dt": DT, "end_time": 2 * DT},
            "output": {"dir": str(tmp_path / "out-err"), "kstep_show": 1, "kstep_save": 1},
        }
        for section, values in changes.items():
            raw.setdefault(section, {}).update(values)
        with pytest.raises(runtime_config.ConfigError, match=text):
            runtime_config.resolve_args({}, runtime_config.config_from_dict(raw),
                                        main.build_parser().parse_args([]))

    bad({"boundary": {"inflow": "digital_filter"}, "digitalfilter": {**df, "initial": -0.5}},
        r"digitalfilter\.initial cannot be less than 0")
    bad({"boundary": {"inflow": "digital_filter"}, "digitalfilter": {**df, "initial": float("nan")}},
        r"digitalfilter\.initial needs a finite number")
    bad({"boundary": {"inflow": "digital_filter"}, "digitalfilter": {**df, "initial": float("inf")}},
        r"digitalfilter\.initial needs a finite number")
    bad({"boundary": {"inflow": "digital_filter"}, "digitalfilter": {**df, "initial": 10 ** 400}},
        r"digitalfilter\.initial needs a finite number")
    # profile 模式给了这一组（含 initial）：不报错，按层流跑，这一组不生效（jisen 2026-12-06 定）
    raw = {
        "case": {"name": "external_flow"},
        "mesh": {"format": "cgns", "file": str(dummy_mesh)},
        "boundary": {"wall_temperature": 1.0, "inflow": "profile", "inflow_profile": str(profile)},
        "time": {"dt": DT, "end_time": 2 * DT},
        "output": {"dir": str(tmp_path / "out-profile"), "kstep_show": 1, "kstep_save": 1},
        "digitalfilter": {**df, "initial": 1.0},
    }
    runtime_config.resolve_args({}, runtime_config.config_from_dict(raw),
                                main.build_parser().parse_args([]))


@_NEEDS_MESH
def test_a_nonzero_wall_row_target_is_rejected(tmp_path):
    """开着初场扰动但壁面行的目标不是 0（参考网格，j− 是壁面）：装配时报配置错误。"""
    out = tmp_path / "out-wall"
    out.mkdir()
    with pytest.raises(runtime_config.ConfigError, match="zero stress in the wall row"):
        main.run(_args(out, 1, **_digital(_wall_stress_target(tmp_path), initial=1)))


# ---- 7b. j−、j+ 哪一面是壁面就查哪一行（合成的小网格，两面的报错各一条） ----

def _mesh_with_a_wall(side):
    """j− 或 j+ 是壁面的单块小网格（其余照参考网格那套：i− 入口、i+ 出流、对侧远场、
    k 周期），写过的不重写。交回 (网格路径, 入口每一行的高度)。"""
    ni, nj, nk = 16, 8, 8
    x = np.broadcast_to(np.linspace(0.0, 2.0, ni)[None, None, :], (nk, nj, ni))
    y = np.linspace(0.0, 1.0, nj)
    z = np.linspace(0.0, 1.0, nk)
    bcs = (("Ilo", "BCInflow", ((1, 1, 1), (1, nj, nk))),
           ("Ihi", "BCOutflow", ((ni, 1, 1), (ni, nj, nk))),
           ("Jlo", "BCWall" if side == "j-" else "BCFarfield", ((1, 1, 1), (ni, 1, nk))),
           ("Jhi", "BCWall" if side == "j+" else "BCFarfield", ((1, nj, 1), (ni, nj, nk))),
           ("Klo", "BCSymmetryPolar", ((1, 1, 1), (ni, nj, 1))),
           ("Khi", "BCSymmetryPolar", ((1, 1, nk), (ni, nj, nk))))
    from Grid.make_cgns_fixture import ZoneSpec, build_multizone
    path = support.MESH_DIR / f"digitalfilter-initial-wall-{side}.cgns"
    build_multizone(path, [ZoneSpec(
        name="blk-1", coords={"Axx": x, "Ayy": np.broadcast_to(y[None, :, None], x.shape),
                              "Azz": np.broadcast_to(z[:, None, None], x.shape)}, bcs=bcs)])
    return path, y


def test_each_wall_face_checks_its_own_row(tmp_path):
    """j− 是壁面查第 0 行、j+ 是壁面查第 nj−1 行：把壁面那一行的目标应力设成非 0，
    各报各的错，消息里说清是哪一面的哪一行。"""
    wall_stress = _wall_stress_target(tmp_path, heights=np.linspace(0.0, 1.0, 8))
    for side, row in (("j-", 0), ("j+", 7)):
        mesh, heights = _mesh_with_a_wall(side)
        profile = tmp_path / f"{side}-profile.dat"
        profile.write_text("y rho u v T\n" + "\n".join(
            f"{float(h):.6f} 1.0 1.0 0.0 1.0" for h in heights) + "\n", encoding="utf-8")
        changes = _digital(wall_stress, initial=1)
        changes["boundary"]["inflow_profile"] = str(profile)
        changes["mesh"] = {"file": str(mesh)}
        out = tmp_path / f"out-{side}"
        out.mkdir()
        with pytest.raises(runtime_config.ConfigError,
                           match=rf"row {row}, the {re.escape(side)} face is a wall"):
            main.run(_args(out, 1, **changes))


# ---- 8. 求解器 ----

@_NEEDS_MESH
def test_solver_restart_matches_the_uninterrupted_run(tmp_path):
    """initial=1 跑 3 步场有限；从第 2 步续算到第 4 步和一口气 4 步比：入口三个数组逐位
    相同、流场按现有的容差（续算不叠）。"""
    out3, out_full, out_split = tmp_path / "three", tmp_path / "full", tmp_path / "split"
    for out in (out3, out_full, out_split):
        out.mkdir()
    changes = _digital(_target(tmp_path), initial=1)
    main.run(_args(out3, 3, **changes))
    with np.load(_checkpoint(out3, PREFIX, 3)) as data:
        assert np.all(np.isfinite(np.asarray(data["b0"])))
    main.run(_args(out_full, 4, **changes))
    main.run(_args(out_split, 2, **changes))
    main.run(_args(out_split, 4, restart=_checkpoint(out_split, PREFIX, 2), **changes))
    with np.load(_checkpoint(out_full, PREFIX, 4)) as whole, \
            np.load(_checkpoint(out_split, PREFIX, 4)) as half:
        for key in ("_df_vf", "_df_history", "_df_key"):
            support.same_bits(half[key], whole[key], key)
        support.compare(np.asarray(whole["b0"]), np.asarray(half["b0"]), "restarted flow field")


@_NEEDS_MESH
def test_restart_ignores_the_amplitude(tmp_path):
    """同一张检查点分别用 initial=0 和 initial=1 续算：起点和结果逐位相同（续算不叠）。"""
    out_base, out0, out1 = tmp_path / "base", tmp_path / "zero", tmp_path / "one"
    for out in (out_base, out0, out1):
        out.mkdir()
    changes = _digital(_target(tmp_path), initial=1)
    main.run(_args(out_base, 2, **changes))
    checkpoint = _checkpoint(out_base, PREFIX, 2)
    starteds = [runner.start(_prepare(_args(out, 4, restart=checkpoint, **_digital(
        _target(tmp_path), initial=value)))) for value, out in ((0, out0), (1, out1))]
    [blk0] = starteds[0].blocks
    [blk1] = starteds[1].blocks
    support.same_bits(np.asarray(starteds[0].cons[blk0.name]),
                      np.asarray(starteds[1].cons[blk1.name]), "restart start")
    for started, out in zip(starteds, (out0, out1)):
        for _ in advance.run(started):
            pass
    with np.load(_checkpoint(out0, PREFIX, 4)) as a, np.load(_checkpoint(out1, PREFIX, 4)) as b:
        support.same_bits(a["b0"], b["b0"], "restart field")
        for key in ("_df_vf", "_df_history", "_df_key"):
            support.same_bits(a[key], b[key], key)


@_NEEDS_MESH
def test_wall_run_records_pressure_and_node_rho_u_changes(tmp_path):
    """带壁面的短跑：把第一个内点列附近压力（ρT）和第一个内点列上节点 ρu 之和的变化
    记下来（对照 initial=0 的同一份运行），断言有限，不设硬阈值。节点 ρu 之和是
    无权的节点求和，不是按面积积分的质量流率。"""
    out_on, out_off = tmp_path / "on", tmp_path / "off"
    for out in (out_on, out_off):
        out.mkdir()
    main.run(_args(out_on, 5, **_digital(_target(tmp_path), initial=1)))
    main.run(_args(out_off, 5, **_digital(_target(tmp_path), initial=0)))
    f_on = np.asarray(io.load_checkpoint(str(_checkpoint(out_on, PREFIX, 5)))[2][0])
    f_off = np.asarray(io.load_checkpoint(str(_checkpoint(out_off, PREFIX, 5)))[2][0])
    # 第一个内点列（内区 i=0）上，ρT 的最大变化和节点 ρu 之和的变化
    delta_p = np.abs(f_on[0][:, 5:36, 0] * f_on[4][:, 5:36, 0]
                     - f_off[0][:, 5:36, 0] * f_off[4][:, 5:36, 0])
    rho_u_on = float(np.sum(f_on[0][:, :, 0] * f_on[1][:, :, 0]))
    rho_u_off = float(np.sum(f_off[0][:, :, 0] * f_off[1][:, :, 0]))
    print(f"initial-fluctuation short run: max |Δ(rho*T)| at the first interior column = "
          f"{float(delta_p.max()):.6e}, node rho*u sum {rho_u_on:.6f} vs {rho_u_off:.6f} "
          f"(change {rho_u_on - rho_u_off:+.6e})")
    assert np.all(np.isfinite(delta_p))
    assert np.isfinite(rho_u_on - rho_u_off)


# ---- 9. FP32 ----

@_NEEDS_MESH
def test_fp32_run(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    main.run(_solver_args(out, 2, precision="fp32", **_digital(_target(tmp_path), initial=1)))
    with np.load(_checkpoint(out, PREFIX, 2)) as data:
        field = np.asarray(data["b0"])
        assert field.dtype == np.float32
        assert np.all(np.isfinite(field))


# ---- 10. 启动信息 ----

@_NEEDS_MESH
def test_startup_message_names_the_amplitude(tmp_path, capsys):
    args = _args(tmp_path / "out", 1, **_digital(_target(tmp_path), initial=1))
    runner.start(_prepare(args))
    assert "initial=1.0" in capsys.readouterr().out
