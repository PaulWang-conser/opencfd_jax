"""对拍链自检（1–3 号口径问题的回归测试）。

思路：把 JAX 自己算出的守恒量/RHS 写成**原版 main_dump 的文本格式**（内区、
物理 1-based 索引、%.17e、守恒量标签 rho/rhou/rhov/rhow/rhoE、每 RK 子步一个
du 文件），再走 compare.py 的 dat2npz → jax-run → diff 全链。两侧是同一份
初值与同一套 rhs，所以 diff 必须逐点一致（舍入级 ≤1e-12）。

覆盖点：
- dat2npz 的文本解析与 (nz,ny,nx) 内区布局；
- 守恒量标签映射（旧版把原始变量 rho/u/v/w/T 当守恒量，本测试会直接失败）；
- jax-run 的 RK 子步对齐（旧版每个 krk 都调完整 rk3_step，du_krk2/3 与
  cons 步号都会错位，本测对不上）；
- diff 的形状/步号匹配。

不做的事：不验证原码 CUDA 侧的实现——那需要 GPU 主机出的 baseline。
"""

import glob
import os
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opencfd_jax.src import config  # noqa: E402
config.enable_x64()

import jax  # noqa: E402  （必须在 enable_x64 之后导入）
import jax.numpy as jnp  # noqa: E402

from opencfd_jax.src import boundary
from opencfd_jax.src.utils import compare  # noqa: E402
from opencfd_jax.src.cases import apply_forcing, build_case  # noqa: E402
from opencfd_jax.src.mesh_data import from_case  # noqa: E402
from opencfd_jax.src.solver import inviscid_rhs, rk3_step_stages  # noqa: E402
from opencfd_jax.src.viscous import viscous_rhs  # noqa: E402


def _write_me1(path, arr):
    """arr: (nz,ny,nx) 内区 → 原版 write_block_me1 风格文本（%.17e）。"""
    nz, ny, nx = arr.shape
    with open(path, "w") as fh:
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    fh.write(f"i={i + 1:3d},j={j + 1:3d},k={k + 1:2d}\t"
                             f"{arr[k, j, i]:23.17e}\n")


def _write_me2(path, arr):
    """arr: (5,nz,ny,nx) 内区 → 原版 write_block_me2 风格文本（n=1..5）。"""
    nv, nz, ny, nx = arr.shape
    with open(path, "w") as fh:
        for n in range(nv):
            for k in range(nz):
                for j in range(ny):
                    for i in range(nx):
                        fh.write(f"i={i + 1:3d},j={j + 1:3d},k={k + 1:2d},"
                                 f"n={n + 1:1d}\t{arr[n, k, j, i]:23.17e}\n")


def _make_case(N=16, dt=1e-3, steps=2):
    args = types.SimpleNamespace(case="sod", ni=N, nj=4, Re=1000.0, Ama=1.0,
                                 p_grad=0.1, scheme="UP7", viscous=True)
    case = build_case(args)
    # 与 compare.cmd_jax_run 同构：先构描述与执行配置，rhs 内先 prepare 再算
    # （2026-11-19 边界执行链后，直拼 rhs 与对拍入口的鬼层口径不一致，
    # 会让本自检假 FAIL——Astra 2026-11-23 复审定位）
    desc = from_case(case)
    execution = boundary.build_execution(case, desc)
    grid = desc.grid
    dxs = desc.dxs

    def rhs(q):
        q = execution.prepare(q)
        du = inviscid_rhs(q, grid, gamma=case["gamma"], bcs=execution.bcs,
                          axes=desc.axes, dx=dxs, scheme=args.scheme,
                          metrics=desc.metrics, farfield=execution.farfield,
                          faces=execution.faces, fill_state_halos=False)
        du = du + viscous_rhs(q, grid, case["params"], execution.bcs,
                              axes=desc.axes, dx=dxs, metrics=desc.metrics,
                              farfield=execution.farfield,
                              faces=execution.faces, fill_state_halos=False)
        return du + apply_forcing(case, q)

    return case, args, jax.jit(rhs), dt, steps


def _write_reference_dump(case, rhs, dt, steps, dump_dir):
    """按原版口径写 dump：内区守恒量 + 每 RK 子步 du。"""
    grid = case["grid"]
    os.makedirs(dump_dir, exist_ok=True)
    inner = grid.inner()[1:]          # 去掉变量轴 → (nz,ny,nx)

    # 与 cmd_jax_run 同一起点定义：dump 只存内区，对拍侧读回后鬼层为 0；
    # build_case 的 cons0 带预填鬼层且 prepare 不重写 outflow 侧，起点
    # 不同会让本自检假 FAIL（Astra 2026-11-23 复审定位，max|du diff|=10.15）。
    q = grid.alloc().at[grid.inner()].set(case["cons0"][grid.inner()])
    for v, tag in enumerate(compare.CONS_TAGS):
        _write_me1(os.path.join(dump_dir, f"cons_{tag}_step000000.dat"),
                   np.asarray(q[grid.inner()][v]))

    for step in range(1, steps + 1):
        q, dus = rk3_step_stages(q, dt, rhs)
        for krk, du in enumerate(dus, start=1):
            _write_me2(os.path.join(dump_dir, f"du_krk{krk}_step{step:06d}.dat"),
                       np.asarray(du[(slice(None),) + inner]))
        for v, tag in enumerate(compare.CONS_TAGS):
            _write_me1(os.path.join(dump_dir, f"cons_{tag}_step{step:06d}.dat"),
                       np.asarray(q[grid.inner()][v]))
    return q


def test_compare_chain_self_consistent(tmp_path):
    """同一初值 + 同一 rhs：dat2npz → jax-run → diff 必须 PASS。"""
    dump_dir = str(tmp_path / "dump")
    ref_dir = str(tmp_path / "dump-npz")
    jax_dir = str(tmp_path / "dump-jax")

    case, args, rhs, dt, steps = _make_case()
    _write_reference_dump(case, rhs, dt, steps, dump_dir)

    compare.cmd_dat2npz(types.SimpleNamespace(dump_dir=dump_dir, out=ref_dir))
    compare.cmd_jax_run(types.SimpleNamespace(
        case=args.case, ni=args.ni, nj=args.nj, Re=args.Re, Ama=args.Ama,
        p_grad=args.p_grad, scheme=args.scheme, viscous=args.viscous,
        steps=steps, dt=dt, ref_dir=ref_dir, out=jax_dir))
    rc = compare.cmd_diff(types.SimpleNamespace(ref_dir=ref_dir, jax_dir=jax_dir))

    # 文件数量对得上（防止"dump 空目录"这类静默失败）
    assert len(glob.glob(os.path.join(ref_dir, "cons_*.npz"))) == 5 * (steps + 1)
    assert len(glob.glob(os.path.join(ref_dir, "du_*.npz"))) == 3 * steps
    assert len(glob.glob(os.path.join(jax_dir, "jax_cons_*.npz"))) == steps
    assert len(glob.glob(os.path.join(jax_dir, "jax_du_*.npz"))) == 3 * steps
    assert rc == 0, "对拍链自检未通过（守恒量口径/RK 子步/形状对不上）"


def test_dat2npz_rejects_empty_dump_dir(tmp_path):
    """空 dump 目录必须报错，而不是静默产出空 npz（旧版 baseline_run.sh 的实际后果）。"""
    empty = str(tmp_path / "empty")
    os.makedirs(empty)
    try:
        compare.cmd_dat2npz(types.SimpleNamespace(
            dump_dir=empty, out=str(tmp_path / "out")))
    except SystemExit as e:
        assert "no dump found" in str(e)
    else:
        raise AssertionError("空 dump 目录应当报错")


def _make_pair(tmp_path, ref_field, jax_field, name="du_krk1_step000001"):
    ref_dir = tmp_path / "ref"
    jax_dir = tmp_path / "jax"
    ref_dir.mkdir(exist_ok=True)
    jax_dir.mkdir(exist_ok=True)
    np.savez(ref_dir / f"{name}.npz", field=ref_field)
    np.savez(jax_dir / f"jax_{name}.npz", field=jax_field)
    return types.SimpleNamespace(ref_dir=str(ref_dir), jax_dir=str(jax_dir))


def test_cmd_diff_nan_field_is_fail_not_pass(tmp_path, capsys):
    """全场 NaN 曾误报 PASS（NaN 与 worst 比较恒 False）——必须 FAIL。"""
    field = np.full((2, 3, 4), 1.0)
    bad = np.full((2, 3, 4), np.nan)
    args = _make_pair(tmp_path, field, bad)
    rc = compare.cmd_diff(args)
    out = capsys.readouterr().out
    assert rc == 1
    assert "NONFINITE" in out
    assert "PASS" not in out.replace("PASS）", "")


def test_cmd_diff_missing_reference_field_is_fail(tmp_path, capsys):
    """缺参考场必须计入失败，不能静默跳过后照常 PASS。"""
    field = np.zeros((2, 3, 4))
    args = _make_pair(tmp_path, field, field)
    # 删掉参考侧，只留 jax 侧 → 全部缺失
    for p in (tmp_path / "ref").glob("*.npz"):
        p.unlink()
    rc = compare.cmd_diff(args)
    out = capsys.readouterr().out
    assert rc == 1
    assert "no comparable fields" in out


def test_cmd_diff_jax_missing_output_is_fail(tmp_path, capsys):
    """参考有三个 RK 阶段、JAX 漏一个：必须 FAIL 而不是其余一致就过。"""
    field = np.zeros((2, 3, 4))
    ref_dir = tmp_path / "ref"
    jax_dir = tmp_path / "jax"
    ref_dir.mkdir(); jax_dir.mkdir()
    for krk in (1, 2, 3):
        np.savez(ref_dir / f"du_krk{krk}_step000001.npz", field=field)
    for krk in (1, 2):  # 漏 krk3
        np.savez(jax_dir / f"jax_du_krk{krk}_step000001.npz", field=field)
    rc = compare.cmd_diff(types.SimpleNamespace(
        ref_dir=str(ref_dir), jax_dir=str(jax_dir)))
    out = capsys.readouterr().out
    assert rc == 1
    assert "missing on the JAX side" in out and "FAIL" in out


def test_cmd_diff_verdict_matches_exit_code(tmp_path, capsys):
    """一好一缺：判定文字必须是 FAIL（与退出码 1 同源，不许打印 PASS）。"""
    field = np.zeros((2, 3, 4))
    ref_dir = tmp_path / "ref"
    jax_dir = tmp_path / "jax"
    ref_dir.mkdir(); jax_dir.mkdir()
    np.savez(ref_dir / "du_krk1_step000001.npz", field=field)
    np.savez(jax_dir / "jax_du_krk1_step000001.npz", field=field)  # 完整一致
    # krk2：JAX 有输出、参考缺失——数值相同的场也必须因缺场判 FAIL
    #（曾用数值不同的场，去掉缺场判定本测试也能过——Astra 复审假通过）
    np.savez(jax_dir / "jax_du_krk2_step000001.npz", field=field)
    rc = compare.cmd_diff(types.SimpleNamespace(
        ref_dir=str(ref_dir), jax_dir=str(jax_dir)))
    out = capsys.readouterr().out
    assert rc == 1
    assert "verdict: FAIL" in out


def test_cmd_diff_shape_mismatch_is_fail(tmp_path, capsys):
    field = np.zeros((2, 3, 4))
    args = _make_pair(tmp_path, field, np.zeros((2, 3, 5)))
    rc = compare.cmd_diff(args)
    out = capsys.readouterr().out
    assert rc == 1
    assert "SHAPE MISMATCH" in out and "FAIL" in out


def test_cmd_diff_digit_alias_reference_is_fail(tmp_path, capsys):
    """终审 P1：step1 与 step000001 数字别名不得折叠为同一身份后漏比。"""
    field = np.zeros((2, 3, 4))
    ref_dir = tmp_path / "ref"
    jax_dir = tmp_path / "jax"
    ref_dir.mkdir(); jax_dir.mkdir()
    np.savez(ref_dir / "du_krk1_step000001.npz", field=field)
    np.savez(ref_dir / "du_krk1_step1.npz", field=field * 999)  # 别名
    np.savez(jax_dir / "jax_du_krk1_step000001.npz", field=field)
    rc = compare.cmd_diff(types.SimpleNamespace(
        ref_dir=str(ref_dir), jax_dir=str(jax_dir)))
    out = capsys.readouterr().out
    assert rc == 1
    assert "malformed/unparseable" in out or "missing" in out
    assert "PASS" not in out.split("verdict:")[-1]
