"""examples/ETDNS 的流程：平均模块、层流剖面的读取、初始场、推进脚本（jisen 2026-11-30 定）。

锁五件事：
  1. ``stats.Mean`` 和 ``stats.Moments`` 对合成的流场给出闭式解：u = U + a·cos(kx)，ρ = 1 + b·cos(kx)
     （和 u 同相），v = V + d·cos(kx)，T = T0 + e·sin(kx)。ρ 恒为 1 时 ⟨ρu″u″⟩ = a²/2、⟨ρu″v″⟩ = ad/2、
     ⟨ρu″T″⟩ = 0；ρ 有脉动时，结果和测试里直接按定义算的逐点相同。
  2. ``stats.integrals`` 对一个线性速度剖面：δ₀=δ₉₉₅=0.995δ，δ₁、δ₂ 是积到 δ₀ 的闭式解，
     τw=μ̄w/(Re·δ)，van Driest 变换对常密度不改变速度。
  3. ``clbl.mesh_ys`` 读 CGNS 网格沿 j 的坐标。
  4. ``make_initial_field``：壁面无滑移、密度和温度不动、流向扰动的平面均方根就是要求的幅值、
     (i, k) 平面上无散；写出的检查点程序能从它起算。
  5. ``run_etdns``：按 T_COLL、N_MEAN、N_RMS、EVERY 分两段收样本，两段完成就停，csv 和 stats.npz
     的内容对得上；流场出了问题就停下，退出码 1，好场和坏场都存下来。
  6. ``forcing``（强迫项 Z0）：层流解的 x 向通量导数 S = −∂F̄/∂x 和 y 向通量的导数 ∂Ḡ/∂y 相抵
     （连续、x 动量、能量三个方程），这是符号和约定的检验；自由来流里 S 为零，没有尖峰；
     二阶后向差分对二次式精确；v 由连续方程积分出来是单调的、顶部接近 δ*/(2x)。
"""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import oj  # noqa: E402
import step6_support as support  # noqa: E402


def _module(name):
    """把 examples/ETDNS 下的脚本当模块载入。"""
    spec = importlib.util.spec_from_file_location(f"etdns_{name}", REPO / "examples" / "ETDNS" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stats = _module("stats")
from opencfd_jax.src.utils import clbl  # noqa: E402
make_initial_field = _module("make_initial_field")
run_etdns = _module("run_etdns")
forcing = _module("forcing")


# ---- 1. 平均 ----

def _synthetic(y, nk, ni, amp):
    """合成的流场 (5, nk, nj, ni) 和它的参数。``amp`` 是 u 的扰动幅值 a(y)。"""
    x = np.arange(ni) * 2 * np.pi / ni
    cos, sin = np.cos(x)[None, None, :], np.sin(x)[None, None, :]
    ones = np.ones((nk, 1, 1))
    b, d, e = 0.1 + 0.02 * y, 0.1 + 0.01 * y, 0.3 * y                # ρ、v、T 的扰动幅值
    big, bigy = 0.5 + 0.1 * y, 0.05 * y
    rho = 1.0 + b[:, None] * cos * ones
    u = big[:, None] + amp[:, None] * cos * ones
    v = bigy[:, None] + d[:, None] * cos * ones
    w = e[:, None] * sin * ones
    temp = 2.5 + (0.1 * e[:, None] * sin) * ones
    return np.stack([rho, u, v, w, temp]), dict(b=b, d=d, e=e, U=big, V=bigy, T0=2.5)


def test_the_mean_and_the_moments_match_closed_forms():
    nj, nk, ni = 5, 4, 32
    y = np.linspace(0.0, 2.0, nj)
    a0 = 0.2 - 0.02 * y

    mean = stats.Mean(y)
    for factor in (1.0, 0.5):                               # 两个样本，扰动幅值不同
        field, _ = _synthetic(y, nk, ni, a0 * factor)
        field[0] = 1.0                                      # ρ 恒为 1
        mean.sample(field, t=factor)
    got = mean.result()
    assert got["samples"] == 2 and got["t_first"] == 1.0 and got["t_last"] == 0.5
    np.testing.assert_allclose(got["rho_bar"], 1.0, rtol=0, atol=1e-15)
    np.testing.assert_allclose(got["u_bar"], 0.5 + 0.1 * y, rtol=0, atol=1e-15)
    np.testing.assert_allclose(got["u_tilde"], got["u_bar"], rtol=0, atol=1e-15)   # ρ 不变时两种平均相同

    field, par = _synthetic(y, nk, ni, a0)
    field[0] = 1.0
    moments = stats.Moments(got)
    moments.sample(field, t=2.0)
    out = stats.combine(got, moments.result())
    assert out["samples"] == 2 and out["samples_moments"] == 1
    np.testing.assert_allclose(out["rho_uu"], 0.5 * a0 ** 2, rtol=1e-14, atol=0)
    np.testing.assert_allclose(out["rho_uv"], 0.5 * a0 * par["d"], rtol=1e-14, atol=0)
    np.testing.assert_allclose(out["rho_uT"], 0.0, rtol=0, atol=1e-16)       # u 和 T 的相位差 90°
    np.testing.assert_allclose(out["rho_TT"], 0.5 * (0.1 * par["e"]) ** 2, rtol=1e-14, atol=0)
    np.testing.assert_allclose(out["rho_var"], 0.0, rtol=0, atol=1e-30)

    # ρ 有脉动：第二段的量等于"逐点减去第一段的法夫平均"以后直接按定义算出来的
    mean = stats.Mean(y)
    for factor in (1.0, 0.5):
        mean.sample(_synthetic(y, nk, ni, a0 * factor)[0])
    first = mean.result()
    field, par = _synthetic(y, nk, ni, a0)
    moments = stats.Moments(first)
    moments.sample(field)
    out = moments.result()
    rho, u, v, w, temp = field
    plane = lambda a: a.mean(axis=(0, 2))                    # noqa: E731
    up = u - first["u_tilde"][None, :, None]
    vp = v - first["v_tilde"][None, :, None]
    np.testing.assert_allclose(out["rho_uu"], plane(rho * up * up), rtol=1e-14, atol=0)
    np.testing.assert_allclose(out["rho_uv"], plane(rho * up * vp), rtol=1e-14, atol=0)
    np.testing.assert_allclose(out["rho_vT"], plane(rho * vp * (temp - first["T_tilde"][None, :, None])),
                               rtol=1e-14, atol=0)
    np.testing.assert_allclose(out["rho_var"], plane((rho - 1.0) ** 2), rtol=1e-14, atol=0)


def test_integrals_of_a_linear_profile_match_the_closed_forms():
    """ρ̄=1、T̄=1、ū=y/δ（y<δ）以后是 1：δ₀=δ₉₉₅=0.995δ；δ₁=δ(δ₀/δ − δ₀²/(2δ²))，
    δ₂=δ(δ₀²/(2δ²) − δ₀³/(3δ³))，都积到 δ₀；τw=μ̄w/(Re·δ)（μ̄w=1），Cf=2τw。"""
    delta, re, suth = 0.8, 1.0e4, 0.4
    y = np.linspace(0.0, 2 * delta, 41)
    u = np.minimum(y / delta, 1.0)
    profile = np.stack([np.ones_like(y), u, 0 * y, 0 * y, np.ones_like(y)])
    mean = stats.Mean(y)
    mean.sample(np.broadcast_to(profile[:, None, :, None], (5, 3, y.size, 5)))
    got = stats.integrals(mean.result(), re, suth)
    edge = 0.995
    assert got["delta0"] == pytest.approx(edge * delta, rel=1e-12) and got["delta0_reached_edge"]
    assert got["delta995"] == pytest.approx(edge * delta, rel=1e-12)
    # 积分用的是梯形公式：δ₁ 的被积函数是线性的，精确；δ₂ 的被积函数是二次的，在这条 41 个点的
    # 粗网格上有 (Δy)² 量级的误差（这里约 0.25%），所以 δ₂、H₁₂、Reθ 只比到 5‰
    assert got["delta1"] == pytest.approx(delta * (edge - edge ** 2 / 2), rel=1e-12)
    assert got["delta2"] == pytest.approx(delta * (edge ** 2 / 2 - edge ** 3 / 3), rel=5e-3)
    assert got["h12"] == pytest.approx(got["delta1"] / got["delta2"], rel=1e-12)
    assert got["re_theta"] == pytest.approx(re * got["delta2"], rel=1e-12)
    assert got["tau_w"] == pytest.approx(1.0 / (re * delta), rel=1e-12)
    assert got["cf"] == pytest.approx(2.0 / (re * delta), rel=1e-12)
    assert got["u_tau"] == pytest.approx(np.sqrt(got["tau_w"]), rel=1e-14)
    np.testing.assert_allclose(got["u_vd"], u, rtol=0, atol=1e-15)
    np.testing.assert_allclose(got["y_plus"], y * got["u_tau"] * re, rtol=1e-15)


def test_wall_slope_on_a_stretched_grid():
    """间距不均匀的三点，ū(0)=0：线性时给出精确的斜率，二次项不贡献。"""
    y = np.array([0.0, 0.01, 0.035, 0.1])
    assert stats.wall_slope(y, 2.0 * y) == pytest.approx(2.0, rel=1e-15)
    assert stats.wall_slope(y, y + 3.0 * y ** 2) == pytest.approx(1.0, rel=1e-15)


# ---- 2、3、4、5. 小盒子上走流程 ----

def _small_box(tmp_path):
    """16×12×8 的盒子：i±、k± 周期，j− 壁面，j+ 远场；壁法向 12 个点，第一层 0.01，增长率 1.2。"""
    from Grid.make_cgns_fixture import ZoneSpec, build_multizone
    ni, nj, nk = 16, 12, 8
    y = 0.01 * (1.2 ** np.arange(nj) - 1) / 0.2
    k, j, i = np.meshgrid(np.arange(nk), np.arange(nj), np.arange(ni), indexing="ij")
    coords = {"Axx": 0.1 * i, "Ayy": y[j] * np.ones_like(i, dtype=float), "Azz": 0.05 * k}
    mesh = tmp_path / "box.cgns"
    build_multizone(mesh, [ZoneSpec(name="Zone 1", coords=coords, bcs=support.outer_bcs(
        ni, nj, nk, low=("Ilo", "BCSymmetryPolar"), high=("Ihi", "BCSymmetryPolar"),
        bottom="BCWall", top="BCFarfield"))])
    config = {"case": {"name": "external_flow"}, "mesh": {"format": "cgns", "file": "box.cgns"},
              "boundary": {"wall_temperature": 2.5},
              "physics": {"Re": 1000.0, "Ama": 3.0, "ref_t": 288.15, "pr": 0.7},
              "numerics": {"scheme": "WENO7", "viscous": True, "vis_order": "CD8"},
              "time": {"dt": 1e-4, "end_time": 12e-4, "restart": "initial.npz"},
              "output": {"dir": "out", "kstep_show": 12, "kstep_save": 12}}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return mesh, path, y


def _profile_rows(y):
    """一个层流状的剖面：u 从 0 升到来流 1，T 从壁温 2.5 降到 1，ρ ∝ 1/T（p 为常数）。
    δ99≈0.23，在小盒子 0.32 的高度以内。"""
    u = 1.0 - np.exp(-y / 0.05)
    temp = 1.0 + 1.5 * np.exp(-y / 0.03)
    return np.stack([y, 1.0 / temp, u, 0.0 * y, temp], axis=1)


def _write_profile(path, rows):
    path.write_text("variables=y,d,u,v,T\n" + "\n".join(
        " ".join(f"{v:.10g}" for v in row) for row in rows) + "\n", encoding="utf-8")


def test_mesh_ys_reads_the_mesh(tmp_path):
    mesh, _, y = _small_box(tmp_path)
    np.testing.assert_array_equal(clbl.mesh_ys(str(mesh), None), y)


def test_the_initial_field_matches_the_mesh_and_the_amplitude(tmp_path):
    mesh, config, y = _small_box(tmp_path)
    rows = _profile_rows(y)
    profile, out = tmp_path / "profile.dat", tmp_path / "initial.npz"
    _write_profile(profile, rows)
    assert make_initial_field.main(["--config", str(config), "--profile", str(profile),
                                    "--out", str(out), "--amplitude", "0.1", "--seed", "3"]) == 0
    with np.load(out, allow_pickle=False) as data:
        field, meta = data["b0"], json.loads(data["_meta"].tobytes().decode("utf-8"))
    assert field.shape == (5, 8, y.size, 16) and meta["step"] == 0 and meta["t"] == 0.0
    du = field[1] - rows[:, 2][None, :, None]                 # (nk, nj, ni) 的流向扰动
    peak = int(np.argmin(np.abs(y - 0.5 * y[np.argmax(rows[:, 2] > 0.99)])))
    assert np.sqrt((du ** 2).mean(axis=(0, 2)))[peak] == pytest.approx(0.1, rel=1e-6)
    assert np.abs(field[1:4, :, 0, :]).max() == 0.0            # 壁面无滑移
    np.testing.assert_allclose(field[0, 0, :, 0], rows[:, 1], rtol=1e-9, atol=0)   # ρ、T 不加扰动
    np.testing.assert_allclose(field[4, 0, :, 0], rows[:, 4], rtol=1e-9, atol=0)   # （剖面文件是 10 位有效数字）
    # (i, k) 平面上无散：∂u/∂x + ∂w/∂z 的谱导数在每一层 y 上为 0
    su = np.fft.fft(np.fft.rfft(du, axis=2), axis=0)         # 先沿 i 实数变换，再沿 k 复数变换
    sw = np.fft.fft(np.fft.rfft(field[3], axis=2), axis=0)
    ki = 2 * np.pi * np.fft.rfftfreq(16) / 0.1                  # fftfreq 已经除了点数，这里只除间距
    kk = 2 * np.pi * np.fft.fftfreq(8) / 0.05
    divergence = 1j * ki[None, None, :] * su + 1j * kk[:, None, None] * sw
    assert np.abs(divergence).max() < 1e-10 * np.abs(su).max()
    # 程序能从这张检查点起算
    final = oj.run(oj.load(str(config)))
    assert final.shape == (5, 8, y.size, 16) and np.isfinite(final).all()
    assert np.abs(final[1:4, :, 0, :]).max() == 0.0


def _settings(monkeypatch, tmp_path, **changes):
    """把运行脚本里的统计设置改成小盒子上几步就能走完的数。"""
    for name, value in {"T_COLL": 0.0, "N_MEAN": 4, "N_RMS": 4, "EVERY": 2, "LOG_EVERY": 1,
                        "LOG": tmp_path / "run.csv", "STATS": tmp_path / "stats.npz",
                        "DIVERGED": tmp_path / "diverged.npz", **changes}.items():
        monkeypatch.setattr(run_etdns, name, value)


def _prepared(tmp_path):
    mesh, config, y = _small_box(tmp_path)
    profile = tmp_path / "profile.dat"
    _write_profile(profile, _profile_rows(y))
    assert make_initial_field.main(["--config", str(config), "--profile", str(profile),
                                    "--out", str(tmp_path / "initial.npz"), "--seed", "3"]) == 0
    return config, y


def test_run_etdns_collects_two_phases_and_stops_when_they_are_done(tmp_path, monkeypatch):
    config, y = _prepared(tmp_path)
    _settings(monkeypatch, tmp_path)
    assert run_etdns.main(["--config", str(config)]) == 0                        # 两段走完在第 9 步停下，没到 end_time（12 步）
    with (tmp_path / "run.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["step"], r["phase"], r["samples"]) for r in rows] == [
        ("1", "mean", "1"), ("3", "mean", "2"), ("5", "mean done", "2"), ("9", "final", "2")]
    assert all(row["cf"] and float(row["h12"]) > 1.0 for row in rows)
    got = stats.load(tmp_path / "stats.npz")
    assert int(got["samples"]) == 2 and int(got["samples_moments"]) == 2
    assert {"rho_uu", "rho_uv", "rho_vv", "rho_TT", "rho_vT", "rho_var", "u_tilde", "cf", "delta0"} <= set(got)
    assert np.asarray(got["y"]).shape == (y.size,)
    assert np.all(got["rho_uu"] >= 0.0) and np.all(got["rho_TT"] >= 0.0)


def test_run_etdns_stops_on_a_bad_field(tmp_path, monkeypatch):
    config, _ = _prepared(tmp_path)
    _settings(monkeypatch, tmp_path)
    real = oj.steps

    def broken(case, **kwargs):
        for step, t, field in real(case, **kwargs):
            if step == 6:
                field = np.array(field)
                field[0, 0, 0, 0] = np.nan
            yield step, t, field
    monkeypatch.setattr(oj, "steps", broken)
    assert run_etdns.main(["--config", str(config)]) == 1
    with np.load(tmp_path / "diverged.npz", allow_pickle=False) as data:
        assert int(data["bad_step"]) == 6 and int(data["good_step"]) == 5
        assert np.isnan(data["bad_field"][0, 0, 0, 0]) and np.isfinite(data["good_field"]).all()
    got = stats.load(tmp_path / "stats.npz")              # 已经有的统计照样保存：
    assert int(got["samples"]) == 2 and int(got["samples_moments"]) == 1   # 平均 2 个样本，脉动 1 个（第 5 步）


# ---- 6. 强迫项 ----

def test_the_laminar_forcing_balances_the_boundary_layer(tmp_path):
    """S = −∂F̄/∂x 应当等于 ∂Ḡ/∂y（层流边界层的定常关系）。这是符号、黏性项和导热项约定的检验：
    错一处，动量或能量那一行的偏差就是 O(1)。"""
    mesh, _, _ = _small_box(tmp_path)
    args = forcing.build_parser().parse_args(["--mesh", str(mesh), "--nx", "4001"])
    profile, facts = forcing.build(args)
    assert profile.shape == (5, 12)
    for name, ratio in zip(("mass", "x-momentum", "energy"), facts["mismatch"] / facts["scale"]):
        assert ratio < 1e-3, (name, ratio)
    source, y = facts["source"], facts["y"]
    assert np.abs(source[2]).max() == pytest.approx(4.06e-6, rel=0.05)     # y 动量：没有尖峰
    assert np.abs(source[3]).max() == 0.0
    far = y > 3.0
    assert np.abs(source[[0, 1, 3, 4]][:, far]).max() < 1e-8              # 自由来流里其余分量是零；
    assert source[2][far].mean() == pytest.approx(1.57e-6, rel=0.05)      # y 动量是 −dv∞/dx（v∞≈δ*/(2x) 随 x 减小），
    assert np.ptp(source[2][far]) < 1e-5 * source[2][far].mean()          # 整个自由来流里均匀（相对起伏 < 1e-5）
    assert source[1][800] > 0 and source[0][800] > 0                        # x 动量、质量源在边界层里是正的
    assert facts["x"] == pytest.approx(385.05, abs=0.16)


def test_the_backward_difference_is_second_order():
    x = np.linspace(0.0, 10.0, 1001)
    flux = (x ** 2)[:, None] * np.ones((1, 3))
    got = forcing.source_from_fluxes(flux[:-4], flux[2:-2], flux[4:], 2 * (x[1] - x[0]))
    np.testing.assert_allclose(got, -2.0 * x[4:, None] * np.ones((1, 3)), rtol=1e-9, atol=0)


def test_the_wall_normal_velocity_from_continuity_is_physical():
    """v(y) 单调、壁面为零，顶部接近 δ*/(2x)（Blasius 型的挟带速度）；y 动量强迫项的量级 1e-6。"""
    args = forcing.build_parser().parse_args(["--nx", "4001"])
    stations, x = forcing.laminar_station(args.re_d1, args.mach, args.tw, args.re, args.pr,
                                          args.suth, args.t_inf, args.xf, args.nx, args.ny, args.dy)
    rho, u, v, temp = stations[2]
    assert v[0] == 0.0 and np.all(np.diff(v) >= -1e-15)
    assert v[-1] == pytest.approx(1.0 / (2.0 * x), rel=0.05)
    assert np.abs(np.diff(v, n=3)[2:-1]).max() < 1e-9                      # 没有逐点的尖峰
