"""时间发展的边界层算例的统计平均：沿流向、展向和时间做平均。

分两段，和运行脚本里的 t_coll、N_mean、N_rms 对应：
- 第一段（``Mean``）：累加雷诺平均 ⟨ρ⟩、⟨a⟩ 和 ⟨ρa⟩（a 取 u、v、w、T），沿流向、展向和对样本平均，
  给出 ρ̄、ū 和法夫平均 ũ = ⟨ρu⟩/⟨ρ⟩；
- 第二段（``Moments``）：相对第一段的平均，累加脉动的乘积 ⟨a′a′⟩、⟨ρa″b″⟩、⟨ρ′ρ′⟩，再对样本平均。

流场是 ``oj.steps`` 交出的原始变量 ``(5, nk, nj, ni)``，依次是 ρ、u、v、w、T；其中 u 是流向（i），
v 是壁法向（j），w 是展向（k）（文章里 v 是展向、w 是壁法向，和这里不同）。记号同文章：f̄ = ⟨f⟩ 是
雷诺平均，f′ = f − f̄；f̃ = ⟨ρf⟩/⟨ρ⟩ 是法夫（Favre）平均，f″ = f − f̃。雷诺应力取 ⟨ρu″u″⟩ 这种带密度
的，雷诺热流是 ⟨ρv″T″⟩。

积分量按文章第 3 节的定义：
- 壁面剪应力 τw = (μ̄w/Re)(dū/dy)|w，uτ = √(τw/ρ̄w)，Cf = 2τw（来流 ρ∞ = u∞ = 1）；
- δ₀：van Driest 变换后的平均速度第一次达到边缘值 99.5% 的最低位置；
- δ₁ = ∫(1 − ρ̄ū)dy，δ₂ = ∫ ρ̄ū(1 − ũ)dy，都从壁面积到 δ₀；Reθ = Re·δ₂，H₁₂ = δ₁/δ₂。
"""

from __future__ import annotations

import numpy as np

NAMES = ("u", "v", "w", "T")                              # 四个原始变量
PAIRS = ("uu", "vv", "ww", "uv", "uw", "vw", "TT", "uT", "vT", "wT")


def sutherland(temp, suth):
    """μ/μ∞ = T^{3/2}(1+S)/(T+S)，S = 110.4K/T∞（程序的物性，PhysParams.Tsb）。"""
    temp = np.asarray(temp, dtype=float)
    return temp ** 1.5 * (1.0 + suth) / (temp + suth)


def _plane(a):
    """沿 k、i 两个周期方向平均，留下 (nj,)。``a`` 的形状是 (nk, nj, ni)。"""
    return a.sum(axis=2).sum(axis=0) / a.shape[0] / a.shape[2]


def _split(field):
    """(5, nk, nj, ni) 的原始变量拆成 ρ、u、v、w、T 五个 float64 数组。"""
    return (np.asarray(a, dtype=float) for a in field)


class Mean:
    """第一段：雷诺平均和法夫平均。"""

    def __init__(self, y):
        self.y = np.asarray(y, dtype=float)
        self.count, self.t_first, self.t_last = 0, None, None
        keys = ("rho",) + NAMES + tuple("rho_" + name for name in NAMES)
        self.sum = {key: np.zeros(self.y.size) for key in keys}

    def sample(self, field, t=None):
        """收一个样本。"""
        rho, u, v, w, temp = _split(field)
        value = dict(zip(NAMES, (u, v, w, temp)))
        self.sum["rho"] += _plane(rho)
        for name in NAMES:
            self.sum[name] += _plane(value[name])
            self.sum["rho_" + name] += _plane(rho * value[name])
        self.count += 1
        if t is not None:
            self.t_first = t if self.t_first is None else self.t_first
            self.t_last = t

    def result(self):
        """没有样本时返回 None。键：``y``、``samples``、``t_first``、``t_last``、``rho_bar``、
        ``u_bar`` 等雷诺平均、``u_tilde`` 等法夫平均。"""
        if not self.count:
            return None
        mean = {key: value / self.count for key, value in self.sum.items()}
        rho = mean["rho"]
        out = {"y": self.y, "samples": self.count, "t_first": self.t_first, "t_last": self.t_last,
               "rho_bar": rho}
        for name in NAMES:
            out[name + "_bar"] = mean[name]
            out[name + "_tilde"] = mean["rho_" + name] / rho
        return out


class Moments:
    """第二段：相对 ``mean``（第一段的结果）的脉动统计量。"""

    def __init__(self, mean):
        self.mean = mean
        self.y = mean["y"]
        self.count, self.t_first, self.t_last = 0, None, None
        self.sum = {key: np.zeros(self.y.size) for key in PAIRS + ("rr",)}

    def sample(self, field, t=None):
        """收一个样本：逐点减去第一段的平均，累加脉动的乘积。"""
        rho, u, v, w, temp = _split(field)
        favre = {name: value - self.mean[name + "_tilde"][None, :, None]
                 for name, value in zip(NAMES, (u, v, w, temp))}
        for pair in PAIRS:
            self.sum[pair] += _plane(rho * favre[pair[0]] * favre[pair[1]])
        drho = rho - self.mean["rho_bar"][None, :, None]
        self.sum["rr"] += _plane(drho * drho)
        self.count += 1
        if t is not None:
            self.t_first = t if self.t_first is None else self.t_first
            self.t_last = t

    def result(self):
        """没有样本时返回 None。键：``y``、``samples``、``t_first``、``t_last``，以及 ``rho_uu``、
        ``rho_uv``、``rho_TT``、``rho_uT`` 等 ⟨ρa″b″⟩ 和 ``rho_var``（⟨ρ′ρ′⟩）。"""
        if not self.count:
            return None
        out = {"y": self.y, "samples": self.count, "t_first": self.t_first, "t_last": self.t_last,
               "rho_var": self.sum["rr"] / self.count}
        for pair in PAIRS:
            out["rho_" + pair] = self.sum[pair] / self.count
        return out


def combine(mean, moments=None):
    """把第一段和第二段的结果并成一个字典（第二段可以还没有）。"""
    out = dict(mean)
    if moments is not None:
        out.update({key: value for key, value in moments.items()
                    if key not in ("y", "samples", "t_first", "t_last")})
        out["samples_moments"] = moments["samples"]
        out["t_first_moments"], out["t_last_moments"] = moments["t_first"], moments["t_last"]
    return out


def turbulent_mach(result, mach):
    """Mt = √(2K)/ã，K 是湍动能，ã = √(T̃)/M∞ 是当地声速。``result`` 要带着第二段的量。"""
    k = 0.5 * (result["rho_uu"] + result["rho_vv"] + result["rho_ww"])
    return np.sqrt(np.maximum(2.0 * k, 0.0) / result["rho_bar"]) * mach / np.sqrt(result["T_tilde"])


def _integral_to(y, f, end):
    """∫₀^end f dy。``end`` 落在两个格点之间时，最后一段按线性插值。"""
    k = int(np.searchsorted(y, end))                     # y[k-1] < end <= y[k]
    total = float(np.trapezoid(f[:k], y[:k]))
    if k < y.size and y[k] > y[k - 1]:
        total += 0.5 * (f[k - 1] + np.interp(end, y, f)) * (end - y[k - 1])
    return total


def _first_crossing(y, f, level):
    """f 第一次达到 ``level`` 的位置（线性插值）；达不到时返回 y 的末值和 False。"""
    hit = np.nonzero(f >= level)[0]
    if not hit.size:
        return float(y[-1]), False
    k = int(hit[0])
    if k == 0:
        return float(y[0]), True
    return float(y[k - 1] + (level - f[k - 1]) / (f[k] - f[k - 1]) * (y[k] - y[k - 1])), True


def wall_slope(y, u):
    """壁面上 dū/dy 的三点单侧差分（间距可以不均匀），ū(0)=0。"""
    h1, h2 = y[1] - y[0], y[2] - y[1]
    return (h1 + h2) / (h1 * h2) * u[1] - h1 / (h2 * (h1 + h2)) * u[2]


def integrals(mean, re, suth):
    """由第一段的平均算积分量和壁面单位：τw、uτ、Cf、δ₀、δ₉₉₅、δ₁、δ₂、Reθ、H₁₂，以及 van Driest
    变换的速度剖面 ``u_vd`` 和 ``y_plus``。``re`` 是程序的 physics.Re，``suth`` 是 Sutherland 的 S。"""
    y = mean["y"]
    rho, u, temp = mean["rho_bar"], mean["u_bar"], mean["T_bar"]
    mass_flux = rho * mean["u_tilde"]                        # ⟨ρu⟩ = ρ̄ũ
    tau_w = float(sutherland(temp[0], suth) * wall_slope(y, u) / re)
    mu_w = float(sutherland(temp[0], suth))
    u_tau = float(np.sqrt(tau_w / rho[0]))
    # van Driest 变换：ū_c(y) = ∫₀^y √(ρ̄/ρ̄w) dū，对 y 分段线性累加
    du = np.diff(u)
    u_vd = np.concatenate(([0.0], np.cumsum(
        0.5 * (np.sqrt(rho[1:] / rho[0]) + np.sqrt(rho[:-1] / rho[0])) * du)))
    delta0, edge0 = _first_crossing(y, u_vd, 0.995 * u_vd[-1])
    delta995, edge995 = _first_crossing(y, u, 0.995 * u[-1])
    utilde = mass_flux / rho
    delta1 = _integral_to(y, 1.0 - mass_flux, delta0)
    delta2 = _integral_to(y, mass_flux * (1.0 - utilde), delta0)
    return {"tau_w": tau_w, "u_tau": u_tau, "cf": 2.0 * tau_w,
            "delta0": delta0, "delta0_reached_edge": edge0,
            "delta995": delta995, "delta995_reached_edge": edge995,
            "delta1": delta1, "delta2": delta2, "re_theta": re * delta2, "h12": delta1 / delta2,
            "u_vd": u_vd, "y_plus": y * u_tau * re * rho[0] / mu_w}


def save(path, result, quantities=None):
    """把统计结果（和积分量）存成 npz。"""
    data = {key: np.asarray(value) for key, value in result.items()}
    if quantities:
        data.update({key: np.asarray(value) for key, value in quantities.items()})
    np.savez(path, **data)


def load(path):
    """读回 ``save`` 存的文件。"""
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}
