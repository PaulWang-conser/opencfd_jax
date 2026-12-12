# Maeder 等（2001）的超声速湍流边界层，算例 A（M∞=3）

**状态：归档。** 2026-12-01 停，没有算到湍流。停的时候有三件事没解决，见文末"重启前要知道的"。
脚本都能跑，测试在 `experiment/test_etdns.py`。

时间发展的盒子：流向、展向周期，壁面在 j−，远场在 j+。长度单位是文章的参考长度 δ*（转捩开始时
层流边界层的位移厚度），Re=10⁴，壁温 2.5T∞。网格 `MaederM3.cgns` 是 192×200×144 个顶点，
1.28×2.73×0.73（流向 × 壁法向 × 展向）。无量纲和文章 (2.9) 一致：γM∞² p = ρT，p∞ = 1/(γM∞²)。
文章在 `refs/`，网格画法和核对过的数在 `方案与核对.md`。

## 目录里有什么

| 文件 | 来历 |
|---|---|
| `MaederM3.cgns`、`MaederM3.pw` | Pointwise 画的网格，j− `BCWall`，j+ `BCFarfield`，i±、k± `BCSymmetryPolar` |
| `flow1d-inlet.dat` | 层流剖面（生成的，不入库）：由 `src/utils/clbl.py` 出 |
| `make_initial_field.py` | 层流剖面加三维随机扰动，写成第 0 步的检查点 |
| `forcing.py` | 强迫项 Z0（文章 (A12)），出 `forcing_lam.npz` |
| `run_etdns.py` | 推进、两段统计、发散判断 |
| `stats.py` | 平均模块：雷诺/法夫平均、积分量 |
| `export_tecplot.py` | 把检查点导成 Tecplot 的 ASCII 文件 |
| `input.json` | 运行配置，`time.restart` 指向 `initial.npz` |
| `wall_normal_A.txt` | 画网格用的 200 个壁法向坐标（`clbl.py --y-file` 读它） |
| `方案与核对.md` | 2026-11-30 的方案稿：网格画法、对过原文的数 |
| `logs/` | 第 1、3 次运行的日志，只在本地，不入库 |

`flow1d-inlet.dat`、`forcing_lam.npz`、`initial.npz`、`output/` 都是脚本生成的，不入库；网格和 `.pw` 也不入库。

## 怎么从头跑

先准备网格：`MaederM3.cgns` 和 `.pw` 不入库，换一份检出要先把它放回本目录，画法见 `方案与核对.md` 5.1，
壁法向的 200 个坐标就是 `wall_normal_A.txt`。没有网格也能先出层流剖面：`python -m opencfd_jax.src.utils.clbl --y-file wall_normal_A.txt --out flow1d-inlet.dat`。

在本目录下，GPU 的环境是 WSL 里的 `~/venv-jax/bin/python`。

| 步 | 命令 | 做什么 |
|---|---|---|
| 1 | `python -m opencfd_jax.src.utils.clbl --mesh MaederM3.cgns --out flow1d-inlet.dat` | 层流剖面 `flow1d-inlet.dat`：Re_δ1=10⁴ 的平板层流边界层，按网格沿 j 的 200 个点逐点给值 |
| 2 | `python make_initial_field.py --amplitude 0.05` | 初始场 `initial.npz`：层流剖面加随机扰动（`--amplitude` 是包络峰值处流向脉动的平面均方根） |
| 3 | `python forcing.py` | 强迫项 `forcing_lam.npz`：层流解在 Re_δ1=10⁴ 那一站的 ∂F̄/∂x |
| 4 | `python run_etdns.py --forcing forcing_lam.npz` | 推进到 `T_COLL` 开始取平均，再取 `N_MEAN` 步平均和 `N_RMS` 步脉动，三段完成自己停 |
| | `python export_tecplot.py` | 把 `output/` 里最新的检查点导到 `tecplot/` |

试跑用 `--until 1500`，约 1250 步。`T_COLL`、`N_MEAN`、`N_RMS`、`EVERY`、`LOG_EVERY` 是 `run_etdns.py`
开头的常量。每步约 1 秒，开站编译约 20 秒。

## 做到了哪

三次运行，第 1、3 次的日志在 `logs/`（只在本地），第 2 次只记了下表的数：

| 次 | 设置 | 步数 | 结果 |
|---|---|---|---|
| 1 | 5% 扰动，不加强迫项 | 23900 | 没转捩，脉动衰到 0.55% |
| 2 | 纯层流，加强迫项（验证） | 3000 | 层流站住了：Cf 2.9711e-4 → 2.9704e-4，δ₁、Reθ、H₁₂ 都稳 |
| 3 | 20% 扰动，加强迫项 | 14700 | 没转捩，脉动衰到 2.2% 后平着；盒子被充气，见下 |

强迫项本身是对的：S = −∂F̄/∂x 和层流的 ∂Ḡ/∂y 在连续、动量、能量三行上四位有效数字一致；
沿 y 积分 1.256e-3，正好是层流解在盒子顶部的法向速度。

## 重启前要知道的

**1. 顶部边界不对，盒子会被充气。** `BCFarfield` 把顶部整层的 v 钉成 0，强迫项加进来的质量
出不去。第 3 次运行到 t=8.4 时，自由来流的压力高到来流的 1.054 倍、密度 1.041，还有一股 0.012
的呼吸速度；压缩加热让边界层中部的温度比层流高 5～10%。文章第 5 页用的是 Thompson (1987) 的
特征无反射边界，库里没有：现成的 `NONREFLECTING` 是原码给超声速出口用的简化，顶部的法向是
亚声速，用它压力没有锚。不动 src 的绕法是 `input.json` 里给 `boundary.aoa = 0.07196°`
（sin 0.07196° = v∞ = 1.2557e-3），质量能出去、压力锚在来流，但声波在顶部还是全反射。

**2. 初始场不是层流加随机扰动。** 文章 §2.1.2：算例 A 用的是一次传统 TDNS 转捩模拟
（Adams & Kleiser 1996）得到的湍流场，重新缩放。随机噪声 5%、20% 都没激起转捩：20% 那次
脉动衰到 2.2% 后不再动，拆开看 62% 的能量在流向均匀（kx=0）的分量上、72% 在展向最长的两个
波上，是随机噪声里剩下的条纹，不是不稳定波。

**3. 湍流阶段的强迫项没做。** 层流阶段的 Z0 取自层流解；转捩以后 F̄ 要换成湍流的统计平均，
按文章的逐站推进更新，这一步没设计。

另外两件和本算例无关、但做它时带出来的事：

- 原码 WENO7 的负通量在壁面带用错了模板，JAX 照搬了。2026-12-01 已改（见
  `docs/boundary_scheme_notes.md` 末尾），层流在场里站得住靠的是这一改。
- 纯层流加强迫项时能量仍以 −0.043%/1000 步漂（不加强迫项是 −0.085%）。强迫项是按 CLBL
  解、二阶差分算的，和盒子自己的离散层流不完全匹配，剩下的就是这一半。
