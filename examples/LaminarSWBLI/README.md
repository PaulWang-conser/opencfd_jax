# 层流激波-边界层干扰（Degrez 算例）——Step 0 的验证算例

V1.0 的验证算例（`12-1 V1.0版本计划.md` Step 0）：入射激波打在平板的层流边界层上，压出分离泡再附着。
工况取 Boin、Robinet、Corre & Deniau (2006, *Theor. Comput. Fluid Dyn.* 20:163–180) 对比的 Degrez、
Boccadoro & Wendt (1987, *J. Fluid Mech.* 177:247–263) 实验。文章的 PDF 在本目录。
jisen 2026-12-01 定：这个验证过了之后，以后每一步的数值都以本程序的结果为准。

**状态：jisen 2026-12-02 跑了 80000 步（dt = 5×10⁻⁵，t = 4，3.4 小时），还没到定常，分离泡还在长；结果在下面。
现在从第 80000 步的检查点续算到 `end_time` = 12.5（250000 步，约 14 小时）。**

## 工况

长度单位 X_sh 是前缘到无粘激波入射点的距离。

| 项 | 值 |
|---|---|
| 来流 | Ma 2.15，ρ∞ = u∞ = T∞ = 1，攻角 0 |
| Re | 10⁵，按 X_sh |
| 入射激波 | 与水平夹角 30.8°，波后气流偏转 3.8°（文章的激波发生器 3.75°）；p₂/p₁ = 1.246、ρ₂/ρ₁ = 1.170、T₂/T₁ = 1.065、u₂ = 0.962、v₂ = −0.064 |
| 壁面 | 等温壁，壁温取恢复温度 T_w = T∞·(1 + Pr^{1/3}·(γ−1)/2·M²) = 1.83 T∞（文章是绝热壁；jisen 定按等温给恢复温度） |
| 物性 | Pr 0.72，γ 1.4，Sutherland（S = 110.4 K，T∞ = 288.15 K） |
| 格式 | WENO7 + CD8，FP64 |
| 初场 | CLBL 的层流剖面沿流向每一站铺满（`initial.npz`，`make_initial_field.py` 出的）。不用它、从均匀来流起步的话，壁面第一层只有 8×10⁻⁵ 厚，500 步就发散 |

和文章的三处不同，都是 jisen 定的：壁面按等温给恢复温度；**激波从顶部远场面入射**，不从入口面的上半截入射；
**平板前面没有对称面**，入口（i−）直接给层流剖面。

## 网格（jisen 画的，`LaminarSWTBLI.cgns`，单块）

| 项 | 值 |
|---|---|
| 计算域 | x 从 0.2 到 2.2；y 从 0 到 0.38；z 周期，0 到 0.1 |
| 点数 | 流向 450（均匀，Δx ≈ 4.4×10⁻³）；法向 180；展向 10（二维算例；周期方向至少要 7 个点） |
| 法向拉伸 | 第一层 8×10⁻⁵（文章 7.8×10⁻⁵），前部接近均匀，末层 0.012；y < 0.05 内有 116 个点（边界层厚约 0.025） |
| 边条 | i− `BCInflow`；i+ `BCOutflow`；j− `BCWall`；j+ `BCFarfield`；k± `BCSymmetryPolar` |

激波在顶部（y = 0.38）的 x = 0.36 进入，斜向下正好落在 x = 1。高度取 0.38：反射激波打顶部在 x ≈ 1.57，
顶部反射回来的非物理波要再走 0.57 才回到壁面，关心的区域（到 x ≈ 1.5）碰不到。

## 在 WSL 里怎么跑

在 WSL 里：

```bash
cd /mnt/d/Desktop/ocfd2jax/opencfd_jax/examples/LaminarSWBLI

# 按 input.json 的 time.restart 续算到 end_time（现在是 80000 → 250000 步，t = 12.5；每步约 0.1 秒），
# 检查点写到 output/，最后写 wall.csv
XLA_PYTHON_CLIENT_PREALLOCATE=false ~/venv-jax/bin/python run_swbli.py
```

`inlet.dat` 是入口剖面，已经按这张网格沿 j 的 180 个点生成好了：CLBL 推进到 x = 0.2（Re_x = 2×10⁴），
壁温 1.8286；入口处 Re_δ1 = 512、δ₁ = 0.0051、δ₉₉ = 0.0096、Cf = 0.00439。网格换了要重生成：
`python -m opencfd_jax.src.utils.clbl --mesh LaminarSWTBLI.cgns --out inlet.dat --mach 2.15 --tw 1.8286 --re 1e5 --pr 0.72 --xf 0.2 --nx 2001 --ny 3801 --dy 1e-4`。

`initial.npz` 是第 0 步的检查点（`input.json` 的 `time.restart` 指向它）：`make_initial_field.py` 用 CLBL 从前缘
推进到出口，每一站取该 x 的剖面铺满。网格或工况换了重跑一次它。

试跑就在 `input.json` 里把 `time.end_time` 改小（比如 0.01，200 步），跑完改回来。续算：在 `input.json` 的 `time` 里加
`"restart": "output/<检查点文件>"`。`wall.csv` 是壁面压力 p/p0 和摩擦系数 Cf 沿 x/X_sh。

## 比什么

和文章图 3 比：壁面压力 p/p0 和摩擦系数 Cf 沿 x/X_sh 的分布，分离点 D 和再附着点 R 的位置。
p0 取 x ∈ [0.4, 0.6] 里壁面压力的最小值。`boin2006_fig3.csv` 是 jisen 从图 3 数字化的数据。`python plot_wall.py --history` 出对比图 `wall_compare.png`，
细线是 `output/` 里各检查点的壁面曲线（要 matplotlib，Windows 的 `.venv` 里有）。

80000 步时（`wall.csv`）：上游 x < 0.7 的压力和 Cf 和文章重合，入口剖面、网格分辨率、Cf 的算法都对；
分离泡比文章的短、深：

| 量 | 文章图 3 | 本程序，80000 步 |
|---|---|---|
| 分离点 D | x/X_sh ≈ 0.78 | 0.803 |
| 再附着点 R | x/X_sh ≈ 1.285 | 1.130 |
| Cf 最低 | −0.00081，在 x/X_sh ≈ 1.14 | −0.00106，在 x/X_sh = 1.015 |

**没到定常**：每 20000 步，D 从 0.945 → 0.867 → 0.830 → 0.803，R 从 1.002 → 1.066 → 1.103 → 1.130，
一直在朝文章的值走，还没停。下游 x > 1.3 的 Cf 也还在往上长。x > 2.05 的拐弯是出口边界和顶部反射回来的
非物理波（它正好在 x ≈ 2.1 回到壁面），不影响分离区。要续算到相邻检查点的 D、R 不再变。

## 文件

| 文件 | 来历 |
|---|---|
| `input.json` | 运行配置 |
| `inlet.dat` | 入口剖面（y ρ u v T，180 行，按网格沿 j 的点） |
| `run_swbli.py` | 启动程序：激波后状态、顶部边界函数（边界点和外面四层鬼胞）、运行、壁面曲线 |
| `make_initial_field.py` | 初始场 `initial.npz` |
| `boin2006_fig3.csv` | 文章图 3 的数据（jisen 数字化的） |
| `plot_wall.py` | 对比图 `wall_compare.png`：本程序的壁面曲线叠文章的数据，`--history` 把各检查点也画上 |
| `wall.csv`、`wall_compare.png`、`output/`、`*.npz`、`*.plt`、`run.log`、网格和 `.pw`、PDF | 结果或本地的，不入库 |
