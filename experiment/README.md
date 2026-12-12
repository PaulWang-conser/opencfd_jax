# 实验与验证记录

## 2026-12-07：Step 8 的量具

Step 8（优化计算速度和显存）先量后改；量具长期留在仓库里，不改 `src/`。两个文件：
`experiment/perf.py`（量）和 `experiment/perf_cases.py`（造算例）。写出的东西不落在仓库里：
缺省都写到仓库上一级的 `archive/opencfd_jax_step8_perf_<日期>/`。测试在 WSL 的 GPU 环境跑：

    XLA_PYTHON_CLIENT_PREALLOCATE=false ~/venv-jax/bin/python experiment/perf.py run --case small
    XLA_PYTHON_CLIENT_PREALLOCATE=false ~/venv-jax/bin/python experiment/perf.py analyze --case small

`run` 量纯推进：import、load、start、第一步的墙钟；窗口一逐步延迟（每步同步，去 warmup）、
窗口二吞吐（每 10 步才同步）；五个时刻的显存（峰值一律是"截至这个时点"）；nvidia-smi 外部
采样整卡用量。`--steps` 要比 warmup+两个窗口至少多 1（末步的存盘不能落进窗口），量满就关
生成器、不走末步。`analyze` 只做单块：照 `_start_multi` 前半段自己装配，量 build_blocks、
compile_blocks、lower/compile/第一次执行和热步的中位数；存编译分析（hlo.txt、
memory_analysis）、五个时刻的显存和活缓冲的快照（pprof，尽力解码）；内层 jit 的分项计时
（只用来找嫌疑，不相加）；`--trace` 存一步的 profiler trace（只存不解析）；`--xla-dump`
重启自己设 `XLA_FLAGS`，从 buffer-assignment 抠缓冲大小。

预设有六个：`small`（Grid/testcgnstest.cgns）、`box`（现造均匀盒子，`--ni --nj --nk`，
尺寸一样就复用）、`x2`/`t3`（`Grid/split_cgns.py` 的 `write_preset` 从
`Grid/testcgnstest_ystr.cgns`——y 向拉伸的那张——现切的多块；拿它们和单块比的时候，
单块用 `--case Grid/testcgnstest_ystr.cgns`）、`swbli`（拷 examples/LaminarSWBLI 的网格、剖面
和 80000 步检查点在拷贝件上跑，dt 固定 5e-5）、`large`（box 192×200×144）。`--precision`
fp64/fp32；`--boundary` 挂 Step 0 的顶部激波回调（只有 swbli 支持）。`--case` 也可以给一个
含 input.json 的算例目录或一个 CGNS 文件。

I/O 各项（缺省都关）：`--kstep-show`/`--kstep-save`（诊断和存盘的间隔）、`--rolling-plt`
（存盘顺手写一张 plt，和存盘同步）、`--slices-every N`（每 N 步取一片：第 0 块的一个 i–j 面，
k 取展向的中间层）、`--stats-every N`（每 N 步采一个样本）。开了任何一项，`--sync-every`
必须是 1；窗口里每一步记下发生了什么，汇总不触发步的中位数、每项触发的那一步多出来的
毫秒、按频率摊到每步，存盘的文件数和总大小另记。`--path` 选走法：`advance`（缺省，现在的
窗口）、`steps`（用 library.steps，每步交主机数组）、`run`（走到底，末步存盘，三段计时和
child 一样，没有窗口二）。

差分法（和原码那一边同一种口径）：`perf.py diff --case small --n1 500 --n2 1500 --repeats 3`
——每个步数一个全新的进程（子命令 `child`，父进程调它、不单独用），墙钟从启动进程以前到
退出，各重复取中位数，相减除以步数差；启动的份额（startup_share）要小于 0.1，不然摘要里
警告加大 n2。swbli 不支持（它从检查点起步，end_time 设不准）。

**持久化编译缓存**（Step 8 二阶段 D，2026-12-09）：`run`、`analyze`、`diff`、`child` 和
`compile-trial` 都有 `--compile-cache`（缺省 `off`）和 `--cache-dir`（缺省
`<仓库上一级>/archive/opencfd_jax_step8_perf_<日期>/jax-cache`）。量具是量基线的工具，缺省不开：
要吃缓存显式给 `--compile-cache on`（同一个缓存目录里第二次跑的 `start_seconds` 会低很多，量
基线别开）。三个开关在 import JAX 以前写进环境变量 `JAX_ENABLE_COMPILATION_CACHE`、
`JAX_COMPILATION_CACHE_DIR`、`JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1`，调用者已经设过的
不覆盖；`--compile-cache off` 显式设 `false`，这样“开”和“关”的对照才干净。每个 JSON 里记开关、
目录和缓存目录里的文件数与字节。

    XLA_PYTHON_CLIENT_PREALLOCATE=false ~/venv-jax/bin/python experiment/perf.py compile-trial \
        --case small --steps 20

`compile-trial` 在独立的进程里对每种情形跑三趟——关缓存的参照、缓存目录清空以后的冷跑、同一
目录再跑一遍的热跑——冷热两趟的末步检查点都要和参照逐位相同（有一条不过就停下）。情形是同网格
再跑、同形不同度量、改精度、改回调，外加“缓存里留着上一个回调的条目、这次换了回调”。JAX 不给
命中计数，JSON 里这一项记“未量”，命中与否看冷热的 `start_seconds`（2.5～7 s 是命中，14～17 s
是未命中）。

正式运行（命令行入口和 `oj`）不吃这个开关，靠环境变量打开：`JAX_ENABLE_COMPILATION_CACHE=true`
加 `JAX_COMPILATION_CACHE_DIR=<目录>`。开发机上量具的缺省目录就在归档目录下，不用管；离线的
工作站把 `--cache-dir` 换成本地盘的用户目录，比如 `--cache-dir ~/.cache/opencfd_jax/jax`，缓存
可以在本机生成再拷过去。缓存目录随时可以整个删掉：删掉以后下一次运行重新编译一遍，数值不变。

`perf_cases.py` 按 (ni, nj, nk) 造均匀盒子的平板类算例，一次写出本程序的 CGNS（bench.cgns、
inlet.dat、input.json）和原码 OpenCFD-SCU 的三份文件（ocfd/ 下），两边同一份坐标；
`--check` 用归档算例回读核对写出器（坐标逐点相等、文件逐字节相同）。

**2026-12-02：** 和原码对拍的工具按 jisen 的要求全部删除，以后不再做：`src/utils/compare.py`、`compare_ocfd_jax.py`、`step49/`，连同它们读的数据目录 `ocfd/`、`baseline/`；第 0 步"旧版 JAX 对新版 JAX"的七例基准工具（`run_step0.py`、`check_step0.py`、`step0_cases.py`、`test_check_step0.py`）也一起删除。下面有关它们的段落保留为历史记录，命令已不能运行。当年和原码对拍的记录、签收在 `docs/archive/experiment/`。

**2026-11-19 的要求：** 历史 JAX 基准已按 jisen 要求从工作区删除，以后不再用于对照或验收。当前只用 plate 进行算例验证，对照来源清楚的 OCFD 参考；通用边界和其他接口仍按实际影响运行行为测试。

## 历史记录：第 0 步回归护栏

对应移植阶段路线图（`11-16 我建议先对齐的.md`，2026-12-02 已删）第六节「第 0 步：固定当前基准」。这一步**不改任何功能**，
只把当前程序的行为钉死：Sod / TG / Poiseuille / plate 各跑一小段，
连同逐文件 sha256 一起存档。之后做第 1~9 步（MeshData、boundary.py、input.json、
Gridgen 读取、case 插件化、多块串行、多块粘性、I/O、多 GPU）时，
每一步收尾都要复跑本清单并拿到 PASS，任何一位变化都能立刻定位到哪个用例。
`channel` 已从 CLI 算例列表移除，原 `.in`/场/OCFD 网格入口不再参与基准。

## 数值口径（2026-11-17 指定）

| 项 | 取值 | 说明 |
|---|---|---|
| 无粘格式 | `--scheme WENO7` | 原码 `SCHEME_INVIS=303`（7 阶 WENO-Z，LAP=4、P/M 模板 ±3）；OMP6 系列 2026-12-12 已从程序删除 |
| 粘性格式 | `--vis-order CD8` | 对应原码 `SCHEME_VIS=CD8` |
| 精度 | FP64（缺省） | 逐位比对的前提 |
| 激波滤波 | 关闭 | 只冻结"格式本身"，滤波属于整步后处理，另案处理 |
| dt | 显式固定 `--dt` | CFL 自适应已从入口删除；固定 dt 让逐位复现已确定 |
| 体积力做功 | `--forcing-work off`（Poiseuille 对拍时） | 原码对应内核只做 `du[1] += F·rho`；JAX 缺省 `on` 会多出 `rho*u*G` |

## 用例清单

| id | 内容 | 覆盖点 | 规模 | 耗时 |
|---|---|---|---|---|
| `sod_1step` | Sod 激波管 1 步，dt=1e-3 | 通量分裂 + WENO7 重构 + 出流/周期 | 128×4×4 | 2.7 s |
| `tg_10step` | Taylor-Green，Re=1000，10 步 | 周期双轴 + 粘性 CD8 + 2D 涡 | 64×64×4 | 4.0 s |
| `poiseuille_5step` | 层流 Poiseuille 5 步 | WALL 镜像鬼胞 + 体积力 + 粘性 | 32×64×4 | 4.2 s |
| `plate_1step` | 平板边界层 1 步 | INFLOW/PLATE 非对称边界 + 零状态鬼层 + `dif_bound` 边界带 | 64×64×4 | 5.3 s |

合计 4 条。`channel_1step` / `channel_small_100step` 已随旧 `.in` 与 OCFD 网格入口删除；
它们的历史基准文件已从当前工作区删除；历史提交仍保留记录。

## 用法

以下是旧脚本的历史用法，不是当前验收命令。历史 JAX 基准早删了，两个脚本本身 2026-12-02 也删了：

```powershell
# 1) 已生成：重写基准（只在明确决定"基准该变"时才跑）
python opencfd_jax\experiment\run_step0.py --phase baseline

# 2) 每次重构后：跑候选
python opencfd_jax\experiment\run_step0.py --phase candidate

# 3) 逐点比对（缺省要求 max|diff| = 0，即逐位一致）
python opencfd_jax\experiment\check_step0.py

# 只跑某几条 / 看清单
python opencfd_jax\experiment\run_step0.py --phase candidate --only sod_1step tg_10step
python opencfd_jax\experiment\run_step0.py --list
```

`run_step0.py` **不复制 `main.py` 的参数解析**，一律子进程调用
`python -m opencfd_jax.src.main <argv>`，所以基准与真实入口永远同源；`main.py` 一旦
把参数名或调用顺序改坏，这一步会直接以非零退出码暴露。

## 判定

- `check_step0.py` 逐 npz、逐守恒量分量比较 `max|diff|` / `rms` / 位置，并核对
  `_meta` 里的 `t` / `step` / `dt`（dt 序列变了 = CFL 口径变了，同样算 FAIL）。
- 文件与字段集合、形状、dtype 必须一致；缺失或损坏 `_meta`、非有限值以及基准
  NPZ 与各用例 `case.json` 记录的 SHA-256 不一致均判 FAIL。零容差逐字节比较数组，
  因此正负零也会区分。当时的测试命令是 `python -m unittest discover -s opencfd_jax/experiment -p test_check_step0.py`（已随脚本删除）。
- 缺省 `--tol 0`：**逐位一致**。本机（Python 3.13.18 / numpy 2.5.4 / jax 0.12.0.1，
  CPU）历史 7 条用例、80 个场实测 `max|diff|=0.000e+00`；后来 CLI 清单缩为 4 条，
  旧 `channel_*` 基准连同整个 `baseline/` 目录 2026-12-02 删除（git 历史里有）。
- 只有当改动**必然**改变运算顺序（例如算子融合、规约顺序）时，才允许
  `--tol 1e-12`，并必须在改动说明里写清"哪个文件、为什么、影响哪些场"。
- 换机器或换 JAX 版本后，基准不再保证逐位可比，需要重新生成 baseline 并在
  `STEP0.md` 里保留旧版本的 git 提交号作为对照。

2026-11-17 补充检查器后，使用原基准记录的 Windows Python 和 CPU 环境重跑
7 条 JAX 用例，80 个场全部通过零容差逐字节对照；基准 NPZ 未重写。报告和事后采集的
源码、Git 差异、输入哈希（`source_record_20261117/`，31 个文件）2026-12-12 删了
（git 历史里有）：原基准生成时只记录了未提交文件数量，那份记录本来就不能证明当时
源码与事后副本逐字相同。

## 与原版 OCFD 的单步对拍（WENO7 + CD8，历史）

第 0 步除了"自己跟自己对"，还做了一次"跟原码对"：原码用 WSL 里的
`ocfd_p1_1/build/opencfd-dump.out`（main_dump 版）在同一套 96×97×64 网格上跑 1 步并 dump，
JAX 用当时的 `compare_ocfd_jax.py` 从原码 step0 出发走同一步。脚本、原码的 dump 和记录文件
`ocfd/channel_weno7/对拍_单步.md` 2026-12-02 已删除，git 历史里有。

结果（**2026-11-17 修正 WENO7 epsilon 之后**）：

| 区域 | du1 最坏 | 一步末态最坏 |
|---|---:|---:|
| 内区 j=12..84 | 1.8e-12（rho，相对 1e-13） | 4.4e-16（rho） |
| 贴壁带 j<12 / j>84 | 4.1e-12（rho，相对 7e-14） | 2.0e-15（rho） |
| 全場最坏 | 2.5e-09（du2 的 rhoE，相对 7e-14） | 4.0e-13（rhoE，相对 7e-16） |

结论：**WENO7 无粘 + CD8 粘性 + 度量链 + 壁面带 + 壁面 BC 已全部对齐到 1e-9 以内**
（绝大多数场到 1e-11~1e-15）。找 bug 的关键一步是 UP7 逐层排查：原码与 JAX 都换成
`UP7`（壁面宏与 WENO7 共用，只改内区重构）后残差是 1e-12~1e-9，说明分裂/差分/度量/BC
本来就对；残差全在 WENO7 重构里，根因是 `_weno7_face_P` 把 `3.456e-4` 当 eps 又平方了一次
（有效加性项 1.19e-7，原码是 3.456e-4，差 2900 倍）。在通量很小（u→0）的贴壁带，
`smoothness ~ eps` 恰好由 epsilon 主导，所以这个口径错误表现为"只在壁面附近、随距壁衰减"
的假象，看起来像边界格式问题。修正后 7 条基准已重新生成，自检仍是 7/7 逐位 PASS。

## 当时基准的已知事实（2026-11-17 的记录，基准已删）

1. **7 条用例的 16 个 npz 文件、共 80 个守恒量场里没有 NaN/Inf**，rho 范围分别是：
   sod `0.125~1`、tg `0.9996~1.0006`、poiseuille `1~1`、plate `0.8625~1.0048`、
   channel_1step `0.9757~1.3700`、channel_small `1~1`。
2. `channel_small_100step` 的 rho 恒为 1 是**一致性解**而不是冻结错误：封闭槽道 +
   沿流向均匀体积力 + 等温壁 ⇒ 压力近似均匀、ρT=1，所以密度不变；
   它在这里的作用是"多步稳定性 + 实现一致性"，不是物理验证。
3. **Poiseuille 长跑会发散**（主格式模板在壁面邻格产生质量通量泄漏），当时的
   `test_poiseuille_steady` 是 skip，第 0 步只冻结前 5 步的有限演化。这条测试 2026-12-02
   删除，以后不做泊肃叶流（V1.0 计划 Step 2，jisen 定）。
4. **不重跑** `channel_case_iiA/main_128x129x96` 的 20000 步原版长跑（那是原版程序
   的外部参考，第 0 步不碰）；JAX 与原版的逐点对拍是 `src/utils/compare.py` 当年的事
   （2026-12-02 删除），与本目录的"自身回归"分开。

## 第 1 步验收：单块网格与边界描述

`test_step1_mesh.py` 冻结五个内置算例的网格/步长/方向，并验收 `src/mesh_data.py`
的六侧语义、执行来源、只读性、非法输入报错，以及"配置先改、描述后建"的入口时序。
读 `channel_case_iiA/quick` 真网格的那一条 2026-12-12 删了：那份数据 2026-12-05 已删，
它永远跑不了（`test_step3_5_axes.py` 里读同一份数据的两条也一起删了）。

```powershell
cd D:\Desktop\ocfd2jax\opencfd_jax
python -m pytest experiment/test_step1_mesh.py -q
```

仓库现有的 `tests/` 已迁移为从 `opencfd_jax.src.*` 导入，不再依赖
`opencfd_jax = opencfd_jax.src` 的旧包别名；各测试文件自身插入仓库根路径，
可直接从仓库根目录运行。里面读 `channel_case_iiA` 的 7 条用例 2026-12-12 也删了。

## 第 2 步验收：统一边界与执行配置

`test_step2_boundary.py` 先冻结旧行为，再验收 `src/boundary.py` 的统一实现和
`BoundaryExecution`：

- 计算 i/j/k 周期与出流、四层鬼胞、角点覆盖次序；
- 槽道三点壁面外推、不同壁温、单侧绝热；平板入口/出口/下壁/顶部及平板两点外推；
- 状态壁面镜像、派生温度、Ev 的计算 j 符号与平板顶部复制；
- 正式路径初态、三个 RHS 和末态的回调次数；`build_execution` 的冲突拒绝；
- case 显式 `special_boundary` 对象 + `bc_apply` 的注入、六侧校验和阶段衔接（这一套 V1.0 计划
  Step 3.5 删了：脚本改成 `bc_apply(q, info)`，契约见 `src/special_boundaries/README.md`）。

```powershell
cd D:\Desktop\ocfd2jax\opencfd_jax
python -m pytest experiment/test_step2_boundary.py -q
```

验收结果（2026-11-17，本机）：`26 passed`。Step 0 七例候选重跑 + `check_step0.py`
总判定 PASS，七例全部 `max|diff|=0.000e+00`；全量套件用别名启动器运行，结果为
`143 passed, 2 skipped, 1 xfailed`。

（滤波相关验收项随模块于 2026-11-23 删除，历史记录见 git。）
`channel.py` / `plate.py`。添加通用边界和 case 特殊边界的位置、参数与约束见
`src/README.md` 第 7.2 节；边界带公式的核对材料见 `docs/boundary_scheme_notes.md`。
特殊边界脚本只填 `special_boundaries/` 目录下的纯文件名，不做动态注册，也不允许 I/O 进入 JIT
（契约见 `src/special_boundaries/README.md`）。

## 第 3 步验收：统一运行配置（input.json）

`test_step3_config.py` 覆盖：

- 默认值 / JSON / 显式命令行的合并优先级，显式判定不靠与默认值比较；
- 未知字段、算例不适用字段（如 Sod 的 `p_grad`）、CGNS 缺 `mesh.file`、CGNS 上只放行 `external_flow` 报错；
- `--no-*` 显式关闭、`time.cfl` / `--adaptive-dt` / `--cfl` 已拒绝、`--fp32/--fp64`；
- 输出前缀取网格文件名，以及在临时目录里 CLI 与 JSON 两条路径的 NPZ 逐位一致；
- 输出文件名为 `<前缀>-istep-00000001.npz` 形式，步号至少八位；`_meta.N` 记录实际 `grid.ni`，
  `_meta.Re/Ama` 记录实际物性；
- 四条 Step 0 用例的 JSON 参数与 CLI 参数逐项相等。

```powershell
cd D:\Desktop\ocfd2jax
python -m pytest opencfd_jax/experiment/test_step3_config.py -q
```

四条 Step 0 的 CLI 用例各有一份 JSON 配置，放在 `experiment/cases/`（`sod_1step`、`tg_10step`、
`poiseuille_5step`、`plate_1step`），同目录还有其他算例的配置；CLI 参数和 JSON 参数的对照表在
`test_step3_config.py` 的 `SAMPLES` 里（原来在 `step0_cases.py`，2026-12-02 随第 0 步的基准工具删除）。
`channel` 算例和 CFL 自适应早删了，它们的三份旧配置（`channel_1step.json`、`channel_small_100step.json`、
`sod_cfl_5step.json`）2026-12-02 删除。网格维数仍由命令行提供（JSON 明确不承载维数/边界开关）。
当时拿 JSON 重跑候选再比对的两个脚本 2026-12-02 也删了，命令留作记录：

```powershell
python opencfd_jax\experiment\run_step0.py --phase candidate_json --arg-source json
python opencfd_jax\experiment\check_step0.py --candidate opencfd_jax\experiment\candidate_json
```

验收结果（2026-11-18，本机）：`test_step3_config.py` 全部通过；`experiment/` 全量 100 passed。
旧 `channel_1step` 的输出名 `OCFD3d-Mesh-istep-00000001.npz` 仍由 `check_step0.py` 的
旧基准映射读取，但当前入口不再生成它。

## 第 3.5 步验收：计算方向命名

`test_step3_5_axes.py` 覆盖：

- `i/j/k`、`0/1/2` 与六侧 `i±/j±/k±` 的规范映射；旧轴名/面名被拒绝；
- `Grid` 只接受 `ni/nj/nk`；旧 `nx/ny/nz` 关键字、属性和只读视图已移除；
- `FaceBoundary` 只接受规范面名，`BlockMesh.face("x-")` 直接报错；
- 只保留 `fill_halos_i/j/k`、`fill_wall_j`、`fill_ev_wall_j`/`fill_ev_plate_j`；
  旧填充函数名和 `spatial_array_axis` 不再导出；
- `infile.grid_dims_ijk` 是唯一的网格尺寸读取入口；
- CLI `--ni/--nj/--nk` 入口；旧 `--N/--ny/--nz` 已移除。

```powershell
cd D:\Desktop\ocfd2jax\opencfd_jax
python -m pytest experiment/test_step3_5_axes.py -q
```

验收结果（2026-11-17，本机）：`test_step3_5_axes.py` 12 passed；
`test_step1_mesh.py + test_step2_boundary.py + test_step3_5_axes.py` 共 57 passed；
仓库 `tests/` 全量 99 passed、2 skipped、1 xfailed。`tests/` 目录按 `.gitignore`
不入库，导入迁移只保留在本地工作区。

新入口尺寸验证：

```powershell
cd D:\Desktop\ocfd2jax
python -m opencfd_jax.src.main --case sod --ni 16 --nj 4 --nk 4 --scheme UP7 `
  --dt 5e-4 --end-time 1.5e-3 --kstep-show 1 --kstep-save 1 --out-dir tmp_new
```

`Ak/Ai/As`、`Axx/Ayy/Azz` 仍是原码/物理度量键，不随计算轴改名；`dif_axis_map`
（平板 `(0,2,1)`）和 `DIF_BOUND` 六标志顺序未改。输出八位步号属于第 3 步，
不并入本步结论。

## 第 4 步验收：单块 CGNS/HDF5 结构网格

第 4 步的 `test_step4_cgns_reader.py`、`test_step4_cgns_adapter.py` 盯的几样，V1.0 计划
Step 3.5（2026-12-03）删旧读取器时并进了 `test_step6_reader.py` 的第 5 节，两个文件删了：

- fixture `Grid/fixtures/poiseuille_box.cgns` 的 `VertexSize=(16,16,8)`、`CellSize=(15,15,7)`、
  `Vertex` 坐标形状 `(nk,nj,ni)` 和四组同块 identity 1to1（`one_zone` 读）；
- zone 名空格归一化、找不到报错、不止一个 zone 又没给名字时不悄悄拿第一个；真实样例
  `Grid/samples/multi_hdf5.cgns` Zone 1 的原始读取（边条类型原样保留；样例不在时跳过）；
- 装配出来六面依次是周期、周期、壁面、壁面、周期、周期，度量的 `Ajac` 在均匀网格上等于
  解析值。

`test_step4n_farfield.py` 另覆盖通用 `FARFIELD` 的边界内点/鬼层写入、`Ev` 零梯度、
`build_execution` 的来流状态校验，以及 CGNS `BCFarfield` 到通用远场的适配（走正式的装配）。

```powershell
cd D:\Desktop\ocfd2jax
python -m pytest opencfd_jax/experiment/test_step6_reader.py `
  opencfd_jax/experiment/test_step4n_farfield.py -q
```

验收结果（2026-11-18，本机）：Step 4 + 4.n 四个文件 22 passed；`experiment/` 全量
110 passed。2026-12-03 删了 `test_step4_cgns_run.py`：CGNS 上的 `poiseuille` 不再做
（jisen 定），`poiseuille` 只剩内置网格。

当前未覆盖：`BCInflow*`/粘性壁面的执行、
CGNS `BCFarfield` 的 `BCDataSet` 来流参数、多块连接与翻转/轴交换、二维 zone、
`Rind`/`PointList`、以及仓库级 `tests/` 全量套件。
已知回归差异：`plate_1step` 的旧基准仍按“特殊回调后清零非周期鬼层”生成，新
“特殊回调最后覆盖”口径下 `check_step0 --only plate_1step` 为 FAIL（最坏
`cons_4 max=2.61e1`）；`poiseuille_5step`、`sod_1step`、`tg_10step` 仍逐位 PASS。
仓库级 `tests/` 仍有 8 个 collection error，均为旧测试导入 `solver.compute_dt`。
`Grid/samples/` 被 `.gitignore` 排除，真实样例测试在缺文件时自动 skip。

## 目录结构

```text
experiment/
  run_related.py          按主题分组跑测试：reader / config / library / multiblock / single / all
                          跑的时候缺省开持久化编译缓存（2026-12-09）：仓库里有三百多处"起算例"的调用点，
                          每处新建 jit 闭包都要重新编译，是全量耗时的主要来源。目录缺省在
                          ~/.cache/opencfd_jax/test-jax-cache；想关掉就设 JAX_ENABLE_COMPILATION_CACHE=false
  test_*.py               测试，每个恰好属于一组（test_run_related.py 盯着）：按步的验收测试，加上格式和物理的
                          单元测试（格式的精度阶、Sod 和 Taylor–Green 的解析解、守恒、粘性的收敛阶等，2026-12-01 从本地
                          tests/ 搬进来入库）
  step6_support.py        测试辅助：验收网格、等价单块参考、阈值与比较（第 6 步起，各组共用）
  step7_support.py        测试辅助：粘性通量的装配与分项
  compare_outlet_ghost.py、compare_supersonic_bl_stations.py   出口鬼层、超声速层流的对照，只读下面两个归档数据目录
  stretch_cgns_y.py       CGNS 的 y 向指数拉伸（testcgnstest_ystr.cgns 的来源）
  cases/                  配置样例：plate_cgns_step49.json、channel_small.in、第 0 步的 4 条 JSON（都在用）
  e1_outlet_ghost_20261123/、supersonic_bl_reference_20261123/   出口鬼层、超声速层流的对照数据（延期项的证据，入库）
```

`cases/` 里另外 7 份手工运行配置（`e1_outlet_*.json`、`plate_supersonic_laminar*.json`）和
`step49_eps_scaled_20261122/` 的 `round7_final.npz` 没有任何测试或脚本读，2026-12-12 删了
（git 历史里有）。

第 4.9 步的进度和交接记录、第 1 步前的任务书，2026-12-01 挪到了 `docs/archive/experiment/`；
第 4.9 步没人再读的中间数据挪到了工作区的 `archive/opencfd_jax_experiment_step49_2026-12-01/`
（仓库外）。
