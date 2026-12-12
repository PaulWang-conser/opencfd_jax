# OpenCFD-JAX 计算流程说明

这套代码用 **JAX + NumPy** 求解五个守恒变量的可压缩流动方程，提供 Sod 激波管、Taylor–Green 涡、Poiseuille 槽道流、平板边界层和 `external_flow` 五个命令行算例。代码包含无粘通量、可选粘性项、物理边界、体积力、三阶 Runge–Kutta 时间推进和 NPZ 存盘（激波选择性滤波已于 2026-11-23 删除）。CGNS/HDF5 结构网格（一个 zone 或多个）只在 `external_flow` 上接入，无粘和粘性都支持，单进程（7.1.1、7.1.2）；`channel` 不再是命令行算例，只保留为内部壁面库。

阅读时只需要先记住一条主线：



```
命令行参数
   ↓
runner.py：选网格（内置网格还是 CGNS 网格）、建算例（cases.py）、装配、启动信息、续算、预热
   ↓
multiblock.py：右端项 L(Q) = 无粘项 + 粘性项 + 源项，单块和多块共用一套
   ↓
advance.py + solver.py：显式固定 dt + SSP-RK3 时间推进
   ↓
io.py：只保存物理内区的原始变量 NPZ
```



***

## 1. 先跑一个最简单的算例

依赖：Python、JAX、NumPy。

在**工作区根目录** `D:\Desktop\ocfd2jax` 下运行：



```
python -m opencfd_jax.src.main --case sod --ni 256 --scheme UP7 --dt 1e-3 --end-time 0.2
```

当前目录结构中，源码包名是 `opencfd_jax.src`，所以不要写成 `python -m opencfd_jax.run`。

计算结果默认写到当前目录的 `output/`。例如：



```
output/sod-istep-00000050.npz
output/sod-istep-00000100.npz
...
```

输出文件名以 `-istep-` 加至少八位步号结尾。历史 JAX 基准已从工作区删除，不再用于验收。

每个保存步写一个检查点，到达终止时间的那一步也写。文件里每块一个数组，键是 `b` 加块号
（单块只有 `b0`，多块是 `b0`、`b1`……），形状 `(5, nk, nj, ni)`：第一根轴依次是原始变量
ρ、u、v、w、T，空间轴按 `(k, j, i)` 排，i 最快；只有内区，各块用自己的形状；dtype 是 float32
或 float64。格式版本 1（2026-12-12 固定）另有三项：

- `_meta`：一个 JSON 对象（UTF-8 字节存成 uint8 数组）。必备项：`format_version`（1）、`t`、`step`、
  `dt`、`case`、`scheme`、`gamma`、`Re`、`Ama`、`Ref_T`、`Pr`、`viscous`、`vis_order`、`precision`、
  `precision_plan`、`state_representation`、`mesh`、`mesh_identity`。按需才有：`N`（单块）、
  `statistics`、`digitalfilter`。`mesh` 里内置网格记格式、zone（空串）和尺寸，CGNS 网格只有格式和文件。
- `_blocks`：块清单，编码同 `_meta`。每块的块名（CGNS 是 zone 原名，内置网格是 `b0`）和尺寸；多块
  网格旁边有旁记并且与网格对得上时，还记等价单块的全局顶点数和各块的起止下标。只有一块的 CGNS
  网格不读旁记，清单里只有块名和尺寸（2026-12-03 起，V1.0 计划 Step 3.5）。版本 1 的文件一定有这一项。
- `mesh_identity`：CGNS 网格记 `{"sha256": ..., "zones": ...}`——按文件顺序取各 zone 的名字、顶点数、
  单元数、三份坐标的字节和 1to1 连接算出来的 SHA-256（边条不算在内）；内置网格没有坐标，记 `null`。

按需才有的数组：`_mean{块号}`（时间平均的累加和）、`_comp{块号}`（FP32 补偿项）、`_df_` 开头的三个
数组（数字滤波入口的状态）。`_meta` 里没有 `format_version` 的是 2026-12-12 以前写的旧文件，按旧规则
读，续算时提示一句；记了别的版本号的文件读不了。

版本 1 的文件读的时候逐项核（2026-12-12 收紧）：`_meta` 和 `_blocks` 都是一维的 uint8 数组；`dt` 和
物性五项是正的有限数，`t` 是有限数，步号是非负整数；`mesh` 是内置网格（带 `file`、`zone` 和三个正整数
的 `size`）或 CGNS 网格（带 `file`），CGNS 网格的 `mesh_identity` 一定记着，内置网格是 `null`；
`state_representation` 的状态是 `fp64`、`fp32`、`fp32+comp-fp32` 之一，和 `precision`、`precision_plan`
对得上；块清单里每块有非空的名字和三个正整数的尺寸，块名不重复；块数组的键名正好是 `b0`、`b1`……
（`b00` 算重复的块号）；`_mean` 和 `_comp` 前缀的键归各自的读取函数管，块号同样从 0 起连续。写入口不让
写出版本 1 的 CGNS 检查点却不带网格身份的文件。同一份 NPZ 里重名的成员在取值以前就拒（`np.load` 取最后
一份，读到的值和文件名对不上，sol 第 53 轮）；`_meta` 和 `_blocks` 的 JSON 里同一对象内重复的键也拒
（`json.loads` 取最后一个，sol 第 54 轮）。更早的 `cons_0` 到 `cons_4` 文件自己记的 `gamma`、`Ama`
逐项核：`gamma` 大于 1、`Ama` 是有限的正数、算出来的 `Cv` 有限且为正，坏值报带路径的 `CheckpointError`
（坏值和缺项混在一起时坏值先拒）；确实缺项才用这一次的物性并提示。

开了 `output.rolling_plt`（命令行 `--rolling-plt`，缺省关）时，每个保存步存完 npz 还会在同一个
目录写一张 Tecplot 的 `<前缀>-field.plt`，每次替换上一张：一块一个 zone，变量依次是 x、y、z、ρ、
u、v、w、T、p、Ma（p = ρT/(γ·Ma∞²)，Ma = Ma∞·|V|/√T），一律 float32。先写临时文件、写完才
替换；写失败就停算，这一步的 npz 留着，旧的 plt 不动。只有 CGNS 网格能写，内置算例开了报配置
错误（2026-12-04 起，V1.0 计划 Step 4）。编码器在 `src/tecplot.py`，离线转换脚本
`outputest/snapshot_to_plt.py` 用的也是它；那个脚本只转一块的检查点，坐标靠它找得到的
`OCFD3d-Mesh.dat` 或内置的槽道网格解析式，要在装了 `opencfd_jax` 的环境里跑。

切片保存在配置组 `collection` 里（2026-12-04 起，V1.0 计划 Step 5）：`N_coll` 是切片的种类数，每种
一份块号和区间，写在列表 `slices` 里，每项 `iblk`、`ib`、`ie`、`jb`、`je`、`kb`、`ke`；四个键要一起给。
块号从 0 起（块的顺序），下标从 1 起的闭区间，只数内区。取片的目标时刻是 `time_coll`、
`time_coll + stridecoll·dt`、`time_coll + 2·stridecoll·dt`……每一步算完，看这一步实际到达的时间越过了下一个
目标没有，越过的那一步把每种各取一片，一直取到算完，没有总片数的上限；按实际到达的时间判，末步被截短也
不会提前取片；`time_coll` 写 0（或者小到可以当成 0）的时候，第一片在第 `stridecoll` 步，不是第一步。
每片一个文件 `<前缀>-slice-<种类号>-<八位步号>.npz`（种类号从 0 起）：`slice` 是这一片内区的
原始变量 (5, kj, ji, ii)，精度跟着算例；`_meta` 记步号、时间、步长、种类号、块号、块名和区间。读回用
`numpy.load`（或 `io.load_npz`）。不另存状态，续算时接着取，续算的配置要保留同一份 `collection`；正好停在
某个取片步上时，那一步可能已经写出了前面几种、后面几种没有，从那一步的检查点续算不会补取。块号和区间在
启动时对着这次的块核，错了报带出处的配置错误。写失败就停算，报错里带着是哪个文件；先写临时文件、写完才
换成正式的文件名。

时间平均在配置组 `statistics` 里（2026-12-04 起，V1.0 计划 Step 6）：`istride` 是几步采一个样本，
`time_mean` 是从什么时候开始采，两个键一起给。全局步号能被 `istride` 整除、且时间过了 `time_mean` 的那一步采
一个样本。只做时间平均，不做空间平均，也不做 RMS：结果是每块一个平均场 ρ、u、v、w、T，内区，形状同检查点。
存检查点的步写一次 `<前缀>_FILEm.npz`（前缀同检查点），就是那张检查点里的和除以样本数，没采过样本的存盘步
不写；布局同检查点，读回也用 `io.load_checkpoint`：`b0`、`b1`… 是各块的平均，精度跟着算例；`_meta` 记检查点的
步号、样本数、首末样本的时间、`istride`、`time_mean`。先写临时文件、写完才替换，写失败就停算。和在显卡上
累加，不出显卡，精度跟着算例（FP32 的算例直接用 float32，不转 float64）。续算默认接着平均：累加状态存在检查点里（开了统计的
运行写的检查点，每块多一个和，`_meta` 里多一节 `statistics`），从任何一张检查点续算都接得上；没开统计时写的
检查点里没有这一项，就从零开始，启动时提示一句；反过来，检查点里有累加状态而这次没配 `statistics`，也提示
一句（这次写出的检查点不再带它）。要重新平均，在 `time` 里给 `resetmean: true`（只在续算时才有意义）。开着
统计时检查点差不多大一倍（每块多一个和，精度同场）。

读回用 `io.load_checkpoint(path)`，把各块的数组拼回等价单块的内区用 `io.assemble`。
记了格式版本的文件按版本核：版本号不是 1、缺必备项、类型或取值不对、没有块清单、块的数组不是
float32/float64，都当坏文件报错。更早的单块检查点都读得出来，也能续算：2026-12-12 以前写的
（`_meta` 里没有 `format_version`），包括 2026-12-03 以前写的单块 CGNS 检查点（`_meta.mesh` 里
带 zone 和尺寸，带或不带块清单）、键是 `cons_0` 到 `cons_4` 的最早那一种。最后这一种是守恒量，
优先用它自己 `_meta` 里记的 `gamma` 和 `Ama` 换成原始变量（跨物性迁移时解出来的初态和新式布局一致），
没记才用这一次的物性，并提示一句。

续算用 `--restart 检查点`，JSON 里是 `time.restart`。步号和时间从检查点接着算，保存和
显示按累计的步号触发；其余配置以这一次为准。启动时核对网格和物性：算例名，每个 zone 的名字和
顶点数，文件里记了网格格式的连格式一起核，网格身份（坐标和 1to1 连接的 SHA-256，2026-12-12 起），
物性（gamma、Re、Ama、Ref_T、Pr）；对不上报一行配置错误。检查点读不了、单块和多块的给反了，报一行
初始化错误。这次的输出会把那张检查点覆盖掉时（它被改过名，文件名里的步号比它记的大），也报
配置错误。检查点没记的项——旧的 zone 名和另外两维、2026-12-12 以前的网格身份、没记的物性——提示
没核对到，照常续；没记格式版本的提示按旧规则读；格式版本 1 的 CGNS 检查点不记网格身份是坏文件（写入口
就拦住）。身份或物性对不上时默认报配置错误；有意迁移（比如
拿同一份场换 Re 接着算）才给 `time.restart_allow_mismatch: true`（命令行 `--restart-allow-mismatch`），
放行并在启动提示里写明对不上的项。放行的迁移有两处跟着变：开着时间平均时默认接着平均并提示（给
`time.resetmean` 才从零开始）；补偿档下网格或 Cv（gamma、Ama）变了，检查点里的补偿项清零并提示。
检查点里的状态有 NaN、Inf、非正密度或非正温度也报初始化错误（2026-12-12 起）。
续算的起点以初场 `cons0` 为底，只把内区换成
检查点的值。检查点不记边界函数，也不记源项（1.5）：要复现同一站的结果，续算时传等价的 `source`；
开新站可以换。程序不核对这一项。边界类型、入口配置、源项和数值格式（格式、步长、粘性开关和阶数）
同样不记在检查点里，续算时以这一次为准，可以改。
开着时间平均时，检查点里的累加状态也读回来，续算接着平均（见前面“时间平均”）；累加状态的数组
块号要从 0 起连续，`statistics` 一节的样本数是正整数、首末时间是有限数、累加和的块数、形状对得上、
是 float32 或 float64 并且全部有限，不合的报配置错误并提示 `time.resetmean`（给了它或这次没配统计就不拦）。
启用统计且没给 `resetmean` 时，这一节和全套 `_meanN` 数组必须成对出现（只有一节、没有数组的不悄悄从零开始；
显式写 `"statistics": null` 也算有这一节，写入口从不写 null），首末样本的时间还要落在 0 和检查点自己的时间
之间（sol 第 53、54 轮）。

**坏状态、坏网格和写盘保护**（2026-12-12 起）：

- 状态有 NaN、Inf、非正密度或非正温度就不让它跑下去：起点的状态（初场或续算重建出来的）在启动时查——
  先转成目标精度，再查实际交给求解器的那一份内区，然后才报 CFL、预热、推进（FP64 下合法、转成 FP32
  后内能归零的状态在这里拦住）；存盘前和统计累加前各查一次（存盘的步查主机上的原始量，只采样的步查
  显卡上那一份）。守恒量那一遍在显卡上、按实际推进的精度核通量分裂要算的那一份热力学（`schemes.split_thermo`：
  动能和按 `u*u + v*v + w*w` 的顺序算，压力和声速必须有限、压力必须为正）——检查的求值顺序必须和通量分裂
  一样、并且在显卡上算，归约平方和或主机上的算法在极低内能的点上会放过让通量分裂算出 NaN 的状态
  （sol 第 53 轮）。x64 关着的整链 FP32、混合精度的两个策略、状态本身是 FP32 的情况都在这份精度下核。
  查到就报错，带块名、步号（存盘和统计那两处）和第一个坏点的下标与值；守恒量那一处打印内能密度
  `rho*e`（原始量的那一处打印 `T`），FP32 的通量链拦下的另带 `in float32: …`。
  存盘前还把将写出的 `bN` 按续算的口径重建一遍再查一遍（先查后原子替换）：写出去的原始量按同一物性
  重建后恢复不出内能的状态，同策略的续算会在启动检查里拒它，写出去就是一张自己续不上的检查点。
  坏状态不写进检查点、不进累加器；补偿项里有非有限值也不写进检查点。诊断行里的 `nan = True` 现在
  Inf 也算。
- 网格退化或折叠在装配时报错，带块名和第一个坏点：内区的坐标或 `J` 不是有限数、`J` 为 0、`1/J` 在
  度量的精度下不是有限数、一块里 `J` 变号；再查单元局部几何（节点差分的 `J` 查不出局部的重合和翻转）——
  内区相邻的两个点不能重合，每个单元中心处三个方向的平均棱向量的混合积不能是 0（零体积），也不能和
  这一块的方向相反（局部翻转）。只用"是不是有限数、是不是 0、符号"判断，没有绝对阈值，薄而有效的
  拉伸网格照样通过。
- 主检查点先写同目录的临时文件、写完才替换：写到一半失败不会留下正式名字的坏文件，也不会毁掉同名的
  好文件。

`time.restart` 有两条规则。写空字符串等于没给，和 `--restart ""` 一样从头算。读 JSON 时
只把它的相对路径解析出来，不核对文件在不在：命令行给了 `--restart` 时以命令行的为准，
JSON 里那一个不看；合并以后只核对最终生效的那一个，不存在时报配置错误，原因里写它是
命令行给的还是 JSON 给的。别的路径字段（`mesh.file`）不是这样，读 JSON 时就核对。

阈值内一致有前提：两边是同一套数值配置（格式、步长、粘性、物性、边界），并且走过的步长
序列相同。末步会按剩余时间截短，所以每一站的 `end_time` 取 dt 的整数倍（末步才不截短），并在保存步切开。比如
一口气跑 100 步、每 50 步存一次，与先跑 50 步、再从第 50 步的检查点续到第 100 步，
两边的结果在阈值内，阈值与 7.1.2 的验收相同。带特殊边界脚本的运行不保证，启动时提示
一句。float32 不在验收范围内。

程序默认使用 FP64。常用控制参数：



| 参数                        | 含义                                                      |
| ------------------------- | ------------------------------------------------------- |
| `--case`                  | 算例：`sod` / `tg` / `poiseuille` / `plate`（内置网格）、`external_flow`（配 CGNS 网格，单块和多块）；`channel` 只保留为内部库    |
| `--ni --nj --nk`          | 内置网格 i/j/k 方向内区离散点数，缺省 256/64/4；配 CGNS 网格不能显式给（7.1.2） |
| `--mesh-format`           | `builtin`（默认）或 `cgns`；只给 `--mesh` 时自动推断为 `cgns`       |
| `--mesh`                  | CGNS/HDF5 文件路径；一个 zone 和多个 zone 走同一个入口（7.1.2）       |
| `--cgns-zone`             | 只读文件里这个名字的 zone（两头的空白、名字里的连续空格不算），按一块的网格走；不给时读全部 zone          |
| `--flux-scale`            | CGNS 网格必填（单 zone 也一样）：三轴参考尺度 `SX SY SZ`，取法见 7.1.2；对应 JSON 的 `numerics.flux_scale`   |
| `--scheme`                | 无粘重构格式，默认 `WENO7`                                       |
| `--dt` | 固定时间步长，**必填且必须为正的有限数**；CFL 自适应已删除。启动时报告对流 CFL 数，只报告，不改步长 |
| `--inflow-profile` | 入口剖面文件（OCFD 1D 格式）。`external_flow` 的网格有入口面（`BCInflow`）时必须给，没有入口面时不能给；内置的 `plate` 可以不给。对应 JSON 的 `boundary.inflow_profile`（内置 `plate` 是 `case.inflow_profile`） |
| `--end-time`              | 终止物理时间，缺省 0.2，要是正的有限数；到达即停，那一步存盘      |
| `--viscous`               | 对 Sod、Taylor–Green、平板启用粘性项；Poiseuille 始终计算粘性项；多块（`external_flow`）也可以，导数取 `CD6` 或 `CD8`（7.1.2） |
| `--vis-order`             | 粘性导数格式：`CD6` 或 `CD8`；多块下粘性打开时两种都放行                 |
| `--Re --Ama --ref-t --pr` | Reynolds 数、参考 Mach 数、有量纲参考温度和 Prandtl 数                 |
| `--kstep-show`            | 每隔多少整步打印一次诊断；必须是正整数                           |
| `--kstep-save`            | 每隔多少整步保存一次；必须是正整数；到达终止时间的那一步也会保存           |
| `--rolling-plt`           | 存完 npz 顺手写一张 `<前缀>-field.plt`（Tecplot 二进制，一块一个 zone，float32）；只有 CGNS 网格能用；JSON 键 `output.rolling_plt` |
| `--restart`               | 从这张检查点续算；不给或给空字符串，就从初始场算起                     |
| `--restart-allow-mismatch` | 续算时检查点的网格身份（坐标、1to1 连接）或物性和这一次对不上也放行，缺省关；结构（算例名、zone 名、尺寸、网格格式）照样核。对应 JSON 的 `time.restart_allow_mismatch` |
| `--out-dir`               | 输出目录，默认 `output`                                        |
| `--fp32`                  | 改用 FP32，主要用于性能测试；逐点验证建议保留默认 FP64                        |

查看全部参数：



```
python -m opencfd_jax.src.main --help
```

### 1.1 用 `input.json` 统一配置（第 3 步）

`src/input.json` 是一份标准的配置：算例 `external_flow` 配一块单板的单块 CGNS 网格，网格用仓库里的 `Grid/testcgnstest.cgns`，
WENO7 加 CD8 的粘性项，跑一步。在工作区根目录下直接用它：

```powershell
python -m opencfd_jax.src.main --config opencfd_jax/src/input.json
```

要改参数，在命令行上覆盖，或者复制一份再改。JSON 里的相对路径相对 JSON 所在的目录，
所以它的 `output.dir` 写 `../../output`，和命令行缺省的 `output/` 是同一个地方。每张 CGNS 网格都要给
`numerics.flux_scale`，这块网格是 `1521 3861 3861`，见 1.4。

`--config path/to/input.json` 可以一次给出运行参数；命令行仍是最高优先级，不写
JSON 的字段保持程序默认值：

```powershell
python -m opencfd_jax.src.main --config opencfd_jax/experiment/cases/sod_1step.json
```

JSON 分十组，另有顶层的两个单值字段：

| 组 | 字段 |
|---|---|
| `case` | `name`；内置网格的 `plate` 用的 `inflow_profile`（可以不给）、`p_grad`、`forcing_work`、`plate_x0`、`plate_x1`、`plate_h` |
| `mesh` | `format`（`builtin`/`cgns`）、`file` |
| `boundary` | `aoa`、`aoss`（自由来流的攻角、侧滑角，单位是度，缺省 0）；`wall_temperature`（壁面的无量纲温度，`external_flow` 必须给）；`inflow_profile`（入口剖面文件，网格有 `BCInflow` 面时必须给，见 1.3）；`inflow`（入口的模式：`profile` 是定常剖面，缺省；`digital_filter` 是数字滤波的湍流入口，见 1.3）；`outlet_ghost`（出口状态鬼层，`keep` 是缺省，`copy` 是零梯度）；`farfield_band`（远场侧是否开单侧差分带，布尔，缺省 `false`，只有 CGNS 网格能给，见 7.1.1）。这几项只有 JSON 能给，命令行没有对应的选项（入口剖面另可以用 `--inflow-profile`） |
| `physics` | `Re`、`Ama`、`ref_t`、`pr`、`tw`（内置网格的 plate 用的壁温，缺省与来流同温） |
| `numerics` | `scheme`、`vis_order`、`viscous`、`flux_scale`（CGNS 网格的三轴参考尺度，每张都要给，见 1.4）；`precision_plan`（混合精度策略，缺省 `state-fp32-compensated`，见下）；`compile_cache`（持久化编译缓存，缺省 `false`）、`compile_cache_dir`（缓存目录，缺省 `<output.dir>/jax-cache`，见 1.6） |
| `time` | `dt`（必填）、`end_time`、`restart`、`resetmean`、`restart_allow_mismatch`（续算时网格身份或物性对不上也放行，缺省关） |
| `output` | `dir`、`kstep_show`、`kstep_save`、`rolling_plt` |
| `collection` | `N_coll`、`time_coll`、`stridecoll`、`slices` |
| `statistics` | `istride`、`time_mean` |
| `digitalfilter` | `target`、`seed`（`inflow` 写 `digital_filter` 时必给）；`temperature`、`u0`、`period`、`initial`（可选，缺省 0、1、不给和 0）；`inflow` 写 `profile`（或者不写）时这一组不生效，留着不报错（组内已给的各键照自身的规则校验） |

顶层的两个单值字段是 `precision`（`fp64` 或 `fp32`）和 `specificboundary`
（`src/special_boundaries/` 下的脚本名，与 plate、channel 互斥；单块和多块都能配）。

**混合精度**（`numerics.precision_plan`，V1.0 计划 Step 8 精度专项）。启动信息里有一行
`precision-plan=<策略名>`：

- `state-fp32-compensated`（缺省，jisen 2026-12-11 定）：通量链 FP32，状态本身也存 FP32，另带一份
  FP32 的补偿项（表示值 = 状态 + 补偿项）。RK3 三个阶段改写成增量形式（`q1 = q + dt·du1`、
  `q2 = q + ¼·dt·(du1 + du2)`、`q3 = q + dt·((du1 + du2)/6 + (2/3)·du3)`），增量在 FP64 里累加后
  一次舍入回 FP32：常状态（右端项恒为 0）逐位保持，小于半个 ulp 的增量跨步攒在补偿项里、不被吞掉。
  右端项只读 FP32 的状态。压力、温度、内能恢复、统计累加、度量和几何留 FP64。检查点多写每块一个
  补偿数组 `_comp{块号}`（内区），`_meta` 里记 `precision_plan` 和 `state_representation`（版本 1；状态按实际的
  dtype 记：`fp64`、`fp32`（整条链 FP32）或 `fp32+comp-fp32`）；
  续算按记下来的表示恢复，策略和检查点不一致时提示，不静默改精度。这个策略要求 x64 开着，不能和
  `precision: fp32` 一起用（增量要在 FP64 里累加）；FP32 的运行（`--fp32` 或 `precision: fp32`）没显式
  给策略时退回 `fp64`，整条链都用当前精度。
- `fp64`：整条链都用当前精度（x64 开着时就是完整的 FP64）。
- `flux-fp32`：状态、RK 阶段组合、增量、时间和统计保持当前精度（x64 开着时是 FP64），只有通量链
  （分裂通量 → 界面重构 → 面差分 → 黏性通量 → 散度）降到 FP32，右端项 `du` 明确舍到 FP32。

**已验的工况（V1.0 的精度支持表，2026-12-12 整理）**。缺省策略 `state-fp32-compensated` 和对照的
`flux-fp32` 只在下面这些工况上有验收记录，发布只承诺这些。平板 CGNS `Grid/testcgnstest_ystr.cgns`
（100×40×40，y 向拉伸），入口 `Grid/testcgnstest-inlet-const.dat`，壁温 1，Re=1000，Pr=0.72，
`flux_scale` (1521, 3861, 3861)，固定步长按初场的对流 CFL 定：

| 工况 | 格式 | Mach | 远场单侧带 | 起始 CFL | dt | 步数（终点 t） | 检查点 | 续算 | 参考 |
|---|---|---|---|---|---|---|---|---|---|
| M5 短跑 | WENO7 + CD8、CD6 | 5 | 关 | 0.15 | 0.0125685 | 1592（20.009） | 末步落盘（25/50/75% 是内存采样） | 无 | 同网格 FP64；细参考 199×79×79 FP64 3245 步 |
| M5 短跑 | UP7、WENO5、NND2 各配 CD6、CD8 | 5 | 关 | 0.15 | 0.0125685 | 1592（20.009） | 末步 | 无 | 同上 |
| M5 长跑 | WENO7 + CD8、CD6 | 5 | 关 | 0.15 | 0.0125685 | 15913（200.003） | 末步 | 无 | 同网格 FP64；细参考 32449 步 |
| M10 短跑 | WENO7 + CD8 | 10 | 开 | 0.1 | 0.0091827 | 2179（20.009） | 末步 | 无 | 同网格 FP64；细参考 8713 步 |
| M10 长跑 | WENO7 + CD8 | 10 | 开 | 0.1 | 0.0091827 | 21780（200.0） | 5000、10000、15000、20000、21780 | 从 15000 步（t≈137.74）续到末步 | 同网格 FP64；细参考 87120 步（CFL 0.05，从 40000 步续算） |

判据两条，都要过——这一句只对两套判据都测过的工况成立：WENO7 的 M5 CD8/CD6 短跑和长跑、M10 CD8 短跑和长跑；
其余工况只测了方案 ①（见下面「实际覆盖」）。已接受的超线例外一条：M10 长跑的主体区 P99.5 两个候选都超线
（补偿档 5.62e-2、`flux-fp32` 5.13e-2，门槛 5e-2），按 jisen 2026-12-11 的决定单列为例外记录，门槛不改。

- 方案 ①（主判定）：每一项 `E_mp ≤ k·E_64 + F`（短跑 k=1.25，长跑 k=1.5）。`E_mp` 是候选和**限制到粗网格
  位置的细网格 FP64 参考**的差，`E_64` 是粗网格 FP64 和同一份细参考的差（网格离散误差），`D` 是候选对
  **同网格 FP64** 的直接偏差。`F` 是保底阈值：短跑压力 2e-4、场量 1e-4、内能 2e-4、壁压 5e-4、Cf 5e-3；
  长跑压力 1e-3、场量 5e-4、内能 1e-3、壁压 2e-3、Cf 2e-2（壁压和 Cf 是短跑的四倍，其余是五倍）。展向
  `w` 用绝对门槛 `max(10·‖w64‖∞, 0.002)`（短跑）、`max(20·‖w64‖∞, 0.01)`（长跑）。红旗 `D > 0.1·E_64`
  （`E_64` 为 0 而 `D > 0` 也报）只报不否决。所读检查点全部有限，密度和温度为正。粗网格和细参考的终点
  时刻有小差（M5 短跑 20.0091 对 20.0008，M5 长跑 200.0029 对 200.0020，M10 短跑 20.0092 对 20.0023），
  记录里照实写了两个时刻。
- 固定关注区的压力直接偏差（方案 ②；同网格、同一时刻对 FP64，体积权重 1/|Ajac|）：全域 RMS 2e-2、壁面
  最大差 5e-3（都按 p∞ 归一化）；下游主体区 P99.5 5e-2、主体区最大值 M5 5e-2、M10 2e-1（按 max(|p64|, p∞)
  局部归一化）。M10 长跑的主体区 P99.5 两个候选都超线（补偿档 5.62e-2、`flux-fp32` 5.13e-2，门槛 5e-2），
  按 jisen 2026-12-11 的决定单列为已接受的例外记录，门槛不改。

实际覆盖按归档如实记：方案 ① 的场量行 M5 短跑八种格式组合两个候选都有；M5 长跑 WENO7 CD8/CD6 两个候选都有
（补偿档 `m5_long/plan1_long_state-fp32-compensated.txt`；对照的 `flux-fp32` 在
`centered_offline/logs/plate_long_plan1_all_candidates.log` 第 39–59 行）；M10 短跑、中途、长跑和续算末态
两个候选都有。方案 ① 的壁压和 Cf 两行只有 WENO7（M5 CD8/CD6 短跑两个候选、长跑两个候选——`flux-fp32` 的
两行在同一份日志第 60–71 行，M10 短跑和六组两个候选）；红旗只有 M10 六组有；方案 ② 的固定关注区复核表
只覆盖 WENO7。`experiment/step8_precision_m5.py` 不存中间检查点，25%/50%/75% 三处是内存采样，只有末步落盘。

没有验收记录、发布不承诺的：M2（周期光滑熵波和 Euler 涡旋，WENO7 无粘，CFL≈0.2）上的混合精度——
`flux-fp32` 在涡旋上实测有 1e-2 量级、不随网格加密下降的系统偏差（2026-12-09），补偿档修完以后没有
重跑 M2；激波、湍流、别的 Mach 数和别的网格。记录在仓库外的
`archive/opencfd_jax_step8_precision_band_2026-12-10/`。
- 续算的表示策略（三个计划通用）：检查点存内区原始量。`fp64` 和 `flux-fp32` 的状态是 FP64，原始量
  往返不逐位可逆（实测内能相对差约 1.8e-16、温度约 2.4e-16），所以续算的起点和连续跑不逐位相同；
  `state-fp32-compensated` 在已验的同策略续算用例里（M10 中途续算、单块 Sod 续算），状态和补偿项与
  连续跑逐位相同；检查点存的是原始量，读回时重建 FP32 守恒状态，这不是通用保证。检查点记的
  `precision_plan`、`state_representation`（状态和版本）和这次运行不一样时，启动会提示；检查点里的
  补偿项在不用它的计划下会被丢掉，也提示。读回来的补偿项按块号配对：键名必须是 `_comp0`、
  `_comp1`…… 连续无缺号（`_comp00` 这种写法算重复的块号），每个数组是 FP32 且全部有限；不合
  这些的报 `cannot restart from the checkpoint`，不把别的块号的数组静默配给这一块。这几条只在
  这次运行要用补偿项时查；不用它的计划续算时只提示丢掉，不因为补偿项不合格而拒绝启动。
- 旧检查点（没记 `precision_plan` 的）按这次的策略续算：缺省是混合精度，状态读回来落成 FP32、
  补偿项从零起，和原来一路 FP64 接着算的结果不再相同；启动会提示检查点没记策略（它的策略未知）、
  这一次按 `state-fp32-compensated` 重建 FP32 守恒状态，缺补偿项另有一句 `holds no compensation term`。
  要接着按 FP64 算就在 `input.json` 里写 `"precision_plan": "fp64"`（x64 开着）。

**两层精度别混。** x64（JAX 的 float64）是第一层：`--fp64` / `--fp32` 或顶层的 `precision` 管它，缺省开着。
策略（`numerics.precision_plan`）是第二层，缺省是 `state-fp32-compensated`。所以光给 `--fp64` 只管了第一层，
整条链还是缺省的混合精度；**完整的 FP64 要 x64 开着并且在 `numerics` 里写 `"precision_plan": "fp64"`**。
`--fp32`（或 `precision: fp32`）没显式给策略时退回 `fp64`，整条链都是 FP32。

优先级：程序默认值 → JSON → 显式命令行。显式与否由“参数是否出现在命令行”判断，
不靠与默认值比较。需要显式关闭 JSON 里的布尔项时用 `--no-viscous`。
`time.cfl`、`--cfl`、`--adaptive-dt` 均已删除；运行必须给出固定 `dt`。

网格文件名决定输出前缀：给了 `--mesh`/`mesh.file` 就用文件名去最后一个扩展名
（`OCFD3d-Mesh.dat` → `OCFD3d-Mesh-istep-00000001.npz`），否则用算例名。JSON 内相对
路径按 JSON 所在目录解析，命令行路径按当前工作目录解析。

`channel` 的 `.in`、场文件和旧 `OCFD3d-Mesh.dat` 入口已从 CLI/JSON 删除；`channel.py`、
`infile.py`、`mesh.read_ocfd_mesh/read_ocfd_field` 只保留为内部库和旧测试依赖，不再从正式入口进入。
CGNS 路径只用于 `external_flow`（`poiseuille` 的 CGNS 分支 2026-12-03 删了，只剩内置网格）：
`mesh.file` 指向 HDF5/CGNS 文件，`mesh.format="cgns"` 可由
`file` 自动推断；`VertexSize` 是离散点数，`CellSize` 只校验 `+1`，不做全局八点平均。未知字段、
不属于当前算例的字段、`CellCenter`、`Rind>0`、`PointList`、二维 zone 和单侧对称面都会在启动前
或 reader 中报错。CGNS 网格都走同一个入口（7.1.2）：只放行 `external_flow`，都要给
`numerics.flux_scale`；`--cgns-zone` 只读名字对得上的那一个 zone，按一块的网格走。

### 1.2 在 WSL 的 GPU 上运行

以后的计算都在 WSL 的 GPU 上跑。环境（2026-11-26 建好，Ubuntu 24.04）：先装
`python3.12-venv`，建虚拟环境 `/root/venv-jax`，再装 `jax[cuda13]==0.12.1`、`numpy==2.5.5`、
`h5py==3.16.0`、`scipy==1.18.1`、`pytest==9.2.0`，版本和 Windows 的 `.venv` 相同。

```
/root/venv-jax/bin/python -c "import jax; print(jax.devices())"     # 应当打印出一块 CudaDevice
```

工作区在 WSL 里是 `/mnt/d/Desktop/ocfd2jax`。命令和 Windows 上的一样，只是把
`.venv/Scripts/python.exe` 换成 `/root/venv-jax/bin/python`：

```
cd /mnt/d/Desktop/ocfd2jax
/root/venv-jax/bin/python -m opencfd_jax.src.main --config opencfd_jax/src/input.json
```

跑测试前要关掉显存预分配。测试里有 16 处另起进程跑命令行入口，父进程把显存占满以后，
子进程起不来：

```
XLA_PYTHON_CLIENT_PREALLOCATE=false /root/venv-jax/bin/python -m pytest opencfd_jax/tests/ opencfd_jax/experiment/ -q -p no:cacheprovider
```

GPU 和 CPU 的结果不逐位相同，差在舍入量级（一步下来密度、温度的最大相对差约 5e-16），
因为两边的浮点运算顺序不同。测试里和 CPU 存下的数据比的那些断言，在 GPU 上按验收的
阈值比；同一台设备上算出来的两份结果（CPU 也好、GPU 也好）照旧逐位比。入口是
`experiment/step6_support.py` 的 `exact`。只检验 FP64：状态是 FP32 的调用方式，在 GPU 上不和
存下的值比。

GPU 上第一次编译比 CPU 慢得多（plate 的 CGNS 网格 15～17 秒，和网格大小基本无关，CPU 约
3 秒），编译完以后每步约 0.04 秒（FP64；CPU 约 0.29 秒）。全量测试在 GPU 上单独跑约 100
分钟（2026-12-09 实测）。不要和 CPU 上的全量同时跑：这一遍自己就占约 10 GB 内存，同时跑
会把机器的内存挤爆。

### 1.3 用自己的 CGNS 网格：边条和来流怎么设

以后用的都是自己导出的 CGNS 网格（Pointwise 导出的也行），算例名写 `external_flow`，单块和
多块都是它。边条分两处写：CGNS 文件说每个面是什么类型，`input.json` 说自由来流、入口剖面和
壁温各取什么值。

**CGNS 文件里写类型。** 单块网格的一个面只能有一条边条，六个面都要有边条盖满。程序认这几种：

| CGNS 里的类型 | 当作 | 怎么赋值 | `input.json` 里要给什么 |
| --- | --- | --- | --- |
| `BCInflow` | 入口 | 边界点和外面四层鬼胞都写成入口剖面上的值 | `boundary.inflow_profile`，必须给 |
| `BCWall` | 壁面 | 壁面点按无滑移、等温写；壁面旁的四层用单侧差分公式 | `boundary.wall_temperature`，必须给 |
| `BCFarfield` | 远场 | 最外面一层内点写成自由来流 | 自由来流：`boundary.aoa`、`boundary.aoss`，不给就是 0 |
| `BCOutflow`、`BCExtrapolate`、`BCOutflowSubsonic` | 出口 | 不赋值，见下面“出口” | `boundary.outlet_ghost`，可以不给 |
| `BCOutflowSupersonic` | 无反射出口 | 见下面“无反射出口” | 不用给 |
| `BCSymmetryPolar`，同一个轴的正、负两个面成对 | 周期 | 鬼胞拷对面内区的值 | 不用给 |

导出时下面几件程序都要查。前两件是实际撞到过的（2026-11-27）：一版网格边条的类型是空的，
另一版有一块在壁面法向只有 5 个点，都被拒了。

- 每个面都要有边条，类型不能是空的。类型可以直接写在边条上，也可以用 Family：边条上写
  `FamilySpecified` 和族名，Base 下有同名的 Family，它的 `FamilyBC` 里写类型。
- 物理面在法向至少要有 7 个点。
- 壁面只能放在 j 方向的两个面上；周期必须同轴成对。`BCWallViscous*`、`BCSymmetryPlane` 和
  `BCInflow` 以外的 `BCInflow*` 不认，启动时报错。
- 多块网格另见 7.1.2：块与块之间用同向的 1to1 连接，一个面可以由几段同类型的边条拼成。

**自由来流。** 密度 1、温度 1、速度大小 1，都是无量纲的。方向由两个角定，单位是度，缺省是 0：
`u = cos(aoa)·cos(aoss)`，`v = sin(aoa)`，`w = cos(aoa)·sin(aoss)`。攻角大于 0，速度往 +y 偏；
侧滑角大于 0，往 +z 偏。两个角都是 0，就是沿 x 的来流 `(1, 1, 0, 0, 1)`。

两个角管两处：远场面（`BCFarfield`）的状态，和流场初始化（单块的初场、多块各块的初场）。
它们不控制 inflow 边界：入口面（`BCInflow`）的值来自入口剖面文件，方向由文件里的 u、v 给，
跟两个角无关（2026-11-28 jisen 定的）。

**入口剖面。** 整张网格里只要有 `BCInflow` 面，就必须给剖面文件 `boundary.inflow_profile`
（命令行是 `--inflow-profile`），不给报配置错误；没有入口面就不能给，给了也报错。文件是文本：
第一行是表头，不读；后面每行五个数 `y rho u v T`，用空格或逗号分开；行数必须等于整张网格
j 方向的点数，程序不插值；`w` 取 0。入口面只认 i 方向法向的。多块网格上，有入口面的块用旁记
里自己的位置取剖面的行（1.4）。参考网格 `Grid/testcgnstest.cgns` 有入口面，配的是一份常数
剖面 `Grid/testcgnstest-inlet-const.dat`，每一行都是自由来流的值。

**数字滤波的湍流入口**（2026-12-04 起，V1.0 计划 Step 7）。在 `boundary` 里给 `inflow: "digital_filter"`，
入口就不再是定常的剖面，而是在均值剖面上叠加随时间变化的湍流脉动，做法照 STREAmS 的数字滤波。均值剖面
`inflow_profile` 照旧要给，另给一组 `digitalfilter`：

- `target`：带表头的列文件。第一行是表头，不读；后面每行十个数 `y uu uv uw vv vw ww Lx Ly Lz`，前六个是
  雷诺应力张量的分量（本程序速度单位的平方），后三个是流向、法向、展向的积分长度尺度。行数等于入口 j 向
  的点数，不插值。每一行的应力矩阵半正定即可，壁面那一行可以全是 0。`y` 是入口在这一行的高度，每一行都要
  和网格对上（容差 1e-4），各行按入口从 j=0 到 j=nj−1 排；均值剖面文件的第一列也要对上。入口是弯的时候，
  一行的高度取这一行沿展向的平均 y，整行共用同一组应力和长度尺度。
- `seed`：随机数种子，非负整数，要小于 2³²。
- `temperature`：温度脉动的系数 χ，缺省 0（只扰动速度）。不为 0 时温度跟着流向的速度脉动反着变：
  T′ = −χ(γ−1)Ma²·ū·u′；每一行压力不变，密度 ρ = ρ̄T̄/T。高斯脉动没有界，χ 不为 0 时温度可能变成负的，
  程序每一步逐点查一次，查到就停算，报出是哪个阶段、哪一行。
- `u0`：把长度尺度换成时间尺度的来流速度，也是搬鬼胞历史的速度，缺省 1，必须大于 0。
- `period`：展向这个方向的物理周期长度，可选，必须大于 0。不给时，闭合段（末点到首点下一个镜像的那一段）
  按首尾两步的平均估，这只在展向等距时是对的。所以程序先看每一行展向边长的实际长度：最长的和最短的相差
  超过最长那条的万分之一，就当作拉伸，报配置错误，指到 `digitalfilter.period`；首尾两步等长、中间拉伸的也算。
  判别看的是边长，不是坐标：坐标等距、x 沿展向均匀地斜着变的入口，边长处处一样，不用给；边长随 k 变的
  （弯入口常见）才要给。长短差在万分之一以内的弱拉伸查不出来，按等距估；单精度坐标的网格，边长本身就
  有这个量级的舍入离差，拿不准就把 `period` 写上。给的周期是所有 j 行共用的一圈弧长，要比每一行沿展向的
  弧长都长；各行的周长本来就不同的网格，一个数只能取个大概。
- `initial`：初场扰动的幅度系数，可选，缺省 0（不叠）。开了以后，从头算起时在整个流域上叠一组三维滤波的
  脉动，用的是和入口同一份雷诺应力和长度尺度：法向、流向、展向各卷积一遍（流向两头按端头的间距往外延拓、
  不绕回），沿展向减均值、归一化，乘每一行的 Cholesky 矩阵，再按入口面同一套公式叠到算例原有的初场上（只动
  内区，压力不变，温度用的是同一个 χ）。`1` 是目标雷诺应力的全幅；其它正数按比例缩放速度脉动，协方差按它
  的平方缩放。必须是有限的非负数，只在 `inflow: "digital_filter"` 时有效。开了它有三个检查：实际是壁面的
  那一行（j− 或 j+）目标应力必须是 0；沿展向减完均值以后的均方根必须大于 0、不能是舍入量级（展向点少、
  `Lz` 比周期大很多时核几乎是常数，一除就是 NaN；全零应力的行和 Cholesky 矩阵里整列为 0 的分量不查），
  不然报配置错误并说清是哪个分量、哪个 (i, j)；叠完交出去的场，五个守恒量有限、密度为正，从场里恢复出来
  的温度有限、为正（幅度太大时总能量还是有限数，内能却在舍入里丢了）。续算不叠（场从检查点来）。初场的
  随机数和入口用的不是同一把 key，入口的随机流不受影响。

每个时间步从当前入口状态出发按时间顺序推进两次、各 dt/2，三个 RK 阶段按各自的时刻取入口状态，随机数只
向前走。入口的几何逐点取，卷积核的权重按实际距离算：法向按沿 j 的累计距离，展向按沿 k 的弧长距离。所以
曲线入口、间距沿展向变化的入口、法向拉伸的入口都照实际的几何走（法向核两边各留 half 行随机延拓，那一段按
首行、末行的间距往外延）。入口外侧的四层鬼胞存前几个时刻的入口面，每推进一次按当地的比例 u0·dt/2 ÷ 鬼胞
间距往里搬一步（速度和温度线性插值，密度由这一行的压力反算），新的入口面写在最外面一层；第一个内点不固定
成剖面，让它自己演化。启动时核两条：鬼胞的层序要沿入流方向，从最外面一层鬼胞到第一个内点逐段查，参考方向
取整个入口的平均（转角大的弯入口，各处的流向和这个平均方向差得多，可能在局部是有序的却被拒掉）；u0·dt/2 在
入口任何一点都不能超过那里的鬼胞间距。越了报配置错误，后一条报出是哪一层、哪一行、哪一列。

起步时四层鬼胞先用均值剖面填满，脉动要搬过几层才到第一个内点，这段时间的长短看 u0·dt 和鬼胞间距的比。
要看入口的统计，先把这一段空跑掉。

限制：只收一块的网格、i− 方向的入口、k 方向是块内周期面。可以和特殊边界脚本、库的边界函数同时用，回调在
入口写完以后执行，回调改了入口面就以回调为准。启动信息里多一行 `digital-filter: half=…`，是法向卷积核的
半宽：按到每个抽头的实际距离算，截掉的核尾（半宽以外的抽头）平方和占比不超过 1e-6，入口各点里取最大的；
拉伸得厉害、或者 Ly 比细端的间距大很多时半宽会到几百上千，要到 5000 以上就报错（长度尺度相对网格间距
太大）。展向的核不截断。这一行里的 `initial=` 是配置的幅度系数（后面还跟着 `target=`）；续算时照样打印，
但续算不叠。

检查点里多三个数组（`_df_vf`、`_df_history`、`_df_key`），`_meta` 里多一节 `digitalfilter`。续算默认读回，
入口逐位接上，前提是两边走过同样的实际步长序列；换了步长，只要过得了上面的搬运检查就能接着算，但和不中断的
运行不逐位相同。没开数字滤波时写的检查点没有这一节，就从种子起步，启动时提示一句。续算要用和写检查点时同样
的均值剖面、目标文件、入口处的网格、`u0`、温度系数、γ 和 Ma：这几样的指纹记在那一节里，对不上就报配置
错误（`Re`、`Pr`、入口以外的网格和 `initial` 不在这里核，`initial` 只决定初场）。随机流来自检查点，`seed` 只在入口从头起步时起作用；换了
种子续算，启动时提示一句。读回时还查状态本身：版本号和半宽是整数（半宽还要和这一次的相同）、数组和随机数
状态的形状与精度、是不是有限数、历史里没有次正规数（绝对值比这个精度最小的正规数还小的非零数，有的设备
会把它当成零）、历史换回原始量（和推进共用同一个换算，按运行精度算）以后速度和温度是有限数、密度和温度
是正的，坏了都报错。

**`input.json` 的写法。** 单块、网格有入口面的样子，就是仓库里的 `src/input.json`：

```json
{
  "case": {"name": "external_flow"},
  "mesh": {"format": "cgns", "file": "../Grid/testcgnstest.cgns"},
  "boundary": {
    "aoa": 0.0,
    "aoss": 0.0,
    "wall_temperature": 1.0,
    "outlet_ghost": "keep",
    "inflow": "profile",
    "inflow_profile": "../Grid/testcgnstest-inlet-const.dat"
  },
  "digitalfilter": {
    "target": "../Grid/testcgnstest-target-const.dat",
    "seed": 2026,
    "temperature": 0.0,
    "u0": 1.0,
    "period": 3.076923076923077,
    "initial": 0.0
  },
  "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
  "numerics": {"scheme": "WENO7", "viscous": true, "vis_order": "CD8", "flux_scale": [1521, 3861, 3861]},
  "time": {"dt": 0.0001, "end_time": 0.0001},
  "output": {"dir": "../../output", "kstep_show": 1, "kstep_save": 1}
}
```

在工作区根目录下跑它：`python -m opencfd_jax.src.main --config opencfd_jax/src/input.json`。
网格没有入口面时，把 `inflow_profile` 这一行去掉；也就没有数字滤波那一组。`aoa`、`aoss`、
`wall_temperature` 只有 JSON 能给，命令行没有对应的选项；出口的开关另有命令行 `--outlet-ghost`
（1 的参数表）。

`inflow` 写 `"profile"`（或者不写）时，`digitalfilter` 那一组不生效、入口按定常剖面走；写
`"digital_filter"` 时按 1.3 的数字滤波入口走（这时 `inflow_profile` 是它的均值剖面）。所以两组参数
可以都留在配置里，切换只改 `inflow` 一个值；写别的值是配置错误。不生效不等于不检查：组内已经写下的
键仍按各自的规则校验（`u0`、`period` 为正，`initial` 非负，`target` 要读得出来），好让笔误在启动时
就露出来。

**出口。** 缺省的 `keep` 是原码的做法：出口外面不赋值，鬼胞保持它原来的值；`external_flow` 的初场里
这些鬼胞是零。要零梯度出口，写 `"outlet_ghost": "copy"`：四层鬼胞取紧挨着的那层内点的值。它只改状态的鬼胞，粘性通量的出口鬼胞照旧清零。两种做法在出口附近的结果
差别很大，做定量对照时要留意选的是哪一种。

**无反射出口。** 把那一面的边条写成 `BCOutflowSupersonic`。它按原码 `NON_REFLETION` 的做法：
紧贴这个面的内点，沿这个方向只累加一半的分裂通量差。它不是特征形式的无反射边界。

#### 特殊边界脚本

上面这些都是程序里现成的边条。要在每个子步的常规处理之后再改一些点（比如在远场加一个
激波），用特殊边界脚本。

1. 脚本放在 `src/special_boundaries/` 下，别的位置不认。例如新建 `src/special_boundaries/demo.py`：

   ```python
   from types import SimpleNamespace


   def build_special_boundary(case):
       """case 是 {"blocks": {"iblk0": 网格信息, "iblk1": 网格信息, …}, "params": 物性}。"""

       def bc_apply(q, info):
           """q 是本块带鬼胞的守恒量，info 是本块的网格信息；把 i- 侧四层鬼胞里的密度固定成 2。"""
           return q.at[0, :, :, :4].set(2.0)

       return SimpleNamespace(name="demo", bc_apply=bc_apply)
   ```

2. 在 `input.json` 顶层写上脚本名：`"specificboundary": "demo.py"`（命令行是
   `--specificboundary demo.py`）。

3. 其余照常。用 `sod`、`tg` 时网格是程序内置的长方体，点数用 `--ni`、`--nj`、`--nk` 给。

脚本的约定（2026-12-03 起，V1.0 计划 Step 3.5；单块和多块是同一份）：

- 入口固定是 `build_special_boundary(case)`。`case` 是 `{"blocks": {"iblk0": 网格信息,
  "iblk1": 网格信息, …}, "params": 物性}`：块按顺序编号，和库交出的流场一个编法；网格信息和 1.5
  的 `info` 是同一种（内置网格没有坐标，`coords` 是 `None`；`position` 是整块的窗口）。它返回
  一个带 `bc_apply` 的对象；`name` 可给可不给。
- 回调写成 `bc_apply(q, info)`，每个块每个子步各调用一次，`q` 和 `info` 都是本块的。`q` 是带
  鬼胞的守恒量数组，形状 `(5, nk+8, nj+8, ni+8)`，三根空间轴依次是 k、j、i；它返回同样形状的
  数组（形状不同报错，dtype 不同时程序转成 `q` 的 dtype）。里面只能做数组的运算：不能读写文件，不能按数值分支。
- 回调在每个 RK 子步的常规处理之后调用。常规处理各管一层（入口写边界点和鬼胞，壁面写壁面点，
  远场写最外面一层内点，出口和周期不写），回调只改它要改的地方。
- 旧的单参写法 `bc_apply(q)` 拒绝：拿不到 `info` 就分不清块。返回对象的 `faces` 已经退出契约
  （面类型、执行器和差分带由网格和算例决定），还声明非空的 `faces` 报迁移错。
- 脚本的配置写错了（名字带路径、脚本不存在、缺入口函数）报一行：
  `init error: specificboundary (CLI --specificboundary, JSON specificboundary): 原因`。

这个例子是可以检查的：`sod` 算例、16×8×4 的网格、`"specificboundary": "demo.py"`，跑一步，
和不挂脚本相比，内区的密度最大差 7e-5，出现在靠 i- 的一侧。

限制：

- 脚本和 `plate`、`channel` 算例互斥。配 CGNS 网格（`external_flow`）也能挂脚本，
  单块和多块都可以；要在单块 CGNS 网格上用函数式的写法，用 1.5 的边界函数。
  内置网格的 `sod`、`tg` 照旧能挂。
- 权限和 1.5 的边界函数相同：多块上只许改本块物理面的窗口（面上边界点一层 +
  外面的鬼胞），窗口外的改动丢弃，接口槽旁边的鬼胞永远不在窗口里；单块和多块一样。
  返回形状不对报错，消息里带块名。没有物理面的块不调回调。脚本和 1.5 的边界函数不能
  同时用（配置里有脚本时 `boundary=` 不收）。
- 带脚本的运行能续算，但不保证和不中断的运行在阈值内一致，启动时会提示一句。
- 脚本以求解器进程的权限运行。`src/special_boundaries/` 里只能放自己看过、信得过的脚本。

#### 现在设不了的

- `BCWallViscous*`、`BCSymmetryPlane`（对称面）。
- 单块网格的一个面上分几段。
- 湍流模型：程序只能算层流。

### 1.4 多块网格怎么跑

多块比单块多两样：一份旁记，`input.json` 里的一组参考尺度。两样都由拼整块的工具
`Grid/assemble_single.py` 一次给齐。拿五块、拼起来 300×50×50 的 `Grid/Multi/Multiblock.cgns`
举例。先在仓库根目录 `opencfd_jax/` 下拼整块、配旁记：

```
python Grid/assemble_single.py --mesh Grid/Multi/Multiblock.cgns --out-dir D:/work/multiblock
```

它做三件事，都写进指定的目录，不往网格原来的目录里写：

1. 把各块拼成一个整块 `Multiblock-single.cgns`。拼得出来，说明各块确实是按下标面切开的一个
   长方体、共享的顶点两份坐标逐位相同；拼不出来会报错说原因。
2. 把多块网格复制一份 `Multiblock.cgns`，旁边写一份同名的旁记 `Multiblock.json`：等价整块的
   顶点数，各块在整块里的起止下标。程序只认网格旁边的同名旁记，所以多块要拿这份副本跑。
3. 打印多块运行要填的参考尺度。300×50×50 对应 `2401 14651 14651`。

工具认一种布局：整块被下标面切成几块，块与块之间是同向的 1to1 切口。周期要留在同一个
块内：两个对应的周期面分属两块的网格，读取器直接拒绝。不给 `--out-dir` 时，输出放到系统
临时目录的 `opencfd_assembled/网格名/` 下。

在这个目录里放一份 `input.json`，网格写副本的名字：

```json
{
  "case": {"name": "external_flow"},
  "mesh": {"format": "cgns", "file": "Multiblock.cgns"},
  "boundary": {"aoa": 0.0, "aoss": 0.0, "wall_temperature": 1.0},
  "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
  "numerics": {"scheme": "WENO7", "viscous": true, "vis_order": "CD8",
               "flux_scale": [2401, 14651, 14651]},
  "time": {"dt": 0.00001, "end_time": 0.00002},
  "output": {"dir": "output", "kstep_show": 1, "kstep_save": 1}
}
```

```
python -m opencfd_jax.src.main --config D:/work/multiblock/input.json
```

求解器的命令在工作区根目录 `D:\Desktop\ocfd2jax` 下运行。这张网格的入口是 `BCFarfield`，所以不写 `inflow_profile`。网格里有 `BCInflow` 面时才写，行数
是整块 j 方向的点数。出口的 `outlet_ghost` 多块和单块一样给（`keep` 是缺省，`copy` 是零梯度
延拓，见 1.3 的“出口”）。

**参考尺度** `numerics.flux_scale`（命令行 `--flux-scale`，CGNS 网格必填，单 zone 也一样）。WENO 的 ε 要按等价整块的
顶点数换算：把等价整块的顶点数记作 (Ni, Nj, Nk)，第 axis 个分量是其余两轴 (N−1) 的乘积。它不是
某一块的尺寸，按某一块填会让接口上的值差出 2×10⁻⁵。拼整块的工具会把这三个数打印出来，照抄
就行。只有一个 zone 时就是它自己的顶点数：100×40×40 的单块网格给 `1521 3861 3861`（2026-12-03
起不再替单块自动算）。

**启动时报告 CFL 数。** 检查点读完以后打印一行，这张网格、`dt = 1e-5` 时是：

```
cfl_convective: i=0.000109633 j=0.001 k=9.8e-05 max=0.001
```

这是对流 CFL 数，和右端项用同一套度量算：方向 α 上是 dt × |Ajac| × (|u·Aα| + c·‖Aα‖) ÷ hα，
在内区上取最大；多块每个方向先在各块里取最大。直角网格上就是 dt·(|u|+c)/Δx。算的是初场或
检查点内区的状态（入口剖面和壁面点在第一个右端项里才写）。只报告，程序不改步长。

#### 多块和整块对得上吗

`experiment/test_multiblock_real.py` 在上面这张网格上验：多块和拼出来的整块从同一份光滑扰动场
起步，各走两个整步，无粘、CD8、CD6 下每一步的末态在四层里（全域、接口邻域、物理边界带、
其余）都在第六步验收的阈值内，实测最大的差不到容差的 0.01%。网格不入库，不在时这条测试跳过。

### 1.5 当库用：在自己的 Python 里 `import oj`

库的名字是 `openjaxYUM`，代码里 `import oj`。装好以后，在自己的脚本里读配置和网格、一步一步算、
把流场拿回来；还可以传一个自己写的边界函数。配置可以读 `input.json`，也可以直接把同样结构的
字典写在脚本里。

**安装。** 两个环境（Windows 的 `.venv` 和 WSL 的 `/root/venv-jax`）2026-11-28 都装好了，是可编辑
的安装：仓库里改了代码，`import oj` 立刻用新的。要重装时：

```
uv pip install --python D:/Desktop/ocfd2jax/.venv/Scripts/python.exe --no-deps -e D:/Desktop/ocfd2jax/opencfd_jax
```

```
/root/venv-jax/bin/pip install --no-deps -e /mnt/d/Desktop/ocfd2jax/opencfd_jax
```

`--no-deps` 是为了不动已经装好的 jax、numpy、h5py。装好以后在任何目录都能 `import oj`，启动要
0.4 到 0.5 秒。打包的配置是仓库根目录的 `pyproject.toml`：包 `opencfd_jax.src` 指向 `src/`，
入口是根目录的 `oj.py`。

**三个入口。**

| 入口 | 做什么 |
| --- | --- |
| `oj.load("input.json")` | 读配置，连带读网格，返回一个对象。配置可以给 `input.json` 的路径，也可以直接给同样结构的字典，相对路径按当前目录解析。配置写错了抛 `ConfigError` 或 `SetupError`，消息就是命令行写的那一行去掉开头的类别。只收 CGNS 网格，配置里必须有 `mesh.file`（内置算例从命令行跑）。CGNS 网格（一个 zone 或多个）都按 1.4 走同一个入口，校验和命令行同一套 |
| `oj.run(case)` | 从头算到尾，返回最终的流场：`{"iblk0": 数组, "iblk1": 数组, …}`，按块的顺序，单块、多块一样。每个数组是 NumPy 数组，形状 `(5, nk, nj, ni)`，依次是 ρ、u、v、w、T，只有内区。一步都没走时返回起点的流场 |
| `oj.steps(case)` | 一步一步算，每算完一步交出 `(步号, 时间, 流场)`。流场同 `run`。交出去的流场已经换成了原始变量，留住它不受下一步的影响 |

`run` 和 `steps` 都可以再传一个 `boundary=`，只有一块的网格还可以再传一个 `source=`（源项函数，见下面"源项
函数"）。检查点、诊断、续算都照 `input.json`，和命令行一样；边界函数和源项函数都不传时，库交出
来的流场和命令行存下的检查点在同一台设备上逐位相同（库交出的 `iblk0`、`iblk1`… 就是检查点里的
`b0`、`b1`…，顺序相同）。

精度是按算例设的全局开关。`run` 算完或抛错以后，库把它还成你调用前的设置；`steps` 每交出
一步以前也先还回去，下一次 `next` 再重新设上。所以取到一步之后，你自己的 JAX 运算用的还是
你自己的精度，交错推进两种精度的算例也不串。混合精度的两个开关（`numerics.precision_plan`
设的通量链 FP32、状态 FP32）同样是全局的，也一起还回去（2026-12-11 修：以前只还 x64，调用者
自己的代码会带着上一个算例的策略跑）。

**同一个进程里库调用要串行**（2026-12-12 写明）：精度和混合精度的两个开关都是进程级的全局量，进入时设、
退出时还。两个线程同时调 `oj.load`、`oj.run`、`oj.steps`（比如一个 FP64、一个补偿档）会互相看到对方的
精度：后进入的那次会被先退出的那次还回去。多线程并发调用不在这一版的支持范围里。

**一个完整的例子。** 在工作区根目录下运行：

```python
import numpy as np
import oj


def my_boundary(q, info):
    """把入口外面四层鬼胞里的密度固定成 2。"""
    return q.at[(0, *info.ghosts("i-"))].set(2.0)


case = oj.load("opencfd_jax/src/input.json")     # 读配置，连带网格
plain = oj.run(case)["iblk0"]                    # 流场是 {"iblk0": 数组}，取这一块：(5, nk, nj, ni)，ρ、u、v、w、T
touched = oj.run(case, boundary=my_boundary)["iblk0"]
print(np.abs(touched - plain).max())             # 3.9e-05

for step, t, fields in oj.steps(case, boundary=my_boundary):
    ...                                          # 每一步的流场 {"iblk0": 数组}
```

这个例子是可以检查的：`src/input.json` 的网格、粘性 CD8、`dt = 1e-4` 走一步，挂上 `my_boundary` 和
不挂相比，内区最大的差是 3.9e-5；密度的最大差是 8.9e-6，在紧挨着入口的第二列（i = 1），入口
那一列（i = 0）的密度不变；从第 14 列起只在舍入误差内（2.2e-16）。什么也不改的函数
（`lambda q, info: q`）和不挂逐位相同。

**配置直接写在脚本里。** 不想另存一个 JSON 文件，就把同样结构的字典交给 `load`。把前面的
`my_boundary` 接上，整个脚本是这样（在工作区根目录下运行；结果和上面读 `src/input.json` 的
例子逐位相同，那个例子的网格、格式和这里一样）：

```python
import oj


def my_boundary(q, info):
    """把入口外面四层鬼胞里的密度固定成 2。"""
    return q.at[(0, *info.ghosts("i-"))].set(2.0)


case = oj.load({
    "case": {"name": "external_flow"},
    "mesh": {"format": "cgns", "file": "opencfd_jax/Grid/testcgnstest.cgns"},
    "boundary": {"aoa": 0.0, "aoss": 0.0, "wall_temperature": 1.0,
                 "inflow_profile": "opencfd_jax/Grid/testcgnstest-inlet-const.dat"},
    "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
    "numerics": {"scheme": "WENO7", "viscous": True, "vis_order": "CD8",
                 "flux_scale": [1521, 3861, 3861]},
    "time": {"dt": 0.0001, "end_time": 0.0001},
    "output": {"dir": "output", "kstep_show": 1, "kstep_save": 1},
})
plain = oj.run(case)["iblk0"]                          # 不改边界
touched = oj.run(case, boundary=my_boundary)["iblk0"]   # 改了边界
print(abs(touched - plain).max())                      # 3.9e-05
```

和 JSON 的写法只差两处：Python 里布尔值写 `True`、`False`；相对路径按**当前目录**解析
（读文件时按文件所在的目录）。字段写错、类型不对、文件不在，报的错和读文件时一样。启动信息里
`config=` 那一项写 `dict`。

**边界函数拿到的两样东西。** `q` 是带鬼胞的守恒量，形状 `(5, nk+8, nj+8, ni+8)`，三根空间轴依次
是 k、j、i。`info` 是网格信息：

- `ni`、`nj`、`nk` 是内区的点数，`lap` 是鬼胞的层数（4）。
- `coords` 是 `{"x", "y", "z"}`，内区各点的物理坐标，形状 `(nk, nj, ni)`。
- `faces` 是六个面各是哪种边条，比如 `{"i-": "inflow", "j-": "wall", "k+": "periodic"}`。
- `inner` 是内区的位置，`ghosts(面)` 是那个面外面四层鬼胞的位置，`edge(面)` 是紧挨着那个面的
  一层内点。这三个都是三根空间轴上的切片，用在 `q` 的一个分量上，比如 `q[0, *info.ghosts("i-")]`。

**边界函数的约定。**

- 签名固定是 `boundary(q, info)`，返回同样形状的数组：形状不同报错，dtype 不同时程序转成 `q` 的
  dtype。里面只能做数组的运算，不能读写文件，不能
  按数值分支：它被编译进右端项。
- 它在每个子步的常规边界处理之后调用；整步结束以后程序还会做一次准备，那次也调用。入口、
  壁面、远场、出口、周期该写的都写完了，它只改它要改的地方。
- 写权：只保留本块物理面（含周期面）边界点一层和外侧鬼胞里的改动，窗口外的改动丢弃——往
  内区深处写等于没写。单块、多块一样（见下面“多块的边界函数”里的权限）。
- 改哪里的鬼胞有用：壁面外面没有用，那里的鬼胞不进内区的计算（壁面旁用单侧差分），改了内区逐位
  不变；远场外面无粘时也没有用，粘性打开时有一点用（把上面函数里的 `"i-"` 换成 `"j+"`，最大差
  5e-7）；入口、周期、出口外面的鬼胞会被模板读到。
- 现在不带时间。以后要带，加在 `info.t` 上，不用改写好的函数。
- 同一次运行里不能再用配置里的特殊边界脚本（`specificboundary`）。

**源项函数（单块）。** `run` 和 `steps` 还可以传 `source=`，只能用关键字传。在工作区根目录下，
接着上面读 `src/input.json` 的例子：

```python
import jax.numpy as jnp


def my_source(q, info):
    """x 向的单位质量体力 G=1：动量源 ρG，做功 (ρu)G。"""
    du = jnp.zeros_like(q)
    du = du.at[1].set(q[0] * 1.0)
    du = du.at[4].set(q[1] * 1.0)
    return du


forced = oj.run(case, source=my_source)["iblk0"]
print(np.abs(forced[1] - plain[1]).max())           # 1.0e-04，就是 G·dt
```

约定：

- 签名固定是 `source(q, info)`，返回和 `q` 同形状的数组 `(5, nk+8, nj+8, ni+8)`，依次是 ρ、ρu、
  ρv、ρw、ρE 每单位无量纲时间的增量：逐点加在已经做完度量换算的右端项上，时间步长由 RK 自己
  乘；有量纲的数据先在脚本里换成这套无量纲。五个分量都要自己给。单位质量力 `f` 对应
  `(0, ρfx, ρfy, ρfz, (ρu)fx+(ρv)fy+(ρw)fz)`，做功一项不能漏。只有内区的贡献生效：返回数组里鬼胞
  那几层的值不进右端项（2026-12-12 起；加到鬼胞上会把"保持原值"的出口鬼层改成 ρ=0 而 ρE≠0，下一
  阶段通量分裂在那里除以零）。
- `q` 是本 RK 阶段边界处理以后的状态，边界函数刚写的值读得到；`info` 和边界函数拿到的相同。
  每个 RK 阶段调用一次，加在无粘、黏性项之后；和 `boundary=` 可以同时给。规定了状态的入口、
  壁面、远场的边界点，下一次边界处理时仍按各面的规则重写；剖面按下面的写法给鬼胞补零。
- 形状必须和 `q` 完全相同。能广播的形状（比如 `(5, 1, nj+8, 1)`）库会拦住，第一次取步时报
  `RuntimeExecutionError`，消息里有实得和期望的形状；不是函数报 `SetupError`。
- 里面只能做数组的运算，没有时间。常数（剖面）用 NumPy 保存，回调里 `jnp.asarray(profile,
  dtype=q.dtype)`：两次取步之间全局精度是调用者的，在 FP32 下先用 JAX 建了剖面、再交给 FP64
  的算例，舍掉的位数就找不回来了。库会把回调的返回值转成 `q.dtype`，加进右端项的源项精度
  由它管住。
- 多块的 CGNS 网格不收源项，给了报 `source= is only supported on a mesh with one block`（`run`
  在调用时就报，`steps` 在第一次取步时报）；从多 zone 文件里只选一个 zone 时能传。
- 每重新调用一次 `run` 或 `steps`，程序重新准备、重新追踪一次，编译能不能复用没有保证。实测
  （GPU、FP64、WENO7、CD8，192×200×144 约 553 万个点，2026-12-09）新调用的第一步约 19 秒
  （装配加编译 17.4 秒），之后每步约 0.65 秒。逐站换剖面就是每站重新调用一次；取步开始后改
  脚本里的变量不生效。
- 源项不进检查点。复现同一站，重新提供等价的 `source` 和相同的剖面；开新站，传新的，并自己
  保存每站用过的剖面和对应的检查点。到达 `end_time` 的那一步一定存盘，每一站的末尾就是现成的切站点。

在壁面（j- 面）上吹气，用 `src/utils/wall_jets.py` 里现成的边界函数，单块、多块通用：

```python
import math

from opencfd_jax.src.utils import wall_jets

boundary = wall_jets.jets(
    # 压力入口：圆心 (3.5, 1.5)、直径 0.8 的圆孔，状态由射流总压比、马赫数、方向决定
    wall_jets.pressure_jet(case, wall_jets.circle(3.5, 1.5, 0.8),
                           p0_ratio=0.3, mach=1.0, direction=(0, 1, 0)),
    # 速度入口：矩形区里的法向速度 a·u∞·sin(kx·(x−xb)/(xe−xb))·sin(kz·(z−zb)/(ze−zb))
    wall_jets.sine_jet(case, a=0.05, xb=6.0, xe=7.0, zb=1.0, ze=2.0, kx=math.pi, kz=math.pi))
fields = oj.run(case, boundary=boundary)           # {"iblk0": 流场, "iblk1": 流场, …}，按块的顺序
```

区域按物理坐标给（x 流向、z 展向）。压力入口的区域用函数规定位置：`circle`、`rectangle`，或者自己写一个
`region(x, z)`，返回和 `x`、`z` 同形状的布尔数组；`t0_ratio` 是总温比，缺省 1。要几个射流就写几个，
`jets(...)` 合成一个交给库，区域重叠时后面的盖前面的。只认 j- 面的平壁，射流速度沿全局 y。多块上，普通切口
两侧共有的那一层由低侧的块写；射流区别压到块内的周期缝上（周期那边的鬼胞在回调之前就复制好了）。样例在
`examples/WallJet/`。

只依赖壁法向坐标的剖面（Maeder 算例的强迫项就是这样，`(5, nj)` 的数组）这样铺到整块：

```python
def profile_source(profile):
    """profile 是 (5, nj) 的 NumPy 数组。"""
    def source(q, info):
        lap = info.lap
        inner = jnp.asarray(profile, dtype=q.dtype)[:, None, :, None]       # (5, 1, nj, 1)
        inner = jnp.broadcast_to(inner, (5, info.nk, info.nj, info.ni))
        return jnp.pad(inner, ((0, 0), (lap, lap), (lap, lap), (lap, lap)))
    return source


profile = np.zeros((5, case.info.nj))
profile[4, :] = 1e-2                                 # 全场常数能量源 1e-2
heated = oj.run(case, source=profile_source(profile))["iblk0"]   # 中心点的 ρE 比不传多 1e-6，就是 1e-2·dt
```

**多块的边界函数。** 每次准备（每个 RK 阶段一次，整步结束以后还有一次末态准备）每个块各
调用一次，没有物理面的块不调用；
`info` 按块给：`ni/nj/nk`、`coords`、`inner`、
`ghosts`、`edge` 是本块的；`faces` 六面齐全，和邻居相接的面记作 `"interface"`；
`position` 是本块在等价整块里的窗口（`((k0,k1),(j0,j1),(i0,i1))`；单块是整块的窗口，
多块的网格旁记没有记位置时是 `None`）。

权限是**本块物理面的读写窗口**：面上边界点一层 + 外面的鬼胞（块内周期面也算本块的
物理面）。函数返回后，程序只把窗口里的改动合并进状态，窗口外的改动丢弃——改了等于
没改。单块只有一块，窗口就是它六个面的边界点和外侧鬼胞，往内区深处写同样被丢弃
（2026-12-03 起单块和多块走同一段）。接口面旁边的鬼胞永远在窗口外：它每个 RK 阶段由
交换从邻居的内点写过来，改了
会被覆盖，所以权限固定不开放。改接口槽不生效（和不传逐位相同）；窗口内的改动生效，
并且通过接口交换传给邻居——块间传播本来就该有。

**切口层归靠前的那块写。** 物理面和切口相交的那条线（比如远场面和切口相交的一列边界点）
两块各存一份，在等价整块里是同一批点。两边的函数都改它时，只有靠前的那块写的生效
（切口是它的高侧面，`i+`、`j+`、`k+` 这样的面）；靠后那块写的等于没改，它那份由程序在
每个 RK 阶段准备好以后从靠前的那块同步过来。所以两块在切口层上始终是一份状态，切口处
守恒，拼回整块也没有两可。想让切口层取某个值，在靠前的那块上写，或者两边写同一个值。
这一步同步只在挂了边界函数或特殊边界脚本时才有，不挂时多块的结果和以前一样。

读的时候没有限制：`q` 是这一块的整个数组，窗口外的值读得到，包括接口面旁边的鬼胞。
注意那些鬼胞是上一轮交换写进来的，不是本阶段刚换的——本阶段的交换在所有块的函数都
返回以后才做。

两条实际的写法在五块的真实网格上对过整块：远场面上一段按 x 坐标改成激波后的状态，
壁面上一段按全局 i 下标给法向速度。同一个函数交给五块和拼出来的整块，无粘、粘性 CD8
各走两步，每一步的末态在四层里都在阈值内，见 `experiment/test_multiblock_real.py`。

现在的范围：单块和多块 CGNS 网格都能算，边界函数单块和多块都收，源项函数只收只有一块的网格；随时间变的
边界函数以后。

### 1.6 编译缓存：同一套配置第二次起省掉编译

每次启动都要重新追踪、编译一遍求解函数（单块 14～17 秒，多块 18～25 秒，和网格大小基本无关）。
`numerics.compile_cache` 写 `true` 就把编好的可执行体存进 `numerics.compile_cache_dir`
（缺省 `<output.dir>/jax-cache`），同一台机器、同一套配置第二次起直接读回来：单块的编译时间从 13 秒
降到 0.7 秒，完整的启动 ystr 2.9～3.0 秒、x2 7.4～7.5 秒、t3 11.5～11.9 秒（实测见
`12-1 V1.0版本计划.md` 的 Step 8 二阶段 D）。数值不变——缓存键是降低后的程序加编译选项和设备环境，
度量、入口剖面这些运行时传的参数不在键里。

```json
"numerics": {"compile_cache": true, "compile_cache_dir": "/data/run1/jax-cache"}
```

**这是进程级设置**：JAX 在第一次编译时建缓存对象，之后再改配置字段不生效。所以程序只在第一次编译
以前按 `input.json` 设一次；同一个进程里后面再来的配置不切换，只打一行
`note: the compile cache stays at …`。没给这个键就什么都不做；明确写 `false` 也不会去关已经开着的
缓存——库里先后算几个算例时不会改掉调用者的设置。环境变量 `JAX_ENABLE_COMPILATION_CACHE` 或
`JAX_COMPILATION_CACHE_DIR` 是进程启动值，设过就听它们的（量具和离线脚本用这一条）。目录建不出来
或写不进去就不开，并打一行 `note: the compile cache is off`，运行照常。缓存目录随时可以整个删掉。

什么时候用不上：换了显卡型号、驱动或 JAX/XLA 版本、换精度、换格式、换边界函数或特殊边界脚本、
换网格形状，缓存键就变了，要重新编译（不会算错，只是没省下）；编译时间不到 1 秒的小模块不进缓存
（多块里那些分段 jit 有不少属于这种，所以多块只省一半）；CPU 上编译本来就快，缺省门槛下基本什么都
写不进缓存（实测把门槛放开到 0 以后 CPU 也能写、能命中）。


***

## 2. 程序保存和推进的是什么量

### 2.1 五个守恒变量

内存和输出中的变量顺序固定为：



| 分量 | 守恒变量    | 含义      |
| -- | ------- | ------- |
| 0  | `rho`   | 密度      |
| 1  | `rho*u` | x 方向动量  |
| 2  | `rho*v` | y 方向动量  |
| 3  | `rho*w` | z 方向动量  |
| 4  | `rho*E` | 单位体积总能量 |

速度、压力、温度、声速等原始变量都是在计算过程中由这五个量临时恢复的，主时间循环始终推进守恒量。

### 2.2 数组布局和鬼胞

对应文件：`fields.py`。

完整守恒量数组形状为：



```
(5, nk + 8, nj + 8, ni + 8)
```



* 计算坐标为 `(i, j, k) = (ξ, η, ζ)`，空间数组轴顺序是 `(k, j, i)`。
  尺寸只使用 `ni/nj/nk`；旧 `nx/ny/nz` 构造/属性不再提供。物理笛卡尔坐标
  `x/y/z` 与计算坐标通过网格度量联系。
* 原码度量键 `Akx/Aky/Akz`、`Aix/Aiy/Aiz`、`Asx/Asy/Asz` 分别属于
  计算 `i/j/k` 方向；键末尾的 `x/y/z` 表示物理坐标分量，不是计算轴名。

* 每个方向有 `LAP = 4` 层鬼胞，为高阶模板和边界处理提供数据。

* `Grid.inner()` 选出不含鬼胞的物理内区。

* 诊断和无粘 / 粘性右端项可以操作完整数组，但最终存盘只保存 `(nk, nj, ni)` 内区。

`boundary.py` 负责周期环绕、出口鬼层（缺省保持原值）、壁面镜像和 Ev 等通用填充；`fields.py`
只保留数组布局、`Grid` 和 canonical 填充入口的重新导出。平板的专用入口、壁面和顶部条件仍由
`plate.py` 写入，槽道双壁由 `channel.py` 写入。



***

## 3. 完整计算流程：每一步在哪个文件

主入口是 `main.py` 的 `main()`。选网格、建算例、启动集中在 `runner.py`（`select_mesh`、`prepare`、`start`；单块的初始化是 `init.py` 的 `prepare()`），推进循环在 `advance.py` 的 `run()`，诊断和存盘都在这个循环里。单块和多块走的是同这三个函数，命令行和库（`oj.load`、`oj.run`、`oj.steps`）也是。实际执行顺序如下。



| 步骤 | 做什么             | 文件和关键函数                            | 处理方式                                            |
| -- | --------------- | ---------------------------------- | ----------------------------------------------- |
| 1  | 读取命令行，核对输入文件，建输出目录 | `main.py::main`、`runtime_config.py` | 配置错误、初始化错误各只往 stderr 写一行，退出码 2 |
| 2  | 判断走内置网格还是 CGNS 网格 | `runner.py::select_mesh`（`multiblock.py::enter`） | 内置网格往下走 `init.prepare`；CGNS 网格（一个 zone 或多个）：先挑 zone（`--cgns-zone`），做放行校验（读坐标以前），再读入 zone 的坐标和边条，然后做拓扑校验 |
| 3  | 建算例            | `runner.py::prepare` → `init.py::prepare`、`cases.py::build_case` | 先设精度（默认 JAX x64，`--fp32` 时关闭；在建任何数组以前）和精度策略（`numerics.precision_plan`，缺省 `state-fp32-compensated`；FP32 的运行没给策略时退回 `fp64`），再创建内置网格的 `Grid`、`PhysParams`、初始守恒量、边界类型、求解方向、步长和源项；旧 `.in`/场/OCFD 网格入口已删除。CGNS 网格不在这里建，只带着入口里校验过的拓扑，只有一块时给库的 `case.info` 从拓扑造 |
| 4  | 装配求解函数，打印启动信息  | `runner.py::start`。内置网格：`runner.py::single_kernels` → `multiblock.py::build_single`、`compile_blocks`；CGNS 网格：先设精度，`multiblock.py::build_blocks`、挂回调、`compile_blocks` | 都装成块集，用同一套 jit 函数：物理准备、无粘、粘性的两段、源项。只有一块的块集（内置网格，或只有一个 zone 的 CGNS 文件）整步编成一个 jit；多块逐块逐段。启动信息一项或一组一行，第一行是计算设备的型号，其中一行是精度策略 `precision-plan=` |
| 5  | 续算、报告 CFL、预热   | `runner.py::start`、`io.py::restore_run` | 给了 `--restart` 就读检查点、核对网格，把各块的内区换成检查点的场；CFL 按起点算，只报告，不改步长；预热是从实际起点空走一整步，结果丢掉，编译都在这一步完成，这一步花的时间打成 `compile-time=` |
| 6  | 确定时间步长          | `advance.py::run`                    | 只接受显式固定 `dt`；不再有 CFL 自适应或 `compute_dt` |
| 7  | 执行一个 SSP-RK3 整步 | `multiblock.py::solve_step`（单块经 `runner.py::single_stepper` 整个编成一个 jit）       | 三个阶段各做准备、算右端项、组合状态；整步末尾再做一次准备，交给下一步 |
| 8  | 打印诊断            | `ana.py::diagnostic_line`          | 输出时间、步数、单步时间 `istep_time`（两条显示行之间平均每步的时间，毫秒，存盘的步算在里面）、内区平均 `rho*E` 和全场 NaN 标志。单块每个显示步一行；多块每块一行，同一步各块共用一个单步时间 |
| 9  | 保存结果            | `io.py::save_checkpoint`          | 每块一个数组的原始变量 ρ、u、v、w、T（只有内区）加 `_meta`（格式版本、时间、步号、步长、算例、格式、物性、粘性开关、阶数、精度、精度策略、状态的表示、网格、网格身份）和块清单 `_blocks` 写入 NPZ；`state-fp32-compensated` 另写每块一个补偿数组 `_comp{块号}` |
| 10 | 重复推进            | `advance.py::run`                     | 回到第 6 步，直到达到终止时间                                      |

报错分三种。

命令行本身解析不了（不认识的选项、缺值），由 argparse 报，带用法说明。

启动时的错误只往 stderr 写一行，退出码 2，不带用法说明：

- `config error: <出处>: <原因>`。JSON 的字段不对、合并后的校验没过、输入文件不存在、
  输出目录建不出来。由 `runtime_config.ConfigError` 转成。
- `init error: <出处>: <原因>`。建算例、多块的放行校验和网格校验、装配各块、读续算的
  检查点。由 `errors.SetupError` 转成。建算例时出的任何异常都算初始化失败，特殊边界
  脚本自己抛的也算，消息里点名脚本。

出处是参数时写成 `<参数名> (CLI <选项>, JSON <键>)`，原因的后面注明这个值是命令行
给的还是 JSON 给的（` (from CLI)`、` (from JSON)`），例如
`config error: restart (CLI --restart, JSON time.restart): file from CLI does not exist or is unreadable: …`。
出处不是哪个参数时写阶段：`reading JSON config`、`cannot create the output directory`，或者
消息里原有的开头（`initialization failed`、`not allowed on a CGNS mesh`、
`the CGNS mesh failed validation`、`the CGNS mesh cannot be read`、`cannot restart from the checkpoint`）。

进入计算以后的错误是 `errors.RuntimeExecutionError`，保留 traceback 和原始异常链，
消息的开头是阶段：`runtime error (building RHS)`、`(RHS warm-up)`、`(time stepping)`、
`(saving checkpoint)`，
后面跟 `case/step/t/dt/grid` 和原始异常；存盘的那一条多一项输出路径。单块和多块都在续算、
报告 CFL 以后，从实际起点空走一整步，结果丢掉：编译都在这一步完成，算 RHS 预热；这一步花的时间打成
`compile-time=`。

下面展开最耗计算量的第 6～7 步。



***

## 4. 一个时间整步内发生了什么

### 4.1 时间步长：只支持显式固定 dt

文件：`advance.py::run`；`solver.py` 只保留 `rk3_step()` / `rk3_step_stages()`。

* `--dt` / JSON `time.dt` 必须显式给出，且为正的有限数；缺失或非正会在启动前报错。
* `end_time` / JSON `time.end_time`（缺省 0.2）要是正的有限数，不然启动前报错。总步数由它和 dt 定（`io.steps_to_end`），循环里只比步号；最后一步的 dt 按 `end_time` 截短，正好到达。
* `compute_dt()`、`--cfl`、`--adaptive-dt` 和 JSON `time.cfl` 已删除；没有 CFL 自适应路径。
* 启动时报告对流 CFL 数（1.4）：`cfl_convective: i=… j=… k=… max=…`，和右端项用同一套度量，算的是初场或检查点内区的状态；只报告，不改步长。

### 4.2 SSP-RK3：三个子步推进守恒量

文件：`solver.py`；函数：`rk3_q1()`、`rk3_q2()`、`rk3_q3()`，正式路径由 `multiblock.solve_step` 逐阶段调用。

一个整步采用三阶 SSP Runge–Kutta 组合：



```
Q*     = Qn + dt L(Qn)
Q**    = 3/4 Qn + 1/4 [Q*  + dt L(Q*)]
Q(n+1) = 1/3 Qn + 2/3 [Q** + dt L(Q**)]
```

`rk3_step_stages()` 把三个阶段连同右端项的计算连起来，还会返回三个 `du`，测试拿它核对三个组合函数；它和 `rk3_step()` 正式运行都不用。

### 4.3 每个 RK 阶段的右端项组装顺序

文件：`multiblock.py`（`BlockKernels`、`solve_step`）；内置网格由 `runner.py::single_kernels` 装成一块的块集（`build_single`），CGNS 网格由 `build_blocks` 装。是同一份代码，没有接口的块集交换表是空的。

顺序固定为：



```
0. execution.prepare(q)：写边界点 → 填鬼层 → 特殊回调（见 7.2）；多块在全部块准备好以后同步交换守恒量鬼胞
1. 计算无粘右端项 inviscid_rhs
2. 黏性打开时：各块算黏性通量 Ev（viscous_fluxes），多块同步交换一次 Ev，再对 Ev 求导（viscous_divergence）后叠加
3. 单块再叠加源项：cases.apply_forcing 的通用体积力；算例带 source 时再叠加它（内置 channel 的体积力，或库的 source= 装进来的源项函数）
返回 du，但不在这里更新 Q
```

边界只在 `prepare` 里走一遍：鬼层、边界点、特殊回调各管一层，互不重写。
RK 的三个组合函数不收边界回调。



***

## 5. 无粘项怎样计算

核心文件：`solver.py`、`schemes.py`、`boundary.py`。

对 `axes` 中的每个计算方向分别执行：



```
守恒量 Q
  ↓ fields.py：填该方向所需鬼胞
  ↓ schemes.py::steger_warming
正通量 f+ 和负通量 f-
  ↓ 所选格式分别做 P/M 界面重构
单元界面通量 F(i+1/2)
  ↓ solver.py：相邻界面通量作差并除以步长
该方向的无粘右端项
  ↓
累加所有求解方向；有曲线度量时乘 Ajac
```

### 5.1 通量分裂

`schemes.py::steger_warming()` 使用 Steger–Warming 分裂，把格点通量分成正、负两部分，供迎风重构使用。



* 直角网格：该方向度量退化为单位向量。

* 曲线网格：把对应余子式 `(A1, A2, A3)` 传入分裂过程，使界面通量包含面面积权重。

* 平板中全零的非周期状态鬼层有专门保护，避免派生量计算出现无意义的 0/0。

### 5.2 可选重构格式



| `--scheme`       | 处理方式                                   |
| ---------------- | -------------------------------------- |
| `UP7`            | 七阶迎风模板，分别重构正、负分裂通量                     |
| `NND2`           | 三点 NND/minmod 限制重构                     |
| `WENO5`          | 五点 WENO-Z 非线性加权重构                      |
| `WENO7`          | 七点、四候选模板 WENO-Z 重构                     |

界面通量最终按守恒形式作差：



```
du = -(F_right - F_left) / h
```

曲线网格还会按照 `mesh.py` 提供的 `Ajac` 做相应缩放。

### 5.3 物理边界附近的处理



* `boundary.py` 提供周期、出流、壁面镜像和 Ev 鬼胞；`fields.py` 只重新导出这些
  canonical 入口，实际实现只在 `boundary.py` 一处。

* `schemes.py::flux_band_faces()` 根据 `DIF_BOUND` 在指定边界带改用原码单侧 / 降阶面通量公式。
  各格式分别声明原码 P/M 内核的 `(ka1, kb1)` 模板范围；新增格式可使用
  `schemes.make_flux_rhs(face_P, face_M, p_template, m_template, m_boundary="m")`
  包装并注册到 `SOLVE_SCHEMES`。模板偏移相对各自的 CUDA 内核节点。超出当前原码边界宏
  定义的范围会报错。

* WENO7 是唯一不跟原码的地方：原码 `OCFD_weno7_M_kernel` 在带内调的是 P 宏
  `boundp1/boundp2`，负通量的面值偏到右边那个面，离壁第 4 格的负通量差分被抵消，
  壁面附近通量有梯度时就多出一份汇。2026-12-01 起改用 M 宏（原码 WENO5、WENO7_SYMBO
  内核的调法），带内 3 个面和原码不再一致；要复现原码这一行为时传 `m_boundary="p"`。
  `experiment/test_band_faces.py` 用线性通量盯着各格式的带内差分。

* 边界带公式的原码核对笔记已移到 `docs/boundary_scheme_notes.md`。



***

## 6. 粘性项怎样计算

核心文件：`viscous.py`；物性参数：`PhysParams`。

计算链为：



```
守恒量
  ↓ 恢复 u/v/w、温度和 Sutherland 粘性系数 μ(T)
  ↓ CD6 或 CD8 计算速度梯度、温度梯度
  ↓ 组装粘性应力 s11...s23 和能量通量 E1/E2/E3
  ↓ 对粘性通量填鬼胞，再沿各求解方向求散度
  ↓ 正号累加到动量和能量右端项 du[1:5]
```

具体处理：



* 空间导数使用六阶或八阶中心差分，对应 `--vis-order CD6/CD8`。

* `DIF_BOUND` 指定的边界带使用 `band_one_sided()` 的单侧差分。

* 曲线网格下，先求参考方向导数，再通过度量组成物理梯度，并构造面积加权粘性通量。

* Sutherland 公式使用 `Ref_T`；`Re` 控制粘性大小，`Pr` 进入热传导能量通量。

注意：Sod 初值采用常见的 `E = p/(gamma-1)` 验证约定，与粘性模块的 OCFD `Ama` 无量纲约定不同。程序保留 `sod + --viscous` 的灵活性，但会打印警告；研究粘性时应优先使用 Taylor–Green、Poiseuille 或 plate 的相应约定。



***

## 7. 边界和源项在哪里处理



| 类型        | 文件                        | 具体处理                                 |
| --------- | ------------------------- | ------------------------------------ |
| 周期边界      | `boundary.py`             | 从对侧内区环绕复制鬼胞                          |
| 出流     | `boundary.py`             | 保持已有状态鬼层，不覆盖出口边界点；缺省不开单侧带       |
| 槽道双壁      | `channel.py`              | 只写壁面层；压力 / 温度按壁面类型外推；鬼层清零 + 该侧单侧带      |
| 平板入口      | `boundary.py` + `plate.py` | 通用 INFLOW：写边界点 + 四层鬼层同一剖面，可来自 1D 剖面文件 |
| 平板出口      | `boundary.py`             | 保持已有状态鬼层；CGNS 的 `external_flow` 初始出口鬼层为零              |
| 无反射出流    | `boundary.py` + `schemes.py` | 原码 `NON_REFLETION` 口径：鬼层、Ev、边界带与出流相同；无粘 RHS 在边界内点只留一半分裂通量差（低侧丢正分裂、高侧丢负分裂） |
| 平板下壁 / 顶部 | `plate.py` / `boundary.py` | 下壁只写壁面点（ρ 两点外推 + 无滑移 + ρ Cv Tw）；顶部远场只写最后一层内点，鬼层清零 + 该侧单侧带 |
| 通用体积力     | `cases.py::apply_forcing` | 动量源 `rho*G`，可选能量做功源 `rho*u*G`        |
| 槽道专用体积力   | `channel.py::body_force`  | 按 `ChannelBC.F` 生成源项；是否做功由 `work` 控制 |
| 库的源项函数（只有一块的网格） | 内置网格：`multiblock.py::build_single`（`Block.sources`）；一块的 CGNS 网格：`runner.py::_start_multi` → `multiblock.py::attach_source` | `source(q, info)` 返回五个守恒量的增量，每个 RK 阶段在无粘、黏性、`apply_forcing` 之后逐点相加；形状必须和 `q` 相同，库显式查；多块不收（见 1.5） |

与原码 channel 逐项对拍时使用 `--forcing-work off`，因为原码对应内核只添加动量源。正式 `main.py` 的默认值为 `on`。
`forcing_work` 管的是 `apply_forcing` 的做功项，不管用户回调的第五分量。

### 7.1 单块网格与边界描述（第 1 步）

文件：`mesh_data.py`。

`init.py`（`prepare`，经 `state_of`）在消费入口由
`from_case(case)` 即时构造只读快照 `BlockMesh`，而不是另外保存一份配置。描述包含：

* `grid`、`dxs`、`axes`、`bcs`：直接复用算例字典里的对象/值；
* 六侧 `FaceBoundary`：每侧语义（periodic/outflow/wall/inflow/farfield）、当前
  执行来源（`halo` / `callback` / `callback+halo`）和该侧的边界带开关；
* `dif_bound`、`dif_axis_map`：保留原码六标志与 JAX 轴映射（平板仍是 `(0,2,1)`）；
  但**执行用的带不再读这六个标志**，改由各面的 kind 派生（见 7.2）；
* `metrics`、`coords`：只有算例真的提供时才引用；没有就保持 `None`，不伪造。

描述现在由 `boundary.build_execution` 转成唯一一份 `BoundaryExecution`，求解函数
（`multiblock.compile_blocks`）用它决定轴级 `bcs` 与 case 回调；描述不写回算例字典，避免出现
两份可独立修改的状态。构造必须发生在创建 JIT 闭包之前；之后修改 `case` 不会回溯
已经建立的闭包。

### 7.1.1 CGNS 网格的读取

文件：`mesh_cgns.py`。V1.0 计划 Step 3.5 起一个 zone 和多个 zone 的文件走同一个读取器
`read_cgns_zones()`：读 HDF5/CGNS 的 `CGNSBase_t`、`Zone_t`、`GridCoordinates_t`、`ZoneBC_t` 和
`GridConnectivity1to1_t`，坐标转成 `(nk,nj,ni)`，`PointRange` 的 1-based 索引转 0-based，按文件
顺序交出各个 zone，只做结构校验；给了 `zone` 就只读名字对得上的那一个。`one_zone()` 读只有
一块的网格（恰好一个 zone，或者显式选一个），工具和测试用。边条类型原样读出，能不能算由
`multiblock.build_topology` 的拓扑校验说了算。

当前执行子集：三维 `Structured`、`Vertex` 坐标、`GridConnectivity1to1_t`（同块的自连接按块内
周期处理）；支持通过 `FamilySpecified`、`FamilyName_t` 和 `FamilyBC_t` 解析边界类型。
`BCWall` 映射 `WALL`，`BCInflow` 映射 `INFLOW`，`BCExtrapolate`、`BCOutflow`、
`BCOutflowSubsonic` 映射 `OUTFLOW`，`BCFarfield` 映射单面的 `FARFIELD`。
本项目约定 `BCSymmetryPolar` 为周期，须同轴正负整面成对；`BCSymmetryPlane`
不支持；`BCOutflowSupersonic` 映射 `NONREFLECTING`（原码 `NON_REFLETION` 口径，
SIDS 字面是"全部外推"，与此不同；零梯度出流用 `outflow` 加 `boundary.outlet_ghost="copy"`，目前只有 CGNS 的 `external_flow`
消费该开关；内置 plate 与其他算例给出时会在配置解析阶段报错。
`BCWallViscous*` 和其他 `BCInflow*` 类型不在执行子集内，拓扑校验点名拒绝。CGNS 不解析 `BCDataSet`。
配 CGNS 网格的 `external_flow`，入口、远场原始量和壁温由 JSON 的 `boundary` 提供；
其他算例的默认来流按各自配置确定。远场那一侧（平板网格是 j+）是否开原码的单侧差分带
（`DIF_BOUND`）由 `boundary.farfield_band` 决定：缺省 `false`，`external_flow_faces` 把远场的
`dif_band` 关掉，与 2026-12-09 之前的行为逐位相同（此时顶部几排的中心模板会读到清零的远场
鬼层）；写 `true` 时保留 `mesh_cgns` 给的 `dif_band`，远场侧按单侧模板重构。两种情况下远场鬼层
都清零（`halo_mode(FARFIELD)` 是 `HALO_ZERO`）。实测开带后 M10 粗网格的最低温度不再钉在顶部
远场，网格尺度二阶差分稳定。真实平板网格的一步三阶段 RHS 与末态已与
原码对拍签收，范围与待验项见 `docs/archive/experiment/step49_progress_2026-11-19.md`。
读取器自己拒绝 `CellCenter`、`Rind>0`、`PointList`、`Periodic_t`、一般的 `GridConnectivity_t`
和二维 zone。

### 7.1.2 多块 CGNS 接入（第 6、7 步）

文件：`multiblock.py`。给了 CGNS 网格就走它（V1.0 计划 Step 3.5：一个 zone 和多个 zone
同一个入口）；`--cgns-zone` 只读名字对得上的那一个 zone，按一块的网格走。只认一种网格：

- 一个 `CGNSBase_t`，所有 zone 都是三维 `Structured`；
- 块与块之间用 `GridConnectivity1to1_t` 相接，`Transform` 是 `(1,2,3)`（缺省即是），
  低侧面接高侧面；一个面可以分成几段，分别接不同的邻居；两个方向各写一条记录；
- 周期只留在块内：周期方向没有被切开时，沿用同轴成对的 `BCSymmetryPolar`，或同块相对
  整面的 1to1 自连接。带 `Periodic_t` 的连接在读取器就拒绝：跨块的是周期接缝（两个对应
  的周期面分属两块），求解器不支持；同块自连接带了它也不收。`Grid/split_cgns.py` 切网格
  时把周期轴切开，同样报错；
- 每个面元恰好被一条边条或一段连接覆盖。

启动后依次做两件事：

1. **放行**：先核对配置，不在放行范围里的在读坐标之前报错。这一步只读各 zone 的名字、类型
   和尺寸（`--cgns-zone` 先挑，没选中的 zone 坏不坏不影响）；文件打不开、没有 Base 或 Zone 也
   在这里报（`the CGNS mesh cannot be read`）；有 zone 读不出来的（不是 `Structured`、节点残缺、
   尺寸解不出）按网格校验报错，消息以 `the CGNS mesh failed validation` 开头。
   - 生效值：算例 `external_flow`、固定的正步长。格式、精度、粘性、特殊边界脚本都放行，
     范围和单块一样。验收过的组合：`WENO7` + FP64 配无粘、CD6、CD8（出口 `keep` 和
      `copy` 都验了）；其余三种格式（`UP7`、`NND2`、`WENO5`）各验了无粘两步、粘性 CD8 两步和
      粘性续算；FP32 验了 `WENO7` 的无粘、粘性 CD8 各两步。
   - 粘性项可以打开（第 7 步）。打开时粘性导数的阶数取 `CD6` 或 `CD8` 都放行（CD6 是
     补尾巴 C1 加的）；粘性关闭时阶数不参与计算。
   - 不能显式给出，取值与缺省相同也不行：`--ni`、`--nj`、`--nk`、`--tw`、`--plate-x0`、
     `--plate-x1`、`--plate-h`、`--plate-dif-bound`（内置的 plate 用它显式给 DIF_BOUND 的六个
     开关，写法是六个 0 或 1，用空格或逗号分开）。这几项 CGNS 网格用不着：尺寸由各 zone 的
     `VertexSize` 定，壁温走 `boundary.wall_temperature`，平板参数属于内置网格。
   - 自由来流的两个角和壁温只从 JSON 的 `boundary` 读，壁温要大于 0，命令行没有对应的
     选项。入口剖面可以由 JSON 或命令行给：网格有入口面时必须给，没有时不能给。
   - 参考尺度（`numerics.flux_scale` 或 `--flux-scale SX SY SZ`，CGNS 网格必填，单 zone 也
     一样）：WENO 的 ε 要按等价单块的全局顶点数换算。把等价单块的全局顶点数记作 (Ni, Nj, Nk)，
     第 axis 个分量是其余两轴 (N−1) 的乘积；只有一个 zone 时就是它自己的顶点数。
     100×40×40 对应 `1521 3861 3861`。它不是顶点数，也不是某一块的尺寸：按某一块填
     会让界面上的面值差出 2×10⁻⁵。校验只拦得住明显填小的，即某个分量小于任何一块按
     自身尺寸算出的值；各块尺寸相同时，按单块尺寸填也能通过，所以数值要按上面的算法算。
2. **校验**（`build_topology`）：读入全部 zone 后查连接、边条、覆盖表、每个面的归类和
   块的尺寸。有问题就报错，消息用原名指出是哪个 zone 的哪条连接或哪条边条；读坐标、
   校验时出的其他异常也报成这一句，消息里带原始异常的类型和文字；Base 下打不开的
   链接点名报错。通过的网格打印一份接口报告：每个接口对的两侧块、面、范围、对应
   点数和最大坐标差。

每个 RK 阶段的顺序是：各块从自己的阶段态做物理准备，全块同步交换接口上的守恒量
鬼胞，各块算无粘右端项，最后用准备之前的阶段态做 RK 组合。整步结束后全块再做一次
带交换的准备。接口旁的坐标和度量在装配时就换好：切口旁取供体的内区值。单块走的是
同一个 `solve_step`（`build_single` 装成一块、交换表为空），整步整个编成一个 jit
（`whole_step`，`runner.single_stepper` 就用它）。

粘性打开时，算完无粘右端项以后多出三步：各块用同一份准备且交换过的状态算自己的粘性
通量 `Ev`（`viscous.viscous_fluxes`；三个计算方向各四个分量，共 12 个平面，物理面和
块内周期面上的 `Ev` 鬼胞在这里按单块的规则填好），全块同步交换一次 `Ev`，各块对换过
的 `Ev` 求导并累加（`viscous.viscous_divergence`）。单块走的也是这两段，只是中间没有
交换；`viscous_rhs` 是把这两段连起来的辅助函数，测试在用。

一个面分成几段时，几段只在棱或角上相接，相接的顶点只归一段：两个切向轴上下标都
较小的那个相邻面元所属的段。T 形处它就是切向起点较小的段拥有那条棱；长棱对着两条
短棱、四段相接的角点，也只有一个写入者，结果与段的先后无关。坐标、度量、守恒量和
粘性通量 `Ev` 共用这一张表，建表后自检每个接收槽恰好被一张表写到，逐槽比对，不只是
数个数。

`Ev` 的交换只覆盖面内、另外两个下标在内区里的鬼胞，块角的鬼胞从不填。这样够用：
内区的粘性右端项只沿三个坐标方向取点，读接口外的守恒量或 `Ev` 时，读的是面内的
鬼胞；块角上的坐标只进得到鬼胞度量，而粘性项里的度量是逐点用的。
`experiment/test_step7_step.py` 在四个合成小网格上把块角的度量、守恒量、`Ev` 分别换成
NaN，内区三个阶段的粘性分项逐位不变；把块角的坐标换成 NaN 后重算度量，内区的度量逐位
不变。所以块角处的坐标不需要另外处理。

`Grid/split_cgns.py` 切网格、`Grid/assemble_single.py` 拼整块时，都在网格旁边写一份同名的
JSON（旁记），记着源网格、
等价单块的全局顶点数 `global_vertices` 和每块在全局上的起止下标。多块运行用其中的
`global_vertices` 给物理面旁的坐标鬼层选规则，与等价单块相同。没有旁记文件、或旁记
里没记这一项时，各块按自己的轴长选。文件在而读不出来，或者这一项不是三个 1 到
2³¹−1 的整数，报错。

输出与内置网格是同一种布局：每个保存步一个 NPZ，里面每块一个数组 `b{块号}`（原始变量，形状
`(5, nk, nj, ni)`），带一份块清单 `_blocks`。块清单照旁记的结构写，另加每块的 `size`：
旁记里的块名按顺序与网格的 zone 一致、每块的起止下标与尺寸对得上时，记全局顶点数和
各块的起止下标；块名对不上时打印一句提示，不记位置。读回用 `io.load_checkpoint`，把
各块的数组换成守恒量、拼回等价单块的内区用 `io.assemble`。每个显示步每块各打印一行
诊断。多块的检查点只能从多块的运行续算，文件见开头的“续算”。

验收网格可以用 `Grid/split_cgns.py` 从 plate 单块网格切出来：`python Grid/split_cgns.py`
把六个预设写到 `Grid/step6_meshes/`（不入库）。三个验收网格各跑两个整步，三个阶段的
右端项、准备之前的 `q1`、`q2` 和末态与等价单块按阈值比较，见
`experiment/test_step6_acceptance.py`。阈值写在 `experiment/step6_support.py`：每个
守恒量各有相对容差（1e-11 乘自身最大值）和绝对容差（1e-13 乘参考场五个分量的最大
值），近零的守恒量由后者控制。六个预设里另有一个 `box27`：25×25×25 个顶点的均匀长方体
（间距 0.5、0.7、1.1，边长 12、16.8、26.4）沿三个方向各切两刀，27 块、54 个切口，中心块
的六个面全是切口。它不是从 plate 切出来的，等价单块是同样大小、六个面全为远场的长方体；
中心块没有物理面，物理准备整块跳过，这一条由它来验。

粘性打开的验收分两层，阈值与无粘时相同。第一层（`experiment/test_step7_acceptance.py`）：
三个验收网格各跑两个整步，比较三个阶段的总项和粘性分项、`q1`、`q2`、末态；粘性分项
的最大差 1.2e-12，总项 1.5e-10。第二层（`experiment/test_step7_linear.py`）：四个合成
小网格（两块切口、T 形、阶梯、一格宽的条带）上放线性场和常数来流，一步的
粘性右端项与各自的等价单块比较，最大差 4e-16。不换 `Ev`、换 `Ev` 时取错层、切口面
被套上单侧公式、RK 组合用了准备过的状态，这四种错误都被验收发现。

粘性导数的阶数 CD6 也放行（补尾巴 C1）。上面两层验收和四种注错对 CD6 各验了一遍；比较
分四层：全域、接口邻域、物理边界带、其余。物理边界带是各块里紧挨着打开了单侧公式的那
一面的几层，验收网格上只有壁面；切口面不套单侧公式，有测试盯着。

入口剖面的行也靠旁记：多块网格里有 `BCInflow` 面时，有入口面的块按旁记里自己的 j 向范围取
剖面的行，网格旁边没有可用的旁记就报配置错误。只有一块的网格用不着旁记。

自己的多块网格怎么跑、怎么验，见 1.4。

还没做的：`external_flow` 以外算例的粘性、和原码多块结果的对拍（原码的构建和对比排在数值验证里）、
翻转和轴交换的连接（第 10 步再定）。

### 7.2 统一边界执行与扩展入口（第 2 步）

文件：`boundary.py`、`mesh_data.py`、`init.py`。

通用边界（周期、出流、计算 j 方向壁面镜像、远场、非周期鬼层清零）只在 `boundary.py` 实现；
`fields.py` 只重新导出 canonical 名，`channel.py` / `plate.py` 保留壁面和回调的兼容入口，
壁面及平板的已有状态赋值公式由 `boundary.py` 提供。`build_execution(case, desc=None)` 在 JIT 前完成：

* 校验 `case["bcs"]`、六侧 `FaceBoundary` 与 `bc_apply` 是否同源；
* 拒绝“有回调但无专属标记”“多个专属标记同时存在”“固定六侧与 bcs 矛盾”
  “通用 WALL 不在计算 j 方向”等组合，未知组合直接报错，不静默改成出流；
* 返回 `BoundaryExecution(mode, bcs, callback, faces, inflow, band, ...)`，`mode` 为
  `generic` / `channel` / `plate`；库的边界函数和特殊边界脚本后来挂到 generic 的 `callback` 上。

### 7.2.1 三层分工：鬼层、边界点、特殊回调

`BoundaryExecution.prepare(q)` 固定三段，后段可以覆盖前段，但职责不交叉：

| 层 | 谁负责 | 做什么 |
| --- | --- | --- |
| 1. 边界点 | `write_faces` | INFLOW 写边界点 + 四层鬼层（同一剖面）；WALL 写壁面点；FARFIELD 写最后一层内点；壁面和远场只写横向内区；OUTFLOW/PERIODIC 不赋值 |
| 2. 鬼层 | `fill_faces` | 周期复制对侧内区；INFLOW 和出口保持已有值；壁面与远场清零 |
| 3. 回调 | 库的边界函数、特殊边界脚本、算例自己的 `bc_apply` | 只在常规赋值之后改局部区域（加射流、改壁面点…），继承该面的 band，自己不设 band |

三段顺序是 **写边界点 → 填鬼层 → 特殊回调**；回调最后写，避免其结果被常规填充重写。

口径依据：原码 `OCFD_bc()` 只在六个块边界面调 `pri_to_cons_kernel`（单层平面），
`commen_kernel.cu` 注明 "eyes on cells WITHOUT LAPs"，未被赋值的鬼胞保留初始化值；入口的填鬼是
入口 `do_u2d_inlet_kernel`（`for(i=0;i<=LAP;i++)`），所以 INFLOW 单列一支。壁面与远场的状态鬼层清零、边界点单独赋值；是否使用单侧带由各面配置决定。
本次原版 IBC=124 出口没有赋值函数，出口状态鬼层保留初始化值；`INIT_STAT=1` 参考中的值为零，`INIT_STAT=0` 可以不同。当前通用出口按此保持语义执行，算例负责初值，它并不等同零梯度出口。

`fill_wall_j` / `fill_halos_j(WALL)` 这一对只服务槽道壁面这种整轴同类型的算例，
按面路径不要用（`mesh_data` 给每侧单独的 `FaceBoundary`，双壁各自清零）。

### 7.2.2 边界带按面配置

构造 face 时 `dif_band(kind)` 为壁面和远场提供默认值；实际执行读取每个 `FaceBoundary.dif_band`，经 `dif_axis_map` 组成六侧 `DIF_BOUND`。CGNS 的 external_flow 参考明确设置远场为 0、壁面为 1，以匹配当前 OCFD 参考配置；其他 case 可以根据自身口径设置。算例字典里的旧 `dif_bound` 只留档。

### 7.2.3 INFLOW 剖面

`write_faces` 对 INFLOW 面写“边界点 + 四层鬼层”，值取自 `case["inflow"]`：

- `external_flow`：每块执行器的 `inflow` 是剖面文件里属于本块的那几行 `(5, 1, nj)`；只有一个
  zone 时就是整份剖面。剖面文件由 `boundary.inflow_profile` 或 `--inflow-profile`
  给，整张网格有没有入口面决定它是必须给还是不能给（1.3）。`inflow.py` 读文件：首行表头，其后
  `y rho u v T`，`w≡0`，与格点逐点对应、不插值，行数要等于整张网格 j 方向的点数。
- 内置的平板（不配 CGNS 网格）：`case["inflow"]` 是 `(5, nk, nj)`，可以由 `case.inflow_profile`
  指定 OCFD 1D 文件；不指定时是均匀来流常数。
- 没有 `case["inflow"]` 而给了 `case["farfield"]` 时，入口按自由来流常数写；两者都没有（旧式
  特殊入口）时不赋值，整段交给算例回调。正式入口上 `external_flow` 有入口面时一定给了剖面，
  走不到这两种。


特殊边界只有回调这一个入口。运行时用脚本文件挂接见 1.3 的“特殊边界脚本”；走库时把函数交给
`run` / `steps`（1.5 节）。两者都由 `multiblock.attach_boundaries` / `attach_script_boundaries`
挂到 generic 执行器的 `callback` 上，单块和多块是同一段；`channel` / `plate` 的回调由算例字典的
`bc_apply` 给。回调只允许数组运算，不得把 I/O 放进 JIT。槽道三点压力外推和平板两点外推在
`boundary.py` 中分别保留原有公式。

***

（激波选择性滤波模块已于 2026-11-23 按 jisen 决定整体删除；历史行为见 git 与 OCFD_filtering.cu。）

## 9. 五个命令行算例分别怎样进入主流程

所有算例都由 `cases.py::build_case()` 统一返回 `case` 字典，后续主循环不再区分初值细节。
`channel` 已从 CLI 算例列表移除；`channel.py` 只作为壁面/初值库保留给 `plate` 和内部测试。



| 算例           | 初值和输入                                 | 求解方向与边界                  | 额外处理               | 验证辅助                              |
| ------------ | ------------------------------------- | ------------------------ | ------------------ | --------------------------------- |
| `sod`        | `make_initial_sod()` 生成左右常数态激波管       | x；x 出流，y/z 周期            | 默认无粘                    | `utils/exact_riemann.py` 提供 Riemann 精确解 |
| `tg`         | `make_initial_tg()` 生成周期正余弦速度场        | x/y；周期边界                 | 可叠加粘性              | `experiment/test_taylor_green.py`      |
| `poiseuille` | 内置 `make_initial_poiseuille()` | x/y；x/z 周期，y 双壁          | 始终计算粘性；x 向恒体积力 | 稳态层流剖面 |
| `plate`      | 均匀来流，边界层从入口向下游发展                      | x/y；入口 / 出口、下壁 / 顶部、z 周期 | 使用平板专用边界和鬼层口径      | 第 4.9 步与原码的逐步对拍（`docs/archive/experiment/`） |
| `external_flow` | 读 CGNS 网格：初场是均匀的自由来流 | 由文件里的边条决定；一个 zone 或多个 | 壁面等温；自由来流、入口剖面、壁温和参考尺度都要给 | 第六步、第七步的验收；多块对整块 |

### 9.1 CGNS 网格路径

CGNS 网格只走 `external_flow`；`poiseuille` 的 CGNS 分支 2026-12-03 删了，只剩内置网格。
只给 `--mesh` 时运行配置自动把 `mesh_format` 推断为 `cgns`。CGNS 的 `VertexSize`（离散点数）与
物理间距进入 `Ajac`，`dxs` 固定为索引空间 `(1,1,1)`，不需要 `dt_dxs`。所有 CGNS 网格走同一个
入口（7.1.2，V1.0 计划 Step 3.5）：单个 Base、三维 `Structured` zone、每个面元恰好被一条边条或
一段连接覆盖；`--cgns-zone` 只读名字对得上的那一个 zone，按一块的网格走。

#### 多块 external_flow

多 zone 的 CGNS 文件不给 `--cgns-zone`，所有 zone 一起算。自由来流的两个角和壁温只有 JSON 能给，
还必须给参考尺度，所以配一份 `input.json`，网格路径相对这个文件。自己的多块网格怎么配旁记、
怎么算参考尺度，见 1.4。下面是一份能跑的例子：x2 是从参考网格切出来的两块，连着旁记可以用
`python Grid/split_cgns.py --preset x2 --out-dir 多块目录` 切出来；它的第一块有入口面，所以要把
常数剖面 `Grid/testcgnstest-inlet-const.dat` 拷到同一个目录（这两条都在仓库根目录 `opencfd_jax/` 下
运行）。

```json
{
  "case": {"name": "external_flow"},
  "mesh": {"format": "cgns", "file": "x2.cgns"},
  "boundary": {
    "aoa": 0.0,
    "aoss": 0.0,
    "wall_temperature": 1.0,
    "inflow_profile": "testcgnstest-inlet-const.dat"
  },
  "numerics": {"scheme": "WENO7", "viscous": false, "vis_order": "CD8", "flux_scale": [1521, 3861, 3861]},
  "time": {"dt": 0.0001, "end_time": 0.0001},
  "output": {"dir": "output", "kstep_show": 1, "kstep_save": 1}
}
```

```powershell
python -m opencfd_jax.src.main --config 多块目录\input.json
```

运行时先打印接口报告和一行对流 CFL 数，再每个显示步每块一行诊断，输出一个检查点
`x2-istep-00000001.npz`，里面两块各一个数组 `b0`、`b1`，带块清单。


要打开粘性，把 `numerics` 里的 `viscous` 改成 `true`、`vis_order` 写成 `"CD8"`，再给一份
`physics`：

```json
"physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
"numerics": {"scheme": "WENO7", "viscous": true, "vis_order": "CD8", "flux_scale": [1521, 3861, 3861]}
```

物性与单块用同一个函数组装。启动时多打印一行 `vis-order=CD8 Re=1000.0 Ama=0.1
Ref_T=288.15 Pr=0.7`；`ref_t` 没给时取 288.15 K，并像单块一样给出提示。`vis_order` 取
`CD6` 或 `CD8` 都放行，这一行和 `_meta` 里记的就是它。存盘的文件名与无粘时相同，`_meta` 只差粘性开关一项。

旧 `channel` 的外部文件链（`--in`、`--field`、`--mesh` OCFD dat）已删除；`infile.py`、
`mesh.read_ocfd_mesh/read_ocfd_field`、`channel.py` 只保留为内部库和旧测试依赖，
不再有正式入口。

### 9.2 平板

平板算例命令示例：



```
python -m opencfd_jax.src.main --case plate `
  --ni 200 --nj 256 --nk 6 `
  --scheme WENO7 --viscous --vis-order CD8 `
  --Re 10000 --Ama 0.0955 --ref-t 1 `
  --dt 0.000009051060300912213 --end-time 0.000009051060300912213
```



***

## 10. 文件导航：想找某一步就看哪个文件



| 文件                 | 责任                                |
| ------------------ | --------------------------------- |
| `main.py` | 命令行：参数定义、输入文件检查、输出目录、启动出错时的退出方式；`run` 把选网格、建算例、启动、推进串起来 |
| `runner.py` | 启动，命令行和库共用：`select_mesh`（选网格：内置网格还是 CGNS 网格）、`prepare`（建算例，返回 `Case`）、`start`（装配、启动信息、续算、CFL、预热，返回 `StartedRun`）；内置网格的 `single_kernels`、`single_stepper` |
| `advance.py` | 推进循环（`run`）和它拿到的 `StartedRun`：取步长、走一步、按节奏诊断和存盘，开了 `rolling_plt` 时存完顺手写 plt，到了取片的步写切片，采样本的步累加平均；单块和多块共用 |
| `library.py` | 库接口：`load`、`run`、`steps`，边界函数拿到的网格信息（1.5） |
| `init.py`           | 初始化编排：解析配置、精度、网格、数组、初场和边界组装 |
| `runtime_config.py`| `input.json` 读取 / 校验 / 合并 / 输出前缀（第 3 步） |
| `cases.py`         | 五个命令行算例的网格、物性、初值、边界与通用体积力            |
| `fields.py`        | 守恒量数组布局、`Grid`、canonical 边界入口重新导出          |
| `axes.py`          | 计算 i/j/k 词表、尺寸和六侧标签工具                  |
| `boundary.py`      | 通用鬼胞填充、壁面镜像、Ev 与统一边界执行配置       |
| `solver.py`        | 单方向 / 多方向无粘 RHS、声速、SSP-RK3、启动时报告的对流 CFL 数；没有 CFL 自适应步长 |
| `schemes.py`       | Steger–Warming 分裂、各对流格式、边界面通量带    |
| `viscous.py`       | 物性、CD6/CD8、单侧导数、应力与粘性通量散度；`viscous_fluxes` 和 `viscous_divergence` 两段供多块在中间交换 `Ev` |
| `mesh_cgns.py`     | CGNS/HDF5 读取（一个 zone 或多个）：坐标、边条、1to1 连接，只做结构校验；显式选 zone |
| `multiblock.py`    | CGNS 网格：入口（选 zone、放行、拓扑校验）、交换表、逐 RK 阶段的编排（第 6 步）；粘性通量的交换和粘性分支（第 7 步）；求解函数单块和多块共用（`build_single`、`compile_blocks`、`solve_step`、`whole_step`） |
| `channel.py`       | 内部槽道壁面/体积力库；不再是 CLI 算例               |
| `plate.py`         | 平板形态封装：自由来流常数、入口剖面形状、`apply` = 只写壁面点 |
| `inflow.py`        | OCFD 1D 入口剖面文件读取（`y rho u v T`，`w≡0`，不插值） |
| `mesh.py`          | 原码网格 / 场读取、坐标补层、曲线网格度量（内部库）         |
| `mesh_data.py`     | 单块网格与六侧边界的只读描述（第 1 步）             |
| `infile.py`        | 原码 in 文件键值解析（内部库；无正式入口）              |
| `ana.py`           | 平均总能量、NaN 检查和诊断行                  |
| `io.py`            | NPZ 检查点读写、续算的起点（`restore_run`：读检查点、核对网格、换内区）、原始量与守恒量的换算（含按续算口径重建的 `rebuilt_conservative`）、检查点里的时间平均状态（`load_mean`、`has_mean`）和只读 `_meta` 的 `load_meta` |
| `tecplot.py`       | Tecplot 二进制 .plt 的写出和读回（v112）：滚动输出和离线转换脚本 `outputest/snapshot_to_plt.py` 共用的编码器；字符串按 UTF-8 的字节逐个写成 INT32（Tecplot 读字符串时每个 INT32 就是一个字节，按码点写的话低字节为 0 的字符会把字符串提前截断、头段错位）；中文的标题、zone 名和辅助数据已在 Tecplot 2025 里验过能打开（2026-12-11） |
| `slices.py`        | 切片保存：读 `collection` 的取片计划、块号和区间对着块核、每片写一个 npz |
| `statistics.py`    | 时间平均：采样计划、各块的累加器、`_FILEm.npz`、检查点里的累加状态 |
| `digitalfilter.py` | 数字滤波湍流入口的生成器：读目标文件、卷积核、Cholesky 矩阵、推进一次、检查点里的入口状态 |
| `utils/exact_riemann.py` | Sod 的 Riemann 精确解，仅用于验证           |
| `utils/clbl.py` | 可压层流边界层的逐站推进（CLBL 的转写），给算例算入口剖面 |
| `utils/wall_jets.py` | 壁面射流的边界函数：速度入口 `sine_jet`、压力入口 `pressure_jet`（圆孔、矩形区），运行脚本里交给库的 `boundary=` |
| `errors.py`        | `SetupError`、`RuntimeExecutionError`：配置/初始化错误和运行期错误 |
| `config.py`        | JAX FP64/FP32 开关                  |
| `__init__.py`      | 包级说明和核心模块导出；`utils/__init__.py` 只是包说明 |

打包和库的入口在仓库根目录，不在 `src/` 里：`pyproject.toml`（发行名 `openjaxyum`）和 `oj.py`（只转出 `load`、`run`、`steps` 三个名字）。

网格工具在 `Grid/` 下，不在 `src/` 里：`split_cgns.py`（把单块切成多块）、`assemble_single.py`（拼回整块）、`override_cgns_bc.py`（改边条）、`make_cgns_fixture.py`（合成测试网格）、`download_cgns_samples.py`（下载 CGNS 官方样例）。
`utils/` 里是不在求解链上的工具，求解器本体不依赖它。

和原码的逐点对拍已经收口（2026-11-22），2026-12-02 起对拍工具按 jisen 的要求删除，不再做；当年的对拍记录和签收在 `docs/archive/experiment/`。



***

## 11. 最容易混淆的几个点



1. **右端项不等于状态更新**：`multiblock` 的求解函数只算每个阶段的 `L(Q)`；真正更新状态的是 `solver.rk3_q1/q2/q3`，由 `solve_step` 逐阶段调用。单块和多块是同一份。

2. **没有滤波**：激波选择性滤波已在 2026-11-23 从正式入口删除，RK 整步之后不再做后处理。

3. **输出不含鬼胞**：内存数组每方向多 8 层，NPZ 只有物理内区。

4. **空间数组的计算轴顺序是 `(k,j,i)`**：计算方向按 `(i,j,k)` 排列，代码通过 `fields.array_axis()` 映射；命令行/接口的旧 `x/y/z` 标签依次对应计算 `i/j/k`。

5. **无粘和粘性是两条独立空间离散链**：前者走 “通量分裂 → 界面重构 → 通量差分”，后者走 “梯度 → 应力 / 热流通量 → 再求导”。

6. **专用边界先于每个子步的 RHS**：channel 和 plate 不只是计算结束后修边，而是在每个 RK 子步中维护边界状态。

7. **Poiseuille 的曲线度量是可选的**：内置网格走直角假设（`Ajac=1`）；给 `--mesh` 才读取 CGNS 并计算曲线度量。

8. **验证模块不参与正式求解**：`utils/exact_riemann.py` 是 Sod 的 Riemann 精确解，只有 `experiment/test_sod.py` 用它。

9. **多块的参考尺度不是块的尺寸**：`flux_scale` 取等价单块的全局顶点数来算，多块文件自己不携带这个数，所以要显式给（7.1.2）。
