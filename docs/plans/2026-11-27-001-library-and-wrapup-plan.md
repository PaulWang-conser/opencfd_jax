---
title: 库接口与收尾 - Plan
type: feat
date: 2026-11-27
topic: library-and-wrapup
artifact_contract: ce-unified-plan/v1
artifact_readiness: draft
execution: code
product_contract_source: ce-plan-bootstrap
---

# 库接口与收尾 - Plan

> 2026-11-29 的补充：`oj.load` 也接受配置字典（结构和 `input.json` 相同，相对路径按当前
> 目录解析），决定和做法记在 `2026-11-28-001` 的文末。本文里"load 读 input.json"的表述
> 按此理解。

## 还等 jisen 定的一处

1. **多块要不要支持出口的 `outlet_ghost`。** 多块现在只放行缺省的 `keep`，显式给了 `copy` 就报错。也就是说，jisen 的多块网格现在只能用“鬼胞保持原值”的出口。要在多块上用零梯度出口，得把这一项放开并接好。放开不难，但 jisen 还没有定；定之前维持现状。

已经定了的：

- **CGNS 和多块那条路的名字是 `external_flow`**（jisen 2026-11-27 定；sol 的建议）。内置的 `plate` 算例保留原名。
- **来流的写法**（jisen 说可以，并重申入口面没给剖面文件就报错）。
- **库名和用法**：`pip install openjaxyum`，代码里 `import oj`，import 以后在脚本里写特殊边条。
- **开工**：jisen 说“按照 sol 的建议开工”，顺序就是下面 Goal Capsule 里写的。

jisen 还问清了一件事：“多块只能用于 plate”指的是什么。回答：入口、壁面、远场、出口、周期这几种边条，每个面是哪一种由 CGNS 文件决定，这是放开的；写死的有三处，壁面只能在每块的 j 方向、初场是均匀的、必须给壁温。多块现在不能挂特殊边界脚本（放行清单明确拒绝），库接口的第一版也只管单块，多块是第二版。

---

## Goal Capsule

- 目标有三件。**收尾（W 组）**：把 jisen 自己的多块网格从“跑得起来”验到“算得对”，同时把来流的给法定下来，给 CGNS 这条路改名，启动时报告 CFL 数。**库接口（L 组）**：在自己的 Python 里 `import oj`，读 `input.json` 和网格，传一个自己写的边界函数，算完把流场拿回来。**数值验证（N 组）**：先让原码 OCFD 算同一网格同一工况，到定常再对比。
- 做的顺序：W1 改名 → W3 拼整块 → W2 来流 → W4 对照 → W5 CFL → W6 README → L 库接口 → N 数值验证。W2 排在 W3 后面，因为 W2 里多块取剖面的行要用旁记，旁记是 W3 的工具写的。
- 依据：jisen 在 2026-11-27 逐条定的（见 Key Decisions 和 Sources）；sol 对这份计划的审查（见文末“实施记录”）。
- 约束：命令行入口保留；不传边界函数时，库算出来的结果和命令行在同一台设备上逐位相同；只检验 FP64；原码树不动。
- 未决：开头那一处（多块的 `outlet_ghost`）。

---

## Product Contract

### Summary

三组。**W 组**是收尾：拿 jisen 的多块网格做验收，加上改名、来流的给法、CFL 报告。**L 组**是库接口。**N 组**是数值验证，只写已定的第一步。上一份计划里没做的四项，jisen 定了拿掉、有需要再做：对称面、`BCWallViscous*`、单块一个面分几段、滚动可视文件。

### Problem Frame

**多块网格的现状**（2026-11-27 实测，只读网格，临时文件放系统临时目录）。

网格是 `Grid/Multi/Multiblock.cgns`，Pointwise 2023.2.2 导出，没有入库。第一版有一块在 y 方向只有 5 个点、外面是物理面，程序拒绝，要求至少 7 个。第二版边条类型大部分是空的，程序拒绝。第三版（18:45 导出）跑通了：

- 五块，沿 x 接成一条链，中间一段沿 y 切成两块：`blk-7` 32×50×50，`blk-6-split-1` 91×43×50，`blk-6-split-2` 91×8×50，`blk-5` 104×50×50，`blk-4` 76×50×50。
- 六个接口对，都是同向的普通切口，接缝两边的坐标差是 0。周期在 z 方向，没有被切开，每块自己一对。
- 边条：周期 10 条，壁面 4 条，远场 5 条，出口 1 条，都是程序认的类型。入口（x=0）和四个顶面同一族，都是 `BCFarfield`。jisen 确认入口就是自由来流。
- 无粘、粘性 CD8、粘性 CD6 各跑一步，都跑完，结果都是有限值。CPU 上每一步（含编译）约 14 秒。
- 试算的参数是随手填的：参考尺度 `2401 14651 14651`（按 300×50×50 算），`dt=1e-5`，`Re=1000`，`Ama=0.1`。

这只说明跑得起来，**还没有按四个区域、按正式的验收比过**，所以不能说算得对。另外网格旁边没有旁记文件。

sol 审查这份计划时自己做过一个探针（实现方没有复现）：在系统临时目录把五块拼成 300×50×50 的整块，生成两份检查点，用现在的命令行无粘、CD6、CD8 各跑两步，按第六步的系数比全域，逐块原始变量的最大误差不到阈值的 8.6e-5。它没有分四个区域。这说明 W3、W4 的做法多半走得通，正式的验收仍按 RW2、RW3 做。

**入口剖面的现状**（2026-11-27 实测）。

配 CGNS 网格时给入口剖面文件，不生效：给一份速度从 0.5 变到 1.0 的剖面，跑一步，结果和不给剖面时逐位相同，也不提示。原因是读剖面的代码只写在“内置 plate”那一条路上，CGNS 那条路没读；现有的三条剖面测试也都只用内置网格。多块那条路明确拒绝这个选项。

**名字的现状。** 外部网格（CGNS，单块和多块）现在只能配算例名 `plate`。代码、报错、文档里把这条路都叫 plate。`plate` 这个名字还写在检查点的 `_meta` 里，续算时程序会核对算例名（`io.check_mesh`）。

**多块现在拒绝的两样东西。** 放行清单里有两项和这次有关：`inflow_profile`（显式给了就报错）和 `boundary_outlet_ghost`（同上）。

**库接口的现状**（2026-11-27 实测）。

- 在自己的 Python 里 import 程序，读 `input.json`（连带网格），建初场和边界，不带边界函数算一步，拿到结果数组：这四步现在就通，但要自己拼四五个内部函数，而且只能在那个目录下 import。
- 挂一个自己写的边界函数，被两处拒绝。一是 `init.attach_specificboundary` 按算例名拒绝。二是 `boundary.validate_special_sides`：它要求没有回调面的方向上不能有入口，而这条路在 i 方向正好可以有入口。这条校验来自早期的“按方向”模型。
- 边界函数现在拿不到时间。它被编译进右端项里。
- 仓库里没有打包配置。

**CFL 的现状。** 原码有按 CFL 自适应的步长，这个程序删了，只认固定步长，启动时也不报告 CFL 数。

### 来流在 `input.json` 里怎么写

jisen 已确认的写法。单块和多块各给一份完整的，因为多块比单块多一项参考尺度、少一项出口的开关。

单块（网格里没有入口面时，不写 `inflow_profile`）：

```json
{
  "case": {"name": "external_flow"},
  "mesh": {"format": "cgns", "file": "../Grid/testcgnstest.cgns"},
  "boundary": {
    "aoa": 0.0,
    "aoss": 0.0,
    "wall_temperature": 1.0,
    "outlet_ghost": "keep",
    "inflow_profile": "../Grid/testcgnstest-inlet-const.dat"
  },
  "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
  "numerics": {"scheme": "WENO7", "viscous": true, "vis_order": "CD8"},
  "time": {"dt": 0.0001, "end_time": 0.0001, "end_step": 1},
  "output": {"dir": "../../output", "kstep_show": 1, "kstep_save": 1}
}
```

上面这份是参考网格的样子：它的入口那一面是 `BCInflow`，所以必须给剖面。给的是一份常数剖面（每一行都是自由来流的值），结果和现在一样。文件 `Grid/testcgnstest-inlet-const.dat` 由 W2 生成、入库。

多块（jisen 的网格：入口是远场，所以不写 `inflow_profile`；`outlet_ghost` 多块现在不给，除非 jisen 定了放开）：

```json
{
  "case": {"name": "external_flow"},
  "mesh": {"format": "cgns", "file": "Multiblock.cgns"},
  "boundary": {"aoa": 0.0, "aoss": 0.0, "wall_temperature": 1.0},
  "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
  "numerics": {"scheme": "WENO7", "viscous": true, "vis_order": "CD8",
               "flux_scale": [2401, 14651, 14651]},
  "time": {"dt": 0.00001, "end_step": 2},
  "output": {"dir": "output", "kstep_show": 1, "kstep_save": 1}
}
```

- **自由来流**用在远场面（`BCFarfield`）上，初场也是它。密度 1、温度 1、速度大小 1，都是无量纲的，和现在的参考口径一致。方向由两个角定：`aoa` 是攻角，`aoss` 是侧滑角，单位都是度，缺省是 0。
  `u = cos(aoa)·cos(aoss)`，`v = sin(aoa)`，`w = cos(aoa)·sin(aoss)`。攻角大于 0，速度往 +y 偏；侧滑角大于 0，往 +z 偏。
- **入口剖面**只用在入口面（`BCInflow`）上。整张网格里有没有入口面，决定了剖面文件是必须给还是不能给。文件格式照原码：第一行表头，其后每行 `y rho u v T`，`w` 取 0；行数等于整张网格 j 方向的点数，不插值。
- `wall_temperature` 不变。
- 现在写的 `inflow`、`farfield` 两块（各五个数）取消。它们原来表达的就是自由来流，新的写法都包含了。
- 内置的 `plate` 算例不动，它读剖面仍然用原来的键 `case.inflow_profile`。CGNS 这条路用 `boundary.inflow_profile`。命令行两边都是 `--inflow-profile`。

### Key Decisions

jisen 在 2026-11-27 定的：

1. 以后都用 CGNS 网格，不用内置的算例。以后会用多块：同向切块、点一一对上，周期方向可能被切开。
2. 把程序做成库：正式的入口 `load` 和 `run`，能 pip 安装，`run` 里直接传自己写的边界函数，把网格信息交给这个函数。
3. 库的第一版：边界函数不带时间，接口上留好位置；只管单块 CGNS；跑完返回最终流场（原始变量），也能一步一步取；检查点照 `input.json` 写。
4. 先收尾，库接口排在后面。
5. 对称面、`BCWallViscous*`、单块一个面分几段：拿掉，有需要再做（以后的网格用不到）。
6. 滚动可视文件：拿掉，有需要再做。
7. 审查用 6.2-sol，不再用 Astra。
8. 数值验证放在库接口之后。摩擦系数低约一半，可能不是计算的问题：先让原码 OCFD 算同样的网格和工况，到定常以后再对比。
9. 不需要 CFL 自适应的步长。开始运行时报告一下现在的 CFL 数就行，不需要给稳定范围。
10. 内置算例的代码和测试留着不动，不再为它们加功能。
11. CGNS 和多块那条路不要再叫 `plate`：多块大多数边界和平板相同，但还可能用于曲线网格，比如压缩拐角。
12. 边界设成 `inflow` 时，必须给 `flow1d-inlet.dat` 这样的来流剖面文件当入口，没给、是空的就报错；设成 `farfield` 时用自由来流。
13. 自由来流加攻角 `AOA` 和侧滑角 `AOSS`，单位是度，在 `input.json` 里设。jisen 网格的入口现在就是自由来流。
14. 库的名字是 `openjaxYUM`，简称 `oj`：安装 `pip install openjaxyum`，代码里 `import oj`，import 以后在自己的脚本里写特殊边条。

### Requirements

**W 组：收尾**

- RW1. 他的网格能读、能装配、能算，有一条入库的测试守着。网格不入库，网格不在时这条测试跳过。
- RW2. 有一个工具把他的多块网格拼回一个整块（300×50×50，点分布和原来一样），同时写出旁记（等价整块的顶点数、各块的起止下标）。拼出来的整块，各块的坐标与原网格逐点相同。工具认一种布局：块沿一根轴接成链，每一环在另外两根轴上点分布相同，链里可以有一环沿第二根轴切成几段；周期是块内的。跨块的周期接缝求解器认，这个工具不做。
- RW3. 同一个工况、同一份起点下，多块和拼出来的整块各走两个整步，每一步的末态在阈值内一致。阈值用第六步验收的那两个数；比较分四层：全域、接口邻域、物理边界带、其余。无粘和粘性（CD6、CD8）都验。
- RW4. 自由来流按上面确认的写法给：攻角、侧滑角在 `input.json` 里设，单位是度。远场面和初场都用它；inflow 边界不用它们，入口面的值来自剖面文件（2026-11-28 jisen 定）。两个角不为 0 时，远场面和初场上的速度方向跟着变；两个角都是 0 时，结果和现在逐位相同。
- RW5. 整张网格里有没有入口面，决定剖面文件是必须给还是不能给，给错了都报带出处的配置错误。入口面用的剖面只认 i 方向的法向入口面、j 方向一维的剖面。行数等于整张网格 j 方向的点数。单块 CGNS 和多块上都生效；多块按各块在全局里 j 方向的范围取剖面对应的行，只给有入口面的块。行数不对、入口面不在 i 方向、多块又没有旁记可用：都报错说清楚。
- RW6. 参考网格 `Grid/testcgnstest.cgns` 和从它切出来的验收网格都有入口面。W2 生成一份常数剖面（每行都是自由来流的值）入库，这些网格的配置和测试改用它，结果和改之前逐位相同。
- RW7. CGNS 单块和多块那条路改名字。`input.json` 里写`external_flow`；写了 `plate` 又给 CGNS 网格，报配置错误并提示`external_flow`。内置的 `plate` 算例保留原名，它的测试不动；`poiseuille` 配 CGNS 网格照旧。改名以前写的检查点，算例名记的是 `plate`、网格是 CGNS 的，续算时认作`external_flow`，并提示一句；其余记着 `plate` 的旧检查点报错说清楚为什么。
- RW8. 开始运行时报告 CFL 数：用右端项里的度量算，三个网格方向各一个，再报告其中最大的一个，标明是对流 CFL。多块每个方向先跨块取最大。只报告，不改步长。
- RW9. README 写明：怎么用自己的 Pointwise 网格，来流怎么给，参考尺度怎么算，旁记怎么生成，怎么跑。单块和多块的配置各给一份能跑的。

**L 组：库接口**

- RL1. 程序能安装：`pip install -e .` 和打成的 wheel 都能在任何目录 `import oj`。Windows 和 WSL 的 GPU 环境各装一次。
- RL2. `load(配置)` 读 `input.json`，连带读网格，返回一个可以拿去算的对象。配置有错时报错，写法和命令行一样带出处。
- RL3. `run(对象, boundary=None)` 从头算到尾，返回最终流场：原始变量 ρ、u、v、w、T，形状 `(5, nk, nj, ni)`，只有内区。检查点照 `input.json` 的设置写。续算也照 `input.json`。一步都没走（终止步数是 0）时返回起点的流场。
- RL4. `steps(对象, boundary=None)` 一步一步地算，每算完一步交出一次（第几步、时间、这一步的流场）。交出去的流场在往下走以前就换好，不受下一步的影响。
- RL5. `boundary` 是用户写的函数，收到两样东西。一样是带鬼胞的守恒量数组，形状 `(5, nk+8, nj+8, ni+8)`，三根空间轴依次是 k、j、i。另一样是网格信息：点数，坐标，每个面是哪种边条，以及它在数组里占哪几层。函数返回同样形状的数组。
- RL6. 不传 `boundary` 时，库的结果和命令行在同一台设备上逐位相同。从头算和续算都比。
- RL7. 边界函数在程序做完常规的边界处理之后调用，只改它要改的地方。
- RL8. 命令行入口、现有的测试都不变。库的边界函数和配置里的特殊边界脚本（`specificboundary`）不能同时有。
- RL9. 第一版只管单块 CGNS 网格。多块网格在 `load` 里、装配以前就拒绝，报错说清楚。显式只选了一个 zone 的运行算单块（那个 zone 和别的块没有连接时）。
- RL10. 接口上留好时间的位置：以后给边界函数加时间，不用改用户写过的函数。

**N 组：数值验证（只写已定的第一步）**

- NN1. 用 W3 拼出来的等价整块，让原码 OCFD 和这个程序算同一网格、同一工况，核对网格、工况、边界和“到定常”的判据以后，对比壁面摩擦系数沿 x 的分布和速度剖面。原码的多进程是在整块上分区，不用照搬五个 zone。这一步回答一个问题：摩擦系数低约一半，原码有没有。它回答不了“问题出在哪一步”。

**文档**

- RD1. README 加“当库用”一节，和一个完整的例子。
- RD2. README 1.3 按`external_flow`、新的来流写法重写；入口剖面那一段改回“能用”，并写清要求。

### 用户写的脚本长什么样

安装 `pip install openjaxyum`，代码里 `import oj`。这是实现方建议的写法：

```python
import oj

case = oj.load("input.json")            # 读配置，连带网格

def my_boundary(q, info):
    # q 是带鬼胞的守恒量，形状 (5, nk+8, nj+8, ni+8)，轴依次是 k、j、i
    # info 里有网格信息：info.wall_ghost 是壁面下面四层鬼胞的下标
    return q.at[0, :, info.wall_ghost, :].set(2.0)

field = oj.run(case, boundary=my_boundary)          # 最终流场，(5, nk, nj, ni)
for step, t, field in oj.steps(case, boundary=my_boundary):
    ...                                             # 每一步的流场
```

### Key Flows

**当库用**：用户脚本 → `load` 读配置和网格（多块网格在这里就拒绝）→ `run` 或 `steps` → 用户拿到流场；检查点照配置写到磁盘。

**来流**：启动时读 `boundary`，按攻角、侧滑角算出自由来流，写在远场面上，初场也用它；入口面不跟角转，用剖面文件。整张网格有入口面：读剖面文件，核对行数，交给入口面；多块按各块的范围取行。没有入口面：不给剖面。

**验多块网格**：W3 的工具在指定的工作目录里拼出整块、写出旁记和一份多块网格的副本 → 造一份光滑扰动场，写成两边的检查点 → 同一个工况，多块走多块路径、整块走单块路径，都从这份场续算两步 → 逐步比末态，分四层。

### Acceptance Examples

- AE1. jisen 的网格在，跑无粘和粘性各一步：都能跑完，结果有限；启动信息里有 CFL 数。网格不在：测试跳过。
- AE2. 拼出来的整块，每个顶点的坐标和多块网格里对应点的坐标逐位相同。旁记里的范围是从 0 开始、左闭右开的，顺序和网格文件里 zone 的顺序一致。拿 x2、t3 拼出来的整块，和切之前的源网格逐点相同。
- AE3. 多块和整块从同一份光滑扰动场起步，各走两步（无粘、CD8、CD6 三种）：每一步的末态在四层里都在阈值内。拼回整块以前，先比切口两侧各有一份的共享点，两份在阈值内一致（2026-11-27 实测不逐位相同：和薄块相接的三道切口上差 1e-16 量级，是舍入，第六步的验收也是按阈值比的）。
- AE4. 攻角 5 度、侧滑角 3 度同时给：远场面和初场上的速度等于按公式手算的三个数；入口面用的还是剖面文件里的值，不跟角转。两个角都是 0：和现在不带了攻角侧滑角的结果逐位相同。
- AE5. 网格有入口面，不给剖面文件：`配置错误：inflow_profile（命令行 --inflow-profile，JSON boundary.inflow_profile）：网格有入口面，必须给剖面文件`。网格没有入口面，给了剖面：配置错误。
- AE6. 单块 CGNS 网格有入口面，给剖面：入口那一列等于剖面；换另一份合法的剖面，结果跟着变。参考网格改用常数剖面以后：结果和改之前逐位相同。
- AE7. 多块逐块取行：用一个跨过切口的剖面，对“远场和入口混在一块”“没有入口面的块”“入口横跨两块”“两块共用一行”四种情形，各核对手算出来的行号。
- AE8. `input.json` 里算例写 `plate` 又给 CGNS 网格：配置错误，消息里提示`external_flow`。写`external_flow`：能跑。改名前后，同一网格同一参数，单块和多块的结果各逐位相同。算例名记 `plate`、网格是 CGNS 的旧检查点能续算；其余旧检查点报错说清楚。
- AE9. 直方体网格上报告的 CFL 数等于手算的 `dt·(|u|+c)/Δx`，三个方向各一个。斜网格上有一个能独立手算的例子。续算时用的是检查点内区的状态（边界的常规处理在首个右端项里才做）。
- AE10. 从仓库外头，可编辑安装和 wheel 安装各装一次：`import oj`、`oj.load`、`oj.run` 都能用。
- AE11. `load` 一份合规的 `input.json` 返回对象；配置写错了，报错和命令行的一样带出处。
- AE12. 不传 `boundary`：库算到某一步的流场，和命令行在保存了这一步的运行里写出的 `b0` 逐位相同。从头算和续算都比。
- AE13. `steps` 交出的步数、时间和检查点的步号对得上；最后一步交出的流场等于 `run` 的返回值；一步都没走时 `steps` 什么都不交出，`run` 返回起点的流场（它和检查点里的那一份在阈值内相同，不逐位相同：读回时有一次原始量和守恒量的来回换算）。
- AE14. 传一个在入口外面鬼胞里改密度的函数：靠入口那几列的结果变了，远离入口的地方只在舍入误差内（不逐位相同：整步的计算图里多了一个改写，编译出的运算次序有末位的差别）。传一个什么也不改的函数：和不传逐位相同。（2026-11-27 实测后从“壁面下面”改成“入口外面”：壁面和远场面开着单侧差分带，外面的鬼胞不进内区的计算，改了内区也不变；入口面不开带，鬼胞被模板读到。）
- AE15. 库接口遇到多块网格，在 `load` 里报错说“第一版只管单块网格”。显式只选一个 zone 的运行能跑（只对和其他 zone 没有连接的 zone：单块的读取器本来就不接受跨块的 1to1 连接，和命令行的 `--cgns-zone` 一样；2026-11-28 实测后补的限定）。

### Scope Boundaries

不在这次：

- 随时间变的边界函数；库接口管多块。这两样是第二版。
- 对称面、`BCWallViscous*`、单块一个面分几段、滚动可视文件：jisen 定了拿掉。
- CFL 自适应的步长、稳定范围；粘性的 CFL 数：jisen 定了不需要。
- 清理内置算例：jisen 定了留着不动。
- 多块用于压缩拐角这类曲线网格时要改哪些地方：记在下面“以后再排”。
- 入口剖面用在 i 方向以外的入口面上，或者二维、三维变化的剖面。
- 把多块拼回整块时处理跨块的周期接缝。
- 湍流模型、recycling。
- 数值验证第一步以外的步骤。
- 第 9 步（多 GPU）、第 10 步（更复杂的多块能力）。

**以后再排**：多块现在按平板的布局写死了一部分（初场、壁面在 j 方向、多块的放行清单）。压缩拐角这类曲线网格要用多块时，得把这些假设一条条去掉，到时候另出方案。

### Dependencies / Assumptions

- 上一批（补尾巴 A、E、C1）已提交并推送（`c7f05f6`）。全量：CPU 906 passed、3 skipped、1 xfailed；GPU 上相同。
- WSL 里有 `mpicc`、`mpirun`、`nvcc`（2026-11-27 核对）。原码的单块版本 2026-11-19 在 WSL 里构建过一次。

**需要 jisen 知道的默认处理**

1. 库接口建在现有的函数上。命令行和库共用同一段推进代码，不复制一份主循环。
2. 把 `main.run` 里的推进循环抽出来，命令行的打印、存盘照旧。
3. 库的边界函数不改程序对入口、壁面、远场、出口的处理，只在它们之后叠加。内置的 `plate` 算例（不用 CGNS 的那个）照旧不能挂边界函数。
4. W3 的工具缺省不往网格自己所在的目录里写东西。它把拼出的整块、旁记、一份多块网格的副本写到你指定的工作目录里。原因是程序只认网格旁边的同名旁记，而 jisen 的网格目录是他的。
5. jisen 的网格不入库，仓库里的测试在网格不在时跳过。
6. 改名只改 CGNS 这条路。内置的 `plate` 和它的测试一个字不动。
7. CFL 数只报对流项的。
8. 改名以前写的检查点：算例名记 `plate`、网格格式记 `cgns` 的，续算时认作`external_flow`并提示一句；其余记着 `plate` 的（内置网格的，或第八步以前的旧格式）报错说清楚。

### Outstanding Questions

**Resolve Before Planning**：开头那一处（多块的 `outlet_ghost`）。

**Deferred to Implementation**

- `load` 除了接受 `input.json` 的路径，要不要也接受字典。建议第一版只收路径。
- 库算的时候命令行那些启动信息和每步的诊断打不打印。建议 `run`、`steps` 默认不打印，检查点照写。
- 边界函数拿到的是守恒量还是原始变量。建议守恒量，和程序内部一致；想改温度、速度的，`info` 里给出换算要用的物性。
- 两个角同时不为 0 时速度方向怎么合。上面给的是一种常见的合，另一种是先转攻角再转侧滑角，两个角都小的时候差可以忽略。
- W3 比较的变量用原始变量（检查点里存的就是它）还是守恒量；四个区域在整块上的确切下标。实施时按第六步验收的分法定下来，写进测试。

### Sources / Research

**实测**（2026-11-27，实现方做的，临时脚本放在系统临时目录、跑完就删，网格只读）

- 把程序当库用：在自己的脚本里 import（不走 `python -m`），用 `runtime_config.load_config`、`resolve_args`、`init.prepare` 读 `src/input.json` 和网格；不带边界函数，用 `main.build_rhs`、`solver.rk3_step` 算一步，拿到 `(5, 48, 48, 108)` 的守恒量和 `(5, 40, 40, 100)` 的原始变量，用时 5.5 秒。挂边界函数时报 `special_boundary axis=0 没有回调面，轴级 bcs 只能是 PERIODIC/OUTFLOW/NONREFLECTING/FARFIELD/WALL，得到 'inflow'`。
- 入口剖面配 CGNS 网格：给一份速度从 0.5 变到 1.0 的剖面（40 行，对应 j 方向 40 个点），`--inflow-profile` 走一步，检查点里五个变量和不给剖面时逐位相同，入口那一列的速度全是 1.0。
- 特殊边界脚本配 CGNS 算例：被 `init.attach_specificboundary` 拒绝（“与 plate/channel 特殊边界互斥”）；`poiseuille` 加 CGNS 网格不被拦，能挂上并算一步，没有验收过。
- jisen 的多块网格：三版的经过见 Problem Frame。第三版跑通的调用是 `main.main(["--config", 配置])`，无粘、粘性 CD8、粘性 CD6 各一次，每次一步。
- 读网格的结构用 h5py 只读地走节点树：块的大小、坐标范围、边条和它们的 `PointRange`、连接和 `Transform`、各族的 `FamilyBC`。
- sol 的探针（sol 自己做的，实现方没有复现，数字取自 sol 的回答）：见 Problem Frame。

**读过的代码**

- 原码 `benchmark_comp/init3d-inlet1d.c` 的 `Read_flow1d_inlet`（只读）：打开 `flow1d-inlet.dat`，第一行用 `fgets` 跳过，其后每行读五个数 `y rho u v T`，读 `ny` 行。和程序里 `inflow.read_inflow_profile` 的读法一致。
- `src/cases.py` 的 `_build_plate`：CGNS 那一支不读 `inflow_profile`，只有内置 plate 那一支读；CGNS 那一支拿入口常数兼作初场；`experiment/test_step4p_halo_contract.py` 里三条剖面测试都只用内置网格。
- `src/io.py` 的 `check_mesh`：续算时核对算例名，不同就报配置错误。
- `src/multiblock.py`：`_NOT_GIVEN`（多块拒绝显式给出的 `inflow_profile`、`boundary_outlet_ghost` 等）、`_check_sizes`（物理面旁至少 7 个点）、`_check_config`、`_check_release`、`_sidecar`（只找网格同目录的同名 `.json`）。
- `src/boundary.py`：`build_block_execution`（入口面没有剖面时拿远场状态兜底）、`validate_special_sides`、`build_execution` 里 `has_special` 的分支。
- `src/init.py` 的 `attach_specificboundary`：互斥按算例名判断。
- `src/main.py` 的 `run`：主循环、整步的 jit（`donate_argnums=(0,)`）、打印和存盘；`io.time_to_save`：单独到达步数上限不存盘。
- `src/solver.py` 的 `inviscid_rhs`：每个方向用余子式向量（`Akx` 一组、`Aix` 一组、`Asx` 一组），最后乘 `Ajac`；CGNS 网格的计算步长是 `(1,1,1)`，物理间距在度量里。
- `Grid/split_cgns.py`：现有旁记的写法，范围从 0 开始、左闭右开。
- `Grid/make_cgns_fixture.py` 的 `build_multizone`：写 CGNS 的现成函数，拼整块的工具可以用。

**决定的时间线**（都是 jisen 在 2026-11-27 说的）

- 以后不用内置的特殊算例了，以后都用 CGNS 网格。
- 做成库：在自己的特殊边条里 import 这个库，读 `input.json` 和网格就可以计算。“我就是这个意思”。
- 库的第一版不带时间，只管单块，跑完返回也能一步一步取。
- 写一份新的计划，把库接口和收尾都放进去；先做收尾。
- 对称面、`BCWallViscous*`、单块一个面分几段：选错了，拿掉，有需要再做。
- 会用多块网格；同向切块、点一一对上，周期方向被切开。
- 网格在 `Grid/Multi`。改过两次。
- 数值验证放在库接口之后。降低约一半可能不是计算的问题，让 OCFD 算同样网格工况、稳定后对比。
- 不需要 CFL 自适应，只需要开始运行时报告一下现在的 CFL 数，不需要给范围。
- 内置算例留着不动，不再为它们加功能。
- 多块大多数边界与 plate 相同，但可能还用于曲线网格如压缩拐角；老叫 plate 很怪异，拿掉或者换其他说法。
- 边界设置为 inflow 时必须添加 `flow1d-inlet.dat` 来流剖面作为入口，设置为 farfield 时就用自由来流。
- 库的名字为 `openjaxYUM`，简称 `oj`。
- 当前给的入口是自由来流；自由来流再加个攻角 AOA 和 AOSS，单位为角度，在 `input.json` 中设置。
- 来流的写法：可以。代码里 import，安装 openjaxyum，import 之后在脚本中可以设置特殊边条。入口设成 inflow 必须给剖面文件，没给、是空的就报错。
- 问：“之前你说多块只能用于 plate，是指 plate 这类的边界条件吗？现在多块特殊边条不行是吗？”实现方答了，见本文件开头。
- “先回答我的问题，回答之后让 sol 审查之后更新计划。”
- “用这个 external_flow。然后按照 sol 的建议开工。”

---

## Planning Contract

### Key Technical Decisions

- **KTD1. 库和命令行共用推进代码。** 把 `main.run` 的主循环抽成一个生成器，打印和存盘仍在里面。每次运行只建一次整步的 jit。整步的 jit 带着 donated 的输入：下一步一开始，上一步的数组就不能再用了，所以库的 `steps` 在往下走以前，先把这一步的守恒量换成原始变量（`io.primitive_field`）再交出去。`main.run` 把生成器跑完，库的 `run` 取最后一步。
- **KTD2. 库的边界函数有自己的入口。** 不借用脚本那一路的 `special_boundary`。`boundary.build_execution` 认出一个“叠加式”的回调：六个面都是常规面，逐面的检查（`_check_generic_faces`）照做，回调在 `prepare` 的最后调用。`validate_special_sides` 那条按方向的限制对它不适用。脚本那一路和固定边界的分支都不动。同一次运行里既有配置里的特殊边界脚本、又有库的边界函数：报错。
- **KTD3. 多块网格在装配以前拒绝。** `load` 解析完配置以后，用 zone 的元数据判断是不是多块（和多块入口的判定同一个办法），是就报错，不去装配。显式只选了一个 zone 的按单块算（那个 zone 和别的块没有连接时）。
- **KTD4. 网格信息由一份现成的描述生成。** `info` 的内容从 `state.desc`（网格、坐标、六侧的面）和鬼胞层数算出来，不另存一份。下标按 `(k, j, i)` 给，和数组一致。
- **KTD5. 打包不改变现在的包路径。** 现在的包路径是 `opencfd_jax.src`，测试和脚本都在用。打包配置把包名 `opencfd_jax` 映射到仓库根目录，装完以后 `import opencfd_jax.src` 照旧。`oj` 是一个很薄的入口模块，只有 `load`、`run`、`steps` 三个名字，实现都在 `opencfd_jax.src` 里。发行名叫 `openjaxYUM`。包和运行依赖在配置里显式列出。
- **KTD6. 库里的启动错误用异常，不用退出进程。** 命令行出口把 `ConfigError`、`SetupError` 写成一行再退出；库的 `load`、`run` 直接抛这两个异常，消息就是那一行去掉开头的类别。运行期错误照旧是 `RuntimeExecutionError`。
- **KTD7. 拼整块的工具认一种布局。** 块沿一根轴接成链；每一环在另外两根轴上点分布相同；链里可以有一环沿第二根轴切成几段，拼起来等于原来的分布。先把切段的那一环拼回去，再把整根链接起来。从接口的对应关系核对每个面元恰好被盖住一次、共享的顶点各份坐标相同。外表面上同类型的边条合并成整块的一条；块内的周期面合成整块的周期面。旁记照 `Grid/split_cgns.py` 的格式：范围从 0 开始、左闭右开，顺序和网格文件里 zone 的顺序一致。
- **KTD8. 工具写到一个指定的工作目录。** 拼出的整块、旁记、一份多块网格的副本，都写到你指定的目录；旁记的名字和那份副本相同。程序只认网格旁边的同名旁记，所以多块那条路要拿副本跑。缺省不往网格原来的目录里写。
- **KTD9. 对照的口径。** 整块走单块路径，参考尺度由程序自己算；多块走多块路径，参考尺度手填同一个数（工具打印给人抄；jisen 的网格是 `2401 14651 14651`）。两边的起点不用均匀来流：均匀场走过接口时什么差错都看不出来，壁面的影响走几步也到不了接口。照第六步、第七步验收的做法：造一份光滑的扰动场，写成两边的检查点。整块的检查点带它自己的 zone 和 `b0`，多块的检查点带按文件顺序的块清单和各块的数组，两份出自同一份 FP64 的原始场。拼回整块以前，先比切口两侧共享点的各份副本。走两个整步，比末态，分四层。
- **KTD10. 自由来流在一个地方算。** 攻角、侧滑角换成速度方向，连同密度、温度，只写一个函数；远场面的状态、初场、多块各块的初场都从这里取。inflow 边界不用这两个角，入口面的值来自剖面文件（jisen 2026-11-28 澄清）。两个角都是 0 时，它给出的状态和现在 `boundary.farfield` 写 `(1, 1, 0, 0, 1)` 时逐位相同，所以现有的结果不变。
- **KTD11. 入口剖面：先按整张网格判定，再逐面交给。** 读网格的时候就知道整张网格有没有入口面、入口面在不在 i 方向。有入口面才读剖面，行数核对的是整张网格 j 方向的点数。单块把整份剖面交给入口面。多块按旁记里各块 j 方向的范围切片，只给有入口面的块。有没有入口面、给没给剖面，两样对不上就报错，不再有“收下了却不用”的情形。多块不再拒绝这个选项。
- **KTD12. 参考网格用常数剖面。** 参考网格和从它切出来的验收网格都有入口面。按 KTD11 它们必须给剖面，所以 W2 生成一份每行都是自由来流的剖面入库，这些网格的配置改用它。入口面拿到常数剖面时写下去的值，应当和原来写常数状态时相同；这一点由冻结测试和第六步、第七步的验收守着，变了就查，不放。
- **KTD13. 改名的做法。** CGNS 那一支从 `_build_plate` 里拆出来，成一个自己的算例构造函数，登记在`external_flow`下。配置的适用范围、JSON 和命令行合并后的校验、多块的放行清单、报错文字、帮助文本、`src/input.json`、`experiment/cases` 下的配置、用到 CGNS 的测试，都从 `plate` 换成`external_flow`。只有在最终的网格格式是 CGNS 时才拒绝旧名字。续算时 `io.check_mesh` 核对算例名：检查点记的算例名是 `plate`、网格格式是 `cgns`，认作`external_flow`；其余情况报错说清楚。换完以后，同一个网格、同一份参数，结果和改名之前逐位相同。
- **KTD14. CFL 数的算法。** 和右端项用同一套度量。对流 CFL 在每个网格方向上是 `dt × |Ajac| × (|u·Aα| + c·‖Aα‖) ÷ hα`，`Aα` 是这个方向的余子式向量，`hα` 是计算步长，在全域内点上取最大。直方体网格上就是 `dt·(|u|+c)/Δx`。用初场或检查点内区的状态算（边界的常规处理在首个右端项里才做；2026-11-28 按审查意见补的限定），续算时就是检查点内区的状态。多块每个方向先跨块取最大，再在三个方向里取最大。
- **KTD15. 时间留位置的做法。** 边界函数的签名固定是 `boundary(q, info)`；时间以后加在 `info.t` 上，不改签名。编译进右端项的闭包里现在不读 `info.t`。
- **KTD16. 和 OCFD 对比的前提。** WSL 里有 MPI 和 nvcc。做 NN1 时在临时副本里构建原码，先拿 W3 拼出来的整块短跑一次，核对网格、工况、边界和“到定常”的判据，再比摩擦系数和速度剖面。

### 触及清单

| 组 | 文件 | 改动 |
|---|---|---|
| W1 | `src/cases.py`、`src/runtime_config.py`、`src/multiblock.py`、`src/io.py`、`src/main.py` | 改名；旧检查点的算例名 |
| W1 | `src/input.json`、`experiment/cases/*.json`、用到 CGNS 的测试 | 名字换成新的 |
| W3 | `Grid/assemble_single.py`（新） | 拼整块、写旁记和网格副本 |
| W2 | `src/cases.py`、`src/runtime_config.py`、`src/multiblock.py`、`src/boundary.py`、`src/main.py` | 自由来流加攻角、侧滑角；入口剖面 |
| W2 | `Grid/testcgnstest-inlet-const.dat`（新） | 参考网格的常数剖面 |
| W4 | `experiment/test_multiblock_real.py`（新） | 读、装配、算一步；多块对整块 |
| W5 | `src/main.py`、`src/multiblock.py` | 启动时报告 CFL 数 |
| W6 | `src/README.md` | 用自己的 Pointwise 网格；来流；1.3 重写 |
| L | `pyproject.toml`（新）、`oj`（新）、`src/__init__.py` | 打包、入口 |
| L | `src/main.py` | 推进循环抽成生成器；`load`、`run`、`steps` |
| L | `src/boundary.py`、`src/init.py` | 叠加式的边界函数、网格信息 |
| L | `experiment/test_library.py`（新） | 库的验收 |
| N | 工具和对比脚本，到时候定 | OCFD 同网格同工况 |

### Risks & Dependencies

| 风险 | 应对 |
|---|---|
| 改名牵动的测试多，漏改或改错 | W1 排在最前；改名前用参考的 CGNS 网格和 jisen 的网格各存一步的结果，改完逐位比；再跑全量 |
| 改名以后旧检查点续不了 | 检查点记 `plate`、网格是 CGNS 的认作`external_flow`；其余报错说清楚（KTD13） |
| 参考网格改用常数剖面以后结果变了 | 冻结测试和第六步、第七步的验收逐位守着；变了就查，不放 |
| 多块逐块取剖面的行，取错了不报错 | 四种情形各用手算的行号核对（AE7） |
| 入口面在相交的棱、角上被别的面覆盖 | 只给有入口面的块传剖面；AE6 用两份合法的剖面比差别，不靠“整列等于剖面” |
| 抽出推进循环会动了命令行的路径 | 抽完先跑全量；冻结测试守着单块逐位不变 |
| 库的 `steps` 交出去的数组被下一步的 donated 缓冲改掉 | 交出去以前换成原始变量（KTD1）；测试里把每一步交出的流场都留住再比 |
| 只靠终止步数停下来的运行，最后一步没有检查点 | AE12 的命令行那一遍设成在比的那一步一定存盘 |
| 放开边界函数时放过了不该放的组合 | 只认“叠加式”这一种写法；内置 plate、多块都另有测试守着 |
| 可编辑安装借了工作区的路径，掩盖打包的错误 | 可编辑安装和 wheel 各从仓库外头验一次 |
| W3 的工具往网格原来的目录里写了东西 | 输出只去指定的工作目录；不在 `Grid/Multi/` 里留文件 |
| jisen 的网格不在仓库里，别人跑不了这组验收 | 网格不在就跳过；README 写明怎么拿到 |
| WSL 里在 `/mnt/d` 上做可编辑安装，import 可能偏慢 | 只影响启动时间，不影响计算；实测后记进 README |
| 原码 OCFD 构建不出来，或者跑不了这张网格 | NN1 之前先确认；跑不了就如实告诉 jisen |

---

## Implementation Units

### W 组：收尾

**W1. 改名**

- Requirements: RW7。
- Files: 见触及清单。
- Approach: 按 KTD13。名字是 `external_flow`（jisen 定）。
- Execution note: 动手以前，在同一台设备上用参考的 CGNS 网格（单块）和 jisen 的网格（多块，没有就 用 x2）各跑一步，把检查点存下来。改完逐位比。
- Test scenarios: Covers AE8。

**W3. 拼整块的工具**

- Requirements: RW2。
- Files: `Grid/assemble_single.py`。
- Approach: 按 KTD7、KTD8。输出目录由参数给。
- Test scenarios: Covers AE2。对 jisen 的网格，拼出的整块每个顶点和原网格逐点相同（网格不在时跳过）。对第六步的验收网格 x2、t3，拼出的整块和切之前的源网格逐点相同。布局不对时报错。不在网格原来的目录里留下任何文件。

**W2. 来流的给法**

- Requirements: RW4、RW5、RW6。
- Files: `src/cases.py`、`src/runtime_config.py`、`src/multiblock.py`、`src/boundary.py`、`src/main.py`、`Grid/testcgnstest-inlet-const.dat`。
- Approach: 按 KTD10、KTD11、KTD12。现有的配置文件里入口和远场都是自由来流（2026-11-27 核对过 `experiment/cases` 下的八份和 `src/input.json`），换成新的写法不改变它们的输入。`experiment/test_step49_plate.py` 里有一条测试故意让入口和远场的状态不同，新写法下改成用剖面表达入口、用攻角表达远场。先把测试写出来：两个角同时不为 0、有入口面缺剖面、没有入口面给了剖面、单块的剖面、多块逐块取行的四种情形、参考网格改用常数剖面以后逐位不变。
- Execution note: 多块的测试要用 W3 的工具先给验收网格配好旁记。
- Test scenarios: Covers AE4、AE5、AE6、AE7。

**W4. 多块对整块**

- Requirements: RW1、RW3。
- Files: `experiment/test_multiblock_real.py`。
- Approach: 按 KTD9。先把验收写成测试，在 jisen 的网格上看结果。
- Execution note: 对照超出阈值时先查原因（旁记、薄块、取行），不改阈值。
- Test scenarios: Covers AE1、AE3。

**W5. 启动时报告 CFL 数**

- Requirements: RW8。
- Approach: 按 KTD14。启动信息里加一行。
- Test scenarios: Covers AE9。

**W6. README**

- Requirements: RW9、RD2。1.3 按`external_flow`和新的来流写法重写；单块、多块的配置各一份。

### L 组：库接口

**L1. 打包**

- Requirements: RL1。Files: `pyproject.toml`、`oj`、`src/__init__.py`。按 KTD5。
- Test scenarios: Covers AE10。

**L2. 推进循环抽成生成器**

- Requirements: RL6、RL8 的前提。Files: `src/main.py`。按 KTD1。
- Test scenarios: 全量不变；冻结测试逐位。

**L3. `load`、`run`、`steps`**

- Requirements: RL2、RL3、RL4、RL6、RL8、RL9。按 KTD3、KTD6。
- Test scenarios: Covers AE11、AE12、AE13、AE15。

**L4. 边界函数和网格信息**

- Requirements: RL5、RL7、RL8、RL10。Files: `src/boundary.py`、`src/init.py`。按 KTD2、KTD4、KTD15。
- Test scenarios: Covers AE14。边界函数里不能读写文件这一条只写进 README，程序没有办法可靠地发现它，不做测试。

**L5. README 和例子**

- Requirements: RD1。例子的结果要能检查（像 1.3 节的特殊边界脚本那样，给出挂与不挂的差）。

### N 组：数值验证

**N1. 和 OCFD 对比**（只写第一步）

- Requirements: NN1。
- Approach: 按 KTD16。先确认原码能构建、能跑这张整块，再定对比的工况、跑多长时间、怎么取定常。
- 这一步的做法等 W、L 做完再细化，届时请 jisen 定。
- 2026-12-01 起 N 组归下一阶段的计划接手：`docs/plans/2026-12-01-001-verify-then-optimize-plan.md` 第 3 节。

---

## Verification Contract

两遍全量，先后单独跑，不要同时：

```bash
# Windows，工作区根目录
.venv/Scripts/python.exe -m pytest opencfd_jax/tests/ opencfd_jax/experiment/ -q -p no:cacheprovider
# WSL，同一个目录
XLA_PYTHON_CLIENT_PREALLOCATE=false /root/venv-jax/bin/python -m pytest opencfd_jax/tests/ opencfd_jax/experiment/ -q -p no:cacheprovider
```

| 门槛 | 通过标准 |
|---|---|
| CPU 全量 | 没有失败。基线 906 passed、3 skipped、1 xfailed；passed 只增 |
| GPU 全量 | 没有失败 |
| 单块逐位不变 | 冻结测试、第六步和第七步的基线照旧逐位 |
| 改名前后 | 同一网格同一参数，单块和多块的结果各逐位相同 |
| 参考网格改用常数剖面前后 | 逐位相同 |
| 来流两个角都是 0 | 和不带了攻角侧滑角的结果逐位相同 |
| 库对命令行 | 不传边界函数时逐位相同（AE12） |
| jisen 的网格 | 多块对整块在四层里都在阈值内（AE3） |

哪些验收用逐位、哪些用阈值：上面表里的“逐位”各项和 AE4 的两个角为 0、AE8、AE12、AE13、AE14 的“什么也不改的函数”都是逐位；AE3 用第六步验收的阈值；AE6 的“换一份剖面结果跟着变”只要求不同。

---

## Definition of Done

**全局**

- W、L 两组做完，Verification Contract 的门槛都满足。N 组的第一步有结论。
- 没有留下试验性的代码、注释掉的分支或一次性脚本。没有引入哈希值。
- 路线图和 README 与代码一致；实施时定下的决定记进这份方案。

**逐组**

- W：名字改掉了；来流按新写法给，入口剖面在 CGNS 上生效；启动信息里有 CFL 数；jisen 的网格有一条入库的测试守着；拼整块的工具能用；多块和整块在阈值内一致。
- L：能 pip 安装，`import oj` 能用；`load`、`run`、`steps` 和边界函数都有验收；不传边界函数时和命令行逐位相同。
- N：OCFD 同网格同工况的对比有了结论，摩擦系数低约一半是不是原码也有。

---

## 实施记录

### sol 第 2 轮：审这份计划（2026-11-27，只读审查）

jisen 让送的。sol 的结论：这份计划要修订后再开工。实现方把它的意见逐条到代码里核过，都成立，全部采纳：

| sol 的意见 | 级别 | 处理 |
|---|---|---|
| 改名：`plate` 还写在检查点里，续算时核对算例名，改名后旧检查点会被拒；要写清改名前后的逐位对照 | 必须 | RW7、KTD13：只在网格是 CGNS 时拒绝旧名；检查点记 `plate`、网格是 CGNS 的认作`external_flow`；W1 排最前，动手前先存结果 |
| 来流：没写清初场和远场共用自由来流、入口单独用剖面；`inflow_profile` 的 JSON 键前后不一致；多块先拒绝剖面参数又要旧的两个状态；参考网格有入口面，要补常数剖面 | 必须 | “来流怎么写”一节重写；CGNS 用 `boundary.inflow_profile`，内置 plate 不动；KTD12 常数剖面入库 |
| 入口剖面：没剖面时现有代码会拿远场兜底，AE6 的两条站不住；要按整张网格判定、逐面交给 | 必须 | KTD11；AE6、AE7 重写，四种情形用手算的行号核对 |
| W2 要用的旁记是 W3 产的，顺序反了；工具缺省写进 `Grid/Multi/` 不好 | 必须 | 顺序改成 W1 → W3 → W2；KTD8 工具只写指定的目录 |
| 对照：两份检查点怎么造、比较规则没写清 | 必须 | KTD9、AE3：出自同一份 FP64 的场；先比共享点；锁定变量和四层 |
| CFL：曲线网格上不能用相邻点的距离，要用右端项里的度量 | 必须 | KTD14；AE9 加斜网格的手算例子和续算例 |
| 库：下一步的 donated 缓冲会让上一步的数组失效；只靠终止步数停下时末步没有检查点 | 必须 | KTD1 交出去以前换成原始变量；AE12 设成在比的那一步一定存盘 |
| 库的回调要有自己的入口，不要借用脚本那一路；多块要在装配以前拒绝 | 必须 | KTD2、KTD3；AE15 |
| 打包：可编辑安装可能借工作区的路径，要把 wheel 也验一遍 | 建议 | RL1、AE10 |
| 两个角要同时不为 0 地测；回调测试要有“什么也不改”的对照；写清哪些验收用逐位 | 建议 | AE4、AE14；Verification Contract 末段 |
| N1 的结论说过头了：一致不能排除移植的问题，不同也不能定位到推进；原码的多进程是在整块上分区 | 建议 | NN1 重写 |
| 没区分求解器的跨块周期接缝和工具支持的布局；通用的配置示例会让多块误传 `outlet_ghost` | 建议 | Scope Boundaries 写明；配置分成单块、多块两份 |
| 实际网格符合链式布局；只报对流 CFL 够用 | 可忽略 | 不动 |

名字：sol 建议 `external_flow`，说 `wall` 也可用，不必卡住开工。jisen 定了用 `external_flow`，并让按 sol 建议的顺序开工。

sol 实际运行的：只读核查了 jisen 的网格和参考 CGNS；在系统临时目录拼了整块、生成两份检查点，用现在的命令行跑了无粘、CD6、CD8 各两步（结果见 Problem Frame）；核对了 JAX 的 donated、改名后的检查点校验和存盘条件；确认 WSL 里找得到 `mpicc`、`mpirun`、`nvcc`。全量、GPU 对照、打包、原码构建都没有运行。


### jisen 2026-11-28 对来流的澄清

aoa 和 aoss 管远场的状态和流场初始化（初场带角），不控制 inflow 边界：入口面（BCInflow）的值
来自剖面文件，方向由文件里的 u、v 给。现在的实现本来就是这样（远场、初场带角，入口用剖面），
所以代码行为没有动；改的是注释和 README 的说法，`test_freestream_inlet.py` 补了一条断言
（角不为 0 时入口面还是剖面的值）锁住这个范围。

### W1 改名：做完了（2026-11-27）

按 KTD13 做的：

- `src/cases.py`：CGNS 那一支从 `_build_plate` 里拆出来，成了 `_build_external_flow`，登记在 `external_flow` 下。`_build_plate` 只剩内置网格那一路，配了 CGNS 网格就报错并指向新名字。
- `src/runtime_config.py`：适用范围、合并后的校验都换成 `external_flow`。写了 `plate` 又给 CGNS 网格，报配置错误并提示 `external_flow`。
- `src/multiblock.py`、`src/init.py`、`src/main.py`、`src/mesh_cgns.py`：放行清单、报错文字、帮助文本跟着改。
- `src/io.py`、`src/main.py`、`src/multiblock.py`：改名以前写的检查点（算例名记 `plate`、网格格式记 `cgns`）续算时认作 `external_flow`，启动时提示一句。内置网格的 `plate` 检查点不受影响，照旧报“算例名不同”。
- `src/input.json`、`experiment/cases` 下的九份配置、测试的辅助模块、README 里 1.3 和“用 CGNS 网格时边条怎么设”、`Grid/CGNS多块网格说明.md`：名字换成新的。
- 用到 CGNS 的七个测试文件跟着改，内置 `plate` 的测试没有动。新加 `experiment/test_external_flow.py`，八条。

实施里多定的一处：`external_flow` 不给网格文件，在配置阶段就拦住（`external_flow 要配 CGNS 网格：给 mesh.file`），不再等到建算例时才报初始化错误。

验证：

- 改名以前，在同一台机器上把五种运行各跑一步、把检查点存下来：单块无粘、单块粘性 CD8、x2 多块无粘、x2 多块粘性 CD6、jisen 的网格粘性 CD8。改名以后用同一份配置重跑，五个检查点逐位相同，`_meta` 除了算例名逐项相同。
- CPU 全量：914 passed、3 skipped、1 xfailed。比基线多的八条是 `test_external_flow.py`。
- GPU 全量（WSL）：923 passed、3 skipped、1 xfailed。比 CPU 那一遍多的九条是 W3 的测试，两遍是先后单独跑的。

### W3 拼整块的工具：做完了（2026-11-27）

`Grid/assemble_single.py`，测试 `experiment/test_assemble_single.py`，九条。按 KTD7、KTD8 做的。实施里定下的几处，计划里原来没有写：

- 工作目录不给时，用系统临时目录下的 `opencfd_assembled/<网格名>/`；`--mesh` 缺省是 jisen 的网格。
- 三样输出的名字：多块副本 `<网格名>`，旁记 `<网格名>.json`，整块 `<网格名>-single.cgns`，整块的 zone 名是 `single`。旁记里另记 `source` 和 `assembled` 两个名字，求解器不读这两项。
- 工具认的布局比“一条链加一环切段”宽：凡是按下标面把一个长方体切成几块的都认，x2、t3、xyz8 这样的切法都能拼回去。拼不了的情形各有报错：跨块的周期接缝、块之间不相连、拼出来有缺口（不是一个长方体）、整块的同一个面上各块的边条类型不同。
- 共享的顶点，两份坐标不逐位相同就拒绝，报出最大差。求解器校验接口两侧的坐标用的是容差（相对 1e-6）；拼整块的要求更严，因为 W4 要拿它做对照。
- 接口的范围两边都倒着写也对得齐：摆放各块只看两侧范围起点之差，和书写方向无关。
- 整块的周期面一律写成 `BCSymmetryPolar`。写完以后按求解器的读法把整块读一遍，读得出来才算写好。

实测：jisen 的网格拼出 300×50×50，各块的范围和手算的一样，每个顶点和原网格逐位相同。x2、t3 拼回去和切之前的源网格逐点相同。`Grid/Multi/` 里没有多出文件。


### W2 来流：做完了（2026-11-27）

按 KTD10、KTD11、KTD12 做的：

- 自由来流：`cases.free_stream(aoa, aoss, params)` 是唯一算自由来流的地方，远场面、单块的初场、多块各块的初场都从它取。`boundary.aoa`、`boundary.aoss` 只有 JSON 能给，缺省 0。
- 入口剖面：`cases.check_inlet_profile` 核对“整张网格有没有入口面”和“给没给剖面文件”；`cases.inlet_profile` 读文件，查入口面的方向和行数。单块在 `_build_external_flow` 里做；多块在 `multiblock.enter` 里核对有没有入口面（读完网格以后），在 `multiblock.build_blocks` 里逐块取行。多块取行靠旁记里各块的位置（`multiblock._block_windows`）；只有一块的网格用不着旁记。
- 配置：`boundary.inflow`、`boundary.farfield` 取消，新增 `boundary.aoa`、`boundary.aoss`、`boundary.inflow_profile`。`inflow_profile` 这一个参数有两个 JSON 键（内置的 `plate` 用 `case.inflow_profile`）：适用范围按给出值的那个键判断（`runtime_config._scope_ok`），报错里写哪个键按算例选（`runtime_config._json_key`）。
- 常数剖面 `Grid/testcgnstest-inlet-const.dat` 入库。`src/input.json`、`experiment/cases` 下的八份配置、测试的辅助模块都改用它。
- 新加 `experiment/test_freestream_inlet.py`，十四条。

实施里定下的，计划里原来没有写：

- 行数不对、入口面不在 i 方向、多块没有可用的旁记、剖面文件读不出来，都报带出处的配置错误（计划只要求报错说清楚）。入口面在 i+ 方向的也认。
- 测试用的合成小网格里有两个带入口面（`two`、`tee`）。多块路径现在要靠旁记取剖面的行，所以 `step7_support._written` 写这两张网格时交给拼整块的工具，顺带配旁记。`step6_support.external_flow_args` 按网格给常数剖面，行数和参考网格不一样的另写一份；`const_profile` 的行数取旁记里的等价整块顶点数，没有旁记时取各块里 j 向最长的。
- `test_step6_exchange`、`test_step6_run` 里原来借用 x2 的运行参数去装配别的网格，改成按各自的网格给参数。
- `test_step8_format` 里“旁记对不上时块清单不记位置、照常跑”那条改用没有入口面的 per3：有入口面的网格，旁记对不上就跑不了。
- `test_step6_blocks` 里“各块都带入口状态”的断言改成“只有带入口面的块带入口剖面”；远场状态各块都带。
- `step6_support.external_flow_args` 判断缓存的配置要不要重写，从“网格路径变没变”改成“内容和这次要写的一不一样”，写法改过的旧配置不会被接着用。

验证：

- W2 之前和之后，同一份物理配置（自由来流 (1, 1, 0, 0, 1)，参考网格改用常数剖面）各跑一步，W1 那五种运行逐位相同，`_meta` 逐项相同。
- 冻结测试、第六步和第七步的验收照旧通过。

踩过的一个坑：只能由 JSON 给的参数，不能用 `argparse` 的 `set_defaults` 给缺省值。`build_parser(explicit_only=True)` 解析出来的值会被当成命令行显式给的，把 JSON 的值压掉。

### W4 多块对整块：做完了（2026-11-27）

`experiment/test_multiblock_real.py`，六条，jisen 的网格不在时跳过。按 KTD9 做的，一处和计划原来写的不一样：

- 共享点的两份副本不逐位相同，按阈值比（AE3 的说法已经改）。实测：和薄块 `blk-6-split-2` 相接的三道切口上差 1.7e-18 到 2.2e-16，占容差的 0.003% 以内；其余三道切口逐位相同。
- 多块对整块：无粘、CD8、CD6 各走两步，四层里最大的差是 ρE 的 2.0e-13，占容差的 0.01% 以内。
- 第 0 步的两份检查点由 `step6_support.acceptance_state` 的光滑扰动场生成，归一化用整块坐标的最大值。整块的带 zone `single` 和 `b0`；多块的带块清单和各块的数组。

### W5 CFL 报告：做完了（2026-11-27）

`solver.convective_cfl`、`largest_cfl`、`cfl_report`。`main.run` 和 `multiblock.run` 在续算的检查点读完以后打印一行 `cfl_convective: i=… j=… k=… max=…`。测试 `experiment/test_cfl_report.py`，四条：直方体网格、沿 y 剪切的斜网格、续算、多块对整块。

实施里定的：

- 没有求解的方向（内置的二维算例）记 `-`。
- 报告用的步长是 `dt` 本身，不按终止时间截短。
- jisen 的网格、`dt=1e-5`：i 向 1.096e-4，j 向 1.0e-3，k 向 9.8e-5，最大 1.0e-3，在壁面法向。多块和整块报的数相同。

### W6 README：做完了（2026-11-27）

1.3 重写成“用自己的 CGNS 网格：边条和来流怎么设”；新加 1.4“多块网格怎么跑”；1 的参数表、1.1 的字段表、4.1、7.1.2、7.2.3、9 的算例表、9.1 的多块例子、10 的文件导航都按新的写法改了。

README 里的命令和配置都实跑过：`src/input.json`；9.1 的 x2 例子（切网格、拷剖面、写配置、运行）；1.4 用 jisen 的网格走了一遍（拼整块、写配置、走两步）。

W 组做完后的全量，两遍先后单独跑：CPU 上 945 passed、3 skipped、1 xfailed；WSL 的 GPU 上 945 passed、3 skipped、1 xfailed。比 W1、W3 之后多的十条是 W4 的六条和 W5 的四条。


### L 组：做完了（2026-11-28）

按 KTD1 到 KTD6、KTD15 做的：

- L2 推进循环：`main.run` 的单块路径拆成 `main.start`（准备：校验、建算例、装配 RHS、预热、启动信息、续算的检查点、CFL 数）和 `main.advance`（推进循环，是生成器，每算完一步交出 `(step, t, cons)`，诊断和存盘都在里面）。`main.run` 把生成器跑完。
- L3、L4：`src/library.py`。`load` 读配置、连带读网格，多块网格在装配以前拒绝；`run` 返回最终的原始变量；`steps` 每一步交出原始变量，交出去以前换好。边界函数装进边界执行器的 `callback`，在常规的边界处理之后调用；网格信息 `MeshInfo` 由 `state.desc` 算出来。
- L1：`pyproject.toml`（发行名 `openjaxyum`，包 `opencfd_jax.src` 指向 `src/`，入口模块 `oj`）和仓库根目录的 `oj.py`。
- L5：README 的 1.5“当库用”。

实施里定下的，计划里原来没有写：

- **同一个 `case` 要能反复用。** 按 README 的例子原样实跑时抓到的：推进时整步的 jit 会把起点的缓冲捐出去，不续算时起点就是算例里存的那一份，所以 `run` 第二次就报 `Array has been deleted`。改法在 `main.start`：起点拷一份自己的。命令行一次进程只跑一次，以前没有暴露；测试原来每次都新 `load` 一个，也没有撞上。现在测试里同一个 `case` 连着算六次（不传、传改入口的、传改壁面的、传什么也不改的、再不传、`steps`），逐位相同；续算的也是同一个 `case` 算两遍，逐位相同。
- `load(配置, zone=None)`：多 zone 的文件里只算一个 zone 时给 `zone`，和命令行的 `--cgns-zone` 一样走单块路径。只对和别的块没有连接的 zone 能跑（单块的读取器本来就不接受跨块的 1to1 连接）。RL9、KTD3、AE15 的说法已经补上这个限定。
- 库的运行照命令行一样打印启动信息、每块的诊断、CFL 数和最后那一行 `done`，检查点也照 `input.json` 写。
- 同一次运行里既有配置里的特殊边界脚本、又传了边界函数，报 `SetupError`。
- AE13、AE14 按实测补了限定：一步都没走时 `run` 返回的起点流场和检查点里的那一份在阈值内相同，不逐位相同（读回时有一次原始量和守恒量的来回换算）；边界函数改了入口外面的鬼胞以后，远离入口的地方只在舍入误差内，不逐位相同（计算图变了）。
- 壁面外面和远场外面的鬼胞：无粘时改了内区逐位不变；粘性打开时壁面外面仍不变，远场外面有一点用（参考网格上把外面四层鬼胞的密度改成 2，走一步最大差 5e-7）。

验证：

- `experiment/test_library.py`，六条：`load` 和网格信息；五种配置错，库抛的消息和命令行写的那一行相同；不传边界函数时库每一步的流场和命令行存下的 `b0` 逐位相同（从头算、续算）；一步都没走；边界函数；多块网格被拒绝、只算一个 zone 能跑。
- 打包：Windows 上用 `uv pip install`（`.venv` 是 uv 建的，没有 pip），WSL 的 GPU 环境里用 `pip install`（仓库在 `/mnt/d` 上）。两边都先装 wheel，再换成可编辑安装，各自从仓库外头验证 `import oj`、`load`、`run`、`steps` 和边界函数。两个环境前后都只多了 `openjaxyum` 一个包（用的是 `--no-deps`）。`import oj` 要 0.4 到 0.5 秒，WSL 上也没有变慢。构建留下的 `build/` 和 `*.egg-info` 已清理，并加进了 `.gitignore`。
- README 1.5 的例子按原样实跑过，里面的数和写的一致：内区最大的差 3.9e-5，密度的最大差 8.9e-6，在 i = 1 那一列。
- 全量（L 组之后）：CPU 上 951 passed、3 skipped、1 xfailed，比 W 组之后多的六条是 `test_library.py`。WSL 的 GPU 上第一遍 950 passed 加 1 条失败，失败的是这条测试自己的一个断言：它拿输出目录的文件名列表时没有排序，直接和 1、2、3 的期望列表比，Windows 的目录序恰好是名字序所以 CPU 上过了，WSL 的 ext4 目录项按哈希排，step 3 排在最前。断言加上 `sorted` 后重跑，GPU 上 951 passed、3 skipped、1 xfailed。库写盘的时机和内容都对，当时插桩核对过：三个检查点都在，只是顺序和期望不一样。

---


### sol 第 3 轮：审 W、L 的改动（2026-11-28，只读审查）

jisen 让送的，一次审全：任务一审这两天的未提交改动，任务二问“全面放开多块”怎么做。sol 的结论：
这批改动暂不能交，先修五处。实现方逐条核对（写临时脚本复现），五处必须改全部属实，全部修掉：

| sol 的意见 | 级别 | 处理 |
|---|---|---|
| 旁记错位后多块入口剖面会静默取错行（错位窗口 + 行数配套的剖面照常接受） | 必须 | `multiblock._verify_partition`：窗口恰好划分等价整块（每个面元恰好属于一块）+ 普通切口两侧在等价整块里的下标重合；缺口、重叠、对不上都点名拒绝（只在校验取行路径时做，坐标鬼层的规则维持现状） |
| 拼整块丢内部物理面（相贴的两面设挡板照样拼） | 必须 | `Grid/assemble_single.py` 的 `_check_no_inner_faces`：整块内部出现物理边条或块内周期面就拒绝（相贴的两面只能是普通切口） |
| 库的精度取决于最后加载的算例（fp32 load 后回头算 fp64 的算例得到 float32） | 必须 | `library._precision_for`：`load`、`run`、`steps` 按算例设全局精度，退出恢复调用者原来的设置 |
| 库放过了单块的 `flux_scale`（CLI 报配置错误，`oj.load` 接受） | 必须 | 提取 `multiblock.reject_single_block_extras`，`enter` 和 `library.load` 共用，两条路径的判定一致 |
| 内置 `plate` 同时写两个剖面键时错键被静默覆盖 | 必须 | `runtime_config.load_config` 改成先登记再校验：一个参数的两个 JSON 键同给就报配置错误（查重走在路径校验前，否则错键先报路径错把查重盖住） |
| 回调测试的轴写错（`max(axis=(0,1,3))` 留下的是 j 轴） | 建议 | 断言改沿 i 轴（入口列 i=0 不变、i=1 最大 3.4e-5、第 6 列起舍入量级）；README 1.5 的数字按沿 i 重测（密度最大 8.9e-6 在 i=1，入口列不变，第 14 列起 2.2e-16） |
| 照旧 input.json 写的 `boundary.inflow` 报“未知字段”不提示迁移；README 残留 | 建议 | 未知字段带迁移提示（来流改用 aoa/aoss 和 inflow_profile）；README 的 `outlet_ghost` 只有 JSON 能给的说法更正（另有 `--outlet-ghost`）、"CGNS plate" 残留叫法清掉 |
| CFL 的采样时刻措辞 | 建议 | main、multiblock 的注释和 README 1.4、4.1、计划 KTD14/AE9 写成“初场或检查点内区的状态（入口剖面和壁面点在首个右端项里才写）” |

sol 确认没问题的：改名兼容的范围、多块输入在 `load` 就被拒、回调抛错的传播、W4 的对照设计、CFL 的手算例子。sol 实际运行了：只读 git 检查、CPU 上六个相关测试文件、五条定向复现，46 条通过。

修完后的回归测试（每处一条）：错位旁记被拒、内部挡板网格被拒、精度不串用、单块 `flux_scale` 库也拒、双键报错（plate 和 external_flow 各一）、旧字段迁移提示。修完后的全量：CPU 上 958 passed、3 skipped、1 xfailed，WSL 的 GPU 上第一遍 957 加 1 条失败——失败的是阈值定的太死（边界函数测试第 6 列起，CPU 实测 1e-41 次正规，GPU 实测 2.2e-16，都是舍入量级），阈值放到 1e-12 后重跑，GPU 上 958 passed、3 skipped、1 xfailed，和 CPU 一致。

### 多块功能放开：jisen 2026-11-28 定的三条

1. **接口层的权限以后固定不给**。边界函数（按块的库边界函数、多块的特殊边界脚本）永远只许改
   本块物理面一侧的东西——面上的边界点和它外面的鬼胞；接口面旁边的鬼胞归交换管，任何版本都
   不开放。理由：改了会被交换覆盖（白改），改供体内点会造成切口两侧不一致，破坏多块对整块的
   验收。
2. **边界函数的定位：按物理坐标在常规边条写的物理位置上改参数。** 典型用例是入射激波（jisen
   的算例）：一块的 j+ 面是远场，程序先按边条写成自由来流，边界函数在这层内点上按 x 坐标分区——
   x 大于激波落点的改写成激波后的状态参数，其余保持来流。远场面开单侧带，改的这层内点直接进
   边界带和右端项，有效；远场面的鬼胞是清零的，不用管。多块上远场横跨几块时，每块用自己的
   物理坐标分区，拼起来的效果和整块一次分区一致（坐标是真值，不会跨块错位）。`info.coords`
   覆盖内区全部点（含边界点），够用。
3. **多块的 `oj.run` 按 zone 返回**：每个 zone 名对应一块的数组（如 `{"blk-4": …}`），单块维持
   返回一个数组。

### 多块功能放开的建议顺序（sol 第 3 轮，jisen 已认可顺序；开工前每步先写小方案）

1. **能直接放开**：出口 `keep/copy`——从放行清单移除、把生效值传进 `external_flow_faces`；按单块的出口测试扩到法向切块和横向切出口两种网格，逐阶段查四层状态、接口供体值和交棱，对照整块的无粘、CD6、CD8 末态。
2. **要设计语义**（按顺序）：先接无回调的库接口（`multiblock.run` 拆出命令行和库共用的准备与推进，多块结果按 zone 名返回各块数组）；边界函数按块跑，首版只给“本块物理面”的读写窗口（回调改接口槽会被交换覆盖，改供体内点会直接传过去，避开接口旧鬼胞、共享边界点和双鬼胞角区）；特殊边界脚本复用同一个按块入口（脚本工厂按块拿 zone 名、本块尺寸、坐标、物理面；`bc_apply` 每次收本块形状的数组；无物理面的块跳过）。
3. **单独验收**：无粘格式和 `weno_tv` 接进编译缓存逐格式验；FP32 单列容差；无法建立全局 j 下标的入口网格要显式逐块剖面。
4. **不建议动**：`--ni/nj/nk`、内置 `plate` 的 `--tw` 和几何参数的作用域，`poiseuille` 的强制粘性，固定 dt 是共同约束。

---

## 附：制造解是什么（jisen 问过）

自己编一个已知的、光滑的流场，比如密度、速度随坐标按正弦变化，并且知道它在每个点上的所有导数。把它代进方程，左边和右边一般不相等，差出来的那一块叫源项。把这一块加到方程右边，这个编出来的流场就成了方程的精确解。然后让程序去算它，看算出来的和精确解差多少，网格加密一倍误差降几阶。

它只回答一个问题：离散格式、粘性项、边界处理有没有写错。不需要参考程序，也不需要跑到定常。jisen 定了先和 OCFD 对比，制造解往后排。
