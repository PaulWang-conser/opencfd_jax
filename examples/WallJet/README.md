# 壁面射流的两个样例——Step 2

V1.0 计划 Step 2 的两个壁面射流样例。边界函数在 `src/utils/wall_jets.py`，在自己的运行脚本里 import 就能用；
这里是两个跑得通的样例（启动程序 `run_jet.py`）。jisen 2026-12-02 定：工况 Yami 定，验到“跑起来可以用”。

## 怎么用（在自己的脚本里）

```python
import math
import oj
from opencfd_jax.src.utils import wall_jets

case = oj.load("input.json")
boundary = wall_jets.jets(
    # 压力入口：圆心 (3.5, 1.5)、直径 0.8 的圆孔，状态由射流总压比、马赫数、方向决定
    wall_jets.pressure_jet(case, wall_jets.circle(3.5, 1.5, 0.8), p0_ratio=0.3, mach=1.0, direction=(0, 1, 0)),
    # 速度入口：矩形区 x ∈ [6, 7)、z ∈ [1, 2)，v = a·u∞·sin(kx·(x−xb)/(xe−xb))·sin(kz·(z−zb)/(ze−zb))
    wall_jets.sine_jet(case, a=0.05, xb=6.0, xe=7.0, zb=1.0, ze=2.0, kx=math.pi, kz=math.pi))
fields = oj.run(case, boundary=boundary)   # {"iblk0": 流场, "iblk1": 流场, …}，按块的顺序，单块、多块一样
```

- **速度入口** `sine_jet(case, a, xb, xe, zb, ze, kx, kz)`：切向速度 0，温度取 `temperature`（缺省来流温度），
  静压取来流静压。`kx`、`kz` 是弧度：π 是半个正弦（边上归零、中间最大），2π 是一整个正弦（后半段往里吸）。
  定常，旁路转捩用。
- **压力入口** `pressure_jet(case, region, p0_ratio, mach, direction)`：`region` 用函数规定位置——`circle(xc, zc, d)`
  是圆孔，`rectangle(xb, xe, zb, ze)` 是矩形，自己写也行，要返回和 `x`、`z` 同形状的布尔数组，比如
  `lambda x, z: x**2 + z**2 <= 1`（这是圆心在原点、**直径 2** 的圆；直径 1 要写 `<= 0.25`，或者直接
  `circle(0, 0, 1)`）。`direction` 是矢量，自动归一，竖直吹是 `(0, 1, 0)`；`t0_ratio` 是总温比，缺省 1。
  流动控制用的射流，现在做定常的；以后要非定常，等边界函数拿到时间（`info.t`）再加。
- 要几个射流就写几个，`jets(...)` 合成一个交给库，区域重叠时后面的盖前面的。
- 范围：只认 j- 面的平壁，射流速度沿全局 y，圆孔定义在 x–z 上。多块上普通切口两侧共有的那一层由低侧的块写；
  射流区别压到块内的周期缝上——周期那边的鬼胞在回调之前就复制好了，拿到的是射流之前的值。

坐标是壁面上的物理坐标：x 流向、z 展向。区域按物理坐标给，单块、多块共用一份。

## 工况（Yami 定的样例数）

网格是仓库里的参考平板 `Grid/testcgnstest_ystr.cgns`：100×40×40，x 0–10、y 0–4、z 0–3（k± 周期），壁面在 y = 0，
y 向拉伸，第一层 0.0168。多块用的 x2 就是从这张切出来的。

| 项 | `pressure` | `sine` |
|---|---|---|
| 来流 | Ma 2.0，Re 10⁵，壁温 1.717（绝热壁的恢复温度），常数入口剖面 | Ma 0.2，Re 10⁵，壁温 = 来流温度，常数入口剖面 |
| 射流 | 圆心 (3.5, 1.5)、直径 0.8 的圆孔（66 个壁面点）；总压比 0.3、总温比 1.0、马赫数 1.0、方向竖直 → ρ 0.827、v 0.612、T 1.5 | 矩形区 x ∈ [3, 4)、z ∈ [1, 2)；a = 0.05，k_x = k_z = π（壁面上离散的最大值 0.0493） |
| 步长 | dt 5×10⁻⁴，`end_time` 0.1，200 步，约 25 秒 | 同左 |

出口写的是 `outlet_ghost: "copy"`（零梯度出口）。缺省的 `keep` 在这个低马赫工况下会把出口那一层点的压力
拉低：不挂射流跑 200 步，出口的压力是 7.6，来流是 17.9；换成 `copy` 就是 17.9。

## 怎么跑（WSL 的 GPU 环境）

```bash
cd /mnt/d/Desktop/ocfd2jax/opencfd_jax/examples/WallJet
export XLA_PYTHON_CLIENT_PREALLOCATE=false

~/venv-jax/bin/python run_jet.py --form pressure        # 单块，读 input_pressure.json，写到 output_pressure/
~/venv-jax/bin/python run_jet.py --form sine            # 单块，读 input_sine.json，写到 output_sine/

# 多块：先把参考网格沿 x 切成两块，再用 *_x2.json 跑（参考尺度 flux_scale 按等价整块算，和单块配置里的相同）
cd ../..
~/venv-jax/bin/python Grid/split_cgns.py --preset x2 --out-dir examples/WallJet/mesh
cd examples/WallJet
~/venv-jax/bin/python run_jet.py --form pressure --config input_pressure_x2.json   # 写到 output_pressure_x2/
~/venv-jax/bin/python run_jet.py --form sine --config input_sine_x2.json           # 写到 output_sine_x2/
```

射流参数在 `run_jet.py` 开头，单块、多块共用。启动时打印给定的射流状态；“质量流量”是按连续圆面积估的
（ρ·v·πd²/4），实际的数值通量还受邻点的状态影响。

## 跑出来是什么样（200 步）

- `pressure`：孔里的壁面点是给定的 v = 0.612，紧挨着上面一层平均 0.37，再往上 0.34、0.30、0.14，到 y ≈ 0.1 处
  降到 0——t = 0.1 时射流前锋刚好推到 0.6 × 0.1 ≈ 0.06 高。切成两块时孔在左边那块，右边那块最大的 v 是 0.08。
- `sine`：壁面点上的 v 和公式的最大差是 0.0，矩形区外是 0，沿 z 13 个点是完整的半个正弦，上面几层跟着起来了。
- 单块和两块用的是同一张源网格，四组都全场有限。
- `experiment/test_wall_jet.py`（12 条）盯着：等熵关系（射流马赫数 1 和 0.6 各核一次）；坏参数在构造时就报错；
  写进壁面点和鬼胞的值等于公式；几个射流各写各的区域；同一个函数交给整块和切开的两块，每一步的末态在全域、
  接口邻域、物理边界带里都在阈值内。

## 文件

| 文件 | 来历 |
|---|---|
| `run_jet.py` | 启动程序，射流参数在开头；边界函数从 `src/utils/wall_jets.py` 来 |
| `input_pressure.json`、`input_sine.json` | 单块的配置 |
| `input_pressure_x2.json`、`input_sine_x2.json` | 多块的配置（网格要先用 `Grid/split_cgns.py` 切） |
| `mesh/`、`output*/` | 生成的网格和检查点，不入库 |
