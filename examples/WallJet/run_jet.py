#!/usr/bin/env python3
"""Step 2 的壁面射流样例的启动程序：读配置，用 src/utils/wall_jets.py 的边界函数在壁面（j-）上吹，算到 end_time。

两种形式（jisen 2026-12-02 定），参数在下面"射流参数"里：
  pressure  压力入口：一个圆孔，孔里的状态由射流总压比、马赫数和方向决定
  sine      速度入口：一块矩形区，v = a·u∞·sin(kx·(x−xb)/(xe−xb))·sin(kz·(z−zb)/(ze−zb))

单块和多块都是这一份：区域按物理坐标给，换一张多块网格只是换配置里的网格文件。

用法（在本目录下）：
    python run_jet.py --form pressure                     # 单块，input_pressure.json
    python run_jet.py --form sine                         # 单块，input_sine.json
    python run_jet.py --form pressure --config input_pressure_x2.json     # 多块，网格先切好
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))        # 仓库根目录，没安装时也能 import oj

import oj  # noqa: E402
from opencfd_jax.src.cases import physical_params  # noqa: E402
from opencfd_jax.src.utils import wall_jets  # noqa: E402

# ---- 射流参数（单块、多块共用）----
HOLE = (3.5, 1.5, 0.8)       # 圆孔：圆心 x、z，直径
PRESSURE = {"p0_ratio": 0.3, "mach": 1.0, "direction": (0.0, 1.0, 0.0)}     # 对来流的总压比；方向竖直
SINE = {"a": 0.05, "xb": 3.0, "xe": 4.0, "zb": 1.0, "ze": 2.0, "kx": math.pi, "kz": math.pi}
CONFIG = {"pressure": "input_pressure.json", "sine": "input_sine.json"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="wall jet samples: a pressure-inlet jet through a round hole "
                                            "and a sine velocity-inlet jet on a rectangular patch")
    p.add_argument("--form", choices=sorted(CONFIG), default="pressure", help="which jet (default: pressure)")
    p.add_argument("--config", default=None, help="run config (default: the single-block one of this form)")
    args = p.parse_args(argv)
    config = args.config or str(HERE / CONFIG[args.form])

    case = oj.load(config)
    params = physical_params(case.args)
    if args.form == "pressure":
        boundary = wall_jets.pressure_jet(case, wall_jets.circle(*HOLE), **PRESSURE)
        rho, u, v, w, temp = wall_jets.total_state(params, **PRESSURE)
        area = math.pi * (0.5 * HOLE[2]) ** 2
        print(f"pressure-inlet jet through the hole at x={HOLE[0]}, z={HOLE[1]}, diameter {HOLE[2]}: "
              f"rho={rho:.4f} u={u:.4f} v={v:.4f} w={w:.4f} T={temp:.4f}; "
              f"mass flow estimate rho*v*(pi d^2/4) = {rho * v * area:.5f} "
              "(the numerical flux also depends on the neighbouring cells)")
    else:
        boundary = wall_jets.sine_jet(case, temperature=case.args.boundary_wall_temperature, **SINE)
        print(f"sine velocity-inlet jet on x [{SINE['xb']}, {SINE['xe']}) x z [{SINE['zb']}, {SINE['ze']}): "
              f"given amplitude a = {SINE['a']:.4f}, T = {case.args.boundary_wall_temperature:.4f}")

    field = oj.run(case, boundary=boundary)
    blocks = field if isinstance(field, dict) else {"single": field}
    for name, block in blocks.items():
        print(f"{name}: shape {block.shape[1:]}, finite = {bool(np.all(np.isfinite(block)))}, "
              f"max v = {float(block[2].max()):.5f}, min rho = {float(block[0].min()):.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
