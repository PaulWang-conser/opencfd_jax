"""按主题只跑一组测试。平时用它；全量留到一批改动做完、送审或提交以前，在 GPU 上跑一遍
（jisen 2026-11-30 定，CPU 那一遍不跑）。

用法（WSL 的 GPU 环境，仓库根目录 opencfd_jax/ 下）：
    ~/venv-jax/bin/python experiment/run_related.py          # 列出各组和它们含的测试文件数
    ~/venv-jax/bin/python experiment/run_related.py reader   # 跑一组
    ~/venv-jax/bin/python experiment/run_related.py reader config   # 跑几组
    ~/venv-jax/bin/python experiment/run_related.py all      # 全量（GPU，约 100 分钟）
    ~/venv-jax/bin/python experiment/run_related.py library -x -k dict   # 其余参数原样转给 pytest

组按主题分，每个测试文件只属于一个组：

  reader      读 CGNS、拓扑校验、切网格和拼整块的工具（mesh_cgns.py、multiblock.py 的
              build_topology、Grid/ 下的工具）。不跑求解器，最快。
  config      配置解析、命令行入口和报错（runtime_config.py、main.py 的参数部分）。
  library     import oj 的 load、run、steps，边界函数、源项函数和特殊边界脚本（library.py、oj.py）。
              含 jisen 的五块网格。
  multiblock  多块求解：装配、交换、粘性、存盘续算、其他格式和精度（multiblock.py）。
  single      单块路径：网格、边界、格式、粘性、内置算例，和格式、物理的单元测试（格式的精度阶、
              Sod 和 Taylor–Green 的解析解、守恒、粘性的收敛阶、边界带的模板等）；本地 tests/ 下
              读仓库外数据的几条也收在这里（不入库）。

改了谁都用的模块（config.py、errors.py、boundary.py、main.py 的推进部分），或者拿不准
属于哪一组时，跑 all。新加测试文件要归到一组里，有测试盯着（test_run_related.py）。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOPICS = ("reader", "config", "library", "multiblock", "single")


def _experiment(stems: str) -> list[str]:
    """experiment 下的测试文件；``stems`` 是去掉 test_ 前缀和 .py 后缀的名字，空格分开。"""
    return [f"experiment/test_{stem}.py" for stem in stems.split()]


GROUPS = {
    "reader": _experiment("step6_reader step6_topology "
                          "step6_meshes assemble_single freestream_inlet"),
    "config": _experiment("step3_config step3_5_axes step8_config step8_precision_plan step8_state_fp32 tails_a case_spec cfl_report "
                          "rolling_plt slices statistics printout host_transfers digitalfilter digitalfilter_run "
                          "digitalfilter_solver digitalfilter_initial run_related"),
    "library": _experiment("library specificboundary multiblock_real wall_jet"),
    "multiblock": _experiment("step6_blocks step6_config step6_exchange step6_run step6_acceptance "
                              "step7_config step7_exchange step7_linear step7_step step7_acceptance "
                              "step8_format step8_restart outlet_ghost multiblock_schemes"),
    "single": _experiment("step1_mesh step2_boundary band_faces external_flow metrics_goldstandard "
                          "nonreflecting_outlet step4n_farfield step4p_halo_contract "
                          "step49_plate step6_baseline step7_baseline "
                          "step7_split tails_e single_block_regression "
                          # 格式和物理的单元测试：格式的精度阶、Sod 和 TG 的解析解、守恒、粘性的收敛阶、
                          # 边界带的模板、体积力口径、ε 换算。原先在本地 tests/，2026-12-01 入库
                          "conservation flux_template_boundaries forcing io_mesh "
                          "nz_grid periodic_axes plate_boundaries ref_t scheme_family scheme_names "
                          "sod taylor_green up7 viscous wall_poiseuille weno_eps_scale "
                          # 手写算子第一刀：WENO7 面重构的 typed FFI FP64 核
                          "weno7_ffi "
                          # Step 8 精度专项的壁面诊断（壁压、壁面摩擦系数）
                          "step8_wall_diagnostics")
              # tests/ 下的都一起跑；里面读仓库外 channel_case_iiA 数据的用例，数据不在就跳过
              + sorted(f"tests/{path.name}" for path in (REPO / "tests").glob("test_*.py")),
}
GROUPS["all"] = [name for topic in TOPICS for name in GROUPS[topic]]


def every() -> list[str]:
    """仓库里现有的全部测试文件（相对仓库根目录），experiment 的在前。"""
    return [f"{folder}/{path.name}" for folder in ("experiment", "tests")
            for path in sorted((REPO / folder).glob("test_*.py"))]


def cache_env() -> dict[str, str]:
    """测试跑的时候开持久化编译缓存（V1.0 计划 Step 8 二阶段 D）。

    全量耗时的主要来源是编译：仓库里有三百多处"起算例"的调用点，每处新建一套 jit 闭包，
    进程内缓存按函数对象去重、跨测试不命中，所以每次都重新编译（单个算例冷启十几秒）。
    持久化缓存的键是降低后的程序加编译选项和设备环境，跨测试能命中；D 的数值对拍已经
    验过冷、热和 foreign 三种跑法末步检查点逐位相同，所以不改变数值。

    环境变量已经设过就听调用者的（想关掉就设 ``JAX_ENABLE_COMPILATION_CACHE=false``）。
    目录缺省在 ``~/.cache/opencfd_jax/test-jax-cache``——不能放进算例的输出目录，仓库里
    有三十多处"输出目录里只有检查点"的断言。
    """
    env = dict(os.environ)
    if "JAX_ENABLE_COMPILATION_CACHE" in env or "JAX_COMPILATION_CACHE_DIR" in env:
        return env
    env["JAX_ENABLE_COMPILATION_CACHE"] = "true"
    env.setdefault("JAX_COMPILATION_CACHE_DIR",
                   str(Path.home() / ".cache" / "opencfd_jax" / "test-jax-cache"))
    env.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")     # 小模块也进缓存
    env.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
    return env


# 这些文件必须在**没有**缓存环境变量、也没有缓存对象的进程里跑：
# test_step8_config.py 测的是"JSON 与环境变量谁说了算"和"缓存是进程级设置"，开了缓存以后
# JAX 在 import 时就把环境变量读进 jax.config，第一次编译就建好缓存对象，用例的前提就没了。
NO_CACHE_FILES = ("experiment/test_step8_config.py",)


def plain_env() -> dict[str, str]:
    """不给缓存环境变量的环境（给 ``NO_CACHE_FILES`` 用）。"""
    env = dict(os.environ)
    env.pop("JAX_ENABLE_COMPILATION_CACHE", None)
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    return env


def main(argv=None) -> int:
    """命令行入口；返回 pytest 的退出码。"""
    parser = argparse.ArgumentParser(
        description="Run one topic group of tests: reader, config, library, multiblock, single, "
                    "all.")
    parser.add_argument("groups", nargs="*", default=[],
                        help="group names (reader, config, library, multiblock, single, all); "
                             "with none given, only list the groups")
    args, passthrough = parser.parse_known_args(argv)
    unknown = [name for name in args.groups if name not in GROUPS]
    if unknown:
        parser.error(f"unknown groups {unknown}; available: {', '.join(GROUPS)}")
    if not args.groups:
        for name, files in GROUPS.items():
            print(f"{name:10s} {len(files):2d} test files")
        return 0
    chosen = []
    for name in args.groups:
        chosen += [file for file in GROUPS[name] if file not in chosen]
    files = [file for file in chosen if (REPO / file).exists()]      # tests/ 只在本地
    plain = [file for file in files if file in NO_CACHE_FILES]
    cached = [file for file in files if file not in NO_CACHE_FILES]
    code = 0
    for group, env, note in ((plain, plain_env(), "（不开缓存）"),
                             (cached, cache_env(), "")):
        if not group:
            continue
        print(f"{len(group)} test files: {' '.join(args.groups)}{note}")
        done = subprocess.run([sys.executable, "-m", "pytest", "-q", *group, *passthrough],
                              cwd=REPO, env=env)
        code |= done.returncode
    return code


if __name__ == "__main__":
    sys.exit(main())
