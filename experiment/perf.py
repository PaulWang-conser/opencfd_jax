"""Step 8 量具（V1.0 计划"Step 8：优化计算速度和显存"）。

子命令 ``run``：纯推进的计时和显存。用法（WSL 的 GPU 环境，显卡上没有别的任务时量）::

    XLA_PYTHON_CLIENT_PREALLOCATE=false ~/venv-jax/bin/python experiment/perf.py run \\
        --case small --precision fp64 --steps 60 --warmup 5 --window-latency 20 \\
        --window-throughput 20 --sync-every 10 --out <目录> --label <名字>

量什么：

  - ``import``、``load``、``start``（到 ``jax.block_until_ready``）、第一步（含预热那一步在
    显卡上的执行）的墙钟；
  - 窗口一（逐步延迟）：每步 ``block_until_ready`` 以后取时间，从上一次等完到这一次等完；
    前 ``--warmup`` 步丢弃、不计入；
  - 窗口二（吞吐）：每 ``--sync-every`` 步才等一次，报每组的总毫秒和折到每步的毫秒；
  - 显存：五个时刻各读一次 ``jax.devices()[0].memory_stats()`` 的整个字典。峰值是累计的，
    报出来一律是"截至这个时点"的意思。窗口量完的顺序是固定的：关生成器，删掉场、生成器、
    ``StartedRun`` 和算例的引用，垃圾回收，再读最后一次——量具、最后的场和编好的可执行体
    都抓着显卡缓冲，不先放掉，读到的在用量不是释放以后的；
  - 整卡用量：外部采样 ``nvidia-smi --query-gpu=... --loop-ms=100``，起一个线程逐行读、每行
    记一个时间戳；进程结束以前先采几秒空闲底数，量完把它停掉并确认退出。WSL 里利用率可能给
    ``[N/A]``，解析宽容：读不出记 ``None``；``nvidia-smi`` 起不来或一行都没采到就整项记"不可用"。

窗口的口径：``kstep_show``、``kstep_save`` 设得比总步数大（缺省一百万），窗口里没有诊断行
和存盘；末步一定存盘（``io.time_to_save`` 的最后一个条件是"到终点就存"），所以 ``--steps``
要比 ``warmup + 两个窗口`` 再多至少 1 步，那多出来的一步在窗口以后、末步的存盘落在它身上，
量满就关掉生成器，不走到末步。

预设（``--case``）：

  - ``small``：``Grid/testcgnstest.cgns`` 配 ``Grid/testcgnstest-inlet-const.dat``；
  - ``box``：``perf_cases`` 现造的均匀盒子（尺寸 ``--ni --nj --nk``，算例目录里有同样
    尺寸的 ``sizes.txt`` 就复用，``--rebuild-case`` 强制重建）；
  - ``x2``、``t3``：``Grid.split_cgns.write_preset`` 从参考网格现切的多块（切过、文件在
    就复用）；配置和 ``small`` 一样，``flux_scale`` 是整块的参考尺度；
  - ``swbli``：Step 0 的规模（450×180×10）。把 ``examples/LaminarSWBLI/`` 的网格、剖面和
    80000 步检查点拷到算例目录里在拷贝件上跑；``time.restart`` 指向拷来的检查点，从它起步；
    dt 固定 5e-5（``--dt`` 不起作用），``end_time`` 设成一个足够大的数——量具走完窗口就关
    生成器，不走到末步；
  - ``large``：就是 ``box --ni 192 --nj 200 --nk 144``，命令行短一点。

``--boundary``（缺省关）：挂 Step 0 的顶部激波回调，照 ``run_swbli.py`` 的 ``main`` 的做法；
只有 ``swbli`` 支持，别的预设给了就报错。

子命令 ``analyze``（只做单块；多块给了就报错）：在一个全新的进程里照 ``runner._start_multi``
的前半段自己装配，量三段计时（``build_blocks``、``compile_blocks``、``lower``/``compile``/
第一次执行）、热步的中位数、编译分析（``as_text`` 存 hlo.txt、``memory_analysis()`` 进 JSON）、
五个时刻的显存、活着的缓冲的快照（``device_memory_profile()`` 存成 pprof 并尽力解码）、
内层 jit 的分项计时（只用来找嫌疑：单独计时强制输出落地，加起来比整步多，单块的不相加、
不分摊百分比）；``--trace``（缺省开）存一步的 profiler trace，不解析；``--xla-dump <目录>``
用 ``os.execve`` 重启自己把 ``XLA_FLAGS`` 设好，量完从导出的 ``buffer-assignment`` 里抠缓冲
的大小。

``--compile-cache``（缺省 ``off``）和 ``--cache-dir``（缺省 ``<--out>/jax-cache``）：JAX 自带的
持久化编译缓存（V1.0 计划 Step 8 二阶段 D）。量具是量基线的工具，缺省不开：要吃缓存显式给
``--compile-cache on``。三个开关在 ``import jax`` 以前写进环境变量
（``JAX_ENABLE_COMPILATION_CACHE``、``JAX_COMPILATION_CACHE_DIR``、
``JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS``），调用者已经设过的不覆盖；``off`` 时显式设
``false``，这样“开”和“关”的对照才干净。每个 JSON 里记开关、目录和缓存目录里的文件数与字节。

子命令 ``compile-trial``：D 的冷热对照。每种情形在独立的进程里跑三趟——关缓存的参照、缓存
目录清空以后的冷跑、同一目录再跑一遍的热跑——冷热两趟的末步检查点都要和参照逐位相同；最后
再加一种“缓存里留着上一个回调的条目、这次换了回调”的情形，确认不会错误命中。

``--out`` 的缺省是仓库上一级的 ``archive/opencfd_jax_step8_perf_<日期>/``：量具写出的东西
不落在仓库里。
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
EXPERIMENT = Path(__file__).resolve().parent
if str(EXPERIMENT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT))

SMALL_MESH = REPO / "Grid" / "testcgnstest.cgns"
SMALL_PROFILE = REPO / "Grid" / "testcgnstest-inlet-const.dat"

# swbli 预设的来源（只读；拷到量具的算例目录里、在拷贝件上跑，那边一个字不写）
SWBLI_SRC = REPO / "examples" / "LaminarSWBLI"
SWBLI_MESH = "LaminarSWTBLI.cgns"
SWBLI_PROFILE = "inlet.dat"
SWBLI_CHECKPOINT = "LaminarSWTBLI-istep-00080000.npz"
SWBLI_DT = 5e-5                              # 这个预设的 dt 固定，--dt 不起作用（历史读数的口径）

# 缺省的输出目录：仓库上一级的 archive（量具写出的东西不落在仓库里）
DEFAULT_OUT = (REPO.parents[0] / "archive"
               / f"opencfd_jax_step8_perf_{datetime.date.today().isoformat()}")

# 持久化编译缓存的缺省目录（V1.0 计划 Step 8 二阶段 D）：和量具的输出放在一起，不落在仓库里
DEFAULT_CACHE_DIR = DEFAULT_OUT / "jax-cache"
CACHE_ENV_KEYS = ("JAX_ENABLE_COMPILATION_CACHE", "JAX_COMPILATION_CACHE_DIR",
                  "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS")


def setup_compile_cache(args) -> dict:
    """把编译缓存的开关写进环境变量，返回记进 JSON 的那一段。

    必须在 ``import jax`` 以前调用；调用者已经设过的不覆盖（``setdefault``）。
    ``--compile-cache off`` 时显式设 ``JAX_ENABLE_COMPILATION_CACHE=false``，这样“开”和“关”
    的对照才干净。JAX 不给命中计数，这一项记“未量”，命中与否看冷热的 ``start_seconds``。
    """
    enabled = getattr(args, "compile_cache", "off") != "off"
    directory = Path(getattr(args, "cache_dir", DEFAULT_CACHE_DIR))
    os.environ.setdefault("JAX_ENABLE_COMPILATION_CACHE", "true" if enabled else "false")
    if enabled:
        os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(directory))
        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")
    return {"enabled": enabled, "dir": str(directory), "hit": "未量",
            "min_compile_time_secs": os.environ.get(
                "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"),
            "dir_files": None, "dir_bytes": None}


def cache_dir_stats(entry: dict) -> dict:
    """量完以后数一数缓存目录里的文件和字节，记进 ``entry``。"""
    if not entry["enabled"]:
        return entry
    directory = Path(entry["dir"])
    files = ([path for path in directory.rglob("*") if path.is_file()]
             if directory.is_dir() else [])
    entry["dir_files"] = len(files)
    entry["dir_bytes"] = sum(path.stat().st_size for path in files)
    return entry


def add_cache_arguments(parser):
    """``run``、``analyze``、``diff``、``child`` 和 ``compile-trial`` 共用的编译缓存参数。"""
    parser.add_argument("--compile-cache", choices=("on", "off"), default="off",
                        help="JAX 的持久化编译缓存（缺省 off：量具量基线，缺省行为不变；on 时"
                             "写进缓存，off 时显式设 JAX_ENABLE_COMPILATION_CACHE=false）")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR,
                        help="编译缓存目录（缺省 <仓库上一级>/archive/"
                             "opencfd_jax_step8_perf_<日期>/jax-cache；离线的工作站换成本地盘"
                             "的用户目录，比如 ~/.cache/opencfd_jax/jax）")


class GpuSampler:
    """整卡用量的外部采样：一个 ``nvidia-smi`` 子进程固定间隔打一行，线程逐行读、每行记
    一个时间戳。``nvidia-smi`` 找不到时 :meth:`start` 返回 False，整项记"不可用"；
    利用率读不出（WSL 里可能是 ``[N/A]``）记 ``None``。"""

    def __init__(self, loop_ms=100):
        self.loop_ms = loop_ms
        self.rows = []                     # [相对开始的秒数, 已用 MiB 或 None, 利用率 % 或 None]
        self.error = None
        self.returncode = None             # stop() 以后的退出码；None 是根本没起来
        self._proc = None
        self._thread = None
        self._t0 = None

    def start(self):
        """起子进程和读线程；起不来（找不到 nvidia-smi）时记原因、返回 False。"""
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits", f"--loop-ms={self.loop_ms}"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError as exc:             # FileNotFoundError 和别的都算：整项不可用
            self.error = f"{type(exc).__name__}: {exc}"
            return False
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        return True

    def _read(self):
        """逐行读子进程的输出；解析宽容：不是数字的（含 [N/A]）记 None。"""
        for line in self._proc.stdout:
            text = line.strip()
            if not text:
                continue
            parts = [item.strip() for item in text.split(",")]
            used = util = None
            if parts:
                try:
                    used = int(parts[0])
                except ValueError:
                    used = None
            if len(parts) > 1:
                try:
                    util = float(parts[1])
                except ValueError:
                    util = None
            self.rows.append([time.monotonic() - self._t0, used, util])

    def stop(self):
        """停掉子进程并确认它退出（还活着就 kill）；返回采样行数。"""
        if self._proc is None:
            self.returncode = None
            return len(self.rows)
        self._proc.terminate()
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait(timeout=5)
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.returncode = self._proc.returncode   # 确认退出：负数是被信号停掉的
        return len(self.rows)

    def drop_if_empty(self, idle_seconds):
        """起来了但一行都没采到（nvidia-smi 马上退出）：停掉、整项改成不可用，error 里写退出码。"""
        if not self.rows and self.error is None:
            self.stop()
            self.error = (f"nvidia-smi exited with code {self.returncode} without "
                          f"sampling any row in {idle_seconds}s")
            return True
        return False


def _quantiles(samples):
    """(中位数, 一成分位, 九成分位)；样本不足两个时分位数记 None（quantiles 要至少 2 个）。"""
    if not samples:
        return None, None, None
    if len(samples) < 2:
        return statistics.median(samples), None, None
    cuts = statistics.quantiles(samples, n=10)
    return statistics.median(samples), cuts[0], cuts[8]


def _config_from_dir(case_dir, args):
    """读算例目录的 ``input.json``，覆盖 time、precision、output；相对路径换成绝对的
    （相对算例目录）——交给 ``library.load`` 的字典按当前目录解析相对路径。
    ``time`` 里原有的别的键（比如 ``restart``）保留，相对路径同样换绝对。"""
    raw = json.loads((case_dir / "input.json").read_text(encoding="utf-8"))
    mesh = Path(raw["mesh"]["file"])
    raw["mesh"]["file"] = str(mesh if mesh.is_absolute() else (case_dir / mesh).resolve())
    profile = raw.get("boundary", {}).get("inflow_profile")
    if profile:
        profile = Path(profile)
        raw["boundary"]["inflow_profile"] = str(profile if profile.is_absolute()
                                                else (case_dir / profile).resolve())
    time_cfg = dict(raw.get("time") or {})
    time_cfg["dt"] = args.dt
    time_cfg["end_time"] = args.steps * args.dt
    restart = time_cfg.get("restart")
    if restart:
        restart = Path(restart)
        time_cfg["restart"] = str(restart if restart.is_absolute()
                                  else (case_dir / restart).resolve())
    raw["time"] = time_cfg
    raw["precision"] = args.precision
    raw["output"] = {"dir": str(Path(args.out) / args.label / "out"),
                     "kstep_show": args.kstep_show, "kstep_save": args.kstep_save}
    return raw


def _copy_if_unchanged(src, dst):
    """拷一个文件；目的地已存在且大小一样就复用（返回是否真的拷了）。只读来源，不写来源。"""
    src, dst = Path(src), Path(dst)
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return True


def _preset_split_mesh(name, out_root):
    """``x2``/``t3`` 的多块网格：``Grid.split_cgns.write_preset`` 从参考网格现切；
    已经切过、文件在就复用。返回（算例目录，网格路径，旁记）。"""
    case_dir = Path(out_root) / "cases" / name
    mesh = case_dir / f"{name}.cgns"
    if not mesh.is_file():
        from Grid.split_cgns import write_preset
        write_preset(name, case_dir)
    sidecar = json.loads((case_dir / f"{name}.json").read_text(encoding="utf-8"))
    return case_dir, mesh, sidecar


def _config_swbli(args):
    """``swbli`` 预设：把 ``examples/LaminarSWBLI/`` 的网格、剖面和 80000 步检查点拷到
    算例目录（检查点放 ``output/`` 下），在拷贝件上跑；拷过一次、大小一样就复用。
    配置照那边的 ``input.json``：那份文件是入口合并以前写的，没有 ``numerics.flux_scale``，
    这里按网格的实际尺寸补上。``end_time`` 设成一个足够大的数（起步的 ``t`` 只有检查点
    知道）：量具走完窗口就关生成器，不走到末步。"""
    case_dir = Path(args.out) / "cases" / "swbli"
    _copy_if_unchanged(SWBLI_SRC / SWBLI_MESH, case_dir / SWBLI_MESH)
    _copy_if_unchanged(SWBLI_SRC / SWBLI_PROFILE, case_dir / SWBLI_PROFILE)
    _copy_if_unchanged(SWBLI_SRC / "output" / SWBLI_CHECKPOINT,
                       case_dir / "output" / SWBLI_CHECKPOINT)
    from opencfd_jax.src import mesh_cgns
    from opencfd_jax.src.solver import scales_from_sizes
    mesh = case_dir / SWBLI_MESH
    [meta] = mesh_cgns.zone_metadata(mesh)
    return {
        "case": {"name": "external_flow"},
        "mesh": {"format": "cgns", "file": str(mesh)},
        "boundary": {"aoa": 0.0, "aoss": 0.0, "wall_temperature": 1.8286,
                     "inflow": "profile", "inflow_profile": str(case_dir / SWBLI_PROFILE)},
        "physics": {"Re": 100000.0, "Ama": 2.15, "ref_t": 288.15, "pr": 0.72},
        "numerics": {"scheme": "WENO7", "viscous": True, "vis_order": "CD8",
                     "flux_scale": list(scales_from_sizes(meta.vertex_size))},
        "time": {"dt": SWBLI_DT, "end_time": args.steps * SWBLI_DT + 1000.0,
                 "restart": str(case_dir / "output" / SWBLI_CHECKPOINT)},
        "output": {"dir": str(Path(args.out) / args.label / "out"),
                   "kstep_show": args.kstep_show, "kstep_save": args.kstep_save},
        "precision": args.precision,
    }


def _config_single_zone(args, mesh, profile, require_single=True):
    """单 zone 预设和用户直接给的 CGNS 文件的配置。``require_single`` 为真时多块的文件
    在这里点名报错，让他改用 x2/t3 预设（x2/t3 自己走这里但关掉检查）。参考尺度按网格
    的实际尺寸算（这张 100×40×40 的网格给 [1521, 3861, 3861]）。"""
    from opencfd_jax.src import mesh_cgns
    from opencfd_jax.src.solver import scales_from_sizes
    metas = mesh_cgns.zone_metadata(mesh)
    if require_single and len(metas) != 1:
        names = [item.name for item in metas]
        raise SystemExit(f"{mesh} has {len(metas)} zones ({names}): the single-zone presets "
                         "are small/box/swbli; use the x2/t3 presets for the split meshes")
    vertex_size = metas[0].vertex_size     # 多块时只是占位：x2/t3 的 flux_scale 会覆盖成整块的
    return {
        "case": {"name": "external_flow"},
        "mesh": {"format": "cgns", "file": str(mesh)},
        "boundary": {"wall_temperature": 1.0, "inflow": "profile",
                     "inflow_profile": str(profile)},
        "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
        "numerics": {"scheme": "WENO7", "viscous": True, "vis_order": "CD8",
                     "flux_scale": list(scales_from_sizes(vertex_size))},
        "time": {"dt": args.dt, "end_time": args.steps * args.dt},
        "output": {"dir": str(Path(args.out) / args.label / "out"),
                   "kstep_show": args.kstep_show, "kstep_save": args.kstep_save},
        "precision": args.precision,
    }


def build_config(args):
    """按 ``--case`` 造交给 ``library.load`` 的配置字典；所有路径写成绝对的。

    ``box``/``large`` 先用 ``perf_cases`` 现造（尺寸一样就复用）再走算例目录同一条路；
    ``x2``/``t3`` 用 ``Grid.split_cgns.write_preset`` 现切的多块，``flux_scale`` 给整块的
    参考尺度；``swbli`` 拷 ``examples/LaminarSWBLI/`` 的三份文件在拷贝件上跑。
    I/O 各项（``--rolling-plt``、``--slices-every``、``--stats-every``）开了就加进配置：
    切片是第 0 块的一个 i–j 面（内区全幅、k 取展向的中间那一层，下标从 1 起）。"""
    config = _build_config(args)
    plan = getattr(args, "precision_plan", "fp64")
    if plan:
        # 量具选定的策略一律写进配置：程序的缺省策略 2026-12-11 起是 state-fp32-compensated，
        # 不写的话量具的 fp64 档会悄悄跑成缺省策略（analyze 里两实参的整步调用也对不上）
        config.setdefault("numerics", {})["precision_plan"] = plan
    if getattr(args, "rolling_plt", False):
        config["output"]["rolling_plt"] = True
    if getattr(args, "stats_every", None):
        config["statistics"] = {"istride": args.stats_every, "time_mean": 0.0}
    if getattr(args, "slices_every", None):
        from opencfd_jax.src import mesh_cgns
        ni, nj, nk = mesh_cgns.zone_metadata(config["mesh"]["file"])[0].vertex_size
        middle = max(1, nk // 2)
        config["collection"] = {
            "N_coll": 1, "time_coll": 0.0, "stridecoll": args.slices_every,
            "slices": [{"iblk": 0, "ib": 1, "ie": ni, "jb": 1, "je": nj,
                        "kb": middle, "ke": middle}]}
    return config


def _build_config(args):
    """按 ``--case`` 造交给 ``library.load`` 的配置字典；所有路径写成绝对的。

    ``box``/``large`` 先用 ``perf_cases`` 现造（尺寸一样就复用）再走算例目录同一条路；
    ``x2``/``t3`` 用 ``Grid.split_cgns.write_preset`` 现切的多块，``flux_scale`` 给整块的
    参考尺度；``swbli`` 拷 ``examples/LaminarSWBLI/`` 的三份文件在拷贝件上跑。"""
    if args.case in ("x2", "t3"):
        _, mesh, sidecar = _preset_split_mesh(args.case, args.out)
        from opencfd_jax.src.solver import scales_from_sizes
        config = _config_single_zone(args, mesh, SMALL_PROFILE, require_single=False)
        # 多块的参考尺度是整块的（旁记里的 global_vertices）：各块自己的尺寸用它做下界校验
        config["numerics"]["flux_scale"] = list(
            scales_from_sizes(tuple(sidecar["global_vertices"])))
        return config
    if args.case in ("box", "large"):
        ni, nj, nk = ((192, 200, 144) if args.case == "large" else (args.ni, args.nj, args.nk))
        case_dir = Path(args.out) / "cases" / f"box-{ni}x{nj}x{nk}"
        import perf_cases
        perf_cases.build_case(case_dir, ni, nj, nk, dt=args.dt, steps=args.steps,
                              rebuild=args.rebuild_case)
        return _config_from_dir(case_dir, args)
    if args.case == "swbli":
        return _config_swbli(args)

    if args.case == "small":
        return _config_single_zone(args, SMALL_MESH, SMALL_PROFILE)
    path = Path(args.case)
    if path.is_dir():
        if not (path / "input.json").is_file():
            raise SystemExit(f"{path} does not hold an input.json: --case takes the "
                             "preset small/box/x2/t3/swbli/large, a case directory, "
                             "or a CGNS file")
        return _config_from_dir(path, args)
    if path.is_file() and path.suffix.lower() == ".cgns":
        # 只有网格的算例：剖面用缺省的常数剖面（自由来流），别的算例自己出目录
        return _config_single_zone(args, path, SMALL_PROFILE)
    raise SystemExit(f"cannot interpret --case {args.case!r}: --case takes the "
                     "preset small/box/x2/t3/swbli/large, a case directory, or a CGNS file")


def _format_ms(value):
    """毫秒数 → 人读的字符串；样本不足时分位数是 None，给横线。"""
    return "-" if value is None else f"{value:.2f}"


def _format_bytes(value):
    """字节数 → 人读的字符串；没有这个键（或不是数）时给横线。"""
    if value is None:
        return "-"
    return f"{value / 2 ** 20:.1f} MiB ({value} bytes)"


def _format_seconds(value):
    """秒数 → 人读的字符串；这一趟没跑成时给横线。"""
    return "-" if value is None else f"{value:.2f}s"


def run(args) -> int:
    """子命令 ``run``：按委托的走法量一轮，写 JSON、打摘要。"""
    program_start = time.perf_counter()
    # 预占关掉是量显存的前提：调用者没给就补上（显式的环境变量不被覆盖）。要在 import jax 以前
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    cache = setup_compile_cache(args)

    sampler = GpuSampler(loop_ms=args.sample_ms)
    sampling = sampler.start()

    import_start = time.perf_counter()
    import jax
    from opencfd_jax.src import library, runner
    import perf_cases                    # noqa: F401 （box 预设用；连带把 h5py 也热好）
    import_seconds = time.perf_counter() - import_start

    time.sleep(args.idle_seconds)        # 空闲底数：采样的开头这几行是显卡空着的时候
    if sampling:
        sampler.drop_if_empty(args.idle_seconds)   # 一行都没采到就停掉、整项改不可用
        sampling = sampler.error is None

    config = build_config(args)
    # I/O 各项的判定材料（判定式照 src/advance.py；plt 和存盘同步，不单列）
    dt = config["time"]["dt"]
    kstep_show = config["output"]["kstep_show"]
    kstep_save = config["output"]["kstep_save"]
    stats_cfg = config.get("statistics")
    coll_cfg = config.get("collection")
    rolling_plt = bool(config["output"].get("rolling_plt"))

    def event_flags(step, t_now, previous_t, finished=False):
        """窗口里这一步发生了什么：诊断是步号是 kstep_show 的倍数；存盘是步号是
        kstep_save 的倍数（末步 finished 也算，advance/steps 两条路不走末步）；采样是
        开了统计、步号是 istride 的倍数且时间过了 time_mean（照 src/statistics.py 的
        due）；取片是开了切片、这一步越过了 time_coll + k·stridecoll·dt（照
        src/slices.py 的 due）。续算的算例按绝对步号算。"""
        flags = {"diagnostic": step % kstep_show == 0,
                 "save": step % kstep_save == 0 or finished}
        if stats_cfg is not None:
            slack = 1e-9 * (abs(t_now) + stats_cfg["time_mean"])
            flags["sample"] = (step % stats_cfg["istride"] == 0
                               and t_now >= stats_cfg["time_mean"] - slack)
        if coll_cfg is not None:
            period = coll_cfg["stridecoll"] * dt
            slack = 1e-8 * (abs(t_now) + period)

            def reached(t_value):
                if t_value < coll_cfg["time_coll"] - slack:
                    return 0
                return int((t_value + slack - coll_cfg["time_coll"]) / period + 1)
            flags["slice"] = reached(t_now) > reached(previous_t)
        flags["plt"] = rolling_plt and flags["save"]
        return flags

    case = started = stream = cons = None
    try:
        load_start = time.perf_counter()
        case = library.load(config)
        load_seconds = time.perf_counter() - load_start

        # 精度是全局开关：照 library.run 的做法包住 start 和推进（不自己调 config.enable_x64）
        with library._precision_for(case.args):
            boundary = None
            if args.boundary:
                # Step 0 的顶部激波回调，照 run_swbli.py 的 main 的做法；只有 swbli 支持
                # （main 里已校验）。run_swbli 在 examples/LaminarSWBLI/ 下，只 import 不跑它
                if str(SWBLI_SRC) not in sys.path:
                    sys.path.insert(0, str(SWBLI_SRC))
                import run_swbli
                from opencfd_jax.src.cases import physical_params
                params = physical_params(case.args)
                x_top, _ = run_swbli.shock_entry(case.info.coords)
                boundary = run_swbli.make_boundary(params, x_top)

            memory = {}

            def memory_snapshot(name):
                """读一次整卡的显存统计（整个字典，键名原样存进 JSON）。

                CPU 后端没有这份统计（``memory_stats()`` 返回 None）：存一个带附注的空字典
                （消费方都用 ``.get`` 读，打出来是横线），后面的时刻照样走。
                """
                stats = jax.devices()[0].memory_stats()
                if stats is None:
                    memory[name] = {"note": "backend reports no memory stats"}
                else:
                    memory[name] = dict(stats)

            blocks_info = points = cons_dtype = device_kind = None
            start_seconds = start_t = start_step = None
            first_step_seconds = first_next_seconds = None
            latency_ms, groups_ms, group_steps, per_step_ms = [], [], [], []
            window_events = []                  # 窗口一（或 run 的循环）里每一步的事件
            loop_seconds = last_step_ms = final_field_seconds = None
            step_ms_full = []                   # --path run：循环里的逐步毫秒（含末步）

            if args.path == "steps":
                # library.steps 自己管精度、自己 start；每一步交出的就是主机上的数组，
                # 不用 block_until_ready（同步发生在 next 返回以前）。第一次 next 含
                # start、编译和第一步，单列。存盘的那一步场会被换算两次（推进循环一次、
                # 库接口随后又一次），都在那一步的毫秒里。
                stream = library.steps(case, boundary=boundary)
                memory_snapshot("after_load")
                first_start = time.perf_counter()
                step, t_now, field = next(stream)
                first_next_seconds = time.perf_counter() - first_start
                blocks_info = [{"name": name, "nk": arr.shape[1], "nj": arr.shape[2],
                                "ni": arr.shape[3]} for name, arr in field.items()]
                points = sum(item["nk"] * item["nj"] * item["ni"] for item in blocks_info)
                cons_dtype = str(next(iter(field.values())).dtype)
                device_kind = jax.devices()[0].device_kind
                memory_snapshot("after_first_step")

                for _ in range(args.warmup):    # 丢弃的 warmup：计时不进窗口
                    step, t_now, field = next(stream)

                previous = time.perf_counter()
                for _ in range(args.window_latency):
                    step, t_now, field = next(stream)
                    now = time.perf_counter()
                    ms = (now - previous) * 1e3
                    latency_ms.append(ms)
                    previous = now
                    window_events.append({"step": step, "ms": ms,
                                          "flags": event_flags(step, t_now, t_now - dt)})
                memory_snapshot("after_window_latency")

                left = args.window_throughput
                while left > 0:
                    take = min(args.sync_every, left)
                    group_start = time.perf_counter()
                    for _ in range(take):
                        step, t_now, field = next(stream)
                    total = (time.perf_counter() - group_start) * 1e3   # 已在主机
                    groups_ms.append(total)
                    group_steps.append(take)
                    per_step_ms.append(total / take)
                    left -= take
                    if take == 1:               # 每步同步（I/O 开着时强制）：逐步记事件
                        window_events.append({"step": step, "ms": total,
                                              "flags": event_flags(step, t_now, t_now - dt)})
                memory_snapshot("after_window_throughput_before_close")

                stream.close()
                stream = field = case = None
                gc.collect()
                memory_snapshot("after_release")

            elif args.path == "run":
                # 走到底（--steps 就是总步数，末步一定存盘）：三段计时和 child 一样，
                # 循环里的逐步耗时照记、末步单列；这条路没有窗口二
                start_start = time.perf_counter()
                started = runner.start(case, boundary=boundary)
                jax.block_until_ready(started.cons)
                start_seconds = time.perf_counter() - start_start
                start_t, start_step = started.t, started.step
                blocks_info = [{"name": block.name, "nk": block.grid.nk, "nj": block.grid.nj,
                                "ni": block.grid.ni} for block in started.blocks]
                points = sum(item["nk"] * item["nj"] * item["ni"] for item in blocks_info)
                cons_dtype = str(next(iter(started.cons.values())).dtype)
                device_kind = jax.devices()[0].device_kind
                memory_snapshot("after_start")

                loop_start = time.perf_counter()
                previous = loop_start
                cons = started.cons
                total_steps = started.total_steps
                for step, t_now, cons in runner.advance(started):
                    jax.block_until_ready(cons)
                    now = time.perf_counter()
                    ms = (now - previous) * 1e3
                    step_ms_full.append(ms)
                    previous = now
                    entry = {"step": step, "ms": ms,
                             "flags": event_flags(step, t_now, t_now - dt,
                                                  finished=step == total_steps)}
                    if step == total_steps:
                        entry["last_step"] = True   # 末步含存盘，汇总时单列
                    window_events.append(entry)
                loop_seconds = time.perf_counter() - loop_start
                last_step_ms = step_ms_full[-1] if step_ms_full else None
                memory_snapshot("after_loop")

                final_start = time.perf_counter()
                field = library._field(started, cons)
                final_field_seconds = time.perf_counter() - final_start
                started = cons = None
                gc.collect()
                memory_snapshot("after_release")

            else:                           # advance（缺省）：现有的走法
                start_start = time.perf_counter()
                started = runner.start(case, boundary=boundary)
                jax.block_until_ready(started.cons)
                start_seconds = time.perf_counter() - start_start
                start_t, start_step = started.t, started.step   # 起步的时刻和步号：续算不是 0

                blocks_info = [{"name": block.name, "nk": block.grid.nk, "nj": block.grid.nj,
                                "ni": block.grid.ni} for block in started.blocks]
                points = sum(item["nk"] * item["nj"] * item["ni"] for item in blocks_info)
                cons_dtype = str(next(iter(started.cons.values())).dtype)
                device_kind = jax.devices()[0].device_kind

                memory_snapshot("after_start")

                stream = runner.advance(started)
                first_start = time.perf_counter()
                step, t_now, cons = next(stream)
                jax.block_until_ready(cons)
                first_step_seconds = time.perf_counter() - first_start
                memory_snapshot("after_first_step")

                # 丢弃 warmup 步（不计入窗口）：每步同步，让派发路径热透，窗口一的基准干净
                for _ in range(args.warmup):
                    step, t_now, cons = next(stream)
                    jax.block_until_ready(cons)

                # 窗口一（逐步延迟）：从上一次等完到这一次等完；每一步记下发生了什么
                previous = time.perf_counter()
                for _ in range(args.window_latency):
                    step, t_now, cons = next(stream)
                    jax.block_until_ready(cons)
                    now = time.perf_counter()
                    ms = (now - previous) * 1e3
                    latency_ms.append(ms)
                    previous = now
                    window_events.append({"step": step, "ms": ms,
                                          "flags": event_flags(step, t_now, t_now - dt)})
                memory_snapshot("after_window_latency")

                # 窗口二（吞吐）：每 sync_every 步才等一次
                left = args.window_throughput
                while left > 0:
                    take = min(args.sync_every, left)
                    group_start = time.perf_counter()
                    for _ in range(take):
                        step, t_now, cons = next(stream)
                    jax.block_until_ready(cons)
                    total = (time.perf_counter() - group_start) * 1e3
                    groups_ms.append(total)
                    group_steps.append(take)
                    per_step_ms.append(total / take)
                    left -= take
                    if take == 1:               # 每步同步（I/O 开着时强制）：逐步记事件
                        window_events.append({"step": step, "ms": total,
                                              "flags": event_flags(step, t_now, t_now - dt)})
                memory_snapshot("after_window_throughput_before_close")

                # 关掉：顺序固定——关生成器，删引用，垃圾回收（没有东西可等，跳过 block_until_ready）
                stream.close()
                cons = stream = started = case = None
                gc.collect()
                memory_snapshot("after_release")
    finally:
        sampler.stop()                   # 量完停掉采样进程，并确认它退出

    latency_median, latency_p10, latency_p90 = _quantiles(latency_ms)
    per_step_median = statistics.median(per_step_ms) if per_step_ms else None
    used = [row[1] for row in sampler.rows if row[1] is not None]

    # I/O 各项的汇总：不触发的步的中位数；每项触发的那一步多出来的毫秒（所有触发步的
    # 中位数）；按频率摊到每步；--path run 的末步单列，不进这里的配对
    # --path run 末步一定存盘（ advance.run 的 finished 条件），所以它总有一项 I/O
    io_on = bool(args.path == "run" or args.rolling_plt or args.stats_every or args.slices_every
                 or kstep_show <= args.steps or kstep_save <= args.steps)
    io_summary = None
    if io_on and window_events:
        # 汇总的配对：窗口一和窗口二里每步同步的那些步（带 ms）；run 路径的末步单列，不进
        pairs = [(entry["ms"], entry["flags"]) for entry in window_events
                 if "ms" in entry and not entry.get("last_step")]
        quiet = [ms for ms, flags in pairs if not any(flags.values())]
        quiet_median = statistics.median(quiet) if quiet else None
        intervals = {"diagnostic": kstep_show, "save": kstep_save,
                     "sample": args.stats_every, "slice": args.slices_every}

        def _overhead(name):
            """这一项触发的那几步比不触发的步的中位数多了多少；摊到每步 = 多的毫秒 ÷ 间隔。"""
            hits = [ms for ms, flags in pairs if flags.get(name)]
            extra = (statistics.median(hits) - quiet_median
                     if hits and quiet_median is not None else None)
            every = intervals.get(name)
            return {"steps": len(hits),
                    "median_ms": statistics.median(hits) if hits else None,
                    "extra_ms": extra,
                    "amortized_ms": (extra / every
                                     if extra is not None and every else None)}

        overheads = {name: _overhead(name) for name in ("diagnostic", "save", "sample", "slice")}
        any_hits = [ms for ms, flags in pairs if any(flags.values())]
        extra_any = (statistics.median(any_hits) - quiet_median
                     if any_hits and quiet_median is not None else None)
        overheads["any"] = {"steps": len(any_hits),
                            "median_ms": statistics.median(any_hits) if any_hits else None,
                            "extra_ms": extra_any}
        out_dir = config["output"]["dir"]
        out_files = None
        if Path(out_dir).is_dir():
            entries = [entry for entry in os.scandir(out_dir) if entry.is_file()]
            out_files = {"count": len(entries),
                         "bytes": sum(entry.stat().st_size for entry in entries)}
        io_summary = {"kstep_show": kstep_show, "kstep_save": kstep_save,
                      "rolling_plt": rolling_plt, "stats_every": args.stats_every,
                      "slices_every": args.slices_every, "start_step": start_step,
                      "quiet_ms_median": quiet_median, "overheads": overheads,
                      "events": window_events, "out_dir": out_dir, "out_files": out_files}

    # 相邻两个时刻的差：bytes_in_use 和 peak_bytes_in_use（峰值是累计的，报"截至这个时点"）
    if args.path == "steps":
        order = ["after_load", "after_first_step", "after_window_latency",
                 "after_window_throughput_before_close", "after_release"]
    elif args.path == "run":
        order = ["after_start", "after_loop", "after_release"]
    else:
        order = ["after_start", "after_first_step", "after_window_latency",
                 "after_window_throughput_before_close", "after_release"]
    deltas = {}
    for before, after in zip(order, order[1:]):
        deltas[f"{before}->{after}"] = {
            key: (memory[after].get(key) - memory[before].get(key))
            if memory[after].get(key) is not None and memory[before].get(key) is not None
            else None
            for key in ("bytes_in_use", "peak_bytes_in_use")}

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    result = {
        "label": args.label, "case": args.case, "precision": args.precision,
        "boundary": bool(args.boundary), "path": args.path,
        "environment": {"device_kind": device_kind, "jax_version": jax.__version__,
                        "platform": platform.platform(),
                        "python": platform.python_version()},
        "config": config,
        "start_point": {"t": start_t, "step": start_step},   # 续算的算例不是 0
        "mesh": {"blocks": len(blocks_info), "zones": blocks_info, "points": points,
                 "cons_dtype": cons_dtype},
        "steps": {"total": args.steps, "warmup": args.warmup,
                  "window_latency": args.window_latency,
                  "window_throughput": args.window_throughput, "sync_every": args.sync_every},
        "timings": {"import_seconds": import_seconds, "load_seconds": load_seconds,
                    "start_seconds": start_seconds,
                    "first_step_seconds": first_step_seconds,
                    "first_next_seconds": first_next_seconds,
                    "loop_seconds": loop_seconds,
                    "last_step_ms": last_step_ms,
                    "final_field_seconds": final_field_seconds,
                    "step_ms_full": step_ms_full or None,
                    "latency_ms": latency_ms,
                    "latency_ms_median": latency_median,
                    "latency_ms_p10": latency_p10, "latency_ms_p90": latency_p90,
                    "throughput": {"groups_ms": groups_ms, "steps_per_group": group_steps,
                                   "per_step_ms": per_step_ms,
                                   "per_step_ms_median": per_step_median}},
        "io": io_summary,
        "memory_stats": memory,          # 五个时刻的整个字典，键名原样
        "memory_deltas": deltas,
        "external_sampling": {
            "available": bool(sampling), "loop_ms": args.sample_ms, "error": sampler.error,
            "returncode": sampler.returncode,
            "idle_seconds": args.idle_seconds, "rows": sampler.rows,
            "used_mib_min": min(used) if used else None,
            "used_mib_max": max(used) if used else None},
        "compile_cache": cache_dir_stats(cache),
        "program_seconds": time.perf_counter() - program_start,
    }
    out_label = Path(args.out) / args.label
    out_label.mkdir(parents=True, exist_ok=True)
    json_path = out_label / f"{args.label}-{args.precision}-{stamp}.json"
    json_path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")

    # 摘要：十几行，峰值一律说"截至这个时点"
    print(f"\nwritten: {json_path}")
    print(f"label={args.label} case={args.case} precision={args.precision} path={args.path} "
          f"boundary={bool(args.boundary)} device={device_kind} cons_dtype={cons_dtype}")
    start_text = (f"; start at t={start_t:.4f} step={start_step}"
                  if start_step is not None else "")
    print(f"mesh: {len(blocks_info)} block(s), {points} points{start_text}")
    timing_parts = [f"import={import_seconds:.2f}s", f"load={load_seconds:.2f}s"]
    if start_seconds is not None:
        timing_parts.append(f"start={start_seconds:.2f}s")
    if first_step_seconds is not None:
        timing_parts.append(f"first-step={first_step_seconds:.3f}s")
    if first_next_seconds is not None:
        timing_parts.append(f"first-next={first_next_seconds:.3f}s")
    print(" ".join(timing_parts))
    print(f"latency (window 1, {len(latency_ms)} steps): "
          f"median={_format_ms(latency_median)} ms p10={_format_ms(latency_p10)} ms "
          f"p90={_format_ms(latency_p90)} ms")
    print(f"throughput (window 2, {args.window_throughput} steps, sync every "
          f"{args.sync_every}): median={_format_ms(per_step_median)} ms/step")
    for name in order:
        stats = memory[name]
        print(f"memory[{name}]: bytes_in_use={_format_bytes(stats.get('bytes_in_use'))}, "
              f"peak_bytes_in_use={_format_bytes(stats.get('peak_bytes_in_use'))} "
              "(截至这个时点)")
    for name, delta in deltas.items():
        print(f"memory delta[{name}]: "
              f"bytes_in_use={_format_bytes(delta['bytes_in_use'])}, "
              f"peak_bytes_in_use={_format_bytes(delta['peak_bytes_in_use'])}")
    if sampling:
        print(f"nvidia-smi: {len(sampler.rows)} rows, used min={min(used) if used else '-'} "
              f"max={max(used) if used else '-'} MiB (idle floor in the first "
              f"{args.idle_seconds}s)")
    else:
        print(f"nvidia-smi: unavailable ({sampler.error})")
    if io_summary is not None:
        print(f"io: quiet={_format_ms(io_summary['quiet_ms_median'])} ms/step "
              f"({len(io_summary['events'])} timed step(s), start at step {io_summary['start_step']})")
        for name, item in io_summary["overheads"].items():
            if item["steps"]:
                print(f"  io[{name}]: {item['steps']} step(s), extra={_format_ms(item.get('extra_ms'))} ms, "
                      f"amortized={_format_ms(item.get('amortized_ms'))} ms/step")
        if io_summary["out_files"]:
            print(f"  out/: {io_summary['out_files']['count']} file(s), "
                  f"{io_summary['out_files']['bytes'] / 2 ** 20:.1f} MiB in {io_summary['out_dir']}")
    return 0


# ---- 子命令 analyze：单块的装配、三段计时、编译分析、显存、分项、trace ----


def _read_varint(buf, pos):
    """protobuf 线格式的 varint：从 pos 读一个数，返回 (值，新位置)。"""
    result = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _iter_fields(buf):
    """按 protobuf 线格式遍历一条消息，交出 (字段号，wire 类型，值)。"""
    pos = 0
    end = len(buf)
    while pos < end:
        key, pos = _read_varint(buf, pos)
        field, wire = key >> 3, key & 0x7
        if wire == 0:                        # varint
            value, pos = _read_varint(buf, pos)
        elif wire == 1:                      # fixed64
            value = bytes(buf[pos:pos + 8])
            pos += 8
        elif wire == 2:                      # length-delimited
            length, pos = _read_varint(buf, pos)
            value = bytes(buf[pos:pos + length])
            pos += length
        elif wire == 5:                      # fixed32
            value = bytes(buf[pos:pos + 4])
            pos += 4
        else:
            raise ValueError(f"unsupported wire type {wire} (field {field})")
        yield field, wire, value


def _varints_from(buf):
    """一段字节里连着的 varint 序列（repeated int64 的 packed 编码的值）。"""
    out = []
    pos = 0
    while pos < len(buf):
        item, pos = _read_varint(buf, pos)
        out.append(item)
    return out


def decode_pprof(data: bytes) -> dict:
    """尽力解码 ``jax.profiler.device_memory_profile()`` 的 pprof（protobuf 线格式）。

    只认需要的字段号：Profile 的 sample_type=1、sample=2、location=4、function=5、
    string_table=6；ValueType 的 type=1、unit=2；Function 的 id=1、name=2（字符串表的
    下标）；Sample 的 location_id=1、value=2；Location 的 id=1、line=4；Line 的
    function_id=1。每个样本的 values 对齐 sample_type 列：取名字是 bytes 的那一列当字节数
    （本机的 profile 有两列：allocations/count 和 space/bytes，字节数不是第一列；
    没有字节列时退回第一列）。把字节数和它的函数名（字符串表里的那一项）配起来，
    按字节从大到小排。``device_memory_profile`` 交回来的是 gzip 压过的（开头 1f 8b），
    先解压再解。解不出来不算错：返回 decoded=False、error 里带原因。"""
    try:
        if data[:2] == b"\x1f\x8b":
            import gzip
            data = gzip.decompress(data)
        strings, types, functions, locations, samples = [], [], {}, {}, []
        for field, wire, value in _iter_fields(data):
            if field == 6 and wire == 2:                     # string_table（顺序即下标）
                strings.append(value.decode("utf-8", errors="replace"))
            elif field == 1 and wire == 2:                   # sample_type：metric 的名字对
                kind = unit = None
                for sub, sw, sv in _iter_fields(value):
                    if sub == 1 and sw == 0:
                        kind = sv
                    elif sub == 2 and sw == 0:
                        unit = sv
                types.append((kind, unit))
            elif field == 5 and wire == 2:                   # Function
                fid = fname = None
                for sub, sw, sv in _iter_fields(value):
                    if sub == 1 and sw == 0:
                        fid = sv
                    elif sub == 2 and sw == 0:
                        fname = sv
                if fid is not None:
                    functions[fid] = fname
            elif field == 4 and wire == 2:                   # Location
                lid = lines = None
                lines = []
                for sub, sw, sv in _iter_fields(value):
                    if sub == 1 and sw == 0:
                        lid = sv
                    elif sub == 4 and sw == 2:               # Line
                        for sub2, sw2, sv2 in _iter_fields(sv):
                            if sub2 == 1 and sw2 == 0:
                                lines.append(sv2)            # function_id
                if lid is not None:
                    locations[lid] = lines
            elif field == 2 and wire == 2:                   # Sample：
                # location_id(1) 和 value(2) 都是 repeated int64，packed 和逐条都认
                loc_ids, values = [], []
                for sub, sw, sv in _iter_fields(value):
                    if sub == 1 and sw == 0:
                        loc_ids.append(sv)
                    elif sub == 1 and sw == 2:
                        loc_ids += _varints_from(sv)
                    elif sub == 2 and sw == 0:
                        values.append(sv)
                    elif sub == 2 and sw == 2:
                        values += _varints_from(sv)
                samples.append((loc_ids, values))
        # sample 的 values 按 sample_type 对齐：找名字是 bytes 的那一列（本机的 profile
        # 第一列是 allocations/count、第二列才是 space/bytes）；没有类型信息就用第一列
        bytes_column = 0
        for index, (kind, unit) in enumerate(types):
            if kind is not None and unit is not None and kind < len(strings) and unit < len(strings):
                if "byte" in strings[kind].lower() or "byte" in strings[unit].lower():
                    bytes_column = index
                    break
        rows = []
        for loc_ids, values in samples:
            if not values or not loc_ids:
                continue
            size = values[bytes_column] if bytes_column < len(values) else max(values)
            lines = locations.get(loc_ids[0], [])
            name = "?"
            if lines:
                index = functions.get(lines[0])
                if index is not None and index < len(strings):
                    name = strings[index]
            rows.append({"bytes": int(size), "function": name})
        rows.sort(key=lambda row: row["bytes"], reverse=True)
        return {"decoded": True, "error": None, "samples": rows,
                "total_bytes": sum(row["bytes"] for row in rows)}
    except Exception as exc:                     # 尽最大努力：解不出记原因，不算错
        return {"decoded": False, "error": f"{type(exc).__name__}: {exc}",
                "samples": [], "total_bytes": None}





def collect_buffer_assignments(dump_dir):
    """从 XLA 导出的目录里找名字含 ``buffer-assignment`` 的文件；每个抠出所有
    ``size <数字>`` 的数字，报总和、最大值和最大的 10 行原文。抠不出记空列表。"""
    files = []
    for path in sorted(Path(dump_dir).rglob("*")):
        if not (path.is_file() and "buffer-assignment" in path.name):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        entries = []
        for match in re.finditer(r"size[:\s]+(\d+)", text):
            line_start = text.rfind("\n", 0, match.start()) + 1
            line_end = text.find("\n", match.end())
            if line_end < 0:
                line_end = len(text)
            entries.append((int(match.group(1)), text[line_start:line_end]))
        sizes = [size for size, _ in entries]
        files.append({"path": str(path), "file_size": path.stat().st_size,
                      "sizes": sizes,
                      "sizes_total": sum(sizes),
                      "sizes_max": max(sizes) if sizes else None,
                      "top_lines": [line for _, line in sorted(entries, reverse=True)[:10]]})
    return {"dir": str(dump_dir), "files": files}


def analyze(args) -> int:
    """子命令 ``analyze``：在一个全新的进程里照 ``runner._start_multi`` 的前半段自己装配
    （不走 ``runner.start``，所以“只编译”量的就是这个进程的第一次编译），量三段计时、
    热步中位数、编译分析、五个时刻的显存、活着的缓冲的快照、内层 jit 的分项、trace；
    ``--xla-dump`` 时从导出的 ``buffer-assignment`` 里抠缓冲的大小。"""
    program_start = time.perf_counter()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    cache = setup_compile_cache(args)
    # XLA 的环境变量必须在 import JAX 以前设好：没设就把自己重新启动一次
    # （同一个解释器、同一套参数，环境里加上 XLA_FLAGS）
    if args.xla_dump and "--xla_dump_to" not in os.environ.get("XLA_FLAGS", ""):
        env = dict(os.environ)
        env["XLA_FLAGS"] = (f"--xla_dump_to={args.xla_dump} --xla_dump_hlo_as_text "
                            + env.get("XLA_FLAGS", ""))
        print(f"xla-dump: restarting with XLA_FLAGS={env['XLA_FLAGS']}")
        os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()),
                                   *sys.argv[1:]], env)
    import_start = time.perf_counter()
    import jax
    import jax.numpy as jnp
    from opencfd_jax.src import library, multiblock
    from opencfd_jax.src.config import state_fp32
    import perf_cases                     # noqa: F401 （box 预设用）
    import_seconds = time.perf_counter() - import_start

    config = build_config(args)
    out_label = Path(args.out) / args.label
    out_label.mkdir(parents=True, exist_ok=True)
    device_kind = jax.devices()[0].device_kind

    case = library.load(config)
    zones = case.setup.topology.zones
    if len(zones) != 1:                   # 多块给了就报错
        raise SystemExit(f"analyze only supports a single-block case: this mesh has "
                         f"{len(zones)} zones ({[zone.name for zone in zones]})")
    dt = config["time"]["dt"]
    cons_dtype = None

    def _timed_inner(fn, warm=2, reps=5):
        """单独计时一个内层的 jit：去前 2 次、取 5 次，返回毫秒样本和中位数。
        每次调用以后 block_until_ready：强制输出落地，开销和排序都会变。"""
        for _ in range(warm):
            jax.block_until_ready(fn())
        samples = []
        for _ in range(reps):
            start = time.perf_counter()
            out = fn()
            jax.block_until_ready(out)
            samples.append((time.perf_counter() - start) * 1e3)
        return samples, statistics.median(samples)

    with library._precision_for(case.args):
        memory = {}

        def snap(name):
            """读一次整卡的显存统计（整个字典，键名原样存进 JSON）。CPU 后端没有这份
            统计（返回 None）：存一个带附注的空字典，后面的时刻和 HLO 的导出照样走。"""
            stats = jax.devices()[0].memory_stats()
            if stats is None:
                memory[name] = {"note": "backend reports no memory stats"}
            else:
                memory[name] = dict(stats)

        snap("before_assembly")

        # 装配照 _start_multi 的前半段（runner.py 的 396-416 行）：build_blocks 到 block_until_ready(cons)
        t0 = time.perf_counter()
        built = multiblock.build_blocks(case.setup.topology, case.args, None)
        vis_order = multiblock.CD_ORDER[case.args.vis_order] if case.args.viscous else None
        [block] = built.blocks
        cons = {block.name: jnp.array(block.cons0)}
        compensated = state_fp32()      # 补偿档：状态存 FP32，整步多带一份补偿项（和正式推进一样）
        if compensated:
            cons = {name: q.astype(jnp.float32) for name, q in cons.items()}
        comp = jnp.zeros_like(cons[block.name]) if compensated else None
        jax.block_until_ready(cons)
        t_build = time.perf_counter() - t0
        cons_dtype = str(next(iter(cons.values())).dtype)
        snap("after_build_blocks")

        t0 = time.perf_counter()
        kernels = multiblock.compile_blocks(built, case.setup.flux_scale, vis_order,
                                            case.args.scheme)
        t_kernels = time.perf_counter() - t0

        stepper = multiblock.whole_step(kernels)

        t0 = time.perf_counter()
        lowered = (stepper.lower(cons[block.name], comp, dt) if compensated
                   else stepper.lower(cons[block.name], dt))
        t_lower = time.perf_counter() - t0

        t0 = time.perf_counter()
        compiled = lowered.compile()
        t_compile = time.perf_counter() - t0
        snap("after_compile")

        # 编译分析先做（第一次执行以前）：as_text 和 memory_analysis 不占显卡，
        # 但留着 compiled 会在热步期间把闭包里的常量多留一份
        analysis = compiled.memory_analysis()
        analysis_fields = {}
        for name in dir(analysis):
            if name.startswith("_"):
                continue
            try:
                value = getattr(analysis, name)
            except Exception:
                continue
            if callable(value):
                continue
            analysis_fields[name] = (value if isinstance(value, (int, float, str, bool))
                                     else str(value))
        hlo_path = out_label / "hlo.txt"
        hlo_path.write_text(compiled.as_text(), encoding="utf-8")

        t0 = time.perf_counter()
        state = (compiled(cons[block.name], comp, dt) if compensated
                 else compiled(cons[block.name], dt))
        jax.block_until_ready(state)
        t_first_exec = time.perf_counter() - t0
        snap("after_first_exec")
        if compensated:
            state, comp = state
        # 第一次执行走的是 compiled(...)、热步走的是 stepper(...)，两条调用路径各把闭包里的
        # 常量传一遍；先放掉这两份引用再热步，同一时刻只有一份常量，峰值和 run 一样
        del lowered, compiled
        gc.collect()

        # 热步：整步的 jit 会把输入的缓冲捐出去，每一步都要接住返回值
        hot_ms = []
        previous = time.perf_counter()
        for _ in range(args.hot_steps):
            state = stepper(state, comp, dt) if compensated else stepper(state, dt)
            jax.block_until_ready(state)
            if compensated:
                state, comp = state
            now = time.perf_counter()
            hot_ms.append((now - previous) * 1e3)
            previous = now
        hot_median = (statistics.median(hot_ms[5:]) if len(hot_ms) > 5
                      else statistics.median(hot_ms) if hot_ms else None)
        snap("after_hot_steps")

        # 活着的缓冲的快照：cons、state、kernels、stepper 都还活着的时候
        # （它看得到还活着的，看不到一步里已经放掉的临时量）
        pprof_path = out_label / "device_memory.pprof"
        pprof_path.write_bytes(jax.profiler.device_memory_profile())
        snapshot = decode_pprof(pprof_path.read_bytes())
        ref = memory["after_hot_steps"].get("bytes_in_use")
        total = snapshot["total_bytes"]
        if snapshot["decoded"] and total is not None and ref:
            ratio = total / ref
            if not 0.1 <= ratio <= 10:     # 差一个数量级就是解错了
                snapshot["decoded"] = False
                snapshot["error"] = (f"decoded total {total} is off from bytes_in_use "
                                     f"{ref} by an order of magnitude")
                ratio = None
        else:
            ratio = None
        snapshot["bytes_in_use"] = ref
        snapshot["ratio"] = ratio

        # 分项计时（只用来找嫌疑）：单块的内层 jit 各自单独计时。
        # 输入链照 solve_step 的头三段：准备、交换、无粘右端项、黏性通量、交换、散度、加法、q1
        q = jnp.asarray(block.cons0, dtype=jnp.float32) if compensated else jnp.array(block.cons0)
        carry = jnp.zeros_like(q) if compensated else None
        prepare_fn = kernels.prepare[0] if kernels.prepare else None
        rhs_fn = kernels.rhs[0]
        flux_fn = kernels.flux[0] if kernels.flux else None
        div_fn = kernels.divergence[0]
        ready = prepare_fn(q) if prepare_fn is not None else q
        state_in = kernels.swap(ready)[0]
        du = rhs_fn(state_in)
        if flux_fn is not None:
            moved = kernels.swap(flux_fn(state_in))[0]
            part = div_fn(moved)
            total_du = du + part
        else:
            part = None
            total_du = du

        stage_ms = {}
        if prepare_fn is not None:
            samples, median = _timed_inner(lambda: prepare_fn(q))
            stage_ms["prepare"] = {"samples_ms": samples, "median_ms": median}
        else:
            stage_ms["prepare"] = None                  # 没有 prepare（记 None）
        samples, median = _timed_inner(lambda: rhs_fn(state_in))
        stage_ms["rhs"] = {"samples_ms": samples, "median_ms": median}
        if flux_fn is not None:
            samples, median = _timed_inner(lambda: kernels.swap(ready))
            stage_ms["swap"] = {"samples_ms": samples, "median_ms": median}
            samples, median = _timed_inner(lambda: flux_fn(state_in))
            stage_ms["flux"] = {"samples_ms": samples, "median_ms": median}
            samples, median = _timed_inner(lambda: div_fn(moved))
            stage_ms["divergence"] = {"samples_ms": samples, "median_ms": median}
            samples, median = _timed_inner(lambda: du + part)
            stage_ms["add_du_part"] = {"samples_ms": samples, "median_ms": median}
        else:                                            # 黏性关着时这几项没有
            stage_ms["swap"] = stage_ms["flux"] = None
            stage_ms["divergence"] = stage_ms["add_du_part"] = None
        samples, median = (_timed_inner(lambda: kernels.q1d(q, carry, dt, total_du)) if compensated
                           else _timed_inner(lambda: kernels.q1(q, dt, total_du)))
        stage_ms["q1"] = {"samples_ms": samples, "median_ms": median}

        trace_info = None
        if args.trace:
            log_dir = out_label / "trace"
            with jax.profiler.trace(str(log_dir), create_perfetto_trace=True):
                for _ in range(3):        # 只存文件，这一批不解析
                    if compensated:        # 补偿档整步交回 (状态, 补偿项) 一对，两个都要接着
                        state, comp = stepper(state, comp, dt)
                    else:
                        state = stepper(state, dt)
                # 同步放在 trace 上下文里：三步都跑完才退出，trace 里是完整的三步
                jax.block_until_ready((state, comp) if compensated else state)
            trace_info = {"dir": str(log_dir),
                          "files": [{"path": str(path), "size": path.stat().st_size}
                                    for path in sorted(log_dir.rglob("*")) if path.is_file()]}

        dump_info = None
        if args.xla_dump:
            dump_info = collect_buffer_assignments(args.xla_dump)

    timings = {"import_seconds": import_seconds, "dt": dt,
               "t_build_seconds": t_build, "t_kernels_seconds": t_kernels,
               "t_lower_seconds": t_lower, "t_compile_seconds": t_compile,
               "t_first_exec_seconds": t_first_exec,
               "hot_ms": hot_ms, "hot_ms_median": hot_median,
               "hot_steps": args.hot_steps,
               "per_stage_ms": {"note": "单独计时强制输出落地，开销和排序都会变，加起来比整步多；"
                                       "单块的不相加、不分摊百分比",
                                **{k: v for k, v in stage_ms.items()}},
               "trace": trace_info, "xla_dump": dump_info}
    order = ["before_assembly", "after_build_blocks", "after_compile", "after_first_exec",
             "after_hot_steps"]
    deltas = {}
    for before, after in zip(order, order[1:]):
        deltas[f"{before}->{after}"] = {
            key: (memory[after].get(key) - memory[before].get(key))
            if memory[after].get(key) is not None and memory[before].get(key) is not None
            else None
            for key in ("bytes_in_use", "peak_bytes_in_use")}

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    result = {
        "label": args.label, "case": args.case, "precision": args.precision,
        "boundary": False,
        "environment": {"device_kind": device_kind, "jax_version": jax.__version__,
                        "platform": platform.platform(),
                        "python": platform.python_version()},
        "config": config,
        "mesh": {"blocks": len(built.blocks),
                 "points": sum(item.grid.nk * item.grid.nj * item.grid.ni
                               for item in built.blocks),
                 "cons_dtype": cons_dtype},
        "timings": timings,
        "hlo": {"path": str(hlo_path), "size": hlo_path.stat().st_size},
        "memory_analysis": analysis_fields,
        "memory_stats": memory, "memory_deltas": deltas,
        "device_memory_profile": {"path": str(pprof_path),
                                   "size": pprof_path.stat().st_size, **snapshot},
        "compile_cache": cache_dir_stats(cache),
    }
    json_path = out_label / f"{args.label}-analyze-{args.precision}-{stamp}.json"
    json_path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")

    print(f"\nwritten: {json_path}")
    print(f"label={args.label} case={args.case} precision={args.precision} "
          f"device={device_kind} cons_dtype={cons_dtype}")
    print(f"import={import_seconds:.2f}s build={t_build:.2f}s kernels={t_kernels:.2f}s "
          f"lower={t_lower:.3f}s compile={t_compile:.2f}s first-exec={t_first_exec:.3f}s")
    print(f"hot steps ({args.hot_steps}, median of the last {max(len(hot_ms) - 5, 0)}): "
          f"{_format_ms(hot_median)} ms/step")
    print(f"memory_analysis: "
          f"argument={_format_bytes(analysis_fields.get('argument_size_in_bytes'))} "
          f"output={_format_bytes(analysis_fields.get('output_size_in_bytes'))} "
          f"alias={_format_bytes(analysis_fields.get('alias_size_in_bytes'))} "
          f"temp={_format_bytes(analysis_fields.get('temp_size_in_bytes'))}")
    for name in order:
        stats = memory[name]
        print(f"memory[{name}]: bytes_in_use={_format_bytes(stats.get('bytes_in_use'))}, "
              f"peak_bytes_in_use={_format_bytes(stats.get('peak_bytes_in_use'))} "
              "(截至这个时点)")
    print(f"device_memory_profile: decoded={snapshot['decoded']} "
          f"total={_format_bytes(snapshot['total_bytes'])} bytes_in_use={_format_bytes(ref)} "
          f"ratio={snapshot['ratio'] if snapshot['ratio'] is None else round(snapshot['ratio'], 3)}")
    for row in snapshot["samples"][:10]:
        print(f"  pprof {row['bytes'] / 2 ** 20:9.2f} MiB  {row['function'][:90]}")
    if trace_info is not None:
        print(f"trace: {len(trace_info['files'])} file(s) in {trace_info['dir']}")
    if dump_info is not None:
        # 文件可能上百个：摘要只报文件数和总和最大的那一个，全部清单在 JSON 里
        biggest = max(dump_info["files"],
                      key=lambda item: item["sizes_total"], default=None)
        print(f"buffer-assignment: {len(dump_info['files'])} file(s) in {dump_info['dir']}")
        if biggest is not None:
            print(f"  biggest: {biggest['path']} ({len(biggest['sizes'])} sizes, "
                  f"total={biggest['sizes_total']} max={biggest['sizes_max']})")
    return 0


# ---- 子命令 child 和 diff：差分法（和原码那一边同一种口径）----


def child(args) -> int:
    """子命令 ``child``：差分法的每一步数一个全新的进程，父进程 ``diff`` 调它；不单独用。

    照 ``library.run`` 的三行走到底（``src/library.py`` 的 93-98 行）：start、循环（末步的
    存盘在里面）、最后把场换算回主机各记一段墙钟；循环里逐步同步、每步记毫秒——末步那
    一步含存盘，单列。三段、逐步毫秒和显存写进 ``<out>/<label>/n<N>_r<k>.json``。"""
    program_start = time.perf_counter()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    cache = setup_compile_cache(args)
    import jax
    from opencfd_jax.src import library, runner

    config = build_config(args)
    # 差分法的口径：只有末步存盘，窗口里没有诊断行；I/O 各项不开（把算例目录里
    # 带进来的 statistics/collection 也去掉，不然每步多出采样和取片）
    config["time"]["end_time"] = args.steps * config["time"]["dt"]
    config["output"] = {"dir": str(Path(args.out) / args.label / "out"),
                        "kstep_show": 10 ** 6, "kstep_save": 10 ** 6}
    config.pop("statistics", None)
    config.pop("collection", None)
    case = library.load(config)
    device_kind = jax.devices()[0].device_kind
    # D 的冷热对照用的库边界函数：整块乘一个系数，写权限由 attach_boundaries 管
    boundary = None
    if args.boundary_factor is not None:
        factor = args.boundary_factor
        boundary = lambda q, info: q * factor      # noqa: E731

    with library._precision_for(case.args):
        start_start = time.perf_counter()
        started = runner.start(case, boundary=boundary)
        jax.block_until_ready(started.cons)
        start_seconds = time.perf_counter() - start_start

        loop_start = time.perf_counter()
        step_ms = []
        previous = time.perf_counter()
        cons = started.cons
        for _, _, cons in runner.advance(started):
            jax.block_until_ready(cons)
            now = time.perf_counter()
            step_ms.append((now - previous) * 1e3)
            previous = now
        loop_seconds = time.perf_counter() - loop_start

        final_start = time.perf_counter()
        field = library._field(started, cons)
        final_field_seconds = time.perf_counter() - final_start
        memory = dict(jax.devices()[0].memory_stats())
        dtype = str(next(iter(field.values())).dtype)

    result = {
        "label": args.label, "case": args.case, "precision": args.precision,
        "steps": args.steps, "dt": config["time"]["dt"],
        "environment": {"device_kind": device_kind, "jax_version": jax.__version__,
                        "platform": platform.platform(),
                        "python": platform.python_version()},
        "timings": {"start_seconds": start_seconds, "loop_seconds": loop_seconds,
                    "final_field_seconds": final_field_seconds,
                    "step_ms": step_ms,
                    "last_step_ms": step_ms[-1] if step_ms else None,
                    "step_ms_median_no_last": (statistics.median(step_ms[:-1])
                                                if len(step_ms) > 1 else None)},
        "memory_stats": memory,
        "cons_dtype": dtype,
        "compile_cache": cache_dir_stats(cache),
        "program_seconds": time.perf_counter() - program_start,
    }
    out_label = Path(args.out) / args.label
    out_label.mkdir(parents=True, exist_ok=True)
    json_path = out_label / f"n{args.steps}_r{args.repeat}.json"
    json_path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    last = f"{step_ms[-1]:.1f}ms" if step_ms else "-"
    print(f"child done: steps={args.steps} start={start_seconds:.2f}s loop={loop_seconds:.2f}s "
          f"final-field={final_field_seconds:.3f}s last-step={last} -> {json_path}")
    return 0


def diff(args) -> int:
    """子命令 ``diff``：每个步数一个全新的进程、墙钟从 Popen 以前到 wait 以后，各重复
    ``--repeats`` 次取中位数，相减除以步数差——和原码那一边（归档的 run_ocfd.py）同一种口径。
    ``swbli`` 预设不支持：它从检查点起步，起步的 ``t`` 只有检查点知道，``end_time`` 设不准。"""
    program_start = time.perf_counter()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    cache = setup_compile_cache(args)
    out_label = Path(args.out) / args.label
    out_label.mkdir(parents=True, exist_ok=True)

    children = []
    walls = {args.n1: [], args.n2: []}
    failures = []
    for steps in (args.n1, args.n2):
        for repeat in range(1, args.repeats + 1):
            log_path = out_label / f"n{steps}_r{repeat}.log"
            json_path = out_label / f"n{steps}_r{repeat}.json"
            command = [sys.executable, str(Path(__file__).resolve()), "child",
                       "--case", args.case, "--precision", args.precision,
                       "--steps", str(steps), "--dt", str(args.dt),
                       "--ni", str(args.ni), "--nj", str(args.nj), "--nk", str(args.nk),
                       "--out", str(args.out), "--label", args.label,
                       "--repeat", str(repeat),
                       "--compile-cache", args.compile_cache,
                       "--cache-dir", str(args.cache_dir)]
            env = {key: value for key, value in os.environ.items()
                   if key not in CACHE_ENV_KEYS}        # 缓存的开关由子进程自己的参数定
            env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"   # 原样传下去，再保证这一项
            wall_start = time.perf_counter()
            with open(log_path, "w", encoding="utf-8") as log:
                proc = subprocess.Popen(command, cwd=str(REPO), stdout=log,
                                        stderr=subprocess.STDOUT, env=env)
                returncode = proc.wait()
            wall = time.perf_counter() - wall_start
            walls[steps].append(wall)
            entry = {"steps": steps, "repeat": repeat, "wall_seconds": wall,
                     "returncode": returncode, "log": str(log_path), "json": str(json_path)}
            if returncode != 0:
                failures.append(entry)
                print(f"warning: child n={steps} r={repeat} exited with {returncode}; "
                      f"see {log_path}")
            if json_path.is_file():
                child_data = json.loads(json_path.read_text(encoding="utf-8"))
                entry.update({
                    "start_seconds": child_data["timings"]["start_seconds"],
                    "loop_seconds": child_data["timings"]["loop_seconds"],
                    "loop_per_step_ms": (child_data["timings"]["loop_seconds"] / steps * 1e3),
                    "final_field_seconds": child_data["timings"]["final_field_seconds"],
                    "last_step_ms": child_data["timings"]["last_step_ms"],
                    "memory_stats": child_data["memory_stats"],
                    "cons_dtype": child_data["cons_dtype"]})
            children.append(entry)

    median = {steps: statistics.median(walls[steps]) for steps in walls}
    per_step_ms = ((median[args.n2] - median[args.n1]) / (args.n2 - args.n1) * 1e3)
    startup_s = median[args.n1] - args.n1 * per_step_ms / 1e3
    denominator = median[args.n2] - median[args.n1]
    startup_share = startup_s / denominator if denominator > 0 else None

    def _median_of(key, steps=None):
        values = [entry[key] for entry in children
                  if entry.get(key) is not None and (steps is None or entry["steps"] == steps)]
        return statistics.median(values) if values else None

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    result = {
        "label": args.label, "case": args.case, "precision": args.precision,
        "n1": args.n1, "n2": args.n2, "repeats": args.repeats, "dt": args.dt,
        "environment": {"platform": platform.platform(),
                        "python": platform.python_version()},
        "walls_seconds": {str(args.n1): walls[args.n1], str(args.n2): walls[args.n2]},
        "wall_median_seconds": {str(args.n1): median[args.n1], str(args.n2): median[args.n2]},
        "per_step_ms": per_step_ms,
        "startup_s": startup_s,
        "startup_share": startup_share,
        "failures": failures,
        "children": children,
        "compile_cache": cache_dir_stats(cache),
        "derived": {
            "loop_per_step_ms_median": _median_of("loop_per_step_ms"),
            "start_seconds_median": _median_of("start_seconds"),
            "final_field_seconds_median": _median_of("final_field_seconds"),
            "last_step_ms_median": _median_of("last_step_ms"),
            "loop_per_step_ms_by_steps": {
                str(steps): _median_of("loop_per_step_ms", steps) for steps in walls},
            "start_seconds_by_steps": {
                str(steps): _median_of("start_seconds", steps) for steps in walls},
        },
        "program_seconds": time.perf_counter() - program_start,
    }
    json_path = out_label / f"{args.label}-diff-{args.precision}-{stamp}.json"
    json_path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")

    print(f"\nwritten: {json_path}")
    print(f"label={args.label} case={args.case} precision={args.precision} "
          f"n1={args.n1} n2={args.n2} repeats={args.repeats}")
    for steps in (args.n1, args.n2):
        values = walls[steps]
        spread = max(values) - min(values) if len(values) > 1 else 0.0
        print(f"n={steps}: median wall={median[steps]:.2f}s "
              f"(spread {spread:.2f}s over {len(values)} runs)")
    print(f"diff: per-step={per_step_ms:.2f} ms (median difference / step difference)")
    print(f"startup: {startup_s:.2f}s share={startup_share:.3f}"
          + ("" if startup_share < 0.1 else "  WARNING: the two step counts are too close; "
             "increase n2 so that startup stays below 10% of the difference"))
    print(f"children: loop={_median_of('loop_per_step_ms') and round(_median_of('loop_per_step_ms'), 2)} ms/step "
          f"start={_median_of('start_seconds') and round(_median_of('start_seconds'), 2)}s "
          f"final-field={_median_of('final_field_seconds') and round(_median_of('final_field_seconds'), 3)}s "
          f"last-step={_median_of('last_step_ms') and round(_median_of('last_step_ms'), 1)}ms")
    if failures:
        print(f"failures: {len(failures)} child process(es) exited non-zero (see the log files)")
    return 0


# ---- 子命令 compile-trial：持久化编译缓存的冷热对照（V1.0 计划 Step 8 二阶段 D）----


# 每种情形：(名字, 传给 child 的额外参数, 冷跑以前要不要清空缓存目录,
#            要不要先在“上一个情形留下的缓存”里跑一趟——验不会错误命中)
TRIAL_SCENARIOS = (
    ("同网格再跑", {}, True, False),
    ("同形不同度量", {"case": "Grid/testcgnstest_ystr.cgns"}, True, True),
    ("改精度", {"precision": "fp32"}, True, True),
    ("改回调", {"boundary_factor": 1.0}, True, True),
    # 缓存里留着上一个回调的条目，这一次换了回调：不能错误命中
    ("换了回调（缓存里是上一个回调的条目）", {"boundary_factor": 1.001}, False, False),
)


def _trial_child(args, label, extra, cache_mode):
    """跑一趟 ``child``，返回 (start_seconds, 末步检查点的路径, 日志路径)。"""
    command = [sys.executable, str(Path(__file__).resolve()), "child",
               "--case", extra.get("case", args.case),
               "--precision", extra.get("precision", args.precision),
               "--steps", str(args.steps), "--dt", str(args.dt),
               "--ni", str(args.ni), "--nj", str(args.nj), "--nk", str(args.nk),
               "--out", str(args.out), "--label", label, "--repeat", "1",
               "--compile-cache", cache_mode, "--cache-dir", str(args.cache_dir)]
    if "boundary_factor" in extra:
        command += ["--boundary-factor", str(extra["boundary_factor"])]
    out_label = Path(args.out) / label
    out_label.mkdir(parents=True, exist_ok=True)
    log_path = out_label / "child.log"
    env = {key: value for key, value in os.environ.items() if key not in CACHE_ENV_KEYS}
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    with open(log_path, "w", encoding="utf-8") as log:
        code = subprocess.run(command, cwd=str(REPO), stdout=log,
                              stderr=subprocess.STDOUT, env=env).returncode
    json_path = out_label / f"n{args.steps}_r1.json"
    if code != 0 or not json_path.is_file():
        return None, None, log_path
    data = json.loads(json_path.read_text(encoding="utf-8"))
    checkpoints = sorted((out_label / "out").glob("*.npz"))
    return data["timings"]["start_seconds"], (checkpoints[-1] if checkpoints else None), log_path


def _same_checkpoint(left, right) -> bool:
    """两个检查点文件逐位相同（每个数组的字节都比）。"""
    import numpy as np
    with np.load(left) as a, np.load(right) as b:
        return a.files == b.files and all(a[key].tobytes() == b[key].tobytes()
                                          for key in a.files)


def compile_trial(args) -> int:
    """子命令 ``compile-trial``：持久化编译缓存的冷热对照（V1.0 计划 Step 8 二阶段 D）。

    每种情形在独立的进程里跑三趟：关缓存的参照、缓存目录清空以后的冷跑、同一目录再跑一遍的
    热跑。冷热两趟的末步检查点都要和参照逐位相同——这是这一项的硬门槛，有一条不过就停下。
    后面几种情形在清空缓存以前先在“上一个情形留下的缓存”里跑一趟（带着别的网格、别的精度或
    别的回调的条目），同样要和参照逐位相同；最后一种情形不清空缓存目录：里面留着上一个回调
    编出来的条目，这一次换了回调，确认不会错误命中。``--steps`` 缺省 60，每一趟都是 ``child``
    （走到底、末步存盘）。
    """
    program_start = time.perf_counter()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    out_label = Path(args.out) / args.label
    out_label.mkdir(parents=True, exist_ok=True)

    rows, failed = [], 0
    for index, (name, extra, wipe, foreign) in enumerate(TRIAL_SCENARIOS):
        tag = f"trial{index}"
        reference, ref_ckpt, ref_log = _trial_child(args, f"{tag}-off", extra, "off")
        starts, same, logs = {"off": reference}, {}, [str(ref_log)]

        def record(key, label):
            seconds, ckpt, log = _trial_child(args, label, extra, "on")
            starts[key] = seconds
            same[key] = (None if ckpt is None or ref_ckpt is None
                         else _same_checkpoint(ckpt, ref_ckpt))
            logs.append(str(log))

        if foreign:                                   # 上一个情形留下的缓存：不能错误命中
            record("foreign", f"{tag}-foreign")
        if wipe:
            shutil.rmtree(args.cache_dir, ignore_errors=True)
            record("cold", f"{tag}-cold")
        record("warm", f"{tag}-warm")
        ok = reference is not None and all(value is True for value in same.values())
        failed += 0 if ok else 1
        rows.append({"scenario": name, "extra": extra, "wipe_cache": wipe,
                     "foreign_cache": foreign, "start_seconds": starts,
                     "bitwise_same_as_off": same, "logs": logs})
        warm = starts.get("warm")
        saved = (f"{reference - warm:.2f}s" if reference is not None and warm is not None
                 else "-")
        print(f"{name:<28} off={_format_seconds(reference)} "
              f"foreign={_format_seconds(starts.get('foreign'))} "
              f"cold={_format_seconds(starts.get('cold'))} "
              f"warm={_format_seconds(warm)} 省={saved} 逐位={same}")

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    cached = ([path for path in Path(args.cache_dir).rglob("*") if path.is_file()]
              if Path(args.cache_dir).is_dir() else [])
    result = {"label": args.label, "case": args.case, "precision": args.precision,
              "steps": args.steps, "cache_dir": str(args.cache_dir),
              "cache_dir_files": len(cached),
              "cache_dir_bytes": sum(path.stat().st_size for path in cached),
              "scenarios": rows, "failed": failed,
              "environment": {"platform": platform.platform(),
                              "python": platform.python_version()},
              "program_seconds": time.perf_counter() - program_start}
    json_path = out_label / f"{args.label}-compile-trial-{stamp}.json"
    json_path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    print(f"\nwritten: {json_path}")
    print("ALL WITHIN LINE" if not failed else f"{failed} scenario(s) FAILED")
    return 1 if failed else 0


def _add_case_arguments(parser):
    """run、analyze、child 共用的算例与输出参数（缺省一致）。"""
    parser.add_argument("--case", default="small",
                        help="预设 small/box/x2/t3/swbli/large、含 input.json 的算例目录、"
                             "或一个 CGNS 文件（缺省 small）")
    parser.add_argument("--ni", type=int, default=100, help="box 的流向点数（缺省 100）")
    parser.add_argument("--nj", type=int, default=40, help="box 的壁面法向点数（缺省 40）")
    parser.add_argument("--nk", type=int, default=40, help="box 的展向点数（缺省 40）")
    parser.add_argument("--dt", type=float, default=1e-4,
                        help="时间步长；end_time = steps×dt（缺省 1e-4；swbli 固定 5e-5，"
                             "这个参数不起作用）")
    parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp64",
                        help="写进配置顶层 precision 的全局精度（缺省 fp64）")
    parser.add_argument("--steps", type=int, default=60,
                        help="run：一共走的步数，要比 warmup+两个窗口至少多 1；"
                             "--path run 就是总步数（末步存盘）；"
                             "analyze/child：只进配置的 end_time（缺省 60）")
    parser.add_argument("--kstep-show", type=int, default=1000000,
                        help="配置的 kstep_show；比步数大窗口里就没有诊断行（缺省一百万；"
                             "开了它就等 I/O 项，--sync-every 必须 1）")
    parser.add_argument("--kstep-save", type=int, default=1000000,
                        help="配置的 kstep_save；比步数大窗口里就不存盘（缺省一百万）")
    parser.add_argument("--rebuild-case", action="store_true", default=False,
                        help="box/large 的算例目录里有同样尺寸的也不复用，强制重建")
    parser.add_argument("--boundary", action="store_true", default=False,
                        help="挂 Step 0 的顶部激波回调（只有 swbli 支持；analyze/child 不支持）")
    parser.add_argument("--rolling-plt", action="store_true", default=False,
                        help="I/O 项：output.rolling_plt = true（每次存盘顺手写一张 plt，"
                             "和存盘同步）")
    parser.add_argument("--slices-every", type=int, default=None,
                        help="I/O 项：配置组 collection，每 N 步取一片：第 0 块的一个 i–j 面，"
                             "k 取展向的中间层（缺省关）")
    parser.add_argument("--stats-every", type=int, default=None,
                        help="I/O 项：配置组 statistics，每 N 步采一个样本（缺省关）")
    parser.add_argument("--path", choices=("advance", "steps", "run"), default="advance",
                        help="advance：现在的窗口走法；steps：用 library.steps（每步交主机"
                             "数组）；run：走到底（末步存盘，三段计时，没有窗口二；缺省 advance）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="输出的根目录（缺省 <仓库上一级>/archive/"
                             "opencfd_jax_step8_perf_<日期>/）")
    parser.add_argument("--label", default="run", help="这次测量的名字（缺省 run）")
    parser.add_argument("--precision-plan",
                        choices=("fp64", "flux-fp32", "state-fp32-compensated"), default="fp64",
                        help="混合精度方案（V1.0 计划 Step 8 精度专项）：flux-fp32 只把通量链降到 FP32，"
                             "状态、RK 阶段组合、增量、时间和统计保持 --precision 给的精度；"
                             "state-fp32-compensated 连状态也存 FP32（另带一份 FP32 补偿项）")
    add_cache_arguments(parser)


def main(argv=None) -> int:
    """命令行入口：``run``（纯推进的计时显存、I/O 各项）、``analyze``（单块的装配、编译
    分析、显存、分项、trace）、``diff``（差分法的父进程）和 ``child``（它调的子进程）。"""
    parser = argparse.ArgumentParser(
        description="Step 8 量具（V1.0 计划 Step 8）：纯推进的计时显存、单块的编译分析、差分法")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="量一轮：import、load、start、第一步、两个窗口、显存、I/O 各项")
    _add_case_arguments(run_parser)
    run_parser.add_argument("--warmup", type=int, default=5,
                            help="窗口以前丢弃的步数（缺省 5）")
    run_parser.add_argument("--window-latency", type=int, default=20,
                            help="窗口一（逐步延迟）的步数（缺省 20）")
    run_parser.add_argument("--window-throughput", type=int, default=20,
                            help="窗口二（吞吐）的步数（缺省 20）")
    run_parser.add_argument("--sync-every", type=int, default=10,
                            help="窗口二每几步同步一次；开了任何 I/O 项必须 1（缺省 10）")
    run_parser.add_argument("--sample-ms", type=int, default=100,
                            help="nvidia-smi 外部采样的间隔毫秒（缺省 100）")
    run_parser.add_argument("--idle-seconds", type=float, default=3.0,
                            help="量以前先采几秒空闲底数（缺省 3）")

    analyze_parser = sub.add_parser(
        "analyze", help="单块的装配三段计时、编译分析、显存、活缓冲快照、分项、trace")
    _add_case_arguments(analyze_parser)
    analyze_parser.set_defaults(label="analyze")
    analyze_parser.add_argument("--hot-steps", type=int, default=20,
                                help="热步的步数，报去掉前 5 步的中位数（缺省 20）")
    analyze_parser.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True,
                                help="热步以后存一步的 profiler trace（只存不解析；缺省开；"
                                     "大网格上可能因 trace 的显存分配失败，那就用 --no-trace 绕）")
    analyze_parser.add_argument("--xla-dump", type=Path, default=None,
                                help="XLA 导出目录：用 os.execve 重启自己把 XLA_FLAGS 设好，"
                                     "量完从 buffer-assignment 里抠缓冲的大小")

    diff_parser = sub.add_parser(
        "diff", help="差分法：每个步数一个全新的进程，墙钟中位数相减除以步数差")
    diff_parser.add_argument("--case", default="small",
                             help="预设 small/box/x2/t3/large、含 input.json 的算例目录、"
                                  "或一个 CGNS 文件（缺省 small；swbli 不支持）")
    diff_parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    diff_parser.add_argument("--n1", type=int, default=500,
                             help="小的步数（缺省 500）")
    diff_parser.add_argument("--n2", type=int, default=1500,
                             help="大的步数，要比 n1 大得多（启动加编译要低于差值的一成）")
    diff_parser.add_argument("--repeats", type=int, default=3,
                             help="每个步数重复几次取中位数（缺省 3）")
    diff_parser.add_argument("--dt", type=float, default=1e-4)
    diff_parser.add_argument("--ni", type=int, default=100)
    diff_parser.add_argument("--nj", type=int, default=40)
    diff_parser.add_argument("--nk", type=int, default=40)
    diff_parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    diff_parser.add_argument("--label", default="diff")
    add_cache_arguments(diff_parser)

    child_parser = sub.add_parser(
        "child", help="差分法的子进程：走到底，三段计时和逐步毫秒写一份 JSON（不单独用）")
    _add_case_arguments(child_parser)
    child_parser.set_defaults(label="child")
    child_parser.add_argument("--repeat", type=int, default=1,
                              help="重复序号，只进子进程 JSON 的文件名（diff 传）")
    child_parser.add_argument("--boundary-factor", type=float, default=None,
                              help="D 的冷热对照用的库边界函数：整块乘这个系数（权限由 "
                                   "attach_boundaries 管，只改物理面的窗口）；缺省不挂回调")

    trial_parser = sub.add_parser(
        "compile-trial", help="持久化编译缓存的冷热对照：每种情形在独立的进程里跑关缓存、"
                              "冷、热三趟，冷热两趟的末步检查点要和关缓存的逐位相同")
    _add_case_arguments(trial_parser)
    trial_parser.set_defaults(label="compile-trial")

    args = parser.parse_args(argv)
    if args.command == "compile-trial":
        return compile_trial(args)
    if args.command == "analyze":
        if args.boundary:
            parser.error("analyze does not support the boundary callback: assemble the "
                         "case without --boundary")
        if args.hot_steps < 6:
            parser.error("--hot-steps must leave at least 1 step after dropping the first 5")
        return analyze(args)
    if args.command == "diff":
        if args.case == "swbli":
            parser.error("diff does not support the swbli preset: it starts from a "
                         "checkpoint, and end_time cannot be set without knowing the "
                         "starting time")
        if args.n2 <= args.n1:
            parser.error(f"--n2 ({args.n2}) must be larger than --n1 ({args.n1})")
        if args.repeats < 1:
            parser.error("--repeats must be >= 1")
        return diff(args)
    if args.command == "child":
        if args.boundary or args.case == "swbli":
            parser.error("child is driven by diff: it takes neither --boundary nor swbli")
        return child(args)

    if args.boundary and args.case != "swbli":
        parser.error(f"--boundary is only supported by the swbli preset: the callback "
                     f"was written for that mesh, not for {args.case!r}")
    # 开了任何一项 I/O（诊断、存盘、plt、采样、取片），--sync-every 必须 1：
    # 十步才同步一次分辨不出单步
    io_on = bool(args.rolling_plt or args.stats_every or args.slices_every
                 or args.kstep_show <= args.steps or args.kstep_save <= args.steps)
    if io_on and args.sync_every != 1:
        parser.error("an I/O item is on (kstep/kstep_save within the run, rolling-plt, "
                     "slices-every, stats-every): --sync-every must be 1, otherwise the "
                     "per-step cost of the triggered steps cannot be resolved")
    if args.path != "run":
        # advance 和 steps 两条路不走到末步：末步的存盘要留在窗口外
        window_total = (args.warmup + args.window_latency + args.window_throughput)
        if args.steps <= window_total:
            parser.error(f"--steps ({args.steps}) must be larger than warmup + the two "
                         f"windows ({window_total}) by at least 1: the final step always "
                         "writes a checkpoint (io.time_to_save), and it must fall outside "
                         "the windows")
    if args.warmup < 0 or args.window_latency < 1 or args.window_throughput < 1:
        parser.error("--warmup must be >= 0, and both windows must have at least 1 step")
    if args.sync_every < 1:
        parser.error("--sync-every must be >= 1")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
