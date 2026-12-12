"""多块的其他格式与 FP32（MO5，AE5）：逐格式、逐精度和等价整块对照。

WENO7 是 MO1 到 MO4 一路用的格式；MO5 把其余格式接进多块的编译路径（``compile_blocks``
的缓存键带上格式），逐个和等价整块对照。网格用参考网格的两块切分
x2，等价整块就是参考网格本身；两路同参数同步数，末态在第六步验收的阈值内。FP32 的
舍入大，阈值单列（RTOL/ATOL 临时放宽到 1e-4/1e-6）。

2026-12-02（V1.0 计划 Step 2，jisen 定）补上这三种格式的黏性 CD8 两步和黏性续算，FP32 补一条黏性两步。
2026-12-12 删掉 OMP6 三个参数档后，RUNS 只剩 UP7 / NND2 / WENO5（WENO7 由下面几条 FP32 和缺省策略的对照覆盖）。"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import io, main  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402

SOURCE = support.SOURCE                       # 等价整块：100×40×40
X2 = support.mesh_path("x2")                  # 法向切两块的合成网格
SCALE = support.FLUX_SCALE                    # 等价整块的参考尺度
DT = 1e-4
STEPS = 2
RUNS = ["UP7", "NND2", "WENO5"]
pytestmark = pytest.mark.skipif(not X2.exists(), reason="x2 synthetic mesh missing")


def _config(out, mesh, scheme, precision="fp64", viscous=False, steps=STEPS, restart=None,
            plan="fp64"):
    """external_flow 的一份配置：常数剖面，走 ``steps`` 步；参考尺度整块和多块都给（同一组数）。

    ``precision="fp32"`` 是整条链 FP32 的老口径（策略退回 fp64）。``plan`` 是混合精度策略：
    缺省显式钉 ``fp64``——``support.compare`` 的阈值（1e-11 / 1e-13）是按 FP64 量的；给 ``None``
    就不写这个键，走程序的缺省策略（state-fp32-compensated）。"""
    time = {"dt": DT, "end_time": steps * DT}
    if restart is not None:
        time["restart"] = str(restart)
    cfg = {"case": {"name": "external_flow"},
           "mesh": {"format": "cgns", "file": str(mesh)},
           "boundary": {"aoa": 0.0, "aoss": 0.0, "wall_temperature": 1.0,
                        "inflow_profile": str(support.CONST_PROFILE)},
           "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
           "numerics": {"scheme": scheme, "viscous": viscous, "vis_order": "CD8",
                        "flux_scale": list(SCALE)},
           "time": time,
           "output": {"dir": str(out), "kstep_show": 1, "kstep_save": 1}}
    if precision == "fp32":
        cfg["precision"] = "fp32"
    elif plan is not None:
        cfg["numerics"]["precision_plan"] = plan
    return cfg


def _run(tmp_path, cfg, name, steps=STEPS):
    """按配置跑一遍命令行，返回第 ``steps`` 步的检查点 (meta, 块清单, 各块的原始变量)。

    ``main.main`` 是命令行路径，不恢复全局精度（它假设一个进程只跑一个运行）；测试
    进程里还有别的测试，跑完把精度恢复回调用者的设置，FP32 的算例不会漏给后面的测试。
    """
    before = config.precision_name()
    try:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        main.main(["--config", str(path)])
        prefix = Path(cfg["mesh"]["file"]).stem      # out_prefix 从网格文件名派生
        return io.load_checkpoint(str(Path(cfg["output"]["dir"]) / io.checkpoint_name(
            prefix, steps)))
    finally:
        (config.enable_x64 if before == "float64" else config.disable_x64)()


def _assembled(checkpoint):
    """检查点里的场换回守恒量（物性用它自己 _meta 里记的）；多块的拼回等价整块。"""
    meta, listing, fields = checkpoint
    conserved = [np.asarray(io.conservative_of(field, io.phys_from_meta(meta))) for field in fields]
    if len(conserved) == 1:
        return conserved[0]
    return io.assemble(listing, dict(zip([entry["name"] for entry in listing["blocks"]], conserved)))


def _checkpoint_path(root, mesh, step):
    return root / io.checkpoint_name(Path(mesh).stem, step)


@pytest.mark.parametrize("scheme", RUNS)
def test_multiblock_matches_the_whole_block_per_scheme(tmp_path, scheme):
    """AE5：逐格式，多块拼回的整块和等价整块的末态在阈值内。"""
    whole = _assembled(_run(tmp_path, _config(tmp_path / "whole", SOURCE, scheme), "whole"))
    multi = _assembled(_run(tmp_path, _config(tmp_path / "multi", X2, scheme), "multi"))
    support.compare(whole, multi, f"{scheme} 的末态")


def test_multiblock_matches_the_whole_block_in_fp32(tmp_path, monkeypatch):
    """AE5 的 FP32：同一套对照，舍入大，容差单列（RTOL/ATOL 临时放宽）。"""
    monkeypatch.setattr(support, "RTOL", 1e-4)
    monkeypatch.setattr(support, "ATOL", 1e-6)
    whole = _assembled(_run(tmp_path, _config(tmp_path / "whole", SOURCE, "WENO7", "fp32"), "whole"))
    multi = _assembled(_run(tmp_path, _config(tmp_path / "multi", X2, "WENO7", "fp32"), "multi"))
    support.compare(whole, multi, "FP32 的末态")


@pytest.mark.parametrize("scheme", RUNS)
def test_multiblock_matches_the_whole_block_per_scheme_with_viscosity(tmp_path, scheme):
    """三种格式开黏性 CD8 各走两步，多块拼回的整块和等价整块在阈值内。"""
    whole = _assembled(_run(tmp_path, _config(tmp_path / "whole", SOURCE, scheme, viscous=True),
                            "whole"))
    multi = _assembled(_run(tmp_path, _config(tmp_path / "multi", X2, scheme, viscous=True), "multi"))
    support.compare(whole, multi, f"{scheme} 黏性 CD8 的末态")


@pytest.mark.parametrize("scheme", RUNS)
def test_multiblock_restart_matches_the_whole_block_per_scheme(tmp_path, scheme):
    """三种格式开黏性 CD8：多块先走一步，从第 1 步的检查点再续一步。每一步的末态拼回整块，和一口气
    算的等价整块在同一步的检查点都在阈值内。"""
    whole = _run(tmp_path, _config(tmp_path / "whole", SOURCE, scheme, viscous=True), "whole")
    first = _run(tmp_path, _config(tmp_path / "multi", X2, scheme, viscous=True, steps=1), "multi", 1)
    again = _run(tmp_path, _config(tmp_path / "multi", X2, scheme, viscous=True,
                                   restart=_checkpoint_path(tmp_path / "multi", X2, 1)), "multi")
    whole_first = io.load_checkpoint(str(_checkpoint_path(tmp_path / "whole", SOURCE, 1)))
    support.compare(_assembled(whole_first), _assembled(first), f"{scheme} 黏性 CD8 第 1 步的末态")
    support.compare(_assembled(whole), _assembled(again), f"{scheme} 黏性 CD8 续到第 2 步的末态")


def test_multiblock_matches_the_whole_block_in_fp32_with_viscosity(tmp_path, monkeypatch):
    """FP32 开黏性 CD8 走两步：容差沿用无粘 FP32 的 1e-4/1e-6。"""
    monkeypatch.setattr(support, "RTOL", 1e-4)
    monkeypatch.setattr(support, "ATOL", 1e-6)
    whole = _assembled(_run(tmp_path, _config(tmp_path / "whole", SOURCE, "WENO7", "fp32", viscous=True),
                            "whole"))
    multi = _assembled(_run(tmp_path, _config(tmp_path / "multi", X2, "WENO7", "fp32", viscous=True),
                            "multi"))
    support.compare(whole, multi, "FP32 黏性 CD8 的末态")


def test_multiblock_matches_the_whole_block_on_the_default_plan(tmp_path, monkeypatch):
    """缺省精度策略（state-fp32-compensated，2026-12-11 起）下的同一套对照：两路都是混合精度，
    容差按 FP32 那一条（1e-4 / 1e-6）。上面三种格式的几条显式钉了 fp64，量的还是 FP64 的口径。"""
    monkeypatch.setattr(support, "RTOL", 1e-4)
    monkeypatch.setattr(support, "ATOL", 1e-6)
    whole = _assembled(_run(tmp_path, _config(tmp_path / "whole", SOURCE, "WENO7", viscous=True,
                                              plan=None), "whole"))
    multi = _assembled(_run(tmp_path, _config(tmp_path / "multi", X2, "WENO7", viscous=True,
                                              plan=None), "multi"))
    support.compare(whole, multi, "缺省策略黏性 CD8 的末态")
    # 两份检查点确实都是缺省策略写的（各带一份补偿数组）：不然两边同时误走 FP64 也能过
    for kind, mesh in (("whole", SOURCE), ("multi", X2)):
        path = _checkpoint_path(tmp_path / kind, mesh, STEPS)
        meta = io.load_checkpoint(str(path))[0]
        assert meta["precision_plan"] == "state-fp32-compensated"
        assert meta["state_representation"] == {"version": 1, "state": "fp32+comp-fp32"}
        assert io.load_comp(str(path)) is not None
