"""多块的其他格式与 FP32（MO5，AE5）：逐格式、逐精度和等价整块对照。

WENO7 是 MO1 到 MO4 一路用的格式；MO5 把其余格式接进多块的编译路径（``compile_blocks``
的缓存键带上格式和 ``weno_tv`` 开关），逐个和等价整块对照。网格用参考网格的两块切分
x2，等价整块就是参考网格本身；两路同参数同步数，末态在第六步验收的阈值内。FP32 的
舍入大，阈值单列（RTOL/ATOL 临时放宽到 1e-4/1e-6）。WENO7-SYMBO 在 CGNS 度量 +
flux_scale 的组合上有既有的未完成项（单块同样），多块不越过，专测一条报错一致。
"""

import json
import subprocess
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
RUNS = [("UP7", False), ("NND2", False), ("WENO5", False), ("OMP6-1", False),
        ("OMP6-2", False), ("OMP6-3", False)]
pytestmark = pytest.mark.skipif(not X2.exists(), reason="x2 synthetic mesh missing")


def _config(out, mesh, scheme, tv, precision="fp64"):
    """external_flow 的一份配置：常数剖面、无粘、走两步；多块给参考尺度，整块不给。"""
    cfg = {"case": {"name": "external_flow"},
           "mesh": {"format": "cgns", "file": str(mesh)},
           "boundary": {"aoa": 0.0, "aoss": 0.0, "wall_temperature": 1.0,
                        "inflow_profile": str(support.CONST_PROFILE)},
           "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
           "numerics": {"scheme": scheme, "viscous": False, "vis_order": "CD8"},
           "time": {"dt": DT, "end_step": STEPS},
           "output": {"dir": str(out), "kstep_show": 1, "kstep_save": 1}}
    if scheme == "WENO7-SYMBO" and tv:
        cfg["numerics"]["weno_tv"] = True
    if mesh != SOURCE:
        cfg["numerics"]["flux_scale"] = list(SCALE)
    if precision == "fp32":
        cfg["precision"] = "fp32"
    return cfg


def _run(tmp_path, cfg, name):
    """按配置跑一遍命令行，返回第 STEPS 步的检查点 (meta, 块清单, 各块的原始变量)。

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
            prefix, STEPS)))
    finally:
        (config.enable_x64 if before == "float64" else config.disable_x64)()


def _conserved(checkpoint):
    """检查点里各块的原始变量换回守恒量（物性用它自己 _meta 里记的）。"""
    meta, listing, fields = checkpoint
    return listing, [np.asarray(io.conservative_of(field, io.phys_from_meta(meta)))
                     for field in fields]


@pytest.mark.parametrize("scheme, tv", RUNS,
                         ids=["UP7", "NND2", "WENO5", "OMP6-1", "OMP6-2", "OMP6-3"])
def test_multiblock_matches_the_whole_block_per_scheme(tmp_path, scheme, tv):
    """AE5：逐格式，多块拼回的整块和等价整块的末态在阈值内。"""
    whole = _conserved(_run(tmp_path, _config(tmp_path / "whole", SOURCE, scheme, tv),
                            "whole"))
    multi = _conserved(_run(tmp_path, _config(tmp_path / "multi", X2, scheme, tv), "multi"))
    back = io.assemble(multi[0], dict(zip([entry["name"] for entry in multi[0]["blocks"]],
                                          multi[1])))
    support.compare(whole[1][0], back, f"{scheme} 的末态")


def test_weno7_symbo_is_refused_on_cgns_metrics_as_before(tmp_path):
    """weno_tv 的开关接进了多块的编译路径，但 WENO7-SYMBO 在 CGNS 度量 + flux_scale 的
    组合上有既有的未完成项（ε、tv_max_cap、band_eps 未按尺度换算）——单块和多块都在
    预热期抛同一个运行期错误（命令行对它不捕获，保留 traceback），多块不越过这个限制。"""
    for mesh, name in ((SOURCE, "whole"), (X2, "multi")):
        cfg = _config(tmp_path / name, mesh, "WENO7-SYMBO", True)
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        done = subprocess.run([sys.executable, "-m", "opencfd_jax.src.main",
                               "--config", str(path)],
                              capture_output=True, text=True)
        assert done.returncode != 0, name
        assert "does not yet apply the flux_scale conversion" in done.stderr, name


def test_multiblock_matches_the_whole_block_in_fp32(tmp_path, monkeypatch):
    """AE5 的 FP32：同一套对照，舍入大，容差单列（RTOL/ATOL 临时放宽）。"""
    monkeypatch.setattr(support, "RTOL", 1e-4)
    monkeypatch.setattr(support, "ATOL", 1e-6)
    whole = _conserved(_run(tmp_path, _config(tmp_path / "whole", SOURCE, "WENO7",
                                              False, "fp32"), "whole"))
    multi = _conserved(_run(tmp_path, _config(tmp_path / "multi", X2, "WENO7",
                                              False, "fp32"), "multi"))
    back = io.assemble(multi[0], dict(zip([entry["name"] for entry in multi[0]["blocks"]],
                                          multi[1])))
    support.compare(whole[1][0], back, "FP32 的末态")
