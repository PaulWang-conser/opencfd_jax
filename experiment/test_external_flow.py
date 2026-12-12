"""CGNS 这条路的算例名是 ``external_flow``（补尾巴新计划 W1，jisen 2026-11-27 定）。

锁四件事：
  1. 外部网格（CGNS）配算例名 ``plate``：配置错误，一行，消息里指向 ``external_flow``；
     单块和多块都一样，多块在读坐标之前就拦住。
  2. 配 ``external_flow``：单块和多块都照常能跑。
  3. 改名以前写的检查点，算例名记的是 ``plate``、网格格式记的是 ``cgns``：续算时认作
     ``external_flow``，并提示一句。内置网格的 ``plate`` 检查点不受影响。
  4. 内置的 ``plate`` 算例保留原名，照常能跑；``external_flow`` 不给网格文件就报错。

改名前后多块的结果逐位相同，由第六步、第七步的验收守着。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import io, main, runtime_config  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402

SOURCE = REPO / "Grid" / "testcgnstest.cgns"
needs_mesh = pytest.mark.skipif(not SOURCE.exists(), reason="source mesh missing")
OLD, NEW = "plate", "external_flow"


def _config(mesh, case=NEW, viscous=False, order="CD8", flux_scale=None, out="out"):
    numerics = {"scheme": "WENO7", "viscous": viscous, "vis_order": order}
    numerics["flux_scale"] = list(flux_scale if flux_scale is not None else support.scale_of(mesh))
    return {"case": {"name": case}, "mesh": {"format": "cgns", "file": str(mesh)},
            "boundary": {"wall_temperature": 1.0,
                         "inflow_profile": str(REPO / "Grid" / "testcgnstest-inlet-const.dat")},
            "physics": {"Re": 1000.0, "Ama": 0.1, "ref_t": 288.15, "pr": 0.7},
            "numerics": numerics, "time": {"dt": 1e-4, "end_time": 1e-4},
            "output": {"dir": out, "kstep_show": 1, "kstep_save": 1}}


def _write(tmp_path, cfg, name="case.json"):
    path = tmp_path / name
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def _startup(capsys, *argv):
    """走正式入口启动一次应当在启动时失败的运行，返回 stderr 的各行。"""
    with pytest.raises(SystemExit) as excinfo:
        main.main(list(argv))
    assert excinfo.value.code == 2
    return capsys.readouterr().err.splitlines()


# ---- 1. plate 配 CGNS 网格被拒 ----

@needs_mesh
def test_plate_with_a_single_block_cgns_mesh_is_rejected(tmp_path, capsys):
    path = _write(tmp_path, _config(SOURCE, case=OLD))
    lines = _startup(capsys, "--config", str(path))
    assert len(lines) == 1, lines
    assert lines[0].startswith("config error: ")
    assert OLD in lines[0] and NEW in lines[0]


@needs_mesh
def test_plate_with_a_multiblock_cgns_mesh_is_rejected(tmp_path, capsys):
    path = _write(tmp_path, _config(support.mesh_path("x2"), case=OLD,
                                    flux_scale=(1521, 3861, 3861)))
    lines = _startup(capsys, "--config", str(path))
    assert len(lines) == 1, lines
    assert lines[0].startswith("config error: ")
    assert OLD in lines[0] and NEW in lines[0]


@needs_mesh
def test_plate_with_a_cgns_mesh_is_rejected_by_the_config_alone(tmp_path):
    """只过配置这一层就拦住，不用等到建算例。"""
    path = _write(tmp_path, _config(SOURCE, case=OLD))
    with pytest.raises(runtime_config.ConfigError) as info:
        runtime_config.resolve_args(
            {}, runtime_config.load_config(str(path)), main.build_parser().parse_args([]))
    assert OLD in str(info.value) and NEW in str(info.value)


# ---- 2. external_flow 照常能跑 ----

@needs_mesh
def test_external_flow_runs_a_single_block_cgns_mesh(tmp_path, capsys):
    path = _write(tmp_path, _config(SOURCE, out=str(tmp_path / "out")))
    main.main(["--config", str(path)])
    capsys.readouterr()
    files = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert files == [io.checkpoint_name("testcgnstest", 1)]
    meta, _, _ = io.load_checkpoint(str(tmp_path / "out" / files[0]))
    assert meta["case"] == NEW


@needs_mesh
def test_external_flow_runs_a_multiblock_cgns_mesh(tmp_path, capsys):
    path = _write(tmp_path, _config(support.mesh_path("x2"), flux_scale=(1521, 3861, 3861),
                                    out=str(tmp_path / "out")))
    main.main(["--config", str(path)])
    capsys.readouterr()
    files = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert files == [io.checkpoint_name("x2", 1)]
    meta, blocks, fields = io.load_checkpoint(str(tmp_path / "out" / files[0]))
    assert meta["case"] == NEW and len(fields) == 2


# ---- 3. 旧检查点的算例名 ----

@needs_mesh
def test_an_old_checkpoint_that_records_plate_restarts_as_external_flow(tmp_path, capsys):
    out = tmp_path / "out"
    path = _write(tmp_path, _config(SOURCE, out=str(out), order="CD8"))
    main.main(["--config", str(path)])                        # 写出第 1 步的检查点
    capsys.readouterr()
    written = out / io.checkpoint_name("testcgnstest", 1)
    meta, blocks, fields = io.load_checkpoint(str(written))
    old = tmp_path / "written-before-the-rename.npz"
    io.save_checkpoint(str(old), {"b0": fields[0]},
                       {**{key: value for key, value in meta.items()
                           if key not in ("format_version", "mesh_identity")},
                        "case": OLD})                        # 冒充改名以前写的（格式版本 1 以前）
    second = tmp_path / "second"
    cfg = _config(SOURCE, out=str(second), order="CD8")
    cfg["time"] = {"dt": 1e-4, "end_time": 2e-4, "restart": str(old)}
    main.main(["--config", str(_write(tmp_path, cfg, "second.json"))])
    lines = capsys.readouterr().out.splitlines()
    assert any(line.startswith("restart:") for line in lines)
    assert any(OLD in line and NEW in line for line in lines), lines   # 提示一句
    assert (second / io.checkpoint_name("testcgnstest", 2)).exists()


def test_a_builtin_plate_checkpoint_is_not_mistaken_for_external_flow(tmp_path):
    """内置网格的 plate 检查点记的网格格式不是 cgns，不能拿来给 external_flow 续算。"""
    meta = {"case": OLD, "mesh": {"format": "builtin", "file": "", "zone": "", "size": [16, 8, 4]}}
    problems, _ = io.check_mesh(meta, NEW, [(None, (16, 8, 4))])
    assert any("case name differs" in problem for problem in problems)


# ---- 4. 内置的 plate 保留原名 ----

def test_builtin_plate_and_external_flow_have_separate_jobs(tmp_path, capsys):
    """内置 plate 不给网格能跑；external_flow 不给网格报错。"""
    main.main(["--case", OLD, "--dt", "1e-4", "--ni", "20", "--nj", "16", "--nk", "4",
               "--end-time", "1e-4", "--kstep-save", "1", "--out-dir", str(tmp_path / "builtin")])
    capsys.readouterr()
    assert (tmp_path / "builtin" / io.checkpoint_name(OLD, 1)).exists()
    lines = _startup(capsys, "--case", NEW, "--dt", "1e-4", "--out-dir", str(tmp_path / "none"))
    assert lines == ["config error: mesh (CLI --mesh, JSON mesh.file): "
                     "external_flow requires a CGNS mesh: give mesh.file"]
