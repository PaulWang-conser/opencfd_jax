"""Step 4.n：通用 FARFIELD 与 CGNS BCFarfield 接入测试。"""

import argparse
import shutil
import sys
from pathlib import Path

import h5py
import jax.numpy as jnp
import numpy as np
import pytest

from opencfd_jax.src.boundary import (FARFIELD, LAP, PERIODIC, WALL,
                                      BoundaryExecution, build_execution,
                                      fill_ev_axis, fill_halos,
                                      zero_nonperiodic_ghosts)
from opencfd_jax.src.cases import build_case
from opencfd_jax.src.fields import Grid
from opencfd_jax.src import mesh_cgns, multiblock
from opencfd_jax.src.mesh_data import FaceBoundary

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))

import step6_support as support  # noqa: E402

FIXTURE = REPO / "Grid" / "fixtures" / "poiseuille_box.cgns"
FAR = jnp.array([1.0, 0.1, 0.2, 0.3, 2.5])
ARGS = dict(case="external_flow", mesh_format="cgns", mesh=None, cgns_zone=None,
            config_sources={}, ni=None, nj=None, nk=None, boundary_wall_temperature=1.0,
            boundary_aoa=0.0, boundary_aoss=0.0, inflow_profile=None,
            Re=1000.0, Ama=0.1, ref_t=288.15, pr=0.7)


def _built(tmp_path, sides):
    """把 fixture 的 ``sides`` 改成 BCFarfield，按正式的装配装出那一块；远场是沿 x 的来流。"""
    mesh = _make_farfield_fixture(tmp_path, sides)
    args = argparse.Namespace(**dict(ARGS, mesh=str(mesh)))
    [block] = multiblock.build_blocks(
        multiblock.build_topology(mesh_cgns.read_cgns_zones(mesh)), args, None).blocks
    return mesh, args, block


def _make_farfield_fixture(tmp_path, sides=("Jlo", "Jhi")):
    """复制 Step 4 fixture，把指定 j 侧改成 BCFarfield。"""
    dst = tmp_path / "poiseuille_farfield.cgns"
    shutil.copyfile(FIXTURE, dst)
    with h5py.File(dst, "r+") as f:
        bcnode = f["Base"]["Zone 1"]["ZoneBC"]
        for name in sides:
            node = bcnode[name]
            del node[" data"]
            node.create_dataset(
                " data", data=np.frombuffer(b"BCFarfield", dtype=np.int8))
    return dst


def test_fill_halos_farfield_writes_boundary_and_ghost_layers():
    grid = Grid(ni=4, nj=5, nk=6)
    q = grid.alloc()
    q = fill_halos(q, (PERIODIC, FARFIELD, PERIODIC),
                   grid.ni, grid.nj, grid.nk, farfield=FAR)
    layer = FAR.astype(q.dtype).reshape(5, 1, 1, 1)
    assert jnp.all(q[:, :, :LAP + 1, :] == layer)
    assert jnp.all(q[:, :, LAP + grid.nj - 1:, :] == layer)


def test_zero_state_ghosts_clears_farfield_ghosts():
    grid = Grid(ni=4, nj=5, nk=6)
    q = fill_halos(grid.alloc(), (PERIODIC, FARFIELD, PERIODIC),
                   grid.ni, grid.nj, grid.nk, farfield=FAR)
    q = zero_nonperiodic_ghosts(q, (PERIODIC, FARFIELD, PERIODIC))
    assert jnp.all(q[:, :, :LAP, :] == 0.0)
    assert jnp.all(q[:, :, LAP + grid.nj:, :] == 0.0)
    # 清零只覆盖鬼层，远场边界第一层内点保留。
    assert jnp.all(q[:, :, LAP:LAP + 1, :] == FAR.astype(q.dtype).reshape(5, 1, 1, 1))


def test_fill_ev_farfield_uses_zero_gradient_ghosts():
    grid = Grid(ni=4, nj=5, nk=6)
    ev = jnp.arange(4 * (grid.nk + 2 * LAP) * (grid.nj + 2 * LAP) *
                    (grid.ni + 2 * LAP), dtype=jnp.float64).reshape(
                        4, grid.nk + 2 * LAP, grid.nj + 2 * LAP,
                        grid.ni + 2 * LAP)
    out = fill_ev_axis(ev, 1, FARFIELD, grid.nj, is_ev=True)
    assert jnp.all(out[:, :, :LAP, :] == ev[:, :, LAP:LAP + 1, :])
    assert jnp.all(out[:, :, LAP + grid.nj:, :] ==
                   ev[:, :, LAP + grid.nj - 1:LAP + grid.nj, :])


def test_generic_execution_requires_valid_farfield_state():
    grid = Grid(ni=4, nj=5, nk=6)
    with pytest.raises(ValueError, match="farfield"):
        build_execution(dict(grid=grid, bcs=(PERIODIC, FARFIELD, PERIODIC),
                             dxs=(1.0, 1.0, 1.0), axes=(0, 1)))
    for raw in (jnp.array([1.0, 0.0, 0.0, 0.0]), jnp.array([0.0, 0.0, 0.0, 0.0, 1.0])):
        with pytest.raises(ValueError, match="farfield"):
            build_execution(dict(grid=grid, bcs=(PERIODIC, FARFIELD, PERIODIC),
                                 dxs=(1.0, 1.0, 1.0), axes=(0, 1),
                                 farfield=raw))


def test_cgns_bcfarfield_maps_to_generic_farfield(tmp_path):
    """fixture 的两面壁面改成 BCFarfield：六个面逐面归类，执行器是通用的那一种，带着远场状态。"""
    mesh, _, block = _built(tmp_path, ("Jlo", "Jhi"))
    assert support.face_kinds(mesh) == [
        ("i-", PERIODIC), ("i+", PERIODIC), ("j-", FARFIELD), ("j+", FARFIELD),
        ("k-", PERIODIC), ("k+", PERIODIC)]
    assert tuple(block.execution.bcs) == (PERIODIC, FARFIELD, PERIODIC)
    assert block.execution.mode == "generic"
    assert block.execution.farfield is not None
    assert tuple(block.execution.farfield.shape) == (5,)


def test_single_sided_cgns_farfield_does_not_require_opposite_face(tmp_path):
    """CGNS 只有 j+ 是 BCFarfield；j- 仍是壁面，不能被轴级 bcs 带成远场：远场只写 j+ 的边界点、
    清它的鬼层；j- 的壁面点由等温壁写（无滑移），不是来流。"""
    mesh, _, block = _built(tmp_path, ("Jhi",))
    assert support.face_kinds(mesh) == [
        ("i-", PERIODIC), ("i+", PERIODIC), ("j-", WALL), ("j+", FARFIELD),
        ("k-", PERIODIC), ("k+", PERIODIC)]
    execution = block.execution
    q = execution.prepare(block.grid.alloc().at[:, :, LAP, :].set(10.0))
    layer = np.asarray(execution.farfield).reshape(5, 1, 1, 1)
    ni, nj, nk = block.grid.ni, block.grid.nj, block.grid.nk
    # FARFIELD 写内区最后一层内点，鬼层清零（开带，模板不读鬼胞）。
    assert jnp.all(q[:, LAP:LAP + nk, LAP + nj - 1:LAP + nj, LAP:LAP + ni] == layer)
    assert jnp.all(q[:, LAP:LAP + nk, LAP + nj:, LAP:LAP + ni] == 0.0)
    # j- 没有被远场写：壁面点是无滑移（ρu = 0），来流的 ρu 是 1。
    assert jnp.all(q[1, LAP:LAP + nk, LAP, LAP:LAP + ni] == 0.0)


def test_default_cgns_farfield_is_plus_x_free_stream(tmp_path):
    _, args, block = _built(tmp_path, ("Jhi",))
    from opencfd_jax.src.cases import physical_params
    params = physical_params(args)
    expected = jnp.array([1.0, 1.0, 0.0, 0.0, 1.0 * params.Cv + 0.5])
    np.testing.assert_allclose(np.asarray(block.execution.farfield),
                               np.asarray(expected), rtol=1e-14, atol=0.0)


def test_the_callback_runs_after_the_general_ghosts():
    """回调在常规处理之后（库的边界函数和特殊边界脚本都挂在这个位置）：它执行时远场的边界点
    已经赋值、鬼层已经清零；回调写的值留在最后。"""
    grid = Grid(4, 5, 6)
    faces = (
        FaceBoundary("i-", 0, PERIODIC, "halo", False),
        FaceBoundary("i+", 0, PERIODIC, "halo", False),
        FaceBoundary("j-", 1, WALL, "halo", False),
        FaceBoundary("j+", 1, FARFIELD, "halo", False),
        FaceBoundary("k-", 2, PERIODIC, "halo", False),
        FaceBoundary("k+", 2, PERIODIC, "halo", False),
    )
    seen = []

    def special(q):
        seen.append(float(np.asarray(q[0, 0, LAP + grid.nj, 0])))
        return q.at[..., LAP + grid.nj:, :].set(99.0)

    execution = BoundaryExecution("generic", (PERIODIC, WALL, PERIODIC),
                                  special, faces, grid=grid, farfield=FAR)
    q = execution.prepare(grid.alloc())
    assert seen == [0.0]              # 回调执行时远场鬼层是 0（边界点已单独赋值）
    assert jnp.all(q[..., LAP + grid.nj:, :] == 99.0)
    ni, nj, nk = grid.ni, grid.nj, grid.nk
    assert jnp.all(q[:, LAP:LAP + nk, LAP + nj - 1, LAP:LAP + ni]
                   == FAR.reshape(5, 1, 1))

