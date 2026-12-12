"""真实 CGNS 平板的 Family 边条与周期配对。

网格经正式的路径读和装配（``step6_support.single_state``、``face_kinds``）；边条不对的几种
（周期没成对、不认的类型、重复的、没盖满的）由拓扑校验报出来。
"""
from pathlib import Path
import sys
import json

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "opencfd_jax" / "experiment"))
from opencfd_jax.src import mesh_cgns, multiblock, runtime_config, main  # noqa: E402
import step6_support as support  # noqa: E402
from Grid.make_cgns_fixture import ZoneSpec, build_multizone  # noqa: E402

SAMPLE = ROOT / "opencfd_jax/Grid/testcgnstest.cgns"
KINDS = ["inflow", "outflow", "wall", "farfield", "periodic", "periodic"]


def _faces(path):
    """六面的边条种类，按 i-、i+、j-、j+、k-、k+ 排；网格先过正式的拓扑校验。"""
    return [kind for _, kind in support.face_kinds(path)]


def _plate_bcs():
    """参考平板的六条边条，每项 (名字, BCType, 面, 1-based 的闭区间)。"""
    zone = mesh_cgns.one_zone(SAMPLE)
    return [(bc.name, bc.bc_type, multiblock._bc_side(zone, bc),
             tuple(tuple(v + 1 for v in end) for end in bc.point_range))
            for bc in zone.bcs]


def _written_plate(tmp_path, bcs, name):
    """参考平板的坐标，边条换成 ``bcs``（每项同 ``_plate_bcs``），写成文件。"""
    zone = mesh_cgns.one_zone(SAMPLE)
    path = tmp_path / name
    build_multizone(path, [ZoneSpec("blk-1", dict(zone.coords),
                                     tuple((bc_name, kind, rng) for bc_name, kind, _, rng in bcs))])
    return path


def test_plate_family_boundaries_are_resolved():
    zone = mesh_cgns.one_zone(SAMPLE)
    assert (zone.ni, zone.nj, zone.nk) == (100, 40, 40)
    assert _faces(SAMPLE) == KINDS


def test_single_polar_periodic_side_is_rejected(tmp_path):
    """k+ 的周期边条改成出口：BCSymmetryPolar 必须同轴正负成对。"""
    bcs = [(name, "BCOutflow" if side == "k+" else kind, side, rng)
           for name, kind, side, rng in _plate_bcs()]
    with pytest.raises(mesh_cgns.CgnsError,
                       match="is BCSymmetryPolar but the opposite k\\+ face is not"):
        _faces(_written_plate(tmp_path, bcs, "single-polar.cgns"))


def test_symmetry_plane_is_not_periodic(tmp_path):
    bcs = [(name, "BCSymmetryPlane" if side[0] == "k" else kind, side, rng)
           for name, kind, side, rng in _plate_bcs()]
    with pytest.raises(mesh_cgns.CgnsError, match="BCSymmetryPlane"):
        _faces(_written_plate(tmp_path, bcs, "symmetry.cgns"))


def test_missing_family_reports_patch(tmp_path):
    import h5py
    import shutil
    import numpy as np
    path = tmp_path / "missing.cgns"
    shutil.copyfile(SAMPLE, path)
    with h5py.File(path, "r+") as f:
        node = f["Base/blk-1/ZoneBC/dom-2/FamilyName/ data"]
        node[...] = np.frombuffer(b"none", dtype=np.int8)
    with pytest.raises(mesh_cgns.CgnsError, match="dom-2.*Family"):
        mesh_cgns.one_zone(path)


def test_external_flow_cgns_json_and_boundary_states(tmp_path):
    """配 CGNS 网格的算例名是 ``external_flow``（网格本身是平板）。入口用剖面文件，远场用攻角：
    这里攻角 30 度，远场是 u=cos 30°、v=sin 30°；剖面每一行都是 u=1。"""
    import math
    import numpy as np
    payload = {"case": {"name": "external_flow"},
               "mesh": {"format": "cgns", "file": str(SAMPLE)},
               "boundary": {"aoa": 30.0, "aoss": 0.0, "wall_temperature": 1.0,
                            "inflow_profile": str(ROOT / "opencfd_jax/Grid/testcgnstest-inlet-const.dat")},
               "numerics": {"flux_scale": [1521, 3861, 3861]},
               "time": {"dt": 1e-4}}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(payload), encoding="utf8")
    cfg = runtime_config.load_config(path)
    defaults = main.build_parser().parse_args([])
    args = runtime_config.resolve_args({}, cfg, defaults)
    state = support.single_state(args)
    grid, execution = state.desc.grid, state.execution
    assert (grid.ni, grid.nj, grid.nk) == (100, 40, 40)
    assert [face.kind for face in execution.faces] == KINDS
    far = np.asarray(execution.farfield)
    assert float(far[1]) == pytest.approx(math.cos(math.radians(30.0)))
    assert float(far[2]) == pytest.approx(0.5) and float(far[3]) == 0.0
    inlet = np.asarray(execution.inflow)
    assert inlet.shape == (5, 1, 40) and np.all(inlet[1, 0] == 1.0)


def test_cgns_external_flow_missing_boundary_data_fails(tmp_path):
    path = tmp_path / "input.json"
    path.write_text(json.dumps({"case": {"name": "external_flow"},
        "mesh": {"format": "cgns", "file": str(SAMPLE)}, "time": {"dt": 1e-4}}))
    with pytest.raises(runtime_config.ConfigError, match="boundary"):
        runtime_config.load_config(path)


def test_cgns_external_flow_outlet_uses_ocfd_ghosts():
    import numpy as np
    import jax.numpy as jnp
    from opencfd_jax.src.boundary import LAP, fill_ev_faces

    cfg = runtime_config.load_config(ROOT / "opencfd_jax/experiment/cases/plate_cgns_step49.json")
    args = runtime_config.resolve_args({}, cfg, main.build_parser().parse_args([]))
    state = support.single_state(args)
    grid = state.desc.grid
    q = state.execution.prepare(state.cons0)
    inner = (slice(LAP, LAP + grid.nk), slice(LAP + 2, LAP + grid.nj - 2))
    assert np.all(np.asarray(q[:, inner[0], inner[1], LAP + grid.ni:]) == 0)
    assert np.all(np.asarray(q[0, inner[0], inner[1], LAP + grid.ni - 1]) == 1)
    ev = fill_ev_faces(jnp.ones((4,) + grid.shape[1:]), state.execution.faces, grid)
    assert np.all(np.asarray(ev[:, inner[0], inner[1], LAP + grid.ni:]) == 0)
    assert np.all(np.asarray(ev[:, inner[0], inner[1], LAP + grid.ni - 1]) == 1)


def test_viscous_derivative_reads_zero_outlet_temperature(monkeypatch):
    import numpy as np
    from opencfd_jax.src import viscous
    from opencfd_jax.src.boundary import LAP, fill_faces
    from opencfd_jax.src.fields import Grid
    from opencfd_jax.src.mesh_data import FaceBoundary

    grid = Grid(ni=8, nj=8, nk=8)
    params = viscous.PhysParams()
    q = grid.alloc().at[0].set(1).at[1].set(1).at[4].set(params.Cv + 0.5)
    faces = (FaceBoundary("i+", 0, "outflow", "halo", False),)
    q = q.at[:, :, :, LAP + grid.ni:].set(0)
    seen = []
    original = viscous.cd_along_axis

    def capture(g, *args, **kwargs):
        seen.append(np.asarray(g))
        return original(g, *args, **kwargs)

    monkeypatch.setattr(viscous, "cd_along_axis", capture)
    viscous.viscous_rhs(q, grid, params, ("outflow",) * 3, axes=(0,),
                        dx=(1, 1, 1), faces=faces, fill_state_halos=False)
    temperature = seen[9]
    np.testing.assert_array_equal(temperature[LAP, LAP, LAP + grid.ni:], 0)
    assert temperature[LAP, LAP, LAP + grid.ni - 1] == pytest.approx(1)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("side", ["-", "+"])
def test_generic_outflow_preserves_state_ghosts_and_clears_ev(axis, side):
    import numpy as np
    import jax.numpy as jnp
    from opencfd_jax.src.boundary import fill_faces, fill_ev_faces
    from opencfd_jax.src.fields import Grid
    from opencfd_jax.src.mesh_data import FaceBoundary

    grid = Grid(ni=8, nj=8, nk=8)
    face = FaceBoundary("ijk"[axis] + side, axis, "outflow", "halo", False)
    q = jnp.arange(np.prod(grid.shape), dtype=jnp.float64).reshape(grid.shape)
    state = np.asarray(fill_faces(q, (face,), grid))
    np.testing.assert_array_equal(state, np.asarray(q))
    ev = np.asarray(fill_ev_faces(q[:4], (face,), grid))
    where = [slice(None)] * 4
    where[3 - axis] = slice(None, 4) if side == "-" else slice(-4, None)
    assert np.all(ev[tuple(where)] == 0)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_periodic_state_and_ev_preserve_inner_endpoints(axis):
    import numpy as np
    import jax.numpy as jnp
    from opencfd_jax.src.boundary import fill_faces, fill_ev_faces
    from opencfd_jax.src.fields import Grid
    from opencfd_jax.src.mesh_data import FaceBoundary

    grid = Grid(ni=9, nj=8, nk=7)
    n = (grid.ni, grid.nj, grid.nk)[axis]
    faces = tuple(FaceBoundary("ijk"[axis]+s, axis, "periodic", "halo", False)
                  for s in ("-", "+"))
    a = jnp.arange(np.prod(grid.shape), dtype=jnp.float64).reshape(grid.shape)
    for source, fill in ((a, fill_faces), (a[:4], fill_ev_faces)):
        src = np.moveaxis(np.asarray(source), 3-axis, -1)
        got = np.moveaxis(np.asarray(fill(source, faces, grid)), 3-axis, -1)
        np.testing.assert_array_equal(got[..., 4:4+n], src[..., 4:4+n])
        np.testing.assert_array_equal(got[..., :4], src[..., n:n+4])
        np.testing.assert_array_equal(got[..., 4+n:], src[..., 4:8])


@pytest.mark.parametrize("axis", ["i", "j", "k"])
def test_polar_pair_supported_on_each_axis(tmp_path, axis):
    """任何一根轴的正负两面都写成 BCSymmetryPolar、其余面写成出口：那一轴的两面都是块内周期。"""
    bcs = [(name, "BCSymmetryPolar" if side[0] == axis else "BCOutflow", side, rng)
           for name, kind, side, rng in _plate_bcs()]
    kinds = dict(support.face_kinds(_written_plate(tmp_path, bcs, f"polar-{axis}.cgns")))
    assert kinds[axis + "-"] == kinds[axis + "+"] == "periodic"
    assert all(kinds[side] == "outflow" for side in kinds if side[0] != axis)


def test_cross_axis_polar_and_duplicate_or_partial_patch_rejected(tmp_path):
    """周期写在不同的两根轴上（i- 和 k+）、同一条边条写两遍、边条没盖满整个面：都拒绝。"""
    bcs = _plate_bcs()
    cross = [(name, "BCSymmetryPolar" if side in ("i-", "k+") else "BCOutflow", side, rng)
             for name, kind, side, rng in bcs]
    with pytest.raises(mesh_cgns.CgnsError,
                       match="is BCSymmetryPolar but the opposite i\\+ face is not"):
        _faces(_written_plate(tmp_path, cross, "cross.cgns"))
    with pytest.raises(mesh_cgns.CgnsError, match="overlapping face cells"):
        _faces(_written_plate(tmp_path, bcs + [("again", *bcs[0][1:])], "twice.cgns"))
    name, kind, side, (lo, hi) = bcs[0]
    axis = next(i for i in range(3) if hi[i] > lo[i])
    shortened = list(hi)
    shortened[axis] -= 1
    with pytest.raises(mesh_cgns.CgnsError, match="has a gap"):
        _faces(_written_plate(tmp_path, [(name, kind, side, (lo, tuple(shortened)))] + bcs[1:],
                              "partial.cgns"))


def test_cgns_external_flow_farfield_uses_reference_band_and_interior_window():
    import numpy as np
    from opencfd_jax.src.boundary import LAP, write_faces

    cfg = runtime_config.load_config(ROOT / "opencfd_jax/experiment/cases/plate_cgns_step49.json")
    args = runtime_config.resolve_args({}, cfg, main.build_parser().parse_args([]))
    state = support.single_state(args)
    execution = state.execution
    grid = state.desc.grid
    assert execution.band[3] == 0
    q = grid.alloc().at[0].set(2.0).at[4].set(10.0)
    far = next(f for f in execution.faces if f.kind == "farfield")
    out = write_faces(q, (far,), grid, farfield=execution.farfield)
    np.testing.assert_array_equal(np.asarray(out[:, LAP:LAP+grid.nk, LAP+grid.nj-1,
                                              LAP+grid.ni:]),
                                  np.asarray(q[:, LAP:LAP+grid.nk, LAP+grid.nj-1,
                                               LAP+grid.ni:]))
    assert float(out[0, LAP, LAP+grid.nj-1, LAP]) == 1.0


def test_explicit_face_band_controls_execution():
    from opencfd_jax.src.boundary import dif_bound_from_faces
    from opencfd_jax.src.mesh_data import FaceBoundary

    face = FaceBoundary("j+", 1, "farfield", "halo", False)
    assert dif_bound_from_faces((face,)) == (0, 0, 0, 0, 0, 0)
    face = FaceBoundary("j+", 1, "farfield", "halo", True)
    assert dif_bound_from_faces((face,)) == (0, 0, 0, 1, 0, 0)


def test_viscous_derivative_reads_zero_farfield_temperature(monkeypatch):
    import numpy as np
    from opencfd_jax.src import viscous
    from opencfd_jax.src.fields import Grid
    from opencfd_jax.src.mesh_data import FaceBoundary

    grid = Grid(ni=8, nj=8, nk=8)
    params = viscous.PhysParams()
    q = grid.alloc().at[0].set(1).at[1].set(1).at[4].set(params.Cv + .5)
    q = q.at[:, :, 4 + grid.nj:, :].set(0)
    faces = (FaceBoundary("j+", 1, "farfield", "halo", False),)
    seen = []
    original = viscous.cd_along_axis

    def capture(g, *args, **kwargs):
        seen.append(np.asarray(g))
        return original(g, *args, **kwargs)

    monkeypatch.setattr(viscous, "cd_along_axis", capture)
    viscous.viscous_rhs(q, grid, params, ("outflow",) * 3, axes=(1,),
                        dx=(1, 1, 1), faces=faces, fill_state_halos=False)
    np.testing.assert_array_equal(seen[10][4, 4+grid.nj:, 4], 0)
    assert seen[10][4, 4+grid.nj-1, 4] == pytest.approx(1)


def test_inflow_ev_ghost_is_zero_without_changing_state():
    import numpy as np
    import jax.numpy as jnp
    from opencfd_jax.src.boundary import fill_faces, fill_ev_faces
    from opencfd_jax.src.fields import Grid
    from opencfd_jax.src.mesh_data import FaceBoundary

    grid = Grid(ni=8, nj=8, nk=8)
    face = FaceBoundary("i-", 0, "inflow", "halo", False)
    state = jnp.ones(grid.shape)
    ev = jnp.ones((4,) + grid.shape[1:])
    np.testing.assert_array_equal(np.asarray(fill_faces(state, (face,), grid)), 1)
    result = fill_ev_faces(ev, (face,), grid)
    np.testing.assert_array_equal(np.asarray(result[..., :4]), 0)
    np.testing.assert_array_equal(np.asarray(result[..., 4:]), 1)
