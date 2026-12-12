"""CaseSpec 算例协议的行为测试（Step 5 交付 1）。"""

from types import SimpleNamespace

import pytest

from opencfd_jax.src import config

config.enable_x64()

import jax.numpy as jnp  # noqa: E402

from opencfd_jax.src.cases import CaseSpec, build_case  # noqa: E402
from opencfd_jax.src.fields import Grid  # noqa: E402
from opencfd_jax.src.viscous import PhysParams  # noqa: E402


def _spec(**kw):
    grid = Grid(8, 8, 4)
    params = PhysParams(gamma=1.5, Ama=0.2, Re=100.0)
    defaults = dict(grid=grid, cons0=jnp.ones(grid.shape), bcs=("outflow",) * 3,
                    dxs=(0.1, 0.1, 0.1), axes=(0,), params=params)
    defaults.update(kw)
    return CaseSpec(**defaults)


def test_gamma_defaults_to_params():
    assert _spec().gamma == 1.5


def test_required_fields_and_shape_validated():
    with pytest.raises(ValueError, match="required CaseSpec field"):
        _spec(grid=None)
    with pytest.raises(ValueError, match="bcs"):
        _spec(bcs=("outflow", "outflow"))
    with pytest.raises(ValueError, match="axes"):
        _spec(axes=(0, 0))
    with pytest.raises(ValueError, match="cons0 shape"):
        _spec(cons0=jnp.ones((5, 4, 4, 4)))


def test_mapping_protocol_read_write_and_guards():
    spec = _spec()
    assert spec["gamma"] == 1.5 and spec.get("forcing") is None
    spec["dif_bound"] = (0, 0, 0, 0, 1, 0)      # 下标写（compare/init 兼容）
    assert spec.get("dif_bound") == (0, 0, 0, 0, 1, 0)
    assert "farfield" in spec and spec.keys()
    with pytest.raises(KeyError):
        spec["nonexistent"]
    with pytest.raises(KeyError):
        spec["nonexistent"] = 1
    with pytest.raises(NotImplementedError):
        del spec["gamma"]


def test_build_case_returns_spec_for_all_public_cases():
    for name in ("sod", "tg", "poiseuille", "plate"):
        args = SimpleNamespace(case=name, ni=16, nj=16, nk=4, Re=1000.0, Ama=0.1,
                               p_grad=0.1, scheme="UP7", viscous=True,
                               vis_order="CD8", ref_t=288.15, pr=0.7,
                               plate_dif_bound=None)
        assert isinstance(build_case(args), CaseSpec), name


def test_registry_drives_both_entries(tmp_path, monkeypatch, capsys):
    """Step 5 交付 3：注册表是名字单一来源——临时算例从 CLI 与 JSON 双入口
    走到 prepare + 一整步；未知名在 build_case 报可选名。"""
    from opencfd_jax.src import cases, init, main as main_mod, runner, runtime_config

    def _build_minimal(args, params, nk):
        grid = Grid(8, 8, 4)
        cons = jnp.ones(grid.shape)
        return CaseSpec(grid=grid, cons0=cons, bcs=("outflow",) * 3,
                        dxs=(0.1, 0.1, 0.1), axes=(0,), params=params)

    monkeypatch.setitem(cases.CASE_BUILDERS, "minimal", _build_minimal)
    monkeypatch.setattr(runtime_config, "CASE_NAMES",
                        cases.PUBLIC_CASE_NAMES + ("minimal",))

    # CLI 入口
    args = main_mod.build_parser().parse_args(
        ["--case", "minimal", "--dt", "1e-4", "--end-time", "1e-4"])
    resolved = runtime_config.resolve_args({}, None, args)
    resolved.precision_plan = "fp64"       # 整步按两实参的写法调：显式钉 fp64，不随缺省策略变
    state = init.prepare(resolved)
    q1 = runner.single_stepper(state)(jnp.array(state.cons0), 1e-4)
    assert q1.shape == state.case.grid.shape

    # JSON 入口
    cfg = tmp_path / "m.json"
    cfg.write_text('{"case": {"name": "minimal"},'
                   ' "time": {"dt": 1e-4, "end_time": 1e-4}}', encoding="utf-8")
    loaded = runtime_config.load_config(str(cfg))
    assert loaded.values["case"] == "minimal"

    # 未注册名：报可选名（含临时注册的 minimal）
    import types
    with pytest.raises(ValueError, match="options:.*minimal"):
        cases.build_case(types.SimpleNamespace(
            case="nope", Ama=0.1, Re=100.0, nk=4))
