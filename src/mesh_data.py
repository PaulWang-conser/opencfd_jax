"""单块网格与边界描述（第 1 步）。

约定（见 ``docs/archive/plans/2026-11-17-step1-mesh-boundary-requirements.md``）：
现有算例字典仍是唯一可变来源；本模块只在消费者入口由 ``from_case()`` 即时
构造一个只读快照，不与旧键并列保存。第 2 步起，``boundary.build_execution``
会把这份描述与 case 回调收敛成唯一一份执行配置。正式运行在 ``init.state_of``
里一次做完这两步，``runner.single_kernels`` 就用那一刻的描述和执行配置：以后再改
算例，要重调 ``init.state_of``。

描述表达的是**现状**：
- ``grid`` / ``dxs`` / ``axes`` / ``bcs`` 复用算例里的既有对象和值；
- 六个面侧只说明该侧当前由哪段既有代码执行（鬼胞填充或算例回调），
  不声称替代壁面状态更新、鬼胞填充或粘性通量处理；
- ``metrics`` / ``coords`` 只在算例真的提供时引用，没有就保持 ``None``；
- ``zone`` 是读 CGNS 网格时记下的所选 zone 原名，内置网格是 ``None``：检查点的 ``_meta.mesh.zone``
  从这里取，启动和存盘不再打开网格文件。
"""

from collections.abc import Mapping as MappingABC
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, Optional, Tuple

from .axes import (AXIS_NAMES, DIMENSION_NAMES, SIDES, grid_extent,
                   normalize_side, side_axis)
from .fields import (INFLOW, LAP, NONREFLECTING, OUTFLOW, PERIODIC, PLATE, WALL,
                     Grid)
from .boundary import dif_band, validate_special_sides
from .mesh import METRIC_KEYS

# 描述的边界种类；farfield 既用于通用轴级边界，也用于平板顶面回调。
FARFIELD = "farfield"

_EXEC_HALO = "halo"
_EXEC_CALLBACK = "callback"
_EXEC_CALLBACK_HALO = "callback+halo"

_VALID_KINDS = (PERIODIC, OUTFLOW, NONREFLECTING, WALL, INFLOW, PLATE, FARFIELD)
_VALID_THERMAL = (None, "isothermal", "adiabatic")
_COORD_KEYS = ("Axx", "Ayy", "Azz")


@dataclass(frozen=True)
class FaceBoundary:
    """单块的一个面侧。

    side: 规范六侧 ``"i-"``/``"i+"``/``"j-"``/``"j+"``/``"k-"``/``"k+"``。
    axis: 计算方向 0/1/2，即 i/j/k（ξ/η/ζ）。
    kind: 该侧语义（periodic/outflow/wall/inflow/plate/farfield）。
    executor: 当前执行来源，``halo`` = 既有鬼胞填充，``callback`` = 算例
        ``bc_apply``，``callback+halo`` = 两者都参与。
    dif_band: 该侧是否启用原码 DIF_BOUND 面通量/导数边界带。
    detail: 给人看的说明，不参与执行。
    """

    side: str
    axis: int
    kind: str
    executor: str
    dif_band: bool
    detail: str = ""
    thermal: Optional[str] = None
    params: Mapping = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self):
        """拒绝拼错的面名、轴号、来源和热条件，避免描述悄悄失真。"""
        side = normalize_side(self.side)
        if self.axis not in (0, 1, 2):
            raise ValueError(f"axis must be 0/1/2, got {self.axis!r}")
        if side[0] != AXIS_NAMES[self.axis]:
            raise ValueError(f"side={side} does not match axis={self.axis}")
        object.__setattr__(self, "side", side)
        if self.kind not in _VALID_KINDS:
            raise ValueError(f"kind must be one of {_VALID_KINDS}, got {self.kind!r}")
        if self.executor not in (_EXEC_HALO, _EXEC_CALLBACK, _EXEC_CALLBACK_HALO):
            raise ValueError(f"unknown executor: {self.executor!r}")
        if self.thermal not in _VALID_THERMAL:
            raise ValueError(f"unknown thermal: {self.thermal!r}")
        if not isinstance(self.params, MappingABC):
            raise ValueError(f"params must be a mapping, got {self.params!r}")
        object.__setattr__(self, "params",
                           MappingProxyType(dict(self.params)))


@dataclass(frozen=True)
class BlockMesh:
    """一个块的网格、步长、方向与六侧边界描述（只读快照）。"""

    grid: Grid
    dxs: Tuple[float, float, float]
    axes: Tuple[int, ...]
    bcs: Tuple[str, str, str]
    dif_bound: Optional[Tuple[int, ...]]
    dif_axis_map: Tuple[int, int, int]
    metrics: Optional[Mapping]
    coords: Optional[Mapping]
    faces: Tuple[FaceBoundary, ...]
    zone: Optional[str] = None              # 所选 zone 的原名（单块的 CGNS 网格）；其余是 None

    def __post_init__(self):
        """确认六侧齐全且按规范顺序排列，方便按名字查找。"""
        if len(self.faces) != 6 or tuple(f.side for f in self.faces) != SIDES:
            raise ValueError(f"faces must give the six sides in the order {SIDES}")

    def face(self, side: str) -> FaceBoundary:
        """按规范面名取单侧面描述。"""
        wanted = normalize_side(side)
        for item in self.faces:
            if item.side == wanted:
                return item
        raise KeyError(side)

    @property
    def inner_shape(self) -> Tuple[int, int, int]:
        """内区数组形状 ``(nk, nj, ni)``。"""
        return (grid_extent(self.grid, 2), grid_extent(self.grid, 1),
                grid_extent(self.grid, 0))

    @property
    def has_metrics(self) -> bool:
        """是否真的带曲线度量（而不是直角假设）。"""
        return self.metrics is not None

    @property
    def has_coords(self) -> bool:
        """是否真的保存了内区坐标。"""
        return self.coords is not None


def _as_floats(raw, name, length=3):
    """把算例里的步长读成有限浮点三元组，拒绝长度或类型不对的值。"""
    if raw is None:
        raise ValueError(f"case is missing {name}")
    try:
        values = tuple(float(x) for x in raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a sequence of length 3 convertible to float") from exc
    if len(values) != length:
        raise ValueError(f"{name} needs {length} values, got {values}")
    if not all(v == v and abs(v) != float("inf") for v in values):
        raise ValueError(f"{name} contains a non-finite value: {values}")
    return values


def _as_ints(raw, name, length=None):
    """把整数序列读成元组；给出 length 时检查长度。"""
    try:
        values = tuple(int(x) for x in raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a sequence of integers") from exc
    if length is not None and len(values) != length:
        raise ValueError(f"{name} needs {length} values, got {values}")
    return values


def _face(side, kind, executor, dif_bound, dif_axis_map, detail="",
          thermal=None, params=None):
    """构造一个面侧描述；显式 dif_bound 优先，缺省按 kind 派生。

    dif_bound 为 None 时按 ``boundary.dif_band(kind)`` 派生（壁面/远场开带）；
    给出时按原码次序逐侧读取——`--plate-dif-bound` 与 in 文件的 DIF_BOUND
    必须真的生效（曾静默被 kind 派生覆盖，2026-11-23 修）。
    """
    side = normalize_side(side)
    axis = side_axis(side)
    if dif_bound is None:
        band = dif_band(kind, executor)
    else:
        band = bool(dif_bound[2 * dif_axis_map[axis]
                               + (1 if side.endswith("+") else 0)])
    return FaceBoundary(side=side, axis=axis, kind=kind, executor=executor,
                        dif_band=band,
                        detail=detail, thermal=thermal,
                        params={} if params is None else params)


def _thermal_for_tw(tw):
    """槽道壁的热条件：Tw>0 等温，Tw<=0 绝热（与 boundary._wall_layer 一致）。"""
    return "isothermal" if float(tw) > 0.0 else "adiabatic"


def _plate_faces(dif_bound, dif_axis_map, Tw=1.0):
    """平板：i 两侧不对称，j 下壁/上远场，k 周期。

    鬼层由 ``fill_faces`` 统一处理（非周期清零），边界点按面写：入口剖面交给
    通用 INFLOW（边界点 + 四层鬼层），下壁由 ``plate.apply`` 写壁面点，顶部由
    通用 FARFIELD 写单点，出口不赋值（方式 A：单侧带 + 零鬼层）。
    """
    return (
        _face("i-", INFLOW, _EXEC_CALLBACK, dif_bound, dif_axis_map,
              "inflow profile: boundary points + four ghost layers (generic INFLOW)",
              params={"profile": "inflow"}),
        _face("i+", OUTFLOW, _EXEC_CALLBACK, dif_bound, dif_axis_map,
              "outflow is not assigned: existing state ghost layers are kept"),
        _face("j-", WALL, _EXEC_CALLBACK, dif_bound, dif_axis_map,
              "no-slip isothermal wall: writes only the wall points, ghost layers zeroed "
              "(plate.apply)",
              thermal="isothermal", params={"Tw": float(Tw)}),
        _face("j+", FARFIELD, _EXEC_CALLBACK, dif_bound, dif_axis_map,
              "top farfield: writes only the last layer of interior points (generic FARFIELD)"),
        _face("k-", PERIODIC, _EXEC_HALO, dif_bound, dif_axis_map, "periodic"),
        _face("k+", PERIODIC, _EXEC_HALO, dif_bound, dif_axis_map, "periodic"),
    )


def _channel_faces(channel_bc, dif_bound, dif_axis_map):
    """槽道：i/k 周期，j 双壁由 ChannelBC 每子步写状态、fill_wall_j 补镜像。

    每侧热条件来自该侧自己的 Tw：Tw>0 等温，Tw<=0 绝热；上下壁可以不同。
    """
    Tw_bottom = float(channel_bc.Tw_bottom)
    Tw_top = float(channel_bc.Tw_top)
    return (
        _face("i-", PERIODIC, _EXEC_HALO, dif_bound, dif_axis_map, "periodic"),
        _face("i+", PERIODIC, _EXEC_HALO, dif_bound, dif_axis_map, "periodic"),
        _face("j-", WALL, _EXEC_CALLBACK_HALO, dif_bound, dif_axis_map,
              f"bottom no-slip {_thermal_for_tw(Tw_bottom)} wall: writes only the wall layer, "
              f"ghost layers zeroed (ChannelBC.apply)",
              thermal=_thermal_for_tw(Tw_bottom), params={"Tw": Tw_bottom}),
        _face("j+", WALL, _EXEC_CALLBACK_HALO, dif_bound, dif_axis_map,
              f"top no-slip {_thermal_for_tw(Tw_top)} wall: writes only the wall layer, ghost "
              f"layers zeroed (ChannelBC.apply)",
              thermal=_thermal_for_tw(Tw_top), params={"Tw": Tw_top}),
        _face("k-", PERIODIC, _EXEC_HALO, dif_bound, dif_axis_map, "periodic"),
        _face("k+", PERIODIC, _EXEC_HALO, dif_bound, dif_axis_map, "periodic"),
    )


def _generic_faces(bcs, dif_bound, dif_axis_map):
    """其余内置算例：按轴级 bc 展开到两侧；INFLOW/PLATE 只有专属算例可表达。"""
    faces = []
    for axis, bc in enumerate(bcs):
        for sign in ("-", "+"):
            side = AXIS_NAMES[axis] + sign
            if bc == PERIODIC:
                faces.append(_face(side, PERIODIC, _EXEC_HALO, dif_bound,
                                   dif_axis_map, "periodic"))
            elif bc in (OUTFLOW, NONREFLECTING):
                faces.append(_face(side, bc, _EXEC_HALO, dif_bound, dif_axis_map,
                                   "outflow (ghost layers kept)" if bc == OUTFLOW
                                   else "non-reflecting outflow"))
            elif bc == WALL:
                if axis != 1:
                    raise ValueError(
                        f"generic WALL is not available for {side}: wall mirroring only supports "
                        f"the computational j direction"
                        f" (axis=1); got axis={axis}")
                faces.append(_face(side, WALL, _EXEC_HALO, dif_bound,
                                   dif_axis_map, "wall mirror ghost cells"))
            elif bc == FARFIELD:
                faces.append(_face(side, FARFIELD, _EXEC_HALO, dif_bound,
                                   dif_axis_map,
                                   "farfield Dirichlet: boundary interior points + ghost layers on "
                                   "both sides"))
            else:
                raise ValueError(
                    f"{side}: the axis-level boundary {bc!r} cannot be represented exactly by the "
                    f"generic single-block description; "
                    "only the plate/channel adapters can express INFLOW/PLATE")
    return tuple(faces)


def _wrap_fields(raw, name, keys, shape, shape_label):
    """校验并只读包装一组场；没有真实场时返回 None，不构造虚拟值。"""
    if raw is None:
        return None
    if not isinstance(raw, MappingABC):
        raise ValueError(f"{name} must be a mapping")
    missing = [k for k in keys if k not in raw]
    if missing:
        raise ValueError(f"{name} is missing keys: {missing}")
    for key in keys:
        if tuple(raw[key].shape) != shape:
            raise ValueError(
                f"{name}[{key}] shape {raw[key].shape} != {shape_label} {shape}")
    return MappingProxyType({k: raw[k] for k in keys})


def from_case(case: Mapping) -> BlockMesh:
    """由现有算例字典即时构造只读单块描述。

    调用点必须在创建 JIT 闭包之前；闭包建立后不再承诺跟随 case 的后续修改。
    描述不写入 case，避免出现两份可独立修改的配置。
    """
    if not isinstance(case, MappingABC):
        raise ValueError("case must be a mapping (the existing case dictionary)")

    grid = case.get("grid")
    # 按结构校验网格对象的 ni/nj/nk、inner 与 alloc，避免依赖具体 Grid 类身份。
    dimension_names = DIMENSION_NAMES
    has_dimensions = all(hasattr(grid, name) for name in dimension_names)
    if grid is None or not (has_dimensions and hasattr(grid, "inner")
                            and hasattr(grid, "alloc")):
        raise ValueError(
            "case['grid'] must be a fields.Grid-compatible object"
            " (has ni/nj/nk and inner/alloc)")

    dxs = _as_floats(case.get("dxs"), "dxs")
    raw_axes = case.get("axes")
    if raw_axes is None:
        raise ValueError("case is missing axes")
    axes = _as_ints(raw_axes, "axes")
    if not axes:
        raise ValueError("axes must not be empty")
    if len(set(axes)) != len(axes) or any(a not in (0, 1, 2) for a in axes):
        raise ValueError(f"axes must be a subset of 0/1/2 without repetition, got {axes}")
    for axis in axes:
        if dxs[axis] <= 0.0:
            raise ValueError(f"step size of solve direction axis={axis} must be positive, got "
                             f"{dxs[axis]}")

    raw_bcs = case.get("bcs")
    if raw_bcs is None:
        raise ValueError("case is missing bcs")
    bcs = tuple(raw_bcs)
    if len(bcs) != 3:
        raise ValueError(f"bcs needs 3 values, got {bcs}")
    for bc in bcs:
        if bc not in _VALID_KINDS:
            raise ValueError(f"unknown boundary type {bc!r}; available: {_VALID_KINDS}")

    raw_dif = case.get("dif_bound")
    dif_bound = None
    if raw_dif is not None:
        dif_bound = _as_ints(raw_dif, "dif_bound", 6)
        if any(v not in (0, 1) for v in dif_bound):
            raise ValueError(f"dif_bound can only be 0/1, got {dif_bound}")

    dif_axis_map = _as_ints(case.get("dif_axis_map", (0, 1, 2)),
                            "dif_axis_map", 3)
    if set(dif_axis_map) != {0, 1, 2}:
        raise ValueError(f"dif_axis_map must be a permutation of 0/1/2, got {dif_axis_map}")

    shape = (grid_extent(grid, 2) + 2 * LAP,
             grid_extent(grid, 1) + 2 * LAP,
             grid_extent(grid, 0) + 2 * LAP)
    metrics = _wrap_fields(case.get("metrics"), "metrics", METRIC_KEYS,
                           shape, "mesh interior including ghost cells")
    coords = _wrap_fields(case.get("coords"), "coords", _COORD_KEYS,
                          (grid_extent(grid, 2), grid_extent(grid, 1),
                           grid_extent(grid, 0)), "interior")

    plate_marker = case.get("plate")
    channel_marker = case.get("channel_bc")
    special_marker = case.get("special_boundary")
    if sum(x is not None for x in (plate_marker, channel_marker, special_marker)) > 1:
        raise ValueError("case can select only one kind of special boundary: plate / channel_bc / "
                         "special_boundary")
    if special_marker is not None:
        if not callable(case.get("bc_apply")):
            raise ValueError(
                "special_boundary needs a callable case['bc_apply'] callback; "
                f"got {case.get('bc_apply')!r}")
        if not isinstance(getattr(special_marker, "name", None), str):
            raise ValueError("special_boundary needs a string name")
        raw_faces = tuple(getattr(special_marker, "faces", ()))
        if not raw_faces:
            # faces 可选：优先继承已解析的 case["faces"]（CGNS 路径的六侧
            # 带异类正负面/壁温/逐侧带标志，_generic_faces 会丢——Astra 复审），
            # 无则按 bcs 派生
            faces = tuple(case["faces"]) if case.get("faces") else _generic_faces(
                bcs, dif_bound, dif_axis_map)
        else:
            if len(raw_faces) != 6 or tuple(f.side for f in raw_faces) != SIDES:
                raise ValueError(
                    f"special_boundary.faces must give the six sides in the order {SIDES}")
            if not all(isinstance(f, FaceBoundary) for f in raw_faces):
                raise ValueError("special_boundary.faces must be FaceBoundary instances")
            faces = validate_special_sides(raw_faces, bcs)
    elif plate_marker is not None:
        if not callable(case.get("bc_apply")):
            raise ValueError(
                "plate special boundary needs a callable case['bc_apply'] callback; "
                f"got {case.get('bc_apply')!r}")
        if bcs != (INFLOW, PLATE, PERIODIC):
            raise ValueError(
                f"the fixed six sides of plate contradict bcs: bcs=(inflow, plate, periodic) is "
                f"required, "
                f"got {bcs}")
        if not isinstance(plate_marker, MappingABC):
            raise ValueError("case['plate'] must be a mapping")
        Tw = float(plate_marker.get("Tw", plate_marker.get("T0", 1.0)))
        if not (Tw == Tw and abs(Tw) != float("inf")) or Tw <= 0.0:
            raise ValueError(f"plate needs a positive finite wall temperature Tw, got {Tw}")
        faces = _plate_faces(dif_bound, dif_axis_map, Tw=Tw)
    elif channel_marker is not None:
        if not callable(case.get("bc_apply")):
            raise ValueError(
                "channel special boundary needs a callable case['bc_apply'] callback; "
                f"got {case.get('bc_apply')!r}")
        if bcs != (PERIODIC, WALL, PERIODIC):
            raise ValueError(
                f"the fixed six sides of channel contradict bcs: bcs=(periodic, wall, periodic) is "
                f"required, "
                f"got {bcs}")
        for attr in ("Tw_bottom", "Tw_top"):
            if not hasattr(channel_marker, attr):
                raise ValueError(f"channel_bc is missing {attr}")
            value = float(getattr(channel_marker, attr))
            if not (value == value and abs(value) != float("inf")):
                raise ValueError(f"channel_bc.{attr} contains a non-finite value: {value}")
        faces = _channel_faces(channel_marker, dif_bound, dif_axis_map)
    else:
        if case.get("bc_apply") is not None:
            raise ValueError(
                "case provides bc_apply but has no channel_bc / plate special boundary marker; "
                "an unknown special boundary must be chosen explicitly on the case side and its "
                "six-side description completed")
        raw_faces = case.get("faces")
        if raw_faces is not None:
            faces = tuple(raw_faces)
            if len(faces) != 6 or tuple(f.side for f in faces) != SIDES:
                raise ValueError(f"case['faces'] must give the six sides in the order {SIDES}")
            if not all(isinstance(f, FaceBoundary) for f in faces):
                raise ValueError("case['faces'] must be FaceBoundary instances")
        else:
            faces = _generic_faces(bcs, dif_bound, dif_axis_map)

    return BlockMesh(grid=grid, dxs=dxs, axes=axes, bcs=bcs,
                     dif_bound=dif_bound, dif_axis_map=dif_axis_map,
                     metrics=metrics, coords=coords, faces=faces,
                     zone=case.get("zone"))
