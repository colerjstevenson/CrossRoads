"""Deterministic, renderer-independent building layout and route geometry.

Persist both :class:`BuildingSettings` and the generated
:class:`BuildingInstance` records with a shot. The settings retain the
generation recipe; the instances (including their stable IDs and edited
positions/design fields) are the saved source of truth. Loading a shot should
not regenerate its instances.

Coordinates use x=east and y=north. ``facing`` points from a building toward
the adjacent road. Camera vectors are ground-plane camera-to-world vectors.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import hashlib
import math
import re
from typing import Any, Iterable, Mapping, Sequence

from building_paths import segment_intersects_rectangle


_CARDINALS = frozenset(("north", "south", "east", "west"))
_AXES = frozenset(("x", "y"))
_MODES = frozenset(("single", "cross"))
_HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}\Z")
_FOOTPRINT_EPSILON = 1e-9
_WALL_COLORS = (
    "#C96F54",
    "#D8A857",
    "#93A86A",
    "#669B9B",
    "#6F88B7",
    "#9C7FA8",
    "#C97988",
    "#D09A67",
)
_DIRECTION_VECTORS = {
    "north": (0.0, 1.0),
    "south": (0.0, -1.0),
    "east": (1.0, 0.0),
    "west": (-1.0, 0.0),
}

Footprint = tuple[float, float, float, float]
Point = tuple[float, float]


def _finite_number(name: str, value: Any, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum:g}")
    return result


def _integer(name: str, value: Any, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _validate_color(name: str, value: Any, *, allow_none: bool = False) -> None:
    if allow_none and value is None:
        return
    if not isinstance(value, str) or not _HEX_COLOR.fullmatch(value):
        raise ValueError(f"{name} must be a #RRGGBB hex color"
                         + (" or None" if allow_none else ""))


@dataclass(frozen=True)
class BuildingSettings:
    """Persistable generation recipe and editable world/building dimensions.

    ``count`` is the number of buildings in each generated row; in cross mode
    it applies to each of the eight arms, plus one building at each corner.
    ``spacing`` is the clear gap between
    adjacent footprints along a row. Floor values count upper floors above the
    ground floor.
    """

    enabled: bool = False
    seed: int = 0
    road_mode: str = "single"
    road_axis: str = "x"
    count: int = 4
    spacing: float = 1.0
    min_upper_floors: int = 0
    max_upper_floors: int = 2
    front_width: float = 6.0
    depth: float = 4.0
    ground_floor_height: float = 4.0
    upper_floor_height: float = 3.0
    roofline_height: float = 1.0
    road_width: float = 6.0
    sidewalk_width: float = 0.8
    road_clearance: float = 0.1
    wall_boil: bool = False
    boil_hold: int = 4
    wall_tint_enabled: bool = False
    wall_color: str = "#9B5748"

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a bool")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if self.road_mode not in _MODES:
            raise ValueError("road_mode must be 'single' or 'cross'")
        if self.road_axis not in _AXES:
            raise ValueError("road_axis must be 'x' or 'y'")
        _integer("count", self.count, minimum=1)
        _finite_number("spacing", self.spacing, minimum=0.0)
        _integer("min_upper_floors", self.min_upper_floors)
        _integer("max_upper_floors", self.max_upper_floors)
        if self.min_upper_floors > self.max_upper_floors:
            raise ValueError("min_upper_floors must not exceed max_upper_floors")
        for name in ("front_width", "depth", "ground_floor_height",
                     "upper_floor_height", "roofline_height", "road_width"):
            _finite_number(name, getattr(self, name), minimum=0.000001)
        _finite_number("sidewalk_width", self.sidewalk_width, minimum=0.0)
        _finite_number("road_clearance", self.road_clearance, minimum=0.0)
        if type(self.wall_boil) is not bool:
            raise ValueError("wall_boil must be a bool")
        _integer("boil_hold", self.boil_hold, minimum=1)
        if type(self.wall_tint_enabled) is not bool:
            raise ValueError("wall_tint_enabled must be a bool")
        _validate_color("wall_color", self.wall_color)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible mapping containing every settings field."""
        return {field.name: getattr(self, field.name) for field in fields(self)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> BuildingSettings:
        """Decode a settings mapping; omitted fields use their dataclass defaults."""
        if not isinstance(value, Mapping):
            raise ValueError("BuildingSettings data must be a mapping")
        allowed = {field.name for field in fields(cls)}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unknown BuildingSettings field(s): {', '.join(sorted(unknown))}")
        try:
            return cls(**dict(value))
        except TypeError as exc:
            raise ValueError(f"Invalid BuildingSettings data: {exc}") from exc


@dataclass(frozen=True)
class BuildingInstance:
    """A saved building, positioned in world coordinates with an explicit ID."""

    building_id: str
    x: float
    y: float
    facing: str
    road_axis: str
    upper_floors: int
    window_style: int = 0
    roofline: int = 0
    ground_feature: int = 0
    window_layout: str = "two"
    wall_color: str | None = None
    wall_original: bool = False
    wall_phase: int = 0
    manually_edited: bool = False
    corner: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.building_id, str) or not self.building_id.strip():
            raise ValueError("building_id must be a non-empty string")
        _finite_number("x", self.x)
        _finite_number("y", self.y)
        if self.facing not in _CARDINALS:
            raise ValueError("facing must be 'north', 'south', 'east', or 'west'")
        if self.road_axis not in _AXES:
            raise ValueError("road_axis must be 'x' or 'y'")
        if (self.road_axis == "x") != (self.facing in ("north", "south")):
            raise ValueError("road_axis 'x' requires north/south facing; 'y' requires east/west")
        _integer("upper_floors", self.upper_floors)
        for name, maximum in (("window_style", 2), ("roofline", 1),
                              ("ground_feature", 2), ("wall_phase", 2)):
            value = getattr(self, name)
            _integer(name, value)
            if value > maximum:
                raise ValueError(f"{name} must be between 0 and {maximum}")
        if self.window_layout not in ("two", "three"):
            raise ValueError("window_layout must be 'two' or 'three'")
        _validate_color("wall_color", self.wall_color, allow_none=True)
        if type(self.wall_original) is not bool:
            raise ValueError("wall_original must be a bool")
        if type(self.manually_edited) is not bool:
            raise ValueError("manually_edited must be a bool")
        if type(self.corner) is not bool:
            raise ValueError("corner must be a bool")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible mapping containing every instance field."""
        return {field.name: getattr(self, field.name) for field in fields(self)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> BuildingInstance:
        """Decode a building mapping and validate all persisted fields."""
        if not isinstance(value, Mapping):
            raise ValueError("BuildingInstance data must be a mapping")
        allowed = {field.name for field in fields(cls)}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unknown BuildingInstance field(s): {', '.join(sorted(unknown))}")
        try:
            return cls(**dict(value))
        except TypeError as exc:
            raise ValueError(f"Invalid BuildingInstance data: {exc}") from exc


def building_footprint(
    building: BuildingInstance, settings: BuildingSettings
) -> Footprint:
    """Return the axis-aligned ``(left, bottom, right, top)`` ground footprint."""
    if building.corner:
        half_x = half_y = settings.depth / 2.0
    elif building.road_axis == "x":
        half_x, half_y = settings.front_width / 2.0, settings.depth / 2.0
    else:
        half_x, half_y = settings.depth / 2.0, settings.front_width / 2.0
    return (building.x - half_x, building.y - half_y,
            building.x + half_x, building.y + half_y)


def building_facings(building: BuildingInstance) -> tuple[str, ...]:
    """Return the street-facing walls of an ordinary or dual-front corner building."""
    if not building.corner:
        return (building.facing,)
    perpendicular = (("east" if building.x < 0 else "west") if building.road_axis == "x"
                     else ("north" if building.y < 0 else "south"))
    return (building.facing, perpendicular)


def align_to_sidewalk(buildings: Iterable[BuildingInstance],
                      previous: BuildingSettings,
                      settings: BuildingSettings) -> tuple[BuildingInstance, ...]:
    """Align existing buildings to the current road edge without changing designs."""
    previous_edge = previous.road_width / 2 + previous.sidewalk_width
    edge = settings.road_width / 2 + settings.sidewalk_width
    lateral = edge + settings.road_clearance + settings.depth / 2
    corner = edge + settings.road_clearance + settings.depth + settings.front_width / 2
    previous_corner = (previous_edge + previous.road_clearance + previous.depth
                       + previous.front_width / 2)
    delta = corner - previous_corner
    aligned = []
    for building in buildings:
        x, y = building.x, building.y
        if building.corner:
            x, y = math.copysign(lateral, x), math.copysign(lateral, y)
        elif building.road_axis == "y":
            x = -lateral if building.facing == "east" else lateral
            if settings.road_mode == "cross":
                y = math.copysign(max(corner, abs(y) + delta), y)
        else:
            y = -lateral if building.facing == "north" else lateral
            if settings.road_mode == "cross":
                x = math.copysign(max(corner, abs(x) + delta), x)
        aligned.append(replace(building, x=x, y=y))
    return tuple(aligned)


def _overlap(a: Footprint, b: Footprint, *, touching: bool = False) -> bool:
    if touching:
        return a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]
    # Consecutive generated footprints may touch within floating-point rounding.
    return (a[0] < b[2] - _FOOTPRINT_EPSILON and a[2] > b[0] + _FOOTPRINT_EPSILON
            and a[1] < b[3] - _FOOTPRINT_EPSILON and a[3] > b[1] + _FOOTPRINT_EPSILON)


def _stable_digest(seed: int, row: str, position: int, purpose: str) -> str:
    value = f"{seed}\0{row}\0{position}\0{purpose}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def _stable_variant(seed: int, row: str, position: int, purpose: str, count: int) -> int:
    """Choose a repeatable per-building alternative from the generation seed."""
    return int(_stable_digest(seed, row, position, purpose)[:16], 16) % count


def _make_instance(
    settings: BuildingSettings, row: str, position: int,
    x: float, y: float, facing: str, road_axis: str,
) -> BuildingInstance:
    digest = _stable_digest(settings.seed, row, position, "id")
    floors_digest = _stable_digest(settings.seed, row, position, "floors")
    floor_span = settings.max_upper_floors - settings.min_upper_floors + 1
    upper_floors = settings.min_upper_floors + (
        int(floors_digest[:16], 16) % floor_span
    )
    window_layout = ("two", "three")[
        _stable_variant(settings.seed, row, position, "window_layout", 2)
    ]
    return BuildingInstance(
        building_id=f"building-{digest[:20]}",
        x=x,
        y=y,
        facing=facing,
        road_axis=road_axis,
        upper_floors=upper_floors,
        window_style=_stable_variant(settings.seed, row, position, "window_style", 3),
        roofline=_stable_variant(settings.seed, row, position, "roofline", 2),
        ground_feature=_stable_variant(
            settings.seed, row, position, "ground_feature", 3
        ),
        window_layout=window_layout,
        wall_color=_WALL_COLORS[
            _stable_variant(settings.seed, row, position, "wall_color", len(_WALL_COLORS))
        ],
        wall_phase=_stable_variant(settings.seed, row, position, "wall_phase", 3),
        manually_edited=False,
    )


def _single_row(
    settings: BuildingSettings, axis: str, facing: str
) -> list[BuildingInstance]:
    span = settings.front_width + settings.spacing
    lateral = settings.road_width / 2.0 + settings.sidewalk_width + settings.road_clearance
    depth_offset = lateral + settings.depth / 2.0
    outward = -1.0 if facing in ("north", "east") else 1.0
    start = -(settings.count - 1) * span / 2.0
    buildings = []
    row = f"{axis}-{facing}"
    for index in range(settings.count):
        along = start + index * span
        if axis == "x":
            x, y = along, outward * depth_offset
        else:
            x, y = outward * depth_offset, along
        buildings.append(_make_instance(settings, row, index, x, y, facing, axis))
    return buildings


def _cross_arm(
    settings: BuildingSettings, axis: str, facing: str, sign: int
) -> list[BuildingInstance]:
    row_width = settings.front_width
    pitch = row_width + settings.spacing
    lateral = settings.road_width / 2.0 + settings.sidewalk_width + settings.road_clearance
    # Reserve a depth-by-depth square for the dual-front corner building.
    first_center = lateral + settings.depth + row_width / 2.0
    sign_name = "positive" if sign > 0 else "negative"
    row = f"{axis}-{facing}-{sign_name}"
    buildings = []
    for index in range(settings.count):
        along = sign * (first_center + index * pitch)
        if axis == "x":
            x, y = along, (-1.0 if facing == "north" else 1.0) * (
                lateral + settings.depth / 2.0
            )
        else:
            x, y = (-1.0 if facing == "east" else 1.0) * (
                lateral + settings.depth / 2.0
            ), along
        buildings.append(_make_instance(settings, row, index, x, y, facing, axis))
    return buildings


def generate_buildings(settings: BuildingSettings) -> tuple[BuildingInstance, ...]:
    """Generate all rows deterministically, or raise if any placement is invalid.

    Single-road mode makes two rows along ``settings.road_axis``. Cross mode
    makes one finite row segment per side and arm (eight segments total), with
    ``count`` buildings in each segment and four square dual-front corners.
    """
    if not isinstance(settings, BuildingSettings):
        raise TypeError("settings must be a BuildingSettings instance")
    generated: list[BuildingInstance] = []
    if settings.road_mode == "single":
        if settings.road_axis == "x":
            generated.extend(_single_row(settings, "x", "north"))
            generated.extend(_single_row(settings, "x", "south"))
        else:
            generated.extend(_single_row(settings, "y", "east"))
            generated.extend(_single_row(settings, "y", "west"))
    else:
        for axis, directions in (("x", ("north", "south")),
                                 ("y", ("east", "west"))):
            for facing in directions:
                for sign in (-1, 1):
                    generated.extend(_cross_arm(settings, axis, facing, sign))
        offset = (settings.road_width / 2 + settings.sidewalk_width
                  + settings.road_clearance + settings.depth / 2)
        for xsign in (-1, 1):
            for ysign in (-1, 1):
                corner = _make_instance(
                    settings, f"corner-{xsign}-{ysign}", 0,
                    xsign * offset, ysign * offset,
                    "north" if ysign < 0 else "south", "x")
                generated.append(replace(corner, corner=True))
    result = tuple(generated)
    validate_buildings(result, settings)
    return result


def _hits_road(footprint: Footprint, settings: BuildingSettings) -> bool:
    half_strip = settings.road_width / 2.0 + settings.sidewalk_width
    if settings.road_mode == "single":
        axes = (settings.road_axis,)
    else:
        axes = ("x", "y")
    for road_axis in axes:
        if (road_axis == "x" and footprint[1] < half_strip - _FOOTPRINT_EPSILON
                and footprint[3] > -half_strip + _FOOTPRINT_EPSILON):
            return True
        if (road_axis == "y" and footprint[0] < half_strip - _FOOTPRINT_EPSILON
                and footprint[2] > -half_strip + _FOOTPRINT_EPSILON):
            return True
    return False


def validate_buildings(
    buildings: Iterable[BuildingInstance], settings: BuildingSettings
) -> None:
    """Reject duplicate IDs, road/sidewalk intrusions, and footprint overlaps."""
    items = tuple(buildings)
    seen: set[str] = set()
    footprints: list[tuple[BuildingInstance, Footprint]] = []
    for building in items:
        if not isinstance(building, BuildingInstance):
            raise ValueError("buildings must contain only BuildingInstance values")
        if building.building_id in seen:
            raise ValueError(f"Duplicate building_id {building.building_id!r}")
        seen.add(building.building_id)
        if building.corner and settings.road_mode != "cross":
            raise ValueError(f"Corner building {building.building_id!r} requires cross-road mode.")
        if settings.road_mode == "single" and building.road_axis != settings.road_axis:
            raise ValueError(
                f"Building {building.building_id!r} uses road_axis {building.road_axis!r}; "
                f"single-road settings require {settings.road_axis!r}"
            )
        footprint = building_footprint(building, settings)
        if _hits_road(footprint, settings):
            raise ValueError(
                f"Building {building.building_id!r} footprint intersects a road or sidewalk; "
                "move it beyond the road/sidewalk edge"
            )
        expected = (("north" if building.y < 0 else "south") if building.road_axis == "x"
                    else ("east" if building.x < 0 else "west"))
        if building.facing != expected:
            raise ValueError(f"Building {building.building_id!r} must face its adjacent road.")
        for other, other_footprint in footprints:
            if _overlap(footprint, other_footprint):
                raise ValueError(
                    f"Buildings {other.building_id!r} and {building.building_id!r} overlap; "
                    "increase spacing or move one building"
                )
        footprints.append((building, footprint))


def _camera_vector(value: Sequence[float]) -> Point:
    if isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError("camera_to_world_ground must contain exactly two numbers")
    return (_finite_number("camera_to_world_ground[0]", value[0]),
            _finite_number("camera_to_world_ground[1]", value[1]))


def is_cutaway(
    building: BuildingInstance, camera_to_world_ground: Sequence[float]
) -> bool:
    """Whether this building is on the near side of either street it faces.

    A building is cut away when its road-facing direction has a positive dot
    product with the camera-to-world vector. A zero component is the stable
    parallel-angle tie rule: that axis has no cutaway.
    """
    dx, dy = _camera_vector(camera_to_world_ground)
    threshold = 1e-10 * max(1.0, math.hypot(dx, dy))
    return any(fx * dx + fy * dy > threshold
               for fx, fy in (_DIRECTION_VECTORS[facing]
                              for facing in building_facings(building)))


def visible_buildings(
    buildings: Iterable[BuildingInstance],
    camera_to_world_ground: Sequence[float],
) -> tuple[BuildingInstance, ...]:
    """Return visible buildings after independently applying each road cutaway."""
    vector = _camera_vector(camera_to_world_ground)
    return tuple(building for building in buildings if not is_cutaway(building, vector))


def _route_points(route: Iterable[Sequence[float]]) -> tuple[Point, ...]:
    points = []
    try:
        for index, point in enumerate(route):
            if isinstance(point, (str, bytes)) or len(point) != 2:
                raise ValueError(f"route point {index} must contain exactly two numbers")
            points.append((_finite_number(f"route point {index} x", point[0]),
                           _finite_number(f"route point {index} y", point[1])))
    except TypeError as exc:
        raise ValueError("route must be an iterable of (x, y) points") from exc
    if not points:
        raise ValueError("route must contain at least one point")
    return tuple(points)


def find_route_conflicts(
    route: Iterable[Sequence[float]],
    buildings: Iterable[BuildingInstance],
    settings: BuildingSettings,
    *,
    clearance: float = 0.0,
) -> tuple[tuple[str, int], ...]:
    """Return ``(building_id, segment_index)`` conflicts against expanded footprints.

    Clearance expands each footprint by that amount in both ground-plane
    dimensions. A single-point route is checked as a point (segment index 0).
    Pass only currently visible buildings when validating routes for a
    particular camera angle.
    """
    points = _route_points(route)
    clearance = _finite_number("clearance", clearance, minimum=0.0)
    building_items = tuple(buildings)
    segments = tuple(zip(points, points[1:])) or ((points[0], points[0]),)
    conflicts = []
    for building in building_items:
        rect = building_footprint(building, settings)
        expanded = (rect[0] - clearance, rect[1] - clearance,
                    rect[2] + clearance, rect[3] + clearance)
        for segment_index, (start, end) in enumerate(segments):
            if segment_intersects_rectangle(start, end, expanded):
                conflicts.append((building.building_id, segment_index))
    return tuple(conflicts)


def validate_route(
    route: Iterable[Sequence[float]],
    buildings: Iterable[BuildingInstance],
    settings: BuildingSettings,
    *,
    clearance: float = 0.0,
    route_name: str = "route",
) -> None:
    """Raise an actionable ``ValueError`` if a route intersects any building."""
    conflicts = find_route_conflicts(route, buildings, settings, clearance=clearance)
    if conflicts:
        building_id, segment_index = conflicts[0]
        raise ValueError(
            f"{route_name} segment {segment_index} conflicts with building "
            f"{building_id!r}; adjust the route or remove that visible building"
        )


__all__ = [
    "BuildingInstance",
    "BuildingSettings",
    "Footprint",
    "Point",
    "building_footprint",
    "building_facings",
    "find_route_conflicts",
    "generate_buildings",
    "is_cutaway",
    "validate_buildings",
    "validate_route",
    "visible_buildings",
]
