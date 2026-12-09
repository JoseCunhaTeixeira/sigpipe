"""A ground as a full-wave mesh follows it: its boundaries as curves over a span of a line
(`boundaries`) and the top of its half-space there (`half_space_top`), the region each point of it
lies in (`region_indices`), and the material a region holds at points (`region_properties`: shear
and compressional velocities and density).

Each kind of ground gives its own curves; nothing is inferred from sampled columns:

- a column (VelocityModel): its layers' interfaces, flat at their depths under its surface;
- a line's ground (LineGround): the interfaces of the ground each side of its fault holds (of
  the channel's ground and the rest), each smooth where the variation moves it, and the vertical
  lines of the fault, or of the channel's two sides;
- a section (VelocitySection): each column's interfaces over the span it is the nearest, the
  surface stepping from one column's elevation to the next at their middle, and a vertical line
  down from each step (the columns' layers differ across it, whatever the jump);
- a grid (VelocityGrid): its surface alone: its cells are a raster read at each point, no cell's
  edge a boundary;
- a drawn ground (DrawnGround): sigpipe.algorithms.grounds.drawing's.

A region is a layer of a column, of a side of a line's ground, or of a section's column; a drawn
ground's, one of its drawing's regions (or the raster's, where none holds); a grid is one. A
region's material is a function of the point: its layer's velocities times the variation's factor
there, the grid's cell there, a soil's rock physics at the point's depth, on the side of the point
its element lies. Every layer of every ground must hold a density: a full-wave run needs it."""

from itertools import pairwise

import numpy as np

from sigpipe.algorithms.grounds import drawing
from sigpipe.algorithms.grounds.rasters import cell_properties, deepest_change, filled_cells
from sigpipe.objects.grounds.boundaries import Boundaries, Curve
from sigpipe.objects.grounds.drawing import DrawnGround, ModelledGround
from sigpipe.objects.grounds.ground import LateralChange, LineGround
from sigpipe.objects.grounds.velocity_model import (
    BOUNDARY_TOLERANCE_M,
    VelocityGrid,
    VelocityModel,
    VelocitySection,
    layers_at,
)

# A line's variation is sampled this many times for each of its shortest wavelength, at most
# MAX_SAMPLE_COUNT times across a span.
SAMPLES_PER_WAVELENGTH = 24
MAX_SAMPLE_COUNT = 4_000
# Two vertices of a line this close (m) are one, and a vertex this close to the straight line
# between its neighbours is on it; two of a section's columns whose depths and elevations differ by
# less are one ground: what a mesh keeps apart is more than the kernel that cuts it tells apart.
VERTEX_TOLERANCE_M = 1e-6


def boundaries(ground: ModelledGround, start_m: float, end_m: float) -> Boundaries:
    """The boundaries of `ground` over `start_m` to `end_m` (m along the line); ValueError where
    a layer holds no density."""
    match ground:
        case VelocityModel():
            return _column_boundaries(ground, start_m, end_m)
        case LineGround():
            return _line_boundaries(ground, start_m, end_m)
        case VelocitySection():
            return _section_boundaries(ground, start_m, end_m)
        case VelocityGrid():
            return _grid_boundaries(ground, start_m, end_m)
        case DrawnGround():
            return drawing.boundaries(ground, start_m, end_m)


def half_space_top(bounds: Boundaries) -> np.ndarray:
    """The top of the ground's half-space over the span of `bounds` (n, 2: x along the line,
    increasing, and elevation; m): at each x the deepest of its open boundaries there (a closed one
    encloses a body), the surface where none lies there; a step's two ends at one x (a fault's, a
    section's columns'). Where the ground changes below every boundary its mesh follows (a grid's
    cells, read by the point), the elevation below which it no longer changes across the span
    (deepest_elevation_m)."""
    surface_m = bounds.surface.points_m
    followed_m = min(
        float(curve.points_m[:, 1].min()) for curve in (bounds.surface, *bounds.curves)
    )
    if bounds.deepest_elevation_m < followed_m - VERTEX_TOLERANCE_M:
        return np.array(
            [
                [surface_m[0, 0], bounds.deepest_elevation_m],
                [surface_m[-1, 0], bounds.deepest_elevation_m],
            ]
        )
    lines_m = [surface_m, *(curve.points_m for curve in bounds.curves if not curve.closed)]
    breaks_m = np.unique(np.concatenate([line_m[:, 0] for line_m in lines_m]))
    starts_m, ends_m = breaks_m[:-1], breaks_m[1:]
    afters_m = np.full((len(lines_m), starts_m.size), np.inf)  # each line's just after a start
    befores_m = np.full((len(lines_m), ends_m.size), np.inf)  # and just before an end
    for row, line_m in enumerate(lines_m):
        across = (line_m[0, 0] <= starts_m + VERTEX_TOLERANCE_M) & (
            line_m[-1, 0] >= ends_m - VERTEX_TOLERANCE_M
        )
        afters_m[row, across] = _limits(line_m, starts_m[across], right=True)
        befores_m[row, across] = _limits(line_m, ends_m[across], right=False)
    held = np.isfinite(afters_m).any(axis=0)  # not past the surface's ends
    points_m = np.stack(
        (
            np.column_stack((starts_m, afters_m.min(axis=0))),
            np.column_stack((ends_m, befores_m.min(axis=0))),
        ),
        axis=1,
    )[held].reshape(-1, 2)
    kept = np.ones(len(points_m), dtype=bool)
    kept[1:] = (np.diff(points_m, axis=0) != 0).any(axis=1)
    return points_m[kept]


def _limits(line_m: np.ndarray, positions_m: np.ndarray, *, right: bool) -> np.ndarray:
    """The elevations (m) of the line through `line_m` (n, 2, x never decreasing) just after each
    of `positions_m` (m along the line), or just before: where the line steps there, the step's
    last end, or its first."""
    x_m, z_m = line_m.T
    at = (
        np.searchsorted(x_m, positions_m + VERTEX_TOLERANCE_M, side="right") - 1
        if right
        else np.searchsorted(x_m, positions_m - VERTEX_TOLERANCE_M, side="left")
    ).clip(0, len(x_m) - 1)
    on = np.abs(x_m[at] - positions_m) <= VERTEX_TOLERANCE_M
    return np.where(on, z_m[at], np.interp(positions_m, x_m, z_m))


def region_indices(ground: ModelledGround, points_m: np.ndarray) -> np.ndarray:
    """The region each of `points_m` (n, 2: x along the line, elevation; m) lies in (n,)."""
    x_m, z_m = points_m.T
    match ground:
        case VelocityModel():
            layers = layers_at(ground.depths_m, ground.position.z_m - z_m)
            return np.minimum(layers, ground.layer_count - 1)
        case LineGround():
            sides = _sides(ground, x_m)
            layers = np.zeros(x_m.size, dtype=np.int64)
            for side, model in enumerate((ground.left, ground.right)):
                these = sides == side
                thicknesses_m = model.thicknesses_m[None, :]
                if ground.variation is not None:
                    thicknesses_m = thicknesses_m * ground.variation.factors_at(x_m[these])[0].T
                bottoms_m = np.cumsum(thicknesses_m[:, :-1], axis=1)
                layers[these] = (bottoms_m <= -z_m[these][:, None] + BOUNDARY_TOLERANCE_M).sum(
                    axis=1
                )
            return sides * _stride(ground) + layers
        case VelocitySection():
            columns = _nearest_columns(ground, x_m)
            offsets = _offsets(ground)
            layers = np.zeros(x_m.size, dtype=np.int64)
            for column in np.unique(columns):
                model = ground.models[column]
                these = columns == column
                held = layers_at(model.depths_m[:-1], model.position.z_m - z_m[these])
                layers[these] = np.minimum(held, model.layer_count - 1)
            return offsets[columns] + layers
        case VelocityGrid():
            return np.zeros(x_m.size, dtype=np.int64)
        case DrawnGround():
            return drawing.region_indices(ground, points_m)


def region_properties(
    ground: ModelledGround, region: int, points_m: np.ndarray, centers_m: np.ndarray
) -> np.ndarray:
    """The shear velocities, compressional velocities (m/s) and densities (kg/m³) of `region` at
    `points_m` (n, 2: x along the line, elevation; m): (3, n), each point read from the side of
    its element's centre `centers_m` (n, 2): where the ground jumps inside a region (a soil's
    water table or interface), a point on the jump takes the value on its element's side."""
    x_m = points_m[:, 0]
    match ground:
        case VelocityModel():
            return _constants(_densities(ground), region, x_m.size)
        case LineGround():
            side, layer = divmod(region, _stride(ground))
            model = ground.right if side else ground.left
            properties = _constants(_densities(model), layer, x_m.size)
            if ground.variation is not None:
                properties[:2] *= ground.variation.factors_at(x_m)[1][layer]
            return properties
        case VelocitySection():
            column = int(np.searchsorted(_offsets(ground), region, side="right")) - 1
            return _constants(
                _densities(ground.models[column]), region - int(_offsets(ground)[column]), x_m.size
            )
        case VelocityGrid():
            return cell_properties(ground, points_m)
        case DrawnGround():
            return drawing.region_properties(ground, region, points_m, centers_m)


def _column_boundaries(column: VelocityModel, start_m: float, end_m: float) -> Boundaries:
    _densities(column)
    top_m = column.position.z_m
    interfaces_m = top_m - column.depths_m[:-1]
    return Boundaries(
        surface=_straight(start_m, end_m, top_m),
        curves=tuple(_straight(start_m, end_m, z_m) for z_m in interfaces_m.tolist()),
        verticals_m=np.zeros((0, 2)),
        deepest_elevation_m=float(min(interfaces_m.min(initial=top_m), top_m)),
    )


def _line_boundaries(ground: LineGround, start_m: float, end_m: float) -> Boundaries:
    _densities(ground.left)
    _densities(ground.right)
    changes_m = {
        LateralChange.NONE: (),
        LateralChange.VARYING: (),
        LateralChange.FAULT: (ground.change_start_m,),
        LateralChange.CHANNEL: (ground.change_start_m, ground.change_end_m),
    }[ground.change]
    cuts_m = sorted({x_m for x_m in changes_m if start_m < x_m < end_m})
    edges_m = [start_m, *cuts_m, end_m]
    curves: list[Curve] = []
    for left_m, right_m in pairwise(edges_m):
        side = int(_sides(ground, np.array([(left_m + right_m) / 2]))[0])
        model = ground.right if side else ground.left
        layer_count = model.layer_count
        if ground.variation is None:
            curves += [
                _straight(left_m, right_m, -float(depth_m)) for depth_m in model.depths_m[:-1]
            ]
            continue
        wavelengths_m = [
            wavelength_m
            for curve in (*ground.variation.thickness_curves, *ground.variation.velocity_curves)
            for wavelength_m, _, _ in curve[1]
        ]
        count = min(
            MAX_SAMPLE_COUNT,
            max(2, int(np.ceil((right_m - left_m) * SAMPLES_PER_WAVELENGTH / min(wavelengths_m)))),
        )
        positions_m = np.linspace(left_m, right_m, count)
        thicknesses_m = model.thicknesses_m[:, None] * ground.variation.factors_at(positions_m)[0]
        bottoms_m = np.cumsum(thicknesses_m, axis=0)[: layer_count - 1]
        curves += [
            Curve(points_m=np.column_stack((positions_m, -bottoms_m[layer])), smooth=True)
            for layer in range(layer_count - 1)
        ]
    deepest_m = min((float(curve.points_m[:, 1].min()) for curve in curves), default=0.0)
    return Boundaries(
        surface=_straight(start_m, end_m, 0.0),
        curves=tuple(curves),
        verticals_m=np.array([(x_m, 0.0) for x_m in cuts_m]).reshape(-1, 2),
        deepest_elevation_m=min(deepest_m, 0.0),
    )


def _section_boundaries(section: VelocitySection, start_m: float, end_m: float) -> Boundaries:
    for model in section.models:
        _densities(model)
    middles_m = _middles(section)
    elevations_m = section.ground_elevations_m
    kept = [
        i
        for i, middle_m in enumerate(middles_m.tolist())
        if start_m < middle_m < end_m and _differ(section, i)
    ]
    edges_m = np.array([start_m, *middles_m[kept].tolist(), end_m])
    columns = _nearest_columns(section, (edges_m[:-1] + edges_m[1:]) / 2)
    points: list[tuple[float, float]] = []
    curves: list[Curve] = []
    for column, left_m, right_m in zip(columns.tolist(), edges_m[:-1], edges_m[1:], strict=True):
        top_m = float(elevations_m[column])
        points += [(float(left_m), top_m), (float(right_m), top_m)]
        curves += [
            _straight(float(left_m), float(right_m), top_m - float(depth_m))
            for depth_m in section.models[column].depths_m[:-1]
        ]
    # A vertical goes down from the lower top of the two columns, from the first one's where they
    # differ by a tolerance's worth at most (the surface has one vertex there).
    steps = np.abs(elevations_m[:-1] - elevations_m[1:]) > VERTEX_TOLERANCE_M
    tops_m = np.where(steps, np.minimum(elevations_m[:-1], elevations_m[1:]), elevations_m[:-1])
    deepest_m = min((float(curve.points_m[:, 1].min()) for curve in curves), default=0.0)
    return Boundaries(
        surface=Curve(points_m=_simplified(np.array(points))),
        curves=tuple(curves),
        verticals_m=np.column_stack((middles_m[kept], tops_m[kept])),
        deepest_elevation_m=min(deepest_m, float(elevations_m.min())),
    )


def _differ(section: VelocitySection, i: int) -> bool:
    """Whether the columns `i` and `i` + 1 of `section` are two grounds: they differ in their
    layers' velocities or densities, or by more than VERTEX_TOLERANCE_M in a depth or in the
    elevation of their top."""
    left, right = section.models[i], section.models[i + 1]
    return not (
        left.layer_count == right.layer_count
        and np.array_equal(left.shear_velocities_m_per_s, right.shear_velocities_m_per_s)
        and np.array_equal(
            left.compressional_velocities_m_per_s, right.compressional_velocities_m_per_s
        )
        and np.array_equal(left.densities_kg_per_m3, right.densities_kg_per_m3)  # pyright: ignore[reportArgumentType]
        and np.allclose(left.thicknesses_m, right.thicknesses_m, rtol=0.0, atol=VERTEX_TOLERANCE_M)
        and abs(left.position.z_m - right.position.z_m) <= VERTEX_TOLERANCE_M
    )


def _grid_boundaries(grid: VelocityGrid, start_m: float, end_m: float) -> Boundaries:
    filled_cells(grid)
    order = np.argsort(grid.positions_m, kind="stable")
    positions_m, ground_m = grid.positions_m[order], grid.ground_elevations_m[order]
    inside = (positions_m > start_m) & (positions_m < end_m)
    surface_positions_m = np.concatenate(([start_m], positions_m[inside], [end_m]))
    surface_m = np.interp(surface_positions_m, positions_m, ground_m)
    return Boundaries(
        surface=Curve(points_m=_simplified(np.column_stack((surface_positions_m, surface_m)))),
        curves=(),
        verticals_m=np.zeros((0, 2)),
        deepest_elevation_m=deepest_change(grid),
    )


def _straight(start_m: float, end_m: float, elevation_m: float) -> Curve:
    """The horizontal line at `elevation_m` from `start_m` to `end_m`."""
    return Curve(points_m=np.array([[start_m, elevation_m], [end_m, elevation_m]]))


def _simplified(points_m: np.ndarray) -> np.ndarray:
    """`points_m` (n, 2) of a line without the vertices that repeat the one before or lie on the
    straight line between their neighbours."""
    kept = [points_m[0]]
    for point_m, next_m in pairwise(points_m[1:]):
        if np.hypot(*(point_m - kept[-1])) <= VERTEX_TOLERANCE_M:
            continue
        before, after = point_m - kept[-1], next_m - point_m
        if (
            abs(before[0] * after[1] - before[1] * after[0])
            <= VERTEX_TOLERANCE_M * max(1.0, float(np.hypot(*before) * np.hypot(*after)))
            and float(before @ after) > 0
        ):
            continue
        kept.append(point_m)
    if np.hypot(*(points_m[-1] - kept[-1])) > VERTEX_TOLERANCE_M or len(kept) == 1:
        kept.append(points_m[-1])
    return np.array(kept)


def _densities(model: VelocityModel) -> VelocityModel:
    """`model`, ValueError where it holds no densities: a full-wave mesh needs them, its waves'
    amplitudes following the densities themselves."""
    if model.densities_kg_per_m3 is None:
        raise ValueError(
            f"the ground's column at {model.position.x_m:g} m holds no densities: a full-wave mesh "
            "needs them, its waves' amplitudes following the densities themselves"
        )
    return model


def _constants(model: VelocityModel, layer: int, count: int) -> np.ndarray:
    """The shear and compressional velocities and the density of `model`'s `layer`, `count` times
    (3, count)."""
    assert model.densities_kg_per_m3 is not None  # _densities checked it
    return np.tile(
        np.array(
            [
                model.shear_velocities_m_per_s[layer],
                model.compressional_velocities_m_per_s[layer],
                model.densities_kg_per_m3[layer],
            ]
        )[:, None],
        (1, count),
    )


def _sides(ground: LineGround, x_m: np.ndarray) -> np.ndarray:
    """Which of its two grounds (0 left, 1 right) holds each of `x_m`."""
    match ground.change:
        case LateralChange.FAULT:
            return (x_m >= ground.change_start_m).astype(np.int64)
        case LateralChange.CHANNEL:
            return ((x_m >= ground.change_start_m) & (x_m <= ground.change_end_m)).astype(np.int64)
        case LateralChange.NONE | LateralChange.VARYING:
            return np.zeros(x_m.size, dtype=np.int64)


def _stride(ground: LineGround) -> int:
    """The region numbers each of a line's two grounds takes: the most layers either holds."""
    return max(ground.left.layer_count, ground.right.layer_count)


def _middles(section: VelocitySection) -> np.ndarray:
    """Where a section's nearest column changes, between each two: half way."""
    return (section.positions_m[:-1] + section.positions_m[1:]) / 2


def _nearest_columns(section: VelocitySection, x_m: np.ndarray) -> np.ndarray:
    """Each of `x_m`'s nearest column (the first of a tie), the first of the columns that are one
    ground with it (_differ): where they are equal, there is no boundary between them."""
    firsts = np.maximum.accumulate(
        np.concatenate(
            (
                [0],
                np.where(
                    [_differ(section, i) for i in range(len(section.models) - 1)],
                    np.arange(1, len(section.models)),
                    0,
                ),
            )
        )
    )
    return firsts[np.searchsorted(_middles(section), x_m, side="left")]


def _offsets(section: VelocitySection) -> np.ndarray:
    """The index of each column's first layer among the section's layers."""
    return np.concatenate(([0], np.cumsum([model.layer_count for model in section.models])[:-1]))
