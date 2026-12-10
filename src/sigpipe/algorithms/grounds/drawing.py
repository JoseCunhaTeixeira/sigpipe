"""A drawn section (objects.grounds.drawing's Drawing) painted on a grid, and each region's curve as
drawn, which is the ground's own.

- A curve is sampled every CURVE_SAMPLE_STEP_IN_CELLS of a cell's smaller side, through its
  points: a body holds what its sampled outline holds, so that the drawing is the ground. A body
  is even-odd: its top and left edges in it, its bottom and right ones not.
- A sample of the grid (sigpipe's ground_grid's: each holds the cell under it) is the first
  region's holding it, else the background's; above the surface (None: the section's top) it is
  air. One below the surface that no region nor the background holds is empty, and a drawing
  with an empty cell gives no grid. The grid's ground is the surface's elevation at each of its
  positions.
- An elastic region's sample, or the background's, is its values.
- A soil's sample is its column's rock physics' (sigpipe's rock_physics: van Genuchten's
  saturation, Hertz-Mindlin's frame, Biot-Gassmann's velocities) at the middle of its cell, in
  its column: the column's samples from its surface down to its deepest soil, each its soil,
  else (an elastic region's, the background's) the soil above it, else below, for the soils'
  stress and saturation; the water table's depth under the surface there, the soils carried
  down to it where it lies deeper. The water table lies under the surface and is no steeper than
  MAX_WATER_TABLE_SLOPE_RATIO anywhere (the rock physics takes each column hydrostatic, as a
  gently sloping table is).
- A drawing as a ground a full-wave mesh follows (a DrawnGround): `boundaries` its regions'
  outlines, its surface and its water table; `region_indices` the first region holding a point,
  else the painted grid's (the drawing's background, and what lies past its span and under its
  depth); `region_properties` an elastic region's values, a soil's rock physics at the point's
  depth under the surface (`soil_values`: each column's at its position to a
  SOIL_COLUMNS_PER_CELL-th of a cell, as painted's are), the grid's cell."""

import math
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from sigpipe.algorithms.grounds.rasters import cell_properties, deepest_change
from sigpipe.algorithms.grounds.rock_physics import rock_physics
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.boundaries import Boundaries, BoundaryCurve
from sigpipe.objects.grounds.drawing import (
    AnyRegion,
    Body,
    Circle,
    Drawing,
    DrawnGround,
    Ellipse,
    Layer,
    Point,
    Rectangle,
    SectionCurve,
    WaterTable,
)
from sigpipe.objects.grounds.petro_model import PetroModel, Soil
from sigpipe.objects.grounds.rock_physics import SOIL_DEPTH_STEP_M
from sigpipe.objects.grounds.velocity_model import Elastic, VelocityGrid, steps_at

# A curve's samples apart, at most, in cells (the smaller side of one).
CURVE_SAMPLE_STEP_IN_CELLS = 0.1
# The steepest a water table may slope (1 in 4): the rock physics takes each column hydrostatic,
# as a gently sloping table (Dupuit's) is.
MAX_WATER_TABLE_SLOPE_RATIO = 0.25
# A slope this close over MAX_WATER_TABLE_SLOPE_RATIO is it: a drawn curve's rounding.
WATER_TABLE_SLOPE_MARGIN = 1e-9
# A soil's columns are read this many to a cell across, at any point (soil_values), and the rock
# physics sampled every SOIL_DEPTH_STEP_M (m) down.
SOIL_COLUMNS_PER_CELL = 4
# A spline a mesh follows runs through this many of its curve's samples at most.
MAX_SPLINE_POINT_COUNT = 400


def axes(drawing: Drawing) -> tuple[np.ndarray, np.ndarray]:
    """The positions of the drawing's grid (m: a cell apart from the span's start, to its end at
    most) and its elevations (m: from 0 down, a cell apart, as sigpipe's ground_grid's)."""
    (start_m, end_m), (across_m, down_m) = drawing.span_m, drawing.cell_m
    count = int(steps_at(end_m - start_m, across_m)) + 1
    return start_m + across_m * np.arange(count), -down_m * np.arange(
        round(drawing.depth_m / down_m)
    )


def drawn_curve(region: AnyRegion | SectionCurve, drawing: Drawing) -> np.ndarray:
    """`region`'s curve as drawn (points, 2: x and depth; m), through its points and sampled
    every CURVE_SAMPLE_STEP_IN_CELLS of a cell at most: a layer's base or a curve across the span
    (from its start to its end, flat past its points), or a body's outline, closed (its first
    point not repeated)."""
    step_m = CURVE_SAMPLE_STEP_IN_CELLS * min(drawing.cell_m)
    match region:
        case Layer() | SectionCurve():
            start_m, end_m = drawing.span_m
            given_m = np.array(region.points_m)
            inside_m = given_m[(given_m[:, 0] > start_m) & (given_m[:, 0] < end_m), 0]
            positions_m = np.array([start_m, *inside_m, end_m])
            if region.smooth:
                positions_m = _along(positions_m, step_m)
            return np.column_stack((positions_m, _base_depths_m(region, positions_m)))
        case Body(smooth=True):
            return _catmull_rom(np.array(region.points_m), step_m)
        case Body():
            return np.array(region.points_m, dtype=float)
        case Circle() | Ellipse():
            a_m, b_m = (region.radius_m,) * 2 if isinstance(region, Circle) else region.radii_m
            angle_degrees = 0.0 if isinstance(region, Circle) else region.angle_degrees
            count = max(16, math.ceil(2 * math.pi * max(a_m, b_m) / step_m))
            turns = np.linspace(0.0, 2 * math.pi, count, endpoint=False)
            return _placed(
                np.column_stack((a_m * np.cos(turns), b_m * np.sin(turns))),
                region.center_m,
                angle_degrees,
            )
        case Rectangle():
            half_width_m, half_height_m = region.size_m[0] / 2, region.size_m[1] / 2
            corners_m = np.array(
                [
                    (-half_width_m, -half_height_m),
                    (half_width_m, -half_height_m),
                    (half_width_m, half_height_m),
                    (-half_width_m, half_height_m),
                ]
            )
            return _placed(corners_m, region.center_m, region.angle_degrees)


def holds(
    region: AnyRegion, drawing: Drawing, positions_m: np.ndarray, depths_m: np.ndarray
) -> np.ndarray:
    """Whether `region`, drawn on `drawing`, holds the sample at each of `positions_m` (m along the
    line) and `depths_m` (m down): (positions, depths) booleans."""
    if isinstance(region, Layer):
        return depths_m[None, :] < _base_depths_m(region, positions_m)[:, None]
    outline_m = drawn_curve(region, drawing)
    inside = np.zeros((positions_m.size, depths_m.size), dtype=bool)
    (left_m, top_m), (right_m, bottom_m) = outline_m.min(axis=0), outline_m.max(axis=0)
    across = (positions_m >= left_m) & (positions_m <= right_m)
    for j in np.flatnonzero((depths_m >= top_m) & (depths_m <= bottom_m)):
        at_m = np.sort(_crossings(outline_m, float(depths_m[j])))
        beyond = at_m.size - np.searchsorted(at_m, positions_m[across], side="right")
        inside[across, j] = beyond % 2 == 1  # a ray along x from a sample crosses it so often
    return inside


def holds_points(
    region: AnyRegion, drawing: Drawing, positions_m: np.ndarray, depths_m: np.ndarray
) -> np.ndarray:
    """Whether `region`, drawn on `drawing`, holds each point at `positions_m` (m along the line)
    and `depths_m` (m down), as `holds` has it: booleans (points)."""
    if isinstance(region, Layer):
        return depths_m < _base_depths_m(region, positions_m)
    outline_m = drawn_curve(region, drawing)
    return np.array(
        [
            (_crossings(outline_m, float(depth_m)) > position_m).sum() % 2 == 1
            for position_m, depth_m in zip(positions_m.tolist(), depths_m.tolist(), strict=True)
        ],
        dtype=bool,
    )


def _crossings(outline_m: np.ndarray, depth_m: float) -> np.ndarray:
    """Where (m along the line) the edges of the closed `outline_m` (points, 2: x and depth) cross
    the depth `depth_m`: the edges one end of which lies deeper than it and the other not."""
    x0_m, z0_m = outline_m.T
    x1_m, z1_m = np.roll(outline_m, -1, axis=0).T
    crossed = (z0_m > depth_m) != (z1_m > depth_m)
    return (
        x0_m[crossed] + (depth_m - z0_m[crossed]) * (x1_m - x0_m)[crossed] / (z1_m - z0_m)[crossed]
    )


def background_cells(drawing: Drawing, folder: Path) -> np.ndarray | None:
    """The background's cells on the drawing's grid, as painted's, its file read in `folder`
    where its path is relative; None without a background. ValueError for a background without
    densities: the cells' waves follow them."""
    file = drawing.background
    if file is None:
        return None
    positions_m, _ = axes(drawing)
    ground = file.replace(path=(folder / file.path).resolve()).read()
    grid = ground_grid(ground, positions_m, drawing.cell_m[1], drawing.depth_m)
    assert grid.compressional_velocities_m_per_s is not None  # ground_grid samples them
    if grid.densities_kg_per_m3 is None:
        raise ValueError(f"the background {file.path} holds no densities, and the cells need them")
    return np.stack(
        (
            grid.shear_velocities_m_per_s,
            grid.compressional_velocities_m_per_s,
            grid.densities_kg_per_m3,
        )
    )


def painted(drawing: Drawing, under: np.ndarray | None) -> np.ndarray:
    """The drawing's cells (3, positions, elevations: each sample's shear and compressional
    velocities and density): the first region's holding it, else `under`'s (background_cells';
    None: no background), NaN where neither holds it and above the surface. ValueError where the
    water table is too steep or not under the surface (check_water_table)."""
    positions_m, elevations_m = axes(drawing)
    cells = (
        np.full((3, positions_m.size, elevations_m.size), np.nan) if under is None else under.copy()
    )
    owner = _owners(drawing, positions_m)
    soil = np.zeros(owner.shape, dtype=bool)
    for region_index, region in enumerate(drawing.regions):
        match region.material:
            case Elastic(
                shear_velocity_m_per_s=shear_velocity_m_per_s,
                compressional_velocity_m_per_s=compressional_velocity_m_per_s,
                density_kg_per_m3=density_kg_per_m3,
            ):
                cells[:, owner == region_index] = [
                    [shear_velocity_m_per_s],
                    [compressional_velocity_m_per_s],
                    [density_kg_per_m3],
                ]
            case Soil():
                soil |= owner == region_index
    if drawing.water_table is not None:
        check_water_table(drawing)
        if soil.any():
            cells[:, soil] = _soil_cells(drawing, owner, drawing.water_table)[:, soil]
    cells[:, _air(drawing)] = np.nan
    return cells


def check_water_table(drawing: Drawing) -> None:
    """ValueError where the water table of `drawing` slopes more than MAX_WATER_TABLE_SLOPE_RATIO
    (the rock physics takes each column hydrostatic, as a gently sloping table is) or is not under
    the surface; nothing where it has none."""
    if drawing.water_table is None:
        return
    positions_m, depths_m = drawn_curve(drawing.water_table, drawing).T
    slopes = np.abs(np.diff(depths_m) / np.diff(positions_m))
    steepest = int(np.argmax(slopes))
    if slopes[steepest] > MAX_WATER_TABLE_SLOPE_RATIO + WATER_TABLE_SLOPE_MARGIN:
        raise ValueError(
            f"A water table slopes 1 in 4 at most (the rock physics takes each column "
            f"hydrostatic, as a gently sloping table is), got {slopes[steepest]:.2g} at "
            f"x = {positions_m[steepest]:g} m"
        )
    surface_depths_m = _surface_depths_m(drawing, positions_m)
    if (above := np.flatnonzero(depths_m <= surface_depths_m)).size:
        raise ValueError(
            f"The water table must lie under the surface, got it at or above it at "
            f"x = {positions_m[above[0]]:g} m"
        )


def empty_cells(drawing: Drawing, cells: np.ndarray) -> str | None:
    """What `cells` (painted's) leave empty below the surface, their count and extent; None where
    none is."""
    empty = np.isnan(cells[0]) & ~_air(drawing)
    if not empty.any():
        return None
    positions_m, elevations_m = axes(drawing)
    across, down = np.nonzero(empty)
    empty_positions_m, empty_depths_m = positions_m[across], -elevations_m[down]
    return (
        f"{int(empty.sum()):_} cells hold no region (x {empty_positions_m.min():g} to "
        f"{empty_positions_m.max():g} m, depth {empty_depths_m.min():g} to "
        f"{empty_depths_m.max():g} m): a layer down to the section's bottom fills them"
    )


def cells_grid(drawing: Drawing, cells: np.ndarray) -> VelocityGrid:
    """`cells` (painted's) as the drawing's grid, as sigpipe's ground_grid makes a ground's, with
    no spread (None: a truth has none). ValueError where a cell is empty (empty_cells)."""
    if (empty := empty_cells(drawing, cells)) is not None:
        raise ValueError(empty)
    positions_m, elevations_m = axes(drawing)
    shear_velocities_m_per_s, compressional_velocities_m_per_s, densities_kg_per_m3 = cells
    surface_depths_m = _surface_depths_m(drawing, positions_m)
    return VelocityGrid(
        positions_m=positions_m,
        elevations_m=elevations_m,
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        ground_elevations_m=0.0 - surface_depths_m,
        floor_elevations_m=np.full(positions_m.size, elevations_m[-1]),
        compressional_velocities_m_per_s=compressional_velocities_m_per_s,
        densities_kg_per_m3=densities_kg_per_m3,
    )


def drawing_grid(drawing: Drawing, folder: Path) -> VelocityGrid:
    """The drawing's grid, its background's file read in `folder` (cells_grid's refusal)."""
    return cells_grid(drawing, painted(drawing, background_cells(drawing, folder)))


def drawn_ground(drawing: Drawing, folder: Path) -> DrawnGround:
    """The drawing as a ground: `drawing` and the grid it paints (drawing_grid: the background's
    file read in `folder`; its refusal)."""
    return DrawnGround(drawing=drawing, grid=drawing_grid(drawing, folder))


def boundaries(ground: DrawnGround, start_m: float, end_m: float) -> Boundaries:
    """The boundaries of the drawn `ground` over `start_m` to `end_m` (m along the line): each
    region's outline as drawn (a layer's base across the span, a body's outline closed), the water
    table across, and the surface (the line at elevation 0 where it has none); each line across
    flat past the drawing's span, and each smooth one a spline through its samples
    (MAX_SPLINE_POINT_COUNT at most) but a line of one point, straight. A mesh follows what the
    drawing says; the ground below its last region, and what no region holds, is its painted
    grid's."""
    drawing = ground.drawing
    curves = [
        _across(region, drawing, start_m, end_m)
        if isinstance(region, Layer)
        else _outline(region, drawing)
        for region in drawing.regions
    ]
    if drawing.water_table is not None:
        curves.append(_across(drawing.water_table, drawing, start_m, end_m))
    surface = (
        BoundaryCurve(points_m=np.array([[start_m, 0.0], [end_m, 0.0]]))
        if drawing.surface is None
        else _across(drawing.surface, drawing, start_m, end_m)
    )
    deepest_m = min(
        deepest_change(ground.grid),
        float(surface.points_m[:, 1].min()),
        *(float(curve.points_m[:, 1].min()) for curve in curves),
    )
    return Boundaries(
        surface=surface,
        curves=tuple(curves),
        verticals_m=np.zeros((0, 2)),
        deepest_elevation_m=deepest_m,
    )


def region_indices(ground: DrawnGround, points_m: np.ndarray) -> np.ndarray:
    """The region of the drawn `ground` each of `points_m` (n, 2: x along the line, elevation; m)
    lies in: the first of the drawing's regions that holds it, else the painted grid's (the number
    of regions)."""
    drawing = ground.drawing
    positions_m, depths_m = points_m[:, 0], -points_m[:, 1]
    found = np.full(positions_m.size, len(drawing.regions))
    for region_index, region in reversed(list(enumerate(drawing.regions))):
        found[holds_points(region, drawing, positions_m, depths_m)] = region_index
    return found


def region_properties(
    ground: DrawnGround, region: int, points_m: np.ndarray, centers_m: np.ndarray
) -> np.ndarray:
    """The shear and compressional velocities (m/s) and the density (kg/m³) of `region` of the
    drawn `ground` at `points_m` (n, 2: x along the line, elevation; m): (3, n). An elastic
    region's are its own, a soil's the rock physics' at the point (soil_values), read
    SOIL_DEPTH_STEP_M toward its element's center `centers_m` (n, 2): the rock physics jumps at the
    water table and between soils from one of its samples to the next, and a point on one takes the
    value on its element's side; where no soil lies near its columns, the painted grid's cell
    there. The painted grid's are those of its cell there (region: the number of regions)."""
    drawing = ground.drawing
    if region == len(drawing.regions):
        return cell_properties(ground.grid, points_m)
    match drawing.regions[region].material:
        case Elastic(
            shear_velocity_m_per_s=shear_velocity_m_per_s,
            compressional_velocity_m_per_s=compressional_velocity_m_per_s,
            density_kg_per_m3=density_kg_per_m3,
        ):
            return np.tile(
                np.array(
                    [shear_velocity_m_per_s, compressional_velocity_m_per_s, density_kg_per_m3]
                )[:, None],
                (1, points_m.shape[0]),
            )
        case Soil():
            depths_m = -points_m[:, 1]
            inward_m = np.sign(-centers_m[:, 1] - depths_m) * SOIL_DEPTH_STEP_M
            found = soil_values(drawing, points_m[:, 0], depths_m + inward_m)
            none = np.isnan(found[0])  # no soil near the point's columns: the painted grid's cell
            found[:, none] = cell_properties(ground.grid, points_m[none])
            return found


def _across(
    line: Layer | SectionCurve, drawing: Drawing, start_m: float, end_m: float
) -> BoundaryCurve:
    """`line` (a layer's base, the surface, the water table) as a curve from `start_m` to `end_m`
    (m along the line), flat past its points."""
    smooth = line.smooth and len(line.points_m) > 1
    points_m = drawn_curve(line.replace(smooth=smooth), drawing)
    inside = (points_m[:, 0] > start_m) & (points_m[:, 0] < end_m)
    positions_m = np.concatenate(([start_m], points_m[inside, 0], [end_m]))
    depths_m = np.interp(positions_m, points_m[:, 0], points_m[:, 1])
    points_m = np.column_stack((positions_m, -depths_m))
    return BoundaryCurve(
        points_m=_thinned(points_m, closed=False) if smooth else points_m, smooth=smooth
    )


def _outline(region: Body | Circle | Ellipse | Rectangle, drawing: Drawing) -> BoundaryCurve:
    """The closed curve of `region`'s outline as drawn."""
    outline_m = drawn_curve(region, drawing)
    smooth = isinstance(region, Circle | Ellipse) or (isinstance(region, Body) and region.smooth)
    points_m = np.column_stack((outline_m[:, 0], -outline_m[:, 1]))
    return BoundaryCurve(
        points_m=_thinned(points_m, closed=True) if smooth else points_m, smooth=smooth, closed=True
    )


def _thinned(points_m: np.ndarray, *, closed: bool) -> np.ndarray:
    """`points_m` (n, 2) of a smooth line, at most MAX_SPLINE_POINT_COUNT of them evenly by index
    (its ends kept if it is open)."""
    if len(points_m) <= MAX_SPLINE_POINT_COUNT:
        return points_m
    kept = np.linspace(
        0, len(points_m) - (0 if closed else 1), MAX_SPLINE_POINT_COUNT, endpoint=not closed
    )
    return points_m[np.unique(np.round(kept).astype(np.int64) % len(points_m))]


def _base_depths_m(line: Layer | SectionCurve, positions_m: np.ndarray) -> np.ndarray:
    """The depth (m) of `line` (a layer's base, a curve) at `positions_m` (m): flat past its
    points."""
    given_m = np.array(line.points_m)
    if not line.smooth or len(given_m) < 2:
        return np.interp(positions_m, given_m[:, 0], given_m[:, 1])
    inside_m = np.clip(positions_m, given_m[0, 0], given_m[-1, 0])
    smooth_m = PchipInterpolator(given_m[:, 0], given_m[:, 1])(inside_m)
    return np.where(positions_m >= given_m[-1, 0], given_m[-1, 1], smooth_m)  # its last point's


def _owners(drawing: Drawing, positions_m: np.ndarray) -> np.ndarray:
    """The region holding each sample of the columns at `positions_m` (m), down the drawing's
    elevations (positions, elevations; -1: none)."""
    _, elevations_m = axes(drawing)
    owner = np.full((positions_m.size, elevations_m.size), -1)
    for region_index, region in reversed(list(enumerate(drawing.regions))):
        owner[holds(region, drawing, positions_m, -elevations_m)] = region_index
    return owner


def _soil_cells(drawing: Drawing, owner: np.ndarray, table: WaterTable) -> np.ndarray:
    """The soils' samples (3, positions, elevations: shear and compressional velocities,
    density; NaN where no soil holds one), each column's rock physics under `table` (the module
    says how); `owner`: the region holding each sample (-1 none)."""
    positions_m, elevations_m = axes(drawing)
    down_m = drawing.cell_m[1]
    surface_depths_m = _surface_depths_m(drawing, positions_m)
    water_table_depths_m = _base_depths_m(table, positions_m)
    depths_m = -elevations_m
    found = np.full((3, *owner.shape), np.nan)
    for i in range(positions_m.size):
        column = _soil_column(
            drawing, owner[i], float(surface_depths_m[i]), float(water_table_depths_m[i])
        )
        if column is None:
            continue
        held, profile_depths_m, profile = column
        middles_m = depths_m[held] + down_m / 2 - surface_depths_m[i]
        for row in range(3):
            found[row, i, held] = np.interp(middles_m, profile_depths_m, profile[row])
    return found


def soil_values(drawing: Drawing, positions_m: np.ndarray, depths_m: np.ndarray) -> np.ndarray:
    """The soils' shear and compressional velocities (m/s) and densities (kg/m³) at the points
    at `positions_m` (m along the line) and `depths_m` (m down): (3, points), each point's
    column's rock physics at its depth under the surface, the columns read every
    1 / SOIL_COLUMNS_PER_CELL of a cell across (as painted's, which they are at its cells'
    positions). A point whose column holds no soil takes the nearest column's that does, within
    two columns; NaN where none does. A drawing's soils need a water table."""
    quantum_m = drawing.cell_m[0] / SOIL_COLUMNS_PER_CELL
    found = np.full((3, positions_m.size), np.nan)
    for shift in (0, 1, -1, 2, -2):
        missing = np.flatnonzero(np.isnan(found[0]))
        if not missing.size:
            break
        found[:, missing] = _soil_values_in_columns(
            drawing, positions_m[missing] + shift * quantum_m, depths_m[missing]
        )
    return found


def _soil_values_in_columns(
    drawing: Drawing, positions_m: np.ndarray, depths_m: np.ndarray
) -> np.ndarray:
    """soil_values' at the columns nearest `positions_m` (a column every 1 / SOIL_COLUMNS_PER_CELL
    of a cell from the span's start): NaN where a column holds no soil."""
    assert drawing.water_table is not None  # a soil needs one (Drawing)
    start_m, across_m = drawing.span_m[0], drawing.cell_m[0] / SOIL_COLUMNS_PER_CELL
    columns_m, column_of = np.unique(
        start_m + np.round((positions_m - start_m) / across_m) * across_m, return_inverse=True
    )
    owner = _owners(drawing, columns_m)
    surface_depths_m = _surface_depths_m(drawing, columns_m)
    water_table_depths_m = _base_depths_m(drawing.water_table, columns_m)
    # The points by column, in their order: column i's from starts[i] to starts[i + 1].
    by_column = np.argsort(column_of, kind="stable")
    starts = np.searchsorted(column_of[by_column], np.arange(columns_m.size + 1))
    found = np.full((3, positions_m.size), np.nan)
    for i in range(columns_m.size):
        column = _soil_column(
            drawing, owner[i], float(surface_depths_m[i]), float(water_table_depths_m[i])
        )
        if column is None:
            continue
        _, profile_depths_m, profile = column
        these = by_column[starts[i] : starts[i + 1]]
        for row in range(3):
            found[row, these] = np.interp(
                depths_m[these] - surface_depths_m[i], profile_depths_m, profile[row]
            )
    return found


def _soil_column(
    drawing: Drawing, owner: np.ndarray, surface_depth_m: float, water_table_depth_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The rock physics of the soils down a column whose samples' regions are `owner` (the
    drawing's elevations; -1 none), its surface `surface_depth_m` (m) and its water table
    `water_table_depth_m` (m) down from elevation 0: the samples a soil holds (indices of the
    drawing's elevations), the profile's depths (m under the surface) and its shear and
    compressional velocities and density (3, depths); None where no soil holds one."""
    down_m = drawing.cell_m[1]
    soils_of = {
        region_index: region.material
        for region_index, region in enumerate(drawing.regions)
        if isinstance(region.material, Soil)
    }
    depths_m = -axes(drawing)[1]
    # Under the surface, a sample on it too.
    below_surface = np.flatnonzero(depths_m >= surface_depth_m)
    column = owner[below_surface]
    is_soil = np.isin(column, list(soils_of))
    held = np.flatnonzero(is_soil)
    if not held.size:
        return None
    above = np.maximum.accumulate(np.where(is_soil, np.arange(column.size), -1))
    soils = column[np.where(above >= 0, above, held[0])][: held[-1] + 1]  # each its soil
    kinds = [soils_of[index] for index in soils.tolist()]
    starts = [j for j in range(len(kinds)) if j == 0 or kinds[j] != kinds[j - 1]]
    thicknesses_m = (np.diff([*starts, len(kinds)]) * down_m).tolist()
    # up to the surface
    thicknesses_m[0] += float(depths_m[below_surface[0]] - surface_depth_m)
    table_depth_m = water_table_depth_m - surface_depth_m
    if table_depth_m > sum(thicknesses_m):  # carried down past the table
        thicknesses_m[-1] += table_depth_m - sum(thicknesses_m) + down_m
    profile_depths_m, profile = _profile(
        tuple(kinds[j] for j in starts), tuple(thicknesses_m), table_depth_m
    )
    return below_surface[held], profile_depths_m, profile


def _surface_depths_m(drawing: Drawing, positions_m: np.ndarray) -> np.ndarray:
    """The depth (m) of the drawing's surface at `positions_m` (m): 0 where it has none."""
    if drawing.surface is None:
        return np.zeros(positions_m.size)
    return _base_depths_m(drawing.surface, positions_m)


@lru_cache(maxsize=4_096)
def _profile(
    soils: tuple[Soil, ...], thicknesses_m: tuple[float, ...], water_table_depth_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """The rock physics' profile of a column of `soils` `thicknesses_m` thick from its surface
    down, its water table `water_table_depth_m` under it: its depths (m) and its shear and
    compressional velocities (m/s) and density (kg/m³) there (3, depths)."""
    column = PetroModel(
        # Its profile the same wherever it stands: at the origin, its surface at elevation 0.
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        thicknesses_m=np.array(thicknesses_m),
        soils=tuple(soil.soil for soil in soils),
        coordination_numbers=np.array([soil.coordination_number for soil in soils]),
        non_slipping_fractions=np.array([soil.non_slipping_fraction for soil in soils]),
        water_table_depth_m=water_table_depth_m,
    )
    profile = rock_physics(column, depth_step_m=SOIL_DEPTH_STEP_M)
    return profile.depths_m, np.stack(
        (
            profile.shear_velocities_m_per_s,
            profile.compressional_velocities_m_per_s,
            profile.bulk_densities_kg_per_m3,
        )
    )


def _air(drawing: Drawing) -> np.ndarray:
    """Whether each sample of the drawing's grid (positions, elevations) lies above its surface
    (a sample on it holds ground)."""
    positions_m, elevations_m = axes(drawing)
    return -elevations_m[None, :] < _surface_depths_m(drawing, positions_m)[:, None]


def _along(ends_m: np.ndarray, step_m: float) -> np.ndarray:
    """Positions from ends_m[0] to ends_m[-1], through each of `ends_m` (increasing), `step_m`
    apart at most."""
    pieces = [
        np.linspace(a_m, b_m, max(1, math.ceil((b_m - a_m) / step_m)), endpoint=False)
        for a_m, b_m in pairwise(ends_m)
    ]
    return np.concatenate([*pieces, ends_m[-1:]])


def _catmull_rom(points_m: np.ndarray, step_m: float) -> np.ndarray:
    """The closed centripetal Catmull-Rom curve through `points_m` (n, 2), from the first: each
    piece sampled finely, then again evenly along its length, `step_m` apart at most (its first
    point not repeated at its end)."""
    point_count = len(points_m)
    found: list[np.ndarray] = []
    for i in range(point_count):
        p0, p1, p2, p3 = (points_m[(i + shift) % point_count] for shift in (-1, 0, 1, 2))
        t1 = math.dist(p0, p1) ** 0.5
        t2 = t1 + math.dist(p1, p2) ** 0.5
        t3 = t2 + math.dist(p2, p3) ** 0.5
        parameters = np.linspace(t1, t2, max(2, math.ceil(4 * math.dist(p1, p2) / step_m)) + 1)[
            :, None
        ]
        a1 = _blend(p0, p1, 0.0, t1, parameters)
        a2 = _blend(p1, p2, t1, t2, parameters)
        a3 = _blend(p2, p3, t2, t3, parameters)
        b1 = _blend(a1, a2, 0.0, t2, parameters)
        b2 = _blend(a2, a3, t1, t3, parameters)
        fine_m = _blend(b1, b2, t1, t2, parameters)
        along_m = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(fine_m, axis=0).T))))
        even_m = np.linspace(0.0, along_m[-1], math.ceil(along_m[-1] / step_m), endpoint=False)
        found.append(
            np.column_stack([np.interp(even_m, along_m, fine_m[:, column]) for column in (0, 1)])
        )
    return np.vstack(found)


def _blend(
    a: np.ndarray, b: np.ndarray, ta: float, tb: float, parameters: np.ndarray
) -> np.ndarray:
    """Barry and Goldman's step: from `a` at `ta` to `b` at `tb` (later), at the parameters parameters."""
    return ((tb - parameters) * a + (parameters - ta) * b) / (tb - ta)


def _placed(shape_m: np.ndarray, center_m: Point, angle_degrees: float) -> np.ndarray:
    """`shape_m`'s points (around 0) turned by `angle_degrees` (clockwise as drawn, depth down)
    and moved to `center_m`."""
    turn = math.radians(angle_degrees)
    cos, sin = math.cos(turn), math.sin(turn)
    x_m, z_m = shape_m.T
    return np.column_stack(
        (center_m[0] + x_m * cos - z_m * sin, center_m[1] + x_m * sin + z_m * cos)
    )
