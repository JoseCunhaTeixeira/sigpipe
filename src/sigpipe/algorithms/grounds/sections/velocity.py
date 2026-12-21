"""The profile's velocity section from its windows' inversions: their models along the profile on a
grid (`velocity_grid`), smoothed along the profile or not, with the depth the data inform
(`informed_elevations_m`), the fraction of the kept models with an interface
(`interface_fraction_grid`) and their uncertainty (`shear_velocity_uncertainty_grid`) on it, and
each window's column (`section_window`), all gathered by `profile_section`. The default view is the
median of the ensemble (DEFAULT_MODEL)."""

import math
from collections.abc import Sequence

import numpy as np

from sigpipe.algorithms.grounds.sections.smoothing import (
    default_window,
    elevation_stride,
    smoothed,
    smoothed_positions,
)
from sigpipe.objects.grounds.ground import Ground
from sigpipe.objects.grounds.sections import AlongProfile, ProfileSection, SectionWindow
from sigpipe.objects.grounds.velocity_model import (
    BOUNDARY_TOLERANCE_M,
    CELL_TOLERANCE_M,
    VelocityGrid,
    VelocitySection,
    cells_outside,
    steps_at,
)
from sigpipe.objects.inversion.inversion import (
    MODEL_DEPTH_STEP_M,
    InversionResult,
    ModelName,
    ShearVelocitySpread,
)
from sigpipe.objects.measures.report import INTERFACE_DEPTH_STEP_M, InversionMeasures

# The model shown unless another is asked for: at each depth, the kept models' median Vs, with
# their spread (what the data support; the smooth models' curves are drawn, and fit worse).
DEFAULT_MODEL: ModelName = "ensemble"


def velocity_grid(
    section: VelocitySection,
    lateral_smoothing: bool = False,
    elevation_count: int | None = None,
    window_length_m: float | None = None,
    max_depths_m: Sequence[float] | None = None,
    max_position_count: int | None = None,
    compressional_velocities: bool = False,
) -> VelocityGrid:
    """`section` on a grid of about `elevation_count` elevations (None: every MODEL_DEPTH_STEP_M,
    as its models are built), its models' shear velocities sampled at them, and their
    compressional velocities where asked (`compressional_velocities`: a modeling over the section
    needs them, the section shown does not), gridded and smoothed as the shear velocities;
    each column from its ground down to the depth its model was built to (`max_depths_m`, one a
    model; by default each model's own), its half-space carried no deeper.

    Unsmoothed: one column per window, at its middle.

    Smoothed along the profile (`smoothed`, `max_position_count` columns at most:
    smoothed_positions): over SMOOTHED_FRACTION of a window's length,
    `window_length_m` (by default STEPS_PER_WINDOW of the windows' median step), the depths the
    models reach too; the ground straight from a window's middle to the next.
    """
    models = section.models
    ground_elevations_m = np.array([model.position.z_m for model in models])
    if max_depths_m is None:
        max_depths_m = [sum(model.thicknesses_m.tolist()) for model in models]
    floor_elevations_m = ground_elevations_m - np.asarray(max_depths_m)
    top_m = ground_elevations_m.max()
    row_count = int(steps_at(top_m - floor_elevations_m.min(), MODEL_DEPTH_STEP_M)) + 1
    rows = np.arange(row_count)
    elevations_m = (top_m - rows * MODEL_DEPTH_STEP_M)[
        :: elevation_stride(row_count, elevation_count)
    ]
    window_positions_m = np.array([model.position.x_m for model in models])
    shear_velocities_m_per_s = np.array(
        [model.sample_shear_velocities(elevations_m) for model in models], dtype=np.float32
    )
    shear_velocity_stds_m_per_s = np.array(
        [model.sample_shear_velocity_stds(elevations_m) for model in models], dtype=np.float32
    )
    compressional_velocities_m_per_s = (
        np.array(
            [model.sample_compressional_velocities(elevations_m) for model in models],
            dtype=np.float32,
        )
        if compressional_velocities
        else None
    )
    plain = VelocityGrid(
        positions_m=window_positions_m,
        elevations_m=elevations_m,
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        shear_velocity_stds_m_per_s=shear_velocity_stds_m_per_s,
        ground_elevations_m=ground_elevations_m,
        floor_elevations_m=floor_elevations_m,
    )
    outside = plain.outside()
    shear_velocities_m_per_s = np.where(outside, np.nan, shear_velocities_m_per_s)
    shear_velocity_stds_m_per_s = np.where(outside, np.nan, shear_velocity_stds_m_per_s)
    if compressional_velocities_m_per_s is not None:
        compressional_velocities_m_per_s = np.where(
            outside, np.nan, compressional_velocities_m_per_s
        )
    plain = plain.replace(
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        shear_velocity_stds_m_per_s=shear_velocity_stds_m_per_s,
        compressional_velocities_m_per_s=compressional_velocities_m_per_s,
    )
    if not lateral_smoothing:
        return plain
    positions_m = smoothed_positions(window_positions_m, max_position_count=max_position_count)
    width_m = window_length_m or default_window(window_positions_m)
    column_ground_elevations_m = np.interp(positions_m, window_positions_m, ground_elevations_m)
    # The depths the models reach smoothed as their shear velocities: the section's bottom a
    # smooth line.
    column_max_depths_m = smoothed(
        (ground_elevations_m - floor_elevations_m)[:, None],
        window_positions_m,
        positions_m,
        width_m,
    )[:, 0]
    column_floor_elevations_m = column_ground_elevations_m - column_max_depths_m
    empty = cells_outside(elevations_m, column_ground_elevations_m, column_floor_elevations_m)
    smoothed_shear_velocities_m_per_s = smoothed(
        shear_velocities_m_per_s, window_positions_m, positions_m, width_m, empty
    )
    # Its bottom smoothed is shallower than the deepest window's: the depths with data alone.
    with_data = rows_with_data(smoothed_shear_velocities_m_per_s)
    smoothed_stds = smoothed(
        shear_velocity_stds_m_per_s, window_positions_m, positions_m, width_m, empty
    )
    smoothed_compressional_velocities_m_per_s = (
        None
        if compressional_velocities_m_per_s is None
        else smoothed(
            compressional_velocities_m_per_s, window_positions_m, positions_m, width_m, empty
        )[:, with_data]
    )
    return VelocityGrid(
        positions_m=positions_m,
        elevations_m=elevations_m[with_data],
        shear_velocities_m_per_s=smoothed_shear_velocities_m_per_s[:, with_data],
        shear_velocity_stds_m_per_s=smoothed_stds[:, with_data],
        ground_elevations_m=column_ground_elevations_m,
        floor_elevations_m=column_floor_elevations_m,
        compressional_velocities_m_per_s=smoothed_compressional_velocities_m_per_s,
    )


def uniform_density(grid: VelocityGrid, density_kg_per_m3: float) -> VelocityGrid:
    """`grid` with the density `density_kg_per_m3` (kg/m³) in every cell holding a shear velocity,
    NaN elsewhere: an inverted section's grid (its models hold no densities, a dispersion curve
    telling their ratios at most) made a ground a full-wave modeling takes. ValueError for a
    density not positive and finite, or a grid without compressional velocities."""
    if not (math.isfinite(density_kg_per_m3) and density_kg_per_m3 > 0):
        raise ValueError(
            f"The density must be positive and finite (kg/m³). Got {density_kg_per_m3}."
        )
    if grid.compressional_velocities_m_per_s is None:
        raise ValueError("The grid needs Vp as well as Vs to take a density.")
    held = np.isfinite(grid.shear_velocities_m_per_s)
    return grid.replace(
        densities_kg_per_m3=np.where(held, np.float32(density_kg_per_m3), np.float32(np.nan))
    )


def ground_corners(grid: VelocityGrid) -> tuple[tuple[float, float], ...]:
    """`grid`'s ground, read straight between its columns (as VelocityGrid.column reads it), as its
    corners alone: each column's position and ground elevation (m), in order along the profile, but
    those on the straight line between the corners on either side (within BOUNDARY_TOLERANCE_M):
    the same ground, a point where it bends (each a point a mesh along it keeps)."""
    order = np.argsort(grid.positions_m)
    positions_m = grid.positions_m[order]
    elevations_m = grid.ground_elevations_m[order]
    kept = np.zeros(positions_m.size, dtype=bool)
    kept[[0, -1]] = True
    # Douglas and Peucker's, by the elevations' departure from each stretch's straight line.
    stretches = [(0, positions_m.size - 1)]
    while stretches:
        first, last = stretches.pop()
        if last - first < 2:
            continue
        inner = slice(first + 1, last)
        straight_m = np.interp(
            positions_m[inner], positions_m[[first, last]], elevations_m[[first, last]]
        )
        departures_m = np.abs(elevations_m[inner] - straight_m)
        farthest = int(np.argmax(departures_m))
        if departures_m[farthest] > BOUNDARY_TOLERANCE_M:
            corner = first + 1 + farthest
            kept[corner] = True
            stretches += [(first, corner), (corner, last)]
    return tuple(zip(positions_m[kept].tolist(), elevations_m[kept].tolist(), strict=True))


def rows_with_data(values: np.ndarray) -> slice:
    """The rows of `values` (positions x elevations) from the first to the last any column
    holds a value in; all of them when none does."""
    filled = np.flatnonzero(np.isfinite(values).any(axis=0))
    return slice(int(filled[0]), int(filled[-1]) + 1) if filled.size else slice(None)


def along_profile(
    window_positions_m: np.ndarray,
    ground_elevations_m: np.ndarray,
    max_depths_m: np.ndarray,
    elevations_m: np.ndarray,
    window_length_m: float | None = None,
    at_least: int = 0,
    max_position_count: int | None = None,
) -> AlongProfile:
    """The columns of windows at `window_positions_m` (their grounds at `ground_elevations_m`,
    reaching `max_depths_m` m down) smoothed along the profile as `velocity_grid` smooths them:
    `smoothed_positions` (`at_least` of them, `max_position_count` at most), the ground straight
    from a window's middle to the
    next, the depths reached smoothed; over `window_length_m`, by default `default_window`."""
    positions_m = smoothed_positions(window_positions_m, at_least, max_position_count)
    width_m = window_length_m or default_window(window_positions_m)
    column_ground_elevations_m = np.interp(positions_m, window_positions_m, ground_elevations_m)
    reached = smoothed(np.asarray(max_depths_m)[:, None], window_positions_m, positions_m, width_m)
    column_floor_elevations_m = column_ground_elevations_m - reached[:, 0]
    cell_elevations_m = elevations_m[None, :]
    empty = (cell_elevations_m > column_ground_elevations_m[:, None] + CELL_TOLERANCE_M) | (
        cell_elevations_m < column_floor_elevations_m[:, None] - CELL_TOLERANCE_M
    )
    return AlongProfile(
        positions_m=positions_m,
        ground_elevations_m=column_ground_elevations_m,
        floor_elevations_m=column_floor_elevations_m,
        empty=empty,
        window_length_m=width_m,
    )


def informed_elevations(
    grid: VelocityGrid,
    windows: Sequence[tuple[float, float, float | None]],
    lateral_smoothing: bool = False,
    window_length_m: float | None = None,
) -> np.ndarray:
    """Per column of `grid` (`velocity_grid`'s, of the same windows): the elevation down to which
    the data inform the section, from each window's middle, ground elevation and depth informed
    (m; None: not known), NaN where not known. Smoothed along the profile as the grid's shear
    velocities when `lateral_smoothing`: the depths, so that no elevation rises above its ground;
    a column nearest a window without one left without."""
    window_positions_m = np.array([position for position, _, _ in windows])
    informed_depths_m = np.array(
        [np.nan if depth_m is None else depth_m for _, _, depth_m in windows]
    )
    positions_m = grid.positions_m
    # Each column's window: its own unsmoothed, the nearest smoothed.
    nearest = np.abs(positions_m[:, None] - window_positions_m[None, :]).argmin(axis=1)
    if not lateral_smoothing:
        return grid.ground_elevations_m - informed_depths_m[nearest]
    width = window_length_m or default_window(window_positions_m)
    along = smoothed(informed_depths_m[:, None], window_positions_m, positions_m, width)[:, 0]
    along[np.isnan(informed_depths_m)[nearest]] = np.nan
    return grid.ground_elevations_m - along


def interface_fraction_grid(
    grid: VelocityGrid,
    windows: Sequence[tuple[float, float, tuple[float, ...] | None]],
    lateral_smoothing: bool = False,
    window_length_m: float | None = None,
) -> np.ndarray:
    """On `grid` (`velocity_grid`'s, of the same windows): the fraction of the kept models with an
    interface at each cell, from each window's middle, ground elevation and fractions per
    INTERFACE_DEPTH_STEP_M from its ground down (None: not known); NaN where not known, and outside
    the grid's columns (above their ground, below their floor). Smoothed along the profile as the
    grid's shear velocities when `lateral_smoothing`; a column nearest a window without fractions
    left without."""
    window_positions_m = np.array([position for position, _, _ in windows])
    values = np.full((len(windows), grid.elevations_m.size), np.nan)
    for i, (_, ground_elevation_m, fractions) in enumerate(windows):
        if fractions is None:
            continue
        steps = steps_at(ground_elevation_m - grid.elevations_m, INTERFACE_DEPTH_STEP_M)
        inside = (steps >= 0) & (steps < len(fractions))
        values[i, inside] = np.asarray(fractions)[steps[inside]]
    nearest = np.abs(grid.positions_m[:, None] - window_positions_m[None, :]).argmin(axis=1)
    unknown = np.array([fractions is None for _, _, fractions in windows])[nearest]
    known = [i for i, (_, _, fractions) in enumerate(windows) if fractions is not None]
    if not lateral_smoothing or not known:
        along = values[nearest]
    else:
        width = window_length_m or default_window(window_positions_m)
        along = smoothed(
            values[known], window_positions_m[known], grid.positions_m, width, grid.outside()
        )
        along[unknown] = np.nan
    along[grid.outside()] = np.nan
    return along


def shear_velocity_uncertainty_grid(
    grid: VelocityGrid,
    windows: Sequence[tuple[float, float, ShearVelocitySpread | None]],
    lateral_smoothing: bool = False,
    window_length_m: float | None = None,
) -> np.ndarray:
    """On `grid` (`velocity_grid`'s, of the same windows): the kept models' relative uncertainty
    of their shear velocities, U(z) = (P90 - P10) / (2 P50) (what the depth informed is read
    from), from each window's middle, ground elevation and spread (None: not known); NaN where
    not known, and outside the grid's columns. Smoothed along the profile as the grid's shear
    velocities when `lateral_smoothing`; a column nearest a window without a spread left
    without."""
    window_positions_m = np.array([position for position, _, _ in windows])
    values = np.full((len(windows), grid.elevations_m.size), np.nan)
    for i, (_, ground_elevation_m, spread) in enumerate(windows):
        if spread is not None:
            # From the ground (its first cell's), down to its last cell.
            values[i] = np.interp(
                ground_elevation_m - grid.elevations_m,
                spread.depths_m,
                spread.uncertainties(),
                right=np.nan,
            )
    nearest = np.abs(grid.positions_m[:, None] - window_positions_m[None, :]).argmin(axis=1)
    unknown = np.array([spread is None for _, _, spread in windows])[nearest]
    known = [i for i, (_, _, spread) in enumerate(windows) if spread is not None]
    if not lateral_smoothing or not known:
        along = values[nearest]
    else:
        width = window_length_m or default_window(window_positions_m)
        along = smoothed(
            values[known], window_positions_m[known], grid.positions_m, width, grid.outside()
        )
        along[unknown] = np.nan
    along[grid.outside()] = np.nan
    return along


def section_window(
    result: InversionResult,
    measures: InversionMeasures | None,
    model: ModelName = DEFAULT_MODEL,
) -> SectionWindow:
    """The column of `result`'s model `model`: what its inversion saved, nothing measured but
    what `measures` (its report's; None where it holds none) say."""
    one = result.models[model]
    # How deep its models were built (a layered model's own file ends half way into the
    # half-space); the model's own depth without measures.
    max_depth_m = round(
        measures.max_depth_m if measures is not None else float(np.sum(one.thicknesses_m)), 2
    )
    informed = None
    if measures is not None:
        # All of it: the model's own depth, the bottom the section draws.
        informed = max_depth_m if measures.informed_depth_m is None else measures.informed_depth_m
    return SectionWindow(
        position_m=float(one.position.x_m),
        ground_elevation_m=float(one.position.z_m),
        max_depth_m=max_depth_m,
        informed_depth_m=informed,
        interface_fractions=measures.interface_fractions if measures is not None else None,
        shear_velocity_spread=result.shear_velocity_spread,
    )


def profile_section(
    results: Sequence[InversionResult],
    measures: Sequence[InversionMeasures | None],
    model: ModelName = DEFAULT_MODEL,
    lateral_smoothing: bool = False,
    window_length_m: float | None = None,
    elevation_count: int | None = None,
    max_position_count: int | None = None,
    compressional_velocities: bool = False,
) -> ProfileSection | None:
    """The section of the model `model` of `results`, the inversions of a profile's windows, on a
    grid, and each window's column (section_window, with its `measures`: one a result, None
    where its report holds none); None with fewer than two windows. Smoothed along the profile
    (`lateral_smoothing`) over a fraction of a window's length `window_length_m` (what a window's
    model describes); each column down to its models' depth, no half-space carried further; on
    about `elevation_count` elevations and `max_position_count` columns at most (velocity_grid's
    None: every step); its grid with the models' compressional velocities where asked
    (`compressional_velocities`, velocity_grid's)."""
    if len(results) < 2:
        return None
    ordered = sorted(
        zip(results, measures, strict=True), key=lambda pair: pair[0].models[model].position.x_m
    )
    section = VelocitySection(models=tuple(result.models[model] for result, _ in ordered))
    windows = [section_window(result, found, model) for result, found in ordered]
    grid = velocity_grid(
        section,
        lateral_smoothing,
        elevation_count=elevation_count,
        window_length_m=window_length_m,
        max_depths_m=[one.max_depth_m for one in windows],
        max_position_count=max_position_count,
        compressional_velocities=compressional_velocities,
    )
    informed = [
        (
            one.position_m,
            one.ground_elevation_m,
            None if one.informed_depth_m is None else min(one.informed_depth_m, one.max_depth_m),
        )
        for one in windows
    ]
    spreads = [
        (one.position_m, one.ground_elevation_m, one.shear_velocity_spread) for one in windows
    ]
    fractions = [
        (one.position_m, one.ground_elevation_m, one.interface_fractions) for one in windows
    ]
    return ProfileSection(
        grid=grid,
        windows=tuple(windows),
        informed_elevations_m=informed_elevations(
            grid, informed, lateral_smoothing, window_length_m
        ),
        interface_fractions=interface_fraction_grid(
            grid, fractions, lateral_smoothing, window_length_m
        ),
        shear_velocity_uncertainties=shear_velocity_uncertainty_grid(
            grid, spreads, lateral_smoothing, window_length_m
        ),
    )


def ground_grid(
    ground: Ground, positions_m: np.ndarray, depth_step_m: float, max_depth_m: float
) -> VelocityGrid:
    """`ground` on a grid: the columns under `positions_m` (m along the profile), each sampled every
    `depth_step_m` m from elevation 0 to just above `max_depth_m` (m), as sigpipe samples a column
    (a sample on an interface takes the layer under it, so that a sample holds the cell below it;
    NaN above its surface), with their compressional velocities, and their densities and spreads
    (when every column holds them; none when one does not: a truth has no spread), the grid's
    ground at each column's surface."""
    elevations_m = -depth_step_m * np.arange(round(max_depth_m / depth_step_m))
    found = [ground.column(float(position)) for position in positions_m]
    shear_velocities_m_per_s = np.array(
        [one.sample_shear_velocities(elevations_m) for one in found]
    )
    return VelocityGrid(
        positions_m=np.asarray(positions_m),
        elevations_m=elevations_m,
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        shear_velocity_stds_m_per_s=np.array(
            [one.sample_shear_velocity_stds(elevations_m) for one in found]
        )
        if all(one.shear_velocity_stds_m_per_s is not None for one in found)
        else None,
        ground_elevations_m=np.array([one.position.z_m for one in found]),
        floor_elevations_m=np.full(len(found), elevations_m[-1]),
        compressional_velocities_m_per_s=np.array(
            [one.sample_compressional_velocities(elevations_m) for one in found]
        ),
        densities_kg_per_m3=np.array([one.sample_densities(elevations_m) for one in found])
        if all(one.densities_kg_per_m3 is not None for one in found)
        else None,
    )
