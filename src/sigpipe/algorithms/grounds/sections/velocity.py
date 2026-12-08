"""The line's velocity section from its windows' inversions: their models along the line on a grid
(`velocity_grid`), smoothed along the line or not, with the depth the data inform
(`informed_elevations`), the share of the kept models with an interface (`interface_share_grid`)
and their uncertainty (`shear_velocity_uncertainty_grid`) on it, and each window's column
(`section_window`), all gathered by `line_section`. The default view is the median of the
ensemble (DEFAULT_MODEL)."""

from collections.abc import Sequence

import numpy as np

from sigpipe.algorithms.grounds.sections.smoothing import (
    default_window,
    smoothed,
    smoothed_positions,
)
from sigpipe.objects.grounds.ground import Ground
from sigpipe.objects.grounds.sections import AlongLine, LineSection, SectionWindow
from sigpipe.objects.grounds.velocity_model import VelocityGrid, VelocitySection
from sigpipe.objects.inversion.inversion import (
    MODEL_DEPTH_STEP,
    InversionResult,
    ModelName,
    ShearVelocitySpread,
)
from sigpipe.objects.measures.report import INTERFACE_DEPTH_STEP, InversionMeasures

# The model shown unless another is asked for: at each depth, the kept models' median Vs, with
# their spread (what the data support; the smooth models' curves are drawn, and fit worse).
DEFAULT_MODEL: ModelName = "ensemble"
# The depths of a section drawn on screen (a canvas 200 to 320 px high): at the
# inversion's 1 cm, a modest line has about 4,000, 60 MB of JSON, for no visible difference.
VIEW_ELEVATION_COUNT = 200


def velocity_grid(
    section: VelocitySection,
    lateral_smoothing: bool = False,
    elevation_count: int = VIEW_ELEVATION_COUNT,
    window_length: float | None = None,
    max_depths: Sequence[float] | None = None,
) -> VelocityGrid:
    """`section` on a grid of about `elevation_count` elevations, its models sampled at them,
    each column from its ground down to the depth its model was built to (`max_depths`, one a
    model; by default each model's own), its half-space carried no deeper.

    Unsmoothed: one column per window, at its middle.

    Smoothed along the line (`smoothed`): over SMOOTHED_SHARE of a window's length,
    `window_length` (by default STEPS_PER_WINDOW of the windows' median step), the depths the
    models reach too; the ground straight from a window's middle to the next.
    """
    models = section.models
    ground_elevations = np.array([model.position.z for model in models])
    if max_depths is None:
        max_depths = [sum(model.thicknesses.tolist()) for model in models]
    floor_elevations = ground_elevations - np.asarray(max_depths)
    top = ground_elevations.max()
    row_count = int(np.floor((top - floor_elevations.min()) / MODEL_DEPTH_STEP)) + 1
    rows = np.arange(row_count)
    elevations = (top - rows * MODEL_DEPTH_STEP)[:: max(row_count // elevation_count, 1)]
    window_positions = np.array([model.position.x for model in models])
    shear_velocities = np.array(
        [model.sample_shear_velocities(elevations) for model in models], dtype=np.float32
    )
    shear_velocity_stds = np.array(
        [model.sample_shear_velocity_stds(elevations) for model in models], dtype=np.float32
    )
    plain = VelocityGrid(
        positions=window_positions,
        elevations=elevations,
        shear_velocities=shear_velocities,
        shear_velocity_stds=shear_velocity_stds,
        ground_elevations=ground_elevations,
        floor_elevations=floor_elevations,
    )
    outside = plain.outside()
    shear_velocities = np.where(outside, np.nan, shear_velocities)
    shear_velocity_stds = np.where(outside, np.nan, shear_velocity_stds)
    plain = plain.replace(
        shear_velocities=shear_velocities, shear_velocity_stds=shear_velocity_stds
    )
    if not lateral_smoothing:
        return plain
    positions = smoothed_positions(window_positions)
    width = window_length or default_window(window_positions)
    column_ground_elevations = np.interp(positions, window_positions, ground_elevations)
    # The depths the models reach smoothed as their shear velocities: the section's bottom a
    # smooth line.
    column_max_depths = smoothed(
        (ground_elevations - floor_elevations)[:, None], window_positions, positions, width
    )[:, 0]
    grid = VelocityGrid(
        positions=positions,
        elevations=elevations,
        shear_velocities=shear_velocities,
        shear_velocity_stds=shear_velocity_stds,
        ground_elevations=column_ground_elevations,
        floor_elevations=column_ground_elevations - column_max_depths,
    )
    empty = grid.outside()
    smoothed_shear_velocities = smoothed(
        shear_velocities, window_positions, positions, width, empty
    )
    # Its bottom smoothed is shallower than the deepest window's: the depths with data alone.
    with_data = rows_with_data(smoothed_shear_velocities)
    smoothed_stds = smoothed(shear_velocity_stds, window_positions, positions, width, empty)
    return VelocityGrid(
        positions=positions,
        elevations=elevations[with_data],
        shear_velocities=smoothed_shear_velocities[:, with_data],
        shear_velocity_stds=smoothed_stds[:, with_data],
        ground_elevations=grid.ground_elevations,
        floor_elevations=grid.floor_elevations,
    )


def rows_with_data(values: np.ndarray) -> slice:
    """The rows of `values` (positions x elevations) from the first to the last any column
    holds a value in; all of them when none does."""
    filled = np.flatnonzero(np.isfinite(values).any(axis=0))
    return slice(int(filled[0]), int(filled[-1]) + 1) if filled.size else slice(None)


def along_line(
    window_positions: np.ndarray,
    ground_elevations: np.ndarray,
    max_depths: np.ndarray,
    elevations: np.ndarray,
    window_length: float | None = None,
    at_least: int = 0,
) -> AlongLine:
    """The columns of windows at `window_positions` (their grounds at `ground_elevations`,
    reaching `max_depths` m down) smoothed along the line as `velocity_grid` smooths them:
    `smoothed_positions` (`at_least` of them), the ground straight from a window's middle to the
    next, the depths reached smoothed; over `window_length`, by default `default_window`."""
    positions = smoothed_positions(window_positions, at_least)
    width = window_length or default_window(window_positions)
    column_ground_elevations = np.interp(positions, window_positions, ground_elevations)
    reached = smoothed(np.asarray(max_depths)[:, None], window_positions, positions, width)
    column_floor_elevations = column_ground_elevations - reached[:, 0]
    cell_elevations = elevations[None, :]
    empty = (cell_elevations > column_ground_elevations[:, None] + 1e-3) | (
        cell_elevations < column_floor_elevations[:, None] - 1e-3
    )
    return AlongLine(
        positions=positions,
        ground_elevations=column_ground_elevations,
        floor_elevations=column_floor_elevations,
        empty=empty,
        window_length=width,
    )


def informed_elevations(
    grid: VelocityGrid,
    windows: Sequence[tuple[float, float, float | None]],
    lateral_smoothing: bool = False,
    window_length: float | None = None,
) -> np.ndarray:
    """Per column of `grid` (`velocity_grid`'s, of the same windows): the elevation down to which
    the data inform the section, from each window's middle, ground elevation and depth informed
    (m; None: not known), NaN where not known. Smoothed along the line as the grid's shear
    velocities when `lateral_smoothing`: the depths, so that no elevation rises above its ground;
    a column nearest a window without one left without."""
    window_positions = np.array([position for position, _, _ in windows])
    informed_depths = np.array([np.nan if depth is None else depth for _, _, depth in windows])
    positions = grid.positions
    # Each column's window: its own unsmoothed, the nearest smoothed.
    nearest = np.abs(positions[:, None] - window_positions[None, :]).argmin(axis=1)
    if not lateral_smoothing:
        return grid.ground_elevations - informed_depths[nearest]
    width = window_length or default_window(window_positions)
    along = smoothed(informed_depths[:, None], window_positions, positions, width)[:, 0]
    along[np.isnan(informed_depths)[nearest]] = np.nan
    return grid.ground_elevations - along


def interface_share_grid(
    grid: VelocityGrid,
    windows: Sequence[tuple[float, float, tuple[float, ...]]],
    lateral_smoothing: bool = False,
    window_length: float | None = None,
) -> np.ndarray:
    """On `grid` (`velocity_grid`'s, of the same windows): the share of the kept models with an
    interface at each cell, from each window's middle, ground elevation and shares per
    INTERFACE_DEPTH_STEP from its ground down (none: not known); NaN where not known, and outside
    the grid's columns (above their ground, below their floor). Smoothed along the line as the
    grid's shear velocities when `lateral_smoothing`; a column nearest a window without shares
    left without."""
    window_positions = np.array([position for position, _, _ in windows])
    values = np.full((len(windows), grid.elevations.size), np.nan)
    for i, (_, ground_elevation, shares) in enumerate(windows):
        steps = np.floor((ground_elevation - grid.elevations) / INTERFACE_DEPTH_STEP).astype(int)
        inside = (steps >= 0) & (steps < len(shares))
        values[i, inside] = np.asarray(shares)[steps[inside]]
    nearest = np.abs(grid.positions[:, None] - window_positions[None, :]).argmin(axis=1)
    unknown = np.array([not shares for _, _, shares in windows])[nearest]
    known = [i for i, (_, _, shares) in enumerate(windows) if shares]
    if not lateral_smoothing or not known:
        along = values[nearest]
    else:
        width = window_length or default_window(window_positions)
        along = smoothed(
            values[known], window_positions[known], grid.positions, width, grid.outside()
        )
        along[unknown] = np.nan
    along[grid.outside()] = np.nan
    return along


def shear_velocity_uncertainty_grid(
    grid: VelocityGrid,
    windows: Sequence[tuple[float, float, ShearVelocitySpread | None]],
    lateral_smoothing: bool = False,
    window_length: float | None = None,
) -> np.ndarray:
    """On `grid` (`velocity_grid`'s, of the same windows): the kept models' relative uncertainty
    of their shear velocities, U(z) = (P90 - P10) / (2 P50) (what the depth informed is read
    from), from each window's middle, ground elevation and spread (None: not known); NaN where
    not known, and outside the grid's columns. Smoothed along the line as the grid's shear
    velocities when `lateral_smoothing`; a column nearest a window without a spread left
    without."""
    window_positions = np.array([position for position, _, _ in windows])
    values = np.full((len(windows), grid.elevations.size), np.nan)
    for i, (_, ground_elevation, spread) in enumerate(windows):
        if spread is not None:
            # From the ground (its first cell's), down to its last cell.
            values[i] = np.interp(
                ground_elevation - grid.elevations,
                spread.depths,
                spread.uncertainties(),
                right=np.nan,
            )
    nearest = np.abs(grid.positions[:, None] - window_positions[None, :]).argmin(axis=1)
    unknown = np.array([spread is None for _, _, spread in windows])[nearest]
    known = [i for i, (_, _, spread) in enumerate(windows) if spread is not None]
    if not lateral_smoothing or not known:
        along = values[nearest]
    else:
        width = window_length or default_window(window_positions)
        along = smoothed(
            values[known], window_positions[known], grid.positions, width, grid.outside()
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
    one = result.model(model)
    # How deep its models were built (a layered model's own file ends half way into the
    # half-space); the model's own depth without measures.
    max_depth = round(
        measures.max_depth if measures is not None else float(np.sum(one.thicknesses)), 2
    )
    informed = None
    if measures is not None:
        # All of it: the model's own depth, the bottom the section draws.
        informed = max_depth if measures.useful_depth is None else measures.useful_depth
    return SectionWindow(
        position=float(one.position.x),
        ground_elevation=float(one.position.z),
        max_depth=max_depth,
        informed_depth=informed,
        interface_shares=measures.interface_shares if measures is not None else (),
        shear_velocity_spread=result.shear_velocity_spread,
    )


def line_section(
    results: Sequence[InversionResult],
    measures: Sequence[InversionMeasures | None],
    model: ModelName = DEFAULT_MODEL,
    lateral_smoothing: bool = False,
    window_length: float | None = None,
) -> LineSection | None:
    """The section of the model `model` of `results`, the inversions of a line's windows, on a
    grid, and each window's column (section_window, with its `measures`: one a result, None
    where its report holds none); None with fewer than two windows. Smoothed along the line
    (`lateral_smoothing`) over a share of a window's length `window_length` (what a window's
    model describes); each column down to its models' depth, no half-space carried further."""
    if len(results) < 2:
        return None
    ordered = sorted(
        zip(results, measures, strict=True), key=lambda pair: pair[0].model(model).position.x
    )
    section = VelocitySection(models=tuple(result.model(model) for result, _ in ordered))
    windows = [section_window(result, found, model) for result, found in ordered]
    grid = velocity_grid(
        section,
        lateral_smoothing,
        window_length=window_length,
        max_depths=[one.max_depth for one in windows],
    )
    informed = [
        (
            one.position,
            one.ground_elevation,
            None if one.informed_depth is None else min(one.informed_depth, one.max_depth),
        )
        for one in windows
    ]
    spreads = [(one.position, one.ground_elevation, one.shear_velocity_spread) for one in windows]
    shares = [(one.position, one.ground_elevation, one.interface_shares) for one in windows]
    return LineSection(
        grid=grid,
        windows=windows,
        informed_elevations=informed_elevations(grid, informed, lateral_smoothing, window_length),
        interface_shares=interface_share_grid(grid, shares, lateral_smoothing, window_length),
        shear_velocity_uncertainties=shear_velocity_uncertainty_grid(
            grid, spreads, lateral_smoothing, window_length
        ),
    )


def ground_grid(
    ground: Ground, positions: np.ndarray, depth_step: float, max_depth: float
) -> VelocityGrid:
    """`ground` on a grid: the columns under `positions` (m along the line), each sampled every
    `depth_step` m from elevation 0 to just above `max_depth` (m), as sigpipe samples a column (a
    sample on an interface takes the layer under it, so that a sample holds the cell below it; NaN
    above its surface), with their compressional velocities and their densities (when every
    column holds them; none when one does not), the grid's ground at each column's surface."""
    elevations = -depth_step * np.arange(round(max_depth / depth_step))
    found = [ground.column(float(position)) for position in positions]
    shear_velocities = np.array([one.sample_shear_velocities(elevations) for one in found])
    return VelocityGrid(
        positions=np.asarray(positions),
        elevations=elevations,
        shear_velocities=shear_velocities,
        shear_velocity_stds=np.zeros_like(shear_velocities),
        ground_elevations=np.array([one.position.z for one in found]),
        floor_elevations=np.full(len(found), elevations[-1]),
        compressional_velocities=np.array(
            [one.sample_compressional_velocities(elevations) for one in found]
        ),
        densities=np.array([one.sample_densities(elevations) for one in found])
        if all(one.densities is not None for one in found)
        else None,
    )
