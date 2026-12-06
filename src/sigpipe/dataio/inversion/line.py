"""The line's velocity section and pseudo-section comparison, from its windows' inversions: its
views and files. Each inverted window folder holds the five model variants sigpipe's inversion
saves (MODEL_NAMES), and the curves each predicts; the default view is the median of the
ensemble (DEFAULT_MODEL). Builders take a run folder and window folders of it (`units`, named
xmid_<x>). What the line shows of them, the run's products: its section (InversionSection) and
its picked curves against those modelled (InversionComparisons), each figure drawn from them."""

import logging
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.figure import Figure
from pydantic import Field, field_validator
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

from sigpipe.algorithms.inversion.measuring import (
    INTERFACE_DEPTH_STEP,
    ShearVelocitySpread,
    informed_depth,
)
from sigpipe.algorithms.quality.model import ModelLimits, ModelReport
from sigpipe.dataio.dispersion.picks import load_curves
from sigpipe.dataio.dispersion.section import pseudo_section_comparison_grids
from sigpipe.dataio.inversion.files import (
    DEPTH_STEP,
    SAMPLES_FILE,
    load_shear_velocity_spread,
    model_path,
    predicted_path,
)
from sigpipe.dataio.inversion.forward import MODEL_NAMES
from sigpipe.dataio.inversion.summary import LINE_SUMMARY_FIGURE, save_line_summary
from sigpipe.dataio.plot_config import save_figure
from sigpipe.dataio.run.finding import window_folders, window_length
from sigpipe.dataio.run.history import Stage
from sigpipe.dataio.run.products import LineProduct, product_inputs
from sigpipe.dataio.run.reports import load_report
from sigpipe.dataio.section_plotting import SectionPanel, plot_sections
from sigpipe.objects.dispersion import (
    DispersionCurve,
    DispersionCurves,
    DispersionSection,
    WaveType,
    mode_name,
    under_mode_names,
)
from sigpipe.objects.model import Array, Float32Array, Model
from sigpipe.objects.velocity_model import VelocityGrid, VelocityModel, VelocitySection

logger = logging.getLogger(__name__)

# sigpipe's MODEL_NAMES, spelled out so that an API can validate one.
type ModelName = Literal["best", "smooth_best", "median", "smooth_median", "ensemble"]
# The model shown unless another is asked for: at each depth, the kept models' median Vs, with
# their spread (what the data support; the smooth models' curves are drawn, and fit worse).
DEFAULT_MODEL: ModelName = "ensemble"

# The figures of the line a run saves, as Visualization shows them: the views not smoothed
# laterally and by frequency; smoothed, "_lateralsmooth" before ".png" (smoothed_name), by
# wavelength "_wavelength"; a mode's comparison <stem>_<label>.png.
SECTION_FIGURE = "SeismicInversion_VelocitySection_0000.png"
COMPARISON_STEM = "SeismicInversion_PseudoSectionComparison_0000"
SMOOTHED_SUFFIX = "_lateralsmooth"
WAVELENGTH_SUFFIX = "_wavelength"
# The depths of a section drawn on screen (a canvas 200 to 320 px high): at the
# inversion's 1 cm, a modest line has about 4,000, 60 MB of JSON, for no visible difference.
VIEW_ELEVATION_COUNT = 200
# Smoothed along the line, a section's columns at most: it is spread over metres, not columns.
VIEW_POSITION_COUNT = 600
# A window's length when not given: MASW windows are commonly about eight steps long.
STEPS_PER_WINDOW = 8
# The smoothing's full width at half height, of a window's length: over the whole of it (what a
# window's model describes) the section blurred; a third keeps what is a few windows wide.
SMOOTHED_SHARE = 1 / 3


def is_inverted(folder: Path) -> bool:
    """Whether window folder `folder` holds every model variant of an inversion (a run's files
    from before sigpipe's objects saved their own, CSVs, are none)."""
    return all(model_path(folder, model).exists() for model in MODEL_NAMES)


def window_model(folder: Path, model: ModelName = DEFAULT_MODEL) -> VelocityModel | None:
    """The model `model` of window folder `folder`; None when it has none."""
    path = model_path(folder, model)
    return VelocityModel.load(path) if path.exists() else None


def velocity_grid(
    section: VelocitySection,
    lateral_smoothing: bool = False,
    elevation_count: int = VIEW_ELEVATION_COUNT,
    window_m: float | None = None,
    max_depths: Sequence[float] | None = None,
) -> VelocityGrid:
    """`section` on a grid of about `elevation_count` elevations, its models sampled at them,
    each column from its ground down to the depth its model was built to (`max_depths`, one a
    model; by default each model's own), its half-space carried no deeper.

    Unsmoothed: one column per window, at its middle.

    Smoothed along the line (`smoothed`): over SMOOTHED_SHARE of a window's length, `window_m`
    (by default STEPS_PER_WINDOW of the windows' median step), the depths the models reach too;
    the ground straight from a window's middle to the next.
    """
    models = section.models
    ground_elevations = np.array([model.position.z for model in models])
    if max_depths is None:
        max_depths = [sum(model.thicknesses.tolist()) for model in models]
    floor_elevations = ground_elevations - np.asarray(max_depths)
    top = ground_elevations.max()
    row_count = int(np.floor((top - floor_elevations.min()) / DEPTH_STEP)) + 1
    rows = np.arange(row_count)
    elevations = (top - rows * DEPTH_STEP)[:: max(row_count // elevation_count, 1)]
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
    width = window_m or default_window(window_positions)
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


def smoothed_positions(window_positions: np.ndarray, at_least: int = 0) -> np.ndarray:
    """The columns of a section smoothed along the line: every half of the windows' smallest step
    (each window two columns at least), `at_least` of them, VIEW_POSITION_COUNT at most."""
    step = (
        max(float(np.min(np.diff(window_positions))) / 2, 1e-6)
        if window_positions.size > 1
        else 1.0
    )
    span = window_positions[-1] - window_positions[0]
    count = min(max(int(np.floor(span / step)) + 1, at_least), VIEW_POSITION_COUNT)
    first, last = float(window_positions[0]), float(window_positions[-1])
    return np.linspace(first, last, max(count, 2))


def default_window(window_positions: np.ndarray) -> float:
    """A window's length when not known: STEPS_PER_WINDOW of the windows' median step."""
    if window_positions.size < 2:
        return 1.0
    return STEPS_PER_WINDOW * float(np.median(np.diff(window_positions)))


def smoothed(
    values: np.ndarray,
    window_positions: np.ndarray,
    positions: np.ndarray,
    window_m: float,
    empty: np.ndarray | None = None,
) -> np.ndarray:
    """`values` (a row per window at `window_positions`, NaN where it has none) along the line at
    `positions`: each window's value the median of its and its two neighbours' (one odd model
    does not spread); between windows, linear from those holding a value; then a Gaussian along
    the line whose full width at half height is SMOOTHED_SHARE of `window_m`, a window's length.
    The cells `empty` (above the ground) left empty, and none of them weighed in."""
    out = _interpolated(values, window_positions, positions, empty)
    step = float(positions[1] - positions[0]) if positions.size > 1 else 1.0
    sigma = SMOOTHED_SHARE * window_m / (2 * np.sqrt(2 * np.log(2))) / step
    weights = (~np.isnan(out)).astype(float)
    total = gaussian_filter1d(np.nan_to_num(out) * weights, sigma, axis=0, mode="nearest")
    weight = gaussian_filter1d(weights, sigma, axis=0, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        result = total / weight
    result[weights == 0] = np.nan
    return result


def _median_of_three(values: np.ndarray) -> np.ndarray:
    """Each window's values (a row each) the median of its and its two neighbours' (the line's
    ends their own twice), NaN left out."""
    padded = np.pad(np.asarray(values, dtype=float), ((1, 1), (0, 0)), mode="edge")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # a row without a value
        return np.nanmedian(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)


def _interpolated(
    values: np.ndarray,
    window_positions: np.ndarray,
    positions: np.ndarray,
    empty: np.ndarray | None,
) -> np.ndarray:
    """`smoothed` before its Gaussian: each window's value the median of its and its two
    neighbours', linear between windows, NaN in the cells `empty`."""
    robust = _median_of_three(values)
    out = np.full((positions.size, robust.shape[1]), np.nan)
    for j in range(robust.shape[1]):
        held = ~np.isnan(robust[:, j])
        if held.any():
            out[:, j] = np.interp(positions, window_positions[held], robust[held, j])
    if empty is not None:
        out[empty] = np.nan
    return out


def smoothed_categories(
    labels: np.ndarray,
    window_positions: np.ndarray,
    positions: np.ndarray,
    depth_step: float,
    empty: np.ndarray | None = None,
) -> np.ndarray:
    """Categories (`labels`, a row per window at `window_positions`, a label per cell
    `depth_step` apart down its column, -1 where it has none) along the line at `positions`, as
    `smoothed` takes values along it before its Gaussian: each category's signed distance to its
    edges (inside it, how far to another; outside, minus how far to it) the median of a window's
    and its neighbours', linear between windows, the largest winning among those the two windows
    around hold there. A boundary deeper in one window than in the next runs straight between
    them, a category one window alone holds does not spread, one two windows hold ends just past
    them, and none shows between two windows that neither holds at that depth. No Gaussian: it
    would blur a thin layer away. -1 in the cells `empty`, and where no window holds a label."""
    labels = np.asarray(labels)
    kinds = np.unique(labels[labels >= 0])
    out = np.full((positions.size, labels.shape[1]), -1, dtype=int)
    if kinds.size == 0:
        return out
    far = labels.shape[1] * depth_step  # farther than any edge of a column
    robust = np.stack(
        [
            _median_of_three(
                np.array([_signed_distance(column, kind, depth_step, far) for column in labels])
            )
            for kind in kinds
        ]
    )  # (kinds, windows, cells)
    for j in range(labels.shape[1]):
        held = ~np.isnan(robust[0, :, j])
        if not held.any():
            continue
        held_positions, values = window_positions[held], robust[:, held, j]
        # Each window's category there: the one it is inside, or the nearest to it.
        own = values.argmax(axis=0)
        if held_positions.size == 1:
            out[:, j] = kinds[own[0]]
            continue
        right = np.clip(np.searchsorted(held_positions, positions), 1, held_positions.size - 1)
        left = right - 1
        span = held_positions[right] - held_positions[left]
        fraction = np.clip((positions - held_positions[left]) / span, 0.0, 1.0)
        between = (
            values[:, left] * (1 - fraction) + values[:, right] * fraction
        )  # (kinds, positions)
        which = np.arange(kinds.size)[:, None]
        allowed = (which == own[left]) | (which == own[right])
        out[:, j] = kinds[np.where(allowed, between, -np.inf).argmax(axis=0)]
    if empty is not None:
        out[empty] = -1
    return out


def _signed_distance(column: np.ndarray, kind: int, depth_step: float, far: float) -> np.ndarray:
    """Down a column of labels (-1: none): inside `kind`, how far (m) to another label, `far`
    without one; elsewhere, minus how far to `kind`, minus `far` without it; NaN where none."""
    inside = column == kind
    other = (column >= 0) & ~inside
    out = np.full(column.shape, np.nan)
    if inside.any():
        out[inside] = _cells_to_false(~other)[inside] * depth_step if other.any() else far
    if other.any():
        out[other] = -_cells_to_false(~inside)[other] * depth_step if inside.any() else -far
    return out


def _cells_to_false(mask: np.ndarray) -> np.ndarray:
    """How many cells from each True cell of `mask` to the nearest False one."""
    # An array: no output array is given.
    return cast(np.ndarray, distance_transform_edt(mask))


class AlongLine(Model):
    """A section's columns smoothed along the line (`along_line`): their positions, ground and
    floor elevations, the cells outside them, and the smoothing's window length."""

    positions: Array
    ground_elevations: Array
    floor_elevations: Array
    empty: Array  # (positions, elevations)
    window_m: float


def along_line(
    window_positions: np.ndarray,
    ground_elevations: np.ndarray,
    max_depths: np.ndarray,
    elevations: np.ndarray,
    window_m: float | None = None,
    at_least: int = 0,
) -> AlongLine:
    """The columns of windows at `window_positions` (their grounds at `ground_elevations`,
    reaching `max_depths` m down) smoothed along the line as `velocity_grid` smooths them:
    `smoothed_positions` (`at_least` of them), the ground straight from a window's middle to the
    next, the depths reached smoothed; over `window_m`, by default `default_window`."""
    positions = smoothed_positions(window_positions, at_least)
    width = window_m or default_window(window_positions)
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
        window_m=width,
    )


def informed_elevations(
    grid: VelocityGrid,
    windows: Sequence[tuple[float, float, float | None]],
    lateral_smoothing: bool = False,
    window_m: float | None = None,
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
    width = window_m or default_window(window_positions)
    along = smoothed(informed_depths[:, None], window_positions, positions, width)[:, 0]
    along[np.isnan(informed_depths)[nearest]] = np.nan
    return grid.ground_elevations - along


def interface_share_grid(
    grid: VelocityGrid,
    windows: Sequence[tuple[float, float, tuple[float, ...]]],
    lateral_smoothing: bool = False,
    window_m: float | None = None,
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
        width = window_m or default_window(window_positions)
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
    window_m: float | None = None,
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
        width = window_m or default_window(window_positions)
        along = smoothed(
            values[known], window_positions[known], grid.positions, width, grid.outside()
        )
        along[unknown] = np.nan
    along[grid.outside()] = np.nan
    return along


def smoothed_name(name: str) -> str:
    """A figure's name smoothed along the line: "_lateralsmooth" before its ".png"."""
    return name.removesuffix(".png") + SMOOTHED_SUFFIX + ".png"


class SectionWindow(Model):
    """A window's column in the sections: its middle, its ground's elevation, how deep its model
    reaches and how deep its data inform it (m; None when its measures do not say)."""

    position: float
    ground_elevation: float
    max_depth: float
    informed_depth: float | None
    # Per INTERFACE_DEPTH_STEP from its ground, the share of its kept models with an interface
    # there (none when its measures do not say).
    interface_shares: tuple[float, ...] = ()
    # Its kept models' shear velocities at each depth, as their 10th, 50th and 90th percentiles
    # (None: none).
    shear_velocity_spread: ShearVelocitySpread | None = None


class LineSection(Model):
    grid: VelocityGrid
    windows: list[SectionWindow]  # by position
    # Per column of the grid, the elevation down to which the data inform it (NaN: not known),
    # smoothed across positions as the grid is.
    informed_elevations: Array
    # On the grid, the share of the kept models with an interface (NaN: not known).
    interface_shares: Float32Array
    # On the grid, the kept models' relative uncertainty of their shear velocities,
    # U(z) = (P90 - P10) / (2 P50) (NaN: not known): what the depth informed is read from.
    shear_velocity_uncertainties: Float32Array


def section_window(folder: Path, model: VelocityModel) -> SectionWindow:
    """Window folder `folder`'s column, its model `model`: what its inversion saved, nothing
    measured (a report older than its kept models, or reading the depth informed by an older
    rule, not shown)."""
    report = load_report(folder / SAMPLES_FILE, ModelReport)
    measures = report.inversion if report is not None else None
    # How deep its models were built (a layered model's own file ends half way into the
    # half-space); the model's own depth without measures.
    max_depth = round(
        measures.depth_max_m if measures is not None else float(np.sum(model.thicknesses)), 2
    )
    informed = None
    if measures is not None and (known := informed_depth(measures)) is not None:
        # All of it: the model's own depth, the bottom the section draws.
        informed = max_depth if measures.useful_depth_m is None else known
    return SectionWindow(
        position=float(model.position.x),
        ground_elevation=float(model.position.z),
        max_depth=max_depth,
        informed_depth=informed,
        interface_shares=measures.interfaces if measures is not None else (),
        shear_velocity_spread=load_shear_velocity_spread(folder),
    )


def line_section(
    run_folder: Path,
    units: Sequence[str],
    model: ModelName = DEFAULT_MODEL,
    lateral_smoothing: bool = False,
    window_m: float | None = None,
) -> LineSection | None:
    """The section of the model `model` of the window folders of `units` on a grid, and each
    window's column (section_window), each read once; None with fewer than two windows holding
    the model. Smoothed along the line (`lateral_smoothing`) over a share of a window's length
    `window_m` (what a window's model describes); each column down to its models' depth, no
    half-space carried further."""
    found = {
        unit: one for unit in units if (one := window_model(run_folder / unit, model)) is not None
    }
    if len(found) < 2:
        return None
    ordered = sorted(found.items(), key=lambda item: item[1].position.x)
    section = VelocitySection(models=tuple(one for _, one in ordered))
    windows = [section_window(run_folder / unit, one) for unit, one in ordered]
    grid = velocity_grid(
        section,
        lateral_smoothing,
        window_m=window_m,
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
        informed_elevations=informed_elevations(grid, informed, lateral_smoothing, window_m),
        interface_shares=interface_share_grid(grid, shares, lateral_smoothing, window_m),
        shear_velocity_uncertainties=shear_velocity_uncertainty_grid(
            grid, spreads, lateral_smoothing, window_m
        ),
    )


class InversionSection(LineProduct):
    """The line's section of DEFAULT_MODEL (line_section) as the windows' columns (`plain`) and
    smoothed along the line over a share of a window's length (`smoothed`); None with fewer than
    two windows inverted."""

    FILE: ClassVar[str] = "SeismicInversion_Section_0000.hdf5"
    STAGE: ClassVar[Stage] = "inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("inversion",)

    plain: LineSection | None = None
    smoothed: LineSection | None = None


def inversion_section(run_folder: Path) -> InversionSection:
    """Run `run_folder`'s section, of the inversions its windows hold now, smoothed over its
    window length."""
    made_of = product_inputs(run_folder, InversionSection)
    units = window_folders(run_folder)
    window_m = window_length(run_folder)
    return InversionSection(
        plain=line_section(run_folder, units, DEFAULT_MODEL, False, window_m),
        smoothed=line_section(run_folder, units, DEFAULT_MODEL, True, window_m),
        made_of=made_of,
    )


def save_section(run_folder: Path, product: InversionSection) -> None:
    """The figures of `product` as Visualization shows them (section_figure), at run folder
    `run_folder`'s root: as the windows' columns (SECTION_FIGURE) and smoothed along the line
    (smoothed_name); with them, the line at a glance at sigpipe's limits (save_line_summary).
    Those from before removed."""
    figures = {SECTION_FIGURE: product.plain, smoothed_name(SECTION_FIGURE): product.smoothed}
    for name in (*figures, LINE_SUMMARY_FIGURE):
        (run_folder / name).unlink(missing_ok=True)
    for name, section in figures.items():
        if section is not None:
            figure = section_figure(section)
            save_figure(figure, run_folder / name)
            plt.close(figure)
    limits = ModelLimits()
    save_line_summary(run_folder, window_folders(run_folder), limits.max_misfit, limits.max_rhat)


def section_figure(section: LineSection) -> Figure:
    """`section`'s shear velocities, their uncertainty U and its interfaces stacked, as
    Visualization's section card draws them (terrain, afmhot_r from 0, Purples on a square-root
    scale from 0), each veiled below the depth the data inform; U or the interfaces left out when
    none is known."""
    grid = section.grid
    panels = [
        SectionPanel(
            positions=grid.positions,
            ys=grid.elevations,
            values=grid.shear_velocities,
            label="Vs [m/s]",
            cmap="terrain",
            informed_elevations=section.informed_elevations,
            floor_elevations=grid.floor_elevations,
        )
    ]
    uncertainties = 100 * section.shear_velocity_uncertainties
    if np.isfinite(uncertainties).any():
        panels.append(
            SectionPanel(
                positions=grid.positions,
                ys=grid.elevations,
                values=uncertainties,
                label="Vs uncertainty [%]",
                cmap="afmhot_r",
                norm=colors.Normalize(vmin=0.0, vmax=max(1.0, float(np.nanmax(uncertainties)))),
                informed_elevations=section.informed_elevations,
                floor_elevations=grid.floor_elevations,
            )
        )
    interface_shares = 100 * section.interface_shares
    if np.isfinite(interface_shares).any():
        top = max(1.0, float(np.nanmax(interface_shares)))
        panels.append(
            SectionPanel(
                positions=grid.positions,
                ys=grid.elevations,
                values=interface_shares,
                label="Interfaces [%]",
                cmap="Purples",
                norm=colors.PowerNorm(0.5, vmin=0.0, vmax=top),
                informed_elevations=section.informed_elevations,
                floor_elevations=grid.floor_elevations,
            )
        )
    return plot_sections(panels)


def picked_curve(folder: Path, mode: int) -> DispersionCurve | None:
    """The curve of mode `mode` picked in window folder `folder`; None when it has none."""
    return next((curve for curve in load_curves(folder) if curve.mode == mode), None)


def predicted_curve(
    folder: Path, observed: DispersionCurve, model: ModelName = DEFAULT_MODEL
) -> DispersionCurve | None:
    """The curve `model` predicts for `observed` (its wave's mode, its velocity type), as the
    inversion saved it in window folder `folder`, at `observed`'s position (the forward model
    knows none); None when the inversion left that curve out."""
    path = predicted_path(folder, model)
    if not path.exists():
        return None
    kind = (observed.wave_type, observed.velocity_type, observed.mode)
    predicted = next(
        (
            curve
            for curve in DispersionCurves.load(path).curves
            if (curve.wave_type, curve.velocity_type, curve.mode) == kind
        ),
        None,
    )
    if predicted is None:
        return None
    return predicted.replace(acquisition=observed.acquisition, velocity_stds=None)


def comparison_sections(
    run_folder: Path,
    units: Sequence[str],
    mode: int,
    model: ModelName = DEFAULT_MODEL,
) -> tuple[DispersionSection, DispersionSection] | None:
    """The picked curves of mode `mode` along the line, and the curves `model` predicts for them,
    over the window folders of `units` holding both; None with fewer than two."""
    observed: list[DispersionCurve] = []
    predicted: list[DispersionCurve] = []
    for unit in units:
        picked = picked_curve(run_folder / unit, mode)
        modeled = None if picked is None else predicted_curve(run_folder / unit, picked, model)
        if picked is None or modeled is None:
            continue
        observed.append(picked)
        predicted.append(modeled)
    if len(observed) < 2:
        return None
    return (
        DispersionSection(curves=tuple(observed)),
        DispersionSection(curves=tuple(predicted)),
    )


def save_comparison_figures(grids: ComparisonGrids, stem: Path) -> Path:
    """`grids` as Visualization's pseudo-section comparison draws them (picked and modelled on
    one cividis scale, the residual on bwr around 0), by frequency (`stem`.png) and by
    wavelength, increasing downward (`stem`_wavelength.png); the first's path."""
    views = (
        (
            "",
            "Frequency [Hz]",
            False,
            grids.frequencies,
            grids.observed_phase_velocities_by_frequency,
            grids.predicted_phase_velocities_by_frequency,
            grids.phase_velocity_residuals_by_frequency,
        ),
        (
            WAVELENGTH_SUFFIX,
            "Wavelength [m]",
            True,
            grids.wavelengths,
            grids.observed_phase_velocities_by_wavelength,
            grids.predicted_phase_velocities_by_wavelength,
            grids.phase_velocity_residuals_by_wavelength,
        ),
    )
    paths: list[Path] = []
    for suffix, label, downward, ys, observed, predicted, residual in views:
        low = float(np.nanmin([np.nanmin(observed), np.nanmin(predicted)]))
        high = float(np.nanmax([np.nanmax(observed), np.nanmax(predicted)]))
        shared = colors.Normalize(vmin=low, vmax=max(high, low + 1.0))
        bound = float(np.nanmax(np.abs(residual))) if np.isfinite(residual).any() else 1.0
        panels = [
            SectionPanel(
                positions=grids.positions,
                ys=ys,
                values=observed,
                label="Picked phase velocity [m/s]",
                cmap="cividis",
                norm=shared,
            ),
            SectionPanel(
                positions=grids.positions,
                ys=ys,
                values=predicted,
                label="Modelled phase velocity [m/s]",
                cmap="cividis",
                norm=shared,
            ),
            SectionPanel(
                positions=grids.positions,
                ys=ys,
                values=residual,
                label="Residual [%]",
                cmap="bwr",
                norm=colors.Normalize(vmin=-max(bound, 0.1), vmax=max(bound, 0.1)),
            ),
        ]
        figure = plot_sections(panels, label, downward)
        path = stem.with_name(f"{stem.name}{suffix}.png")
        save_figure(figure, path)
        plt.close(figure)
        paths.append(path)
    return paths[0]


class ComparisonGrids(Model):
    """The pseudo-section comparison of mode `mode` of `wave_type` waves on grids: picked,
    predicted and their residual (%, of the predicted), by position and frequency, and by
    position and wavelength (as a pseudo-section's)."""

    wave_type: WaveType
    mode: int = Field(ge=0)
    positions: Array
    frequencies: Array
    wavelengths: Array
    observed_phase_velocities_by_frequency: Float32Array
    predicted_phase_velocities_by_frequency: Float32Array
    phase_velocity_residuals_by_frequency: Float32Array
    observed_phase_velocities_by_wavelength: Float32Array
    predicted_phase_velocities_by_wavelength: Float32Array
    phase_velocity_residuals_by_wavelength: Float32Array


def grids_of(observed: DispersionSection, predicted: DispersionSection) -> ComparisonGrids:
    """`observed` against `predicted` on both grids; ValueError for sections of two kinds
    (pseudo_section_comparison_grids)."""
    positions, frequencies, by_f_observed, by_f_predicted, by_f_residual = (
        pseudo_section_comparison_grids(observed, predicted)
    )
    _, wavelengths, by_l_observed, by_l_predicted, by_l_residual = pseudo_section_comparison_grids(
        observed, predicted, along="wavelength"
    )
    return ComparisonGrids(
        wave_type=observed.wave_type,
        mode=observed.mode,
        positions=positions,
        frequencies=frequencies,
        wavelengths=wavelengths,
        observed_phase_velocities_by_frequency=by_f_observed,
        predicted_phase_velocities_by_frequency=by_f_predicted,
        phase_velocity_residuals_by_frequency=by_f_residual,
        observed_phase_velocities_by_wavelength=by_l_observed,
        predicted_phase_velocities_by_wavelength=by_l_predicted,
        phase_velocity_residuals_by_wavelength=by_l_residual,
    )


def comparison_grids(
    run_folder: Path,
    units: Sequence[str],
    mode: int,
    model: ModelName = DEFAULT_MODEL,
) -> ComparisonGrids | None:
    """The picked curves of mode `mode` against those `model` gives back, on grids; None with
    fewer than two windows holding both."""
    sections = comparison_sections(run_folder, units, mode, model)
    if sections is None:
        return None
    return grids_of(*sections)


class InversionComparisons(LineProduct):
    """Each mode's picked curves against those DEFAULT_MODEL gives back (comparison_grids),
    under its name (mode_name), all of one wave: the modes picked and modelled in two windows or
    more."""

    FILE: ClassVar[str] = "SeismicInversion_Comparisons_0000.hdf5"
    STAGE: ClassVar[Stage] = "inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("picking", "inversion")

    comparisons: dict[str, ComparisonGrids] = Field(default_factory=dict)

    @field_validator("comparisons")
    @classmethod
    def _of_one_wave(cls, comparisons: dict[str, ComparisonGrids]) -> dict[str, ComparisonGrids]:
        under_mode_names("A line's comparisons", comparisons)
        return comparisons


def inversion_comparisons(run_folder: Path) -> InversionComparisons:
    """Run `run_folder`'s comparisons, of the curves and inversions its windows hold now."""
    made_of = product_inputs(run_folder, InversionComparisons)
    units = window_folders(run_folder)
    picked = {curve.mode for unit in units for curve in load_curves(run_folder / unit)}
    comparisons: dict[str, ComparisonGrids] = {}
    for mode in sorted(picked):
        grids = comparison_grids(run_folder, units, mode)
        if grids is not None:
            comparisons[mode_name(grids.wave_type, grids.mode)] = grids
    return InversionComparisons(comparisons=comparisons, made_of=made_of)


def save_comparisons(run_folder: Path, product: InversionComparisons) -> None:
    """The figures of `product`'s comparisons (save_comparison_figures), at run folder
    `run_folder`'s root (COMPARISON_STEM), those from before removed."""
    for path in run_folder.glob(f"{COMPARISON_STEM}_*.png"):
        path.unlink(missing_ok=True)
    for label, grids in product.comparisons.items():
        save_comparison_figures(grids, run_folder / f"{COMPARISON_STEM}_{label}")
