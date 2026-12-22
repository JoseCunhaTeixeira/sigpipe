"""What the pickers share: a column's peaks and their refinement, the cells inside a lasso and
the curve kept inside it, picks cleaned and smoothed, a curve made of picks with its Lorentzian
spread, and a curve resampled over wavelength."""

import math
from collections.abc import Sequence

import numpy as np
from matplotlib.path import Path
from scipy.interpolate import make_smoothing_spline
from scipy.ndimage import median_filter

from sigpipe.algorithms.dispersion.imaging.phase_shift import summed_traces
from sigpipe.algorithms.dispersion.resolution import max_resolvable_wavelength
from sigpipe.objects.acquisition.acquisition import Acquisition
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.dispersion.picking import FINEST_STEP_FRACTION, WAVELENGTH_STEP_FRACTION

# The uncertainty a phase velocity is given, as a fraction of the velocities the receivers that
# imaged it resolve around it: the Lorentzian's 10^-a, a = 0.5 (O'Neill's), at most
# MAX_UNCERTAINTY_FRACTION of the velocity and at least MIN_UNCERTAINTY_M_PER_S (SWIP's bounds).
UNCERTAINTY_FRACTION = 10**-0.5
MAX_UNCERTAINTY_FRACTION = 0.4
MIN_UNCERTAINTY_M_PER_S = 5.0
# Neighbouring cells of a column within this fraction of its largest value are level: float noise
# (an image's sums, near 1e-16 of it) makes no peak on a flat top or a plateau, nor shifts a flat
# top's refined velocity, while any bump an image holds (float32 keeps 6e-8 of a value) stays one.
FLAT_MARGIN_FRACTION = 1e-9
# A wavelength within this fraction of the resampling step of a grid's is on it: a pick's float
# noise (float32 velocities over frequencies, a micrometre on 13 m) neither drops a grid
# wavelength at a curve's end nor counts it twice where the curve turns back on it.
WAVELENGTH_MARGIN_IN_STEPS = 1e-3
# How far a fraction may lie off a whole number of FINEST_STEP_FRACTION and be one.
FRACTION_MARGIN = 1e-9


def lorentzian_uncertainty(
    frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray, acquisition: Acquisition | None
) -> np.ndarray | None:
    """Per-point phase-velocity uncertainty from the receiver array's resolving power: the
    Lorentzian resolution of O'Neill (2003) over N dx with a = 0.5, where SWIP's lorentzerr.m
    (Pasquet and Bodet, 2017) takes (N - 1) dx and a = 0.55. The N traces the phase shift sums
    (summed_traces: a virtual source's own receiver is not one), its receivers a mean spacing dx
    apart along the ground (receiver_spacings), resolve slowness to
    1 / (2 f N dx 10^(1 / sqrt(N dx))); the uncertainty is UNCERTAINTY_FRACTION of the velocities
    within that slowness of the pick's, capped and floored. Where the resolution reaches the
    pick's slowness (its longest wavelengths), every faster velocity fits: the cap. A tighter
    array (more receivers, smaller spacing) resolves velocity more precisely, so its curve gets a
    smaller uncertainty.

    Returns None when the acquisition's geometry isn't known (e.g. a stacked
    dispersion image whose shots don't share a single geometry) — there is
    no array to derive a resolving power from.
    """
    window_length_m = max_resolvable_wavelength(acquisition)
    if window_length_m is None or acquisition is None:
        return None
    spacing_m = window_length_m / (len(acquisition.receivers) - 1)
    summed_count = int(summed_traces(acquisition.offsets_m).sum())

    factor = 10 ** (1 / np.sqrt(summed_count * spacing_m))
    with np.errstate(divide="ignore"):  # 0 Hz resolves no slowness
        resolutions_s_per_m = 1 / (2 * frequencies_hz * summed_count * factor * spacing_m)
    slownesses_s_per_m = 1 / velocities_m_per_s
    faster_m_per_s = np.divide(
        1.0,
        slownesses_s_per_m - resolutions_s_per_m,
        out=np.full(slownesses_s_per_m.shape, np.inf),
        where=slownesses_s_per_m > resolutions_s_per_m,
    )
    slower_m_per_s = 1 / (slownesses_s_per_m + resolutions_s_per_m)

    raw = UNCERTAINTY_FRACTION * (faster_m_per_s - slower_m_per_s)
    uncertainty = np.minimum(raw, MAX_UNCERTAINTY_FRACTION * velocities_m_per_s)
    return np.where(raw < MIN_UNCERTAINTY_M_PER_S, MIN_UNCERTAINTY_M_PER_S, uncertainty)


def curve_from_picks(
    image: DispersionImage,
    frequencies_hz: np.ndarray,
    velocities_m_per_s: np.ndarray,
    mode: int,
    *,
    smooth: bool = True,
) -> DispersionCurve:
    """Mode `mode`'s picks on `image` (their outliers replaced: replace_outliers) as a curve of
    the image's wave and velocity type, under its acquisition, at its position, the picks kept
    with it (picked_frequencies_hz, picked_velocities_m_per_s): through them smoothed (smoothed)
    where `smooth`, else through them; phase velocities with their Lorentzian uncertainties
    (lorentzian_uncertainty), group velocities with none, no spread being known for them yet."""
    curve_m_per_s = smoothed(frequencies_hz, velocities_m_per_s) if smooth else velocities_m_per_s
    return DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=curve_m_per_s,
        velocity_stds_m_per_s=lorentzian_uncertainty(
            frequencies_hz, curve_m_per_s, image.acquisition
        )
        if image.velocity_type == "phase"
        else None,
        wave_type=image.wave_type,
        velocity_type=image.velocity_type,
        mode=mode,
        acquisition=image.acquisition,
        position=image.position,
        picked_frequencies_hz=frequencies_hz,
        picked_velocities_m_per_s=velocities_m_per_s,
    )


def resample_wavelength(
    curve: DispersionCurve,
    step_fraction: float = WAVELENGTH_STEP_FRACTION,
    min_point_count: int | None = None,
) -> DispersionCurve:
    """Resample a picked curve onto the wavelength grid of `step_fraction`.

    The grid's wavelengths are (1 + step_fraction)^k m, k whole, each `step_fraction` longer than
    the one before: every curve's points lie on the same wavelengths, spread evenly along the
    curve's logarithm. Where the curve's wavelengths hold fewer than `min_point_count` of them (a
    narrow curve), the grid of the largest finer fraction holding them, which holds the
    `step_fraction` grid's own (_fraction_holding). Velocity (and uncertainty, if present) is
    interpolated linearly in wavelength (velocity / frequency) between the curve's points, so
    that along each chord the frequency runs one way (a steep step comes out as a ramp, never as
    a zigzag), then converted back to frequency and re-sorted by frequency. A curve whose
    wavelengths hold none of the grid's keeps its first point. Where the curve's wavelength turns
    back (its velocity rising faster than its frequency, a stretch of inverse dispersion), the
    curve meets a wavelength more than once: each meeting is kept, along the curve (_crossings).
    """
    frequencies_hz = curve.frequencies_hz
    velocities_m_per_s = curve.velocities_m_per_s
    wavelengths_m = velocities_m_per_s / frequencies_hz
    if min_point_count is not None:
        step_fraction = _fraction_holding([wavelengths_m], step_fraction, min_point_count)

    # Each wavelength in the grid's steps, the grid's at whole steps, each end's to the margin.
    steps = _in_steps(wavelengths_m, step_fraction)
    first_step, last_step = _grid_ends(steps)

    if first_step > last_step:
        return curve.replace(
            frequencies_hz=frequencies_hz[:1],
            velocities_m_per_s=velocities_m_per_s[:1],
            velocity_stds_m_per_s=curve.velocity_stds_m_per_s[:1]
            if curve.velocity_stds_m_per_s is not None
            else None,
        )

    grid_steps = np.arange(first_step, last_step + 1, dtype=np.float64)
    grid_wavelengths_m = (1 + step_fraction) ** grid_steps
    margin = WAVELENGTH_MARGIN_IN_STEPS

    by_frequency = np.argsort(frequencies_hz, kind="stable")
    changes = np.diff(steps[by_frequency])
    one_way = bool(np.all(changes > margin) or np.all(changes < -margin))
    if not one_way:
        grid_steps, resampled_velocities_m_per_s, resampled_velocity_stds_m_per_s = _crossings(
            steps[by_frequency],
            wavelengths_m[by_frequency],
            velocities_m_per_s[by_frequency],
            curve.velocity_stds_m_per_s[by_frequency]
            if curve.velocity_stds_m_per_s is not None
            else None,
            grid_steps,
            grid_wavelengths_m,
            margin,
        )
        grid_wavelengths_m = (1 + step_fraction) ** grid_steps
    else:
        # An end of the grid on the curve's to the margin is read at the curve's end, nothing
        # extrapolated: the curve's points in wavelength order (ties in the curve's order).
        within_m = np.clip(grid_wavelengths_m, np.min(wavelengths_m), np.max(wavelengths_m))
        by_wavelength = np.argsort(steps, kind="stable")
        resampled_velocities_m_per_s = np.interp(
            within_m, wavelengths_m[by_wavelength], velocities_m_per_s[by_wavelength]
        )
        resampled_velocity_stds_m_per_s = (
            np.interp(
                within_m, wavelengths_m[by_wavelength], curve.velocity_stds_m_per_s[by_wavelength]
            )
            if curve.velocity_stds_m_per_s is not None
            else None
        )
    resampled_frequencies_hz = resampled_velocities_m_per_s / grid_wavelengths_m
    order = np.argsort(resampled_frequencies_hz)
    resampled_frequencies_hz = resampled_frequencies_hz[order]
    resampled_velocities_m_per_s = resampled_velocities_m_per_s[order]
    if resampled_velocity_stds_m_per_s is not None:
        resampled_velocity_stds_m_per_s = resampled_velocity_stds_m_per_s[order]

    return curve.replace(
        frequencies_hz=resampled_frequencies_hz,
        velocities_m_per_s=resampled_velocities_m_per_s,
        velocity_stds_m_per_s=resampled_velocity_stds_m_per_s,
    )


def _in_steps(wavelengths_m: np.ndarray, step_fraction: float) -> np.ndarray:
    """`wavelengths_m` in steps of the grid of `step_fraction`: (1 + step_fraction)^steps m."""
    return np.log(np.asarray(wavelengths_m, dtype=np.float64)) / np.log1p(step_fraction)


def _grid_ends(steps: np.ndarray) -> tuple[int, int]:
    """The first and the last whole step within `steps`, each end's to the margin."""
    return (
        int(np.ceil(np.min(steps) - WAVELENGTH_MARGIN_IN_STEPS)),
        int(np.floor(np.max(steps) + WAVELENGTH_MARGIN_IN_STEPS)),
    )


def _fraction_holding(
    runs_wavelengths_m: Sequence[np.ndarray], step_fraction: float, min_point_count: int
) -> float:
    """`step_fraction`, or where its grid holds fewer than `min_point_count` wavelengths within
    the runs' (`runs_wavelengths_m`, each run's: a narrow curve, or one in short pieces), the
    largest finer fraction whose grid holds that many, among those whose grids hold
    `step_fraction`'s (each of its steps divided in n equal steps of the logarithm, n whole), down
    to FINEST_STEP_FRACTION; where none does, the finest of them (`step_fraction` itself if
    finer)."""
    step = math.log1p(step_fraction)
    finest_count = max(1, math.floor(step / math.log1p(FINEST_STEP_FRACTION) + FRACTION_MARGIN))
    fractions = [math.expm1(step / count) for count in range(1, finest_count + 1)]
    for fraction in fractions:
        if sum(_grid_count(run, fraction) for run in runs_wavelengths_m) >= min_point_count:
            return fraction
    return fractions[-1]


def _grid_count(wavelengths_m: np.ndarray, step_fraction: float) -> int:
    """How many wavelengths of the grid of `step_fraction` lie within `wavelengths_m`'s."""
    first_step, last_step = _grid_ends(_in_steps(wavelengths_m, step_fraction))
    return max(0, last_step - first_step + 1)


def _crossings(
    steps: np.ndarray,
    wavelengths_m: np.ndarray,
    velocities_m_per_s: np.ndarray,
    velocity_stds_m_per_s: np.ndarray | None,
    grid_steps: np.ndarray,
    grid_wavelengths_m: np.ndarray,
    margin: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Where a curve, its points in frequency order at `steps` (their `wavelengths_m` in the
    grid's steps), meets each wavelength of the grid (`grid_steps`, `grid_wavelengths_m`), every
    time: the grid's steps met, the velocities there (and uncertainties, if given), interpolated
    linearly in wavelength between the two points around. A wavelength met at a point (within
    `margin` steps of it) is taken once there; a stretch no longer than `margin` (a wavelength
    held) meets none."""
    met_steps: list[np.ndarray] = []
    met_velocities: list[np.ndarray] = []
    met_velocity_stds_m_per_s: list[np.ndarray] = []

    def within(start_step: float, end_step: float) -> np.ndarray:
        return (grid_steps >= min(start_step, end_step) - margin) & (
            grid_steps <= max(start_step, end_step) + margin
        )

    moving: list[int] = np.flatnonzero(np.abs(np.diff(steps)) > margin).tolist()
    for i, following in zip(moving, [*moving[1:], None], strict=True):
        end_step = steps[i + 1]
        meets = within(steps[i], end_step)
        if following is not None:
            # A wavelength at its end that the next moving stretch meets too: the next one's.
            meets &= (np.abs(grid_steps - end_step) > margin) | ~within(
                steps[following], steps[following + 1]
            )
        stretch_steps = grid_steps[meets]
        fraction = (grid_wavelengths_m[meets] - wavelengths_m[i]) / (
            wavelengths_m[i + 1] - wavelengths_m[i]
        )
        met_steps.append(stretch_steps)
        met_velocities.append(
            velocities_m_per_s[i] + fraction * (velocities_m_per_s[i + 1] - velocities_m_per_s[i])
        )
        if velocity_stds_m_per_s is not None:
            met_velocity_stds_m_per_s.append(
                velocity_stds_m_per_s[i]
                + fraction * (velocity_stds_m_per_s[i + 1] - velocity_stds_m_per_s[i])
            )
    if not met_steps:
        empty = np.empty(0)
        return empty, empty, empty if velocity_stds_m_per_s is not None else None
    return (
        np.concatenate(met_steps),
        np.concatenate(met_velocities),
        np.concatenate(met_velocity_stds_m_per_s) if velocity_stds_m_per_s is not None else None,
    )


# The most columns between two picks that a box's or a lasso's pick bridges when resampled:
# farther apart, the image has no peak between them within its bounds, and nothing is made up there.
BRIDGED_COLUMNS = 2


def resample_runs(
    curve: DispersionCurve,
    rows: np.ndarray,
    step_fraction: float = WAVELENGTH_STEP_FRACTION,
    bridged: int = BRIDGED_COLUMNS,
    min_point_count: int | None = None,
) -> DispersionCurve:
    """`curve`, its points picked on the image's `rows`, resampled over wavelength along it
    (resample_wavelength) run by run: picks at most `bridged` columns apart in one run, a run of
    a single pick dropped; every run on the grid of `step_fraction`, or where the runs'
    wavelengths hold fewer than `min_point_count` of its, of the largest finer fraction holding
    them (_fraction_holding); a run holding none of the grid's wavelengths dropped too, so that
    every point lies on the grid. Across a wider gap a single resampling would draw a chord, off
    the ridge; each run keeps to its picks, and none left keeps no point."""
    rows = np.asarray(rows)
    breaks = np.flatnonzero(np.diff(rows) > bridged) + 1
    runs = [run for run in np.split(np.arange(rows.size), breaks) if run.size >= 2]
    wavelengths_m = curve.wavelengths_m
    if min_point_count is not None and runs:
        step_fraction = _fraction_holding(
            [wavelengths_m[run] for run in runs], step_fraction, min_point_count
        )
    runs = [run for run in runs if _grid_count(wavelengths_m[run], step_fraction)]
    pieces = [
        resample_wavelength(
            curve.replace(
                frequencies_hz=curve.frequencies_hz[run],
                velocities_m_per_s=curve.velocities_m_per_s[run],
                velocity_stds_m_per_s=curve.velocity_stds_m_per_s[run]
                if curve.velocity_stds_m_per_s is not None
                else None,
            ),
            step_fraction=step_fraction,
        )
        for run in runs
    ]
    if not pieces:
        empty = np.empty(0)
        return curve.replace(
            frequencies_hz=empty,
            velocities_m_per_s=empty,
            velocity_stds_m_per_s=None if curve.velocity_stds_m_per_s is None else empty,
        )
    frequencies_hz = np.concatenate([piece.frequencies_hz for piece in pieces])
    order = np.argsort(frequencies_hz, kind="stable")
    piece_velocity_stds_m_per_s = [piece.velocity_stds_m_per_s for piece in pieces]
    return curve.replace(
        frequencies_hz=frequencies_hz[order],
        velocities_m_per_s=np.concatenate([piece.velocities_m_per_s for piece in pieces])[order],
        velocity_stds_m_per_s=np.concatenate(
            [one for one in piece_velocity_stds_m_per_s if one is not None]
        )[order]
        if all(one is not None for one in piece_velocity_stds_m_per_s)
        else None,
    )


# The faintest peak a pick takes, as a fraction of the brightest value it may take in its column:
# fainter, a bump beside the ridge (a sidelobe, noise) where the bounds cut the ridge itself.
PEAK_FRACTION = 0.5


def brightest_peaks(
    values: np.ndarray,
    velocities_m_per_s: np.ndarray,
    within: np.ndarray,
    fraction: float = PEAK_FRACTION,
) -> tuple[np.ndarray, np.ndarray]:
    """Per frequency (row) of `values` [frequency, velocity]: the brightest of the column's peaks
    `within` the bounds (a [frequency, velocity] mask), when it reaches `fraction` of the brightest
    value within them, its velocity refined between cells (refined_peaks). The rows picked, and
    their velocities.

    A peak is where the whole column rises into a cell and falls after it (column_peaks), so
    that where a bound cuts a ridge still rising at its edge, the column gives no pick: the
    ridge's maximum lies beyond, and the edge is not where the image peaks. Each column of a
    phase-shift image is a frequency's own delay and sum, so its peak is that frequency's
    velocity, however steep the curve there."""
    column = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0)
    peaks = column_peaks(column)
    held = np.where(within, column, -np.inf)
    brightest = held.max(axis=1, initial=-np.inf)
    candidates = peaks & within & (column >= fraction * brightest[:, None])
    rows = np.flatnonzero(candidates.any(axis=1))
    cells = np.argmax(np.where(candidates[rows], column[rows], -np.inf), axis=1)
    return rows, refined_peaks(column, velocities_m_per_s, rows, cells)


def column_peaks(values: np.ndarray) -> np.ndarray:
    """[frequency, velocity] mask: the cells each column of `values` rises into and falls after,
    past any flat stretch: a flat top (level within FLAT_MARGIN_FRACTION) is one peak, its middle
    cell (the lower of two). A column that only rises, or only falls, has none, whatever steps
    rounding leaves on its slope; nor has a flat one, nor its edges. The one definition of a
    column's peak: the picker's, the tracker's and the measures'."""
    differences = np.diff(values, axis=1)  # step j: from cell j to j + 1
    margins = FLAT_MARGIN_FRACTION * np.abs(values).max(axis=1, keepdims=True)
    steps = np.where(np.abs(differences) > margins, np.sign(differences), 0.0)
    step_count = steps.shape[1]
    step_indices = np.arange(step_count)
    # The last step that changes the value before each cell, and the first from it on.
    before = np.maximum.accumulate(np.where(steps != 0, step_indices, -1), axis=1)
    after = np.minimum.accumulate(np.where(steps != 0, step_indices, step_count)[:, ::-1], axis=1)[
        :, ::-1
    ]
    rises = np.take_along_axis(steps, np.clip(before, 0, None), axis=1) > 0
    rises &= before >= 0
    falls = np.take_along_axis(steps, np.clip(after, None, step_count - 1), axis=1) < 0
    falls &= after < step_count
    # Cell j (inner): risen into by the steps before it (to j - 1), falling from step j on; its
    # flat top from the cell after that rise to the cell the fall leaves.
    first, last = before[:, :-1] + 1, after[:, 1:]
    middle = np.arange(1, values.shape[1] - 1) == (first + last) // 2
    peaks = np.zeros(values.shape, dtype=bool)
    peaks[:, 1:-1] = rises[:, :-1] & falls[:, 1:] & middle
    return peaks


def refined_peaks(
    values: np.ndarray, velocities_m_per_s: np.ndarray, rows: np.ndarray, cells: np.ndarray
) -> np.ndarray:
    """The velocity of each peak (`rows`, `cells`: inner cells of `values`), between cells: the
    vertex of the parabola through the peak and its two neighbours, at most half a cell away; the
    peak's own where the three are level (within FLAT_MARGIN_FRACTION of its column's largest)."""
    if rows.size == 0:
        return np.empty(0)
    left, peak, right = (values[rows, cells + neighbour] for neighbour in (-1, 0, 1))
    curvature = left - 2 * peak + right
    margins = FLAT_MARGIN_FRACTION * np.abs(values[rows]).max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where(curvature < -margins, 0.5 * (left - right) / curvature, 0.0)
    shift = np.clip(np.nan_to_num(shift), -0.5, 0.5)
    step_m_per_s = np.where(
        shift >= 0,
        velocities_m_per_s[cells + 1] - velocities_m_per_s[cells],
        velocities_m_per_s[cells] - velocities_m_per_s[cells - 1],
    )
    return velocities_m_per_s[cells] + shift * step_m_per_s


def replace_outliers(velocities_m_per_s: np.ndarray) -> np.ndarray:
    """Picked `velocities_m_per_s` (in frequency order), each point standing apart from both its
    neighbours (beyond 2.5 times the median distance, and 1 % of its velocity, from the median of
    itself and them) given that median, its nearer neighbour's velocity: a lone stray column comes
    back to its ridge, where the others' interpolation would draw a spike; two columns side by
    side stay as picked, a bump of the ridge or a step onto another ridge (the user's choice,
    2026-12-22: a wider median turned a ridge's bump two columns wide upside down)."""
    velocities_m_per_s = velocities_m_per_s.copy()  # its outliers replaced in place
    # The ends padded with their own values: zeros would make them outliers.
    medians = median_filter(velocities_m_per_s, size=3, mode="nearest")
    residual = np.abs(velocities_m_per_s - medians) / medians
    # On a monotonic stretch each point is its neighbours' median: with more than half the curve
    # such, the median distance is 0, and without a floor any point off it would be an outlier.
    outliers = residual > max(2.5 * float(np.median(residual)), 0.01)
    velocities_m_per_s[outliers] = medians[outliers]
    return velocities_m_per_s


def smoothed(frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray) -> np.ndarray:
    """`velocities_m_per_s` smoothed: the smoothing spline of ln v over ln f whose smoothness
    generalized cross-validation chooses (scipy's make_smoothing_spline), as little as the picks'
    own scatter calls for. Where they follow a steep branch and its knee, so does the curve, which
    one polynomial over much of it would cut across; where they scatter about a flat stretch, it is
    smoothed as much. Under 5 points, or frequencies not increasing, kept as picked."""
    if (
        frequencies_hz.size < 5
        or np.any(frequencies_hz <= 0)
        or np.any(velocities_m_per_s <= 0)
        or np.any(np.diff(frequencies_hz) <= 0)
    ):
        return velocities_m_per_s
    log_frequencies = np.log(frequencies_hz)
    spline = make_smoothing_spline(log_frequencies, np.log(velocities_m_per_s))
    return np.exp(spline(log_frequencies))


def prominences(columns: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """Each column's height at its peak index over its median height (both above the floor)."""
    heights = columns[np.arange(peaks.size), peaks]
    return heights / np.maximum(np.median(columns, axis=1), 1e-3)


def lasso_cells(
    image: DispersionImage, lasso_vertices: Sequence[tuple[float, float]]
) -> np.ndarray:
    """[frequency, velocity] mask: the cells of `image` inside `lasso_vertices`, its (frequency, velocity)
    vertices closed as drawn."""
    lasso = Path(lasso_vertices)
    grid_frequencies_hz, grid_velocities_m_per_s = np.meshgrid(
        image.frequencies_hz, image.velocities_m_per_s, indexing="ij"
    )
    return lasso.contains_points(
        np.column_stack([grid_frequencies_hz.ravel(), grid_velocities_m_per_s.ravel()])
    ).reshape(grid_frequencies_hz.shape)


def lasso_picks(
    image: DispersionImage, inside: np.ndarray, floor: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """The rows of `image` whose column peaks `inside` the lasso's cells (brightest_peaks) at
    `floor` or above, and their velocities, their outliers replaced (replace_outliers) from 2 rows
    on. A peak under the noise floor, where random phases sum, is noise."""
    rows, peaks = brightest_peaks(image.energies, image.velocities_m_per_s, inside)
    if floor > 0 and rows.size:
        cells = np.clip(
            np.searchsorted(image.velocities_m_per_s, peaks), 0, image.velocities_m_per_s.size - 1
        )
        above = image.energies[rows, cells] >= floor
        rows, peaks = rows[above], peaks[above]
    if rows.size < 2:
        return rows, peaks
    return rows, replace_outliers(peaks)


def lasso_curve(
    image: DispersionImage,
    rows: np.ndarray,
    velocities_m_per_s: np.ndarray,
    lasso_vertices: Sequence[tuple[float, float]],
    mode: int,
    step_fraction: float = WAVELENGTH_STEP_FRACTION,
    min_point_count: int | None = None,
) -> DispersionCurve | None:
    """The picks at `rows` as `mode`'s curve (curve_from_picks: smoothed), resampled over
    wavelength run by run, each point `step_fraction` longer than the one before, finer where the
    curve would keep fewer than `min_point_count` (resample_runs), its points kept inside
    `lasso_vertices`; None where it keeps fewer than `min_point_count` even at the finest step (2
    without it).

    Between two picks the resampling may step out of a lasso drawn close to the ridge, and the
    smoothing move a pick at its edge: the curve keeps the points inside the lasso."""
    resampled = resample_runs(
        curve_from_picks(image, image.frequencies_hz[rows], velocities_m_per_s, mode),
        rows,
        step_fraction=step_fraction,
        min_point_count=min_point_count,
    )
    lasso = Path(lasso_vertices)
    kept = lasso.contains_points(
        np.column_stack([resampled.frequencies_hz, resampled.velocities_m_per_s])
    )
    if np.count_nonzero(kept) < max(min_point_count or 2, 2):
        return None
    return resampled.replace(
        frequencies_hz=resampled.frequencies_hz[kept],
        velocities_m_per_s=resampled.velocities_m_per_s[kept],
        velocity_stds_m_per_s=resampled.velocity_stds_m_per_s[kept]
        if resampled.velocity_stds_m_per_s is not None
        else None,
    )
