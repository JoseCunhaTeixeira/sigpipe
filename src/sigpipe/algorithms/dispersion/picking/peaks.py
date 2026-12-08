"""What the pickers share: a column's peaks and their refinement, the cells inside a lasso and
the curve kept inside it, picks cleaned and smoothed, a curve made of picks with its Lorentzian
spread, and a curve resampled over wavelength."""

from collections.abc import Sequence

import numpy as np
from matplotlib.path import Path
from scipy.interpolate import interp1d, make_smoothing_spline
from scipy.ndimage import median_filter

from sigpipe.objects.acquisition.acquisition import Acquisition
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage

# The uncertainty a phase velocity is given, as a share of the velocity resolution of the
# receivers that imaged it: the Lorentzian's 10^-a, a = 0.5.
UNCERTAINTY_SHARE = 10**-0.5


def lorentzian_uncertainty(
    frequencies: np.ndarray, velocities: np.ndarray, acquisition: Acquisition
) -> np.ndarray | None:
    """Per-point phase-velocity uncertainty from the receiver array's resolving power.

    Lorentzian resolution formula: a tighter array (more receivers, smaller
    spacing) resolves velocity more precisely, so its curve gets a smaller
    uncertainty. Receiver count and spacing are taken from the curve's own
    acquisition geometry (assumed uniform, from the first two receivers).

    Returns None when the acquisition's geometry isn't known (e.g. a stacked
    dispersion image whose shots don't share a single geometry) — there is
    no array to derive a resolving power from.
    """

    if acquisition.is_unknown or len(acquisition.receivers) < 2:
        return None

    receivers = acquisition.receivers
    receiver_count = len(receivers)
    spacing = abs(receivers[1].x - receivers[0].x)

    factor = 10 ** (1 / np.sqrt(receiver_count * spacing))
    slowness_resolution = 1 / (2 * frequencies * receiver_count * factor * spacing + 1e-12)
    faster = 1 / (1 / velocities + 1e-12 - slowness_resolution)
    slower = 1 / (1 / velocities + 1e-12 + slowness_resolution)
    resolution = np.abs(faster - slower)

    raw = UNCERTAINTY_SHARE * resolution
    uncertainty = np.where(raw > 0.4 * velocities, 0.4 * velocities, raw)
    return np.where(raw < 5, 5, uncertainty)


def curve_from_picks(
    image: DispersionImage, frequencies: np.ndarray, velocities: np.ndarray, mode: int
) -> DispersionCurve:
    """Mode `mode`'s picks on `image` as a curve of the image's wave and velocity type, under
    its acquisition: phase velocities with their Lorentzian uncertainties
    (lorentzian_uncertainty), group velocities with none, no spread being known for them yet."""
    return DispersionCurve(
        frequencies=frequencies,
        velocities=velocities,
        velocity_stds=lorentzian_uncertainty(frequencies, velocities, image.acquisition)
        if image.velocity_type == "phase"
        else None,
        wave_type=image.wave_type,
        velocity_type=image.velocity_type,
        mode=mode,
        acquisition=image.acquisition,
    )


def resample_wavelength(
    curve: DispersionCurve,
    step: float = 1.0,
    max_wavelength: float | None = None,
    along: bool = False,
) -> DispersionCurve:
    """Resample a picked curve onto a uniform wavelength grid.

    Interpolates velocity (and uncertainty, if present) over wavelength
    (velocity / frequency) at uniform steps, then converts back to frequency and re-sorts
    by frequency. Where the curve's wavelength turns back (its velocity rising
    faster than its frequency, a stretch of inverse dispersion), the curve meets
    a wavelength more than once: `along`, each meeting is kept, along the curve
    (_crossings: a box's or a lasso's pick), where interpolating over the wavelengths sorted
    mixes points of both stretches (the tracker's).
    """
    frequencies = curve.frequencies
    velocities = curve.velocities
    wavelengths = velocities / frequencies

    min_resampled_wavelength = float(np.ceil(np.min(wavelengths) / step) * step)
    max_resampled_wavelength = float(np.floor(np.max(wavelengths) / step) * step)

    if min_resampled_wavelength >= max_resampled_wavelength:
        return curve.replace(
            frequencies=frequencies[:1],
            velocities=velocities[:1],
            velocity_stds=curve.velocity_stds[:1] if curve.velocity_stds is not None else None,
        )

    wavelength_count = round((max_resampled_wavelength - min_resampled_wavelength) / step) + 1
    resampled_wavelengths = np.linspace(
        min_resampled_wavelength, max_resampled_wavelength, wavelength_count
    )

    by_frequency = np.argsort(frequencies, kind="stable")
    turns = np.diff(np.sign(np.diff(wavelengths[by_frequency])))
    if along and (np.any(turns != 0) or np.any(np.diff(wavelengths[by_frequency]) == 0)):
        resampled_wavelengths, resampled_velocities, resampled_velocity_stds = _crossings(
            wavelengths[by_frequency],
            velocities[by_frequency],
            curve.velocity_stds[by_frequency] if curve.velocity_stds is not None else None,
            resampled_wavelengths,
        )
    else:
        resampled_velocities = interp1d(wavelengths, velocities, kind="linear")(
            resampled_wavelengths
        )
        resampled_velocity_stds = (
            interp1d(
                wavelengths,
                curve.velocity_stds,
                kind="linear",
                fill_value="extrapolate",  # pyright: ignore[reportArgumentType] -- scipy's stub omits this valid literal
            )(resampled_wavelengths)
            if curve.velocity_stds is not None
            else None
        )

    if max_wavelength is not None and resampled_wavelengths.max() > max_wavelength:
        keep = resampled_wavelengths <= max_wavelength
        if not np.any(keep):
            keep[0] = True
        resampled_wavelengths = resampled_wavelengths[keep]
        resampled_velocities = resampled_velocities[keep]
        if resampled_velocity_stds is not None:
            resampled_velocity_stds = resampled_velocity_stds[keep]

    resampled_frequencies = resampled_velocities / resampled_wavelengths
    order = np.argsort(resampled_frequencies)
    resampled_frequencies = resampled_frequencies[order]
    resampled_velocities = resampled_velocities[order]
    if resampled_velocity_stds is not None:
        resampled_velocity_stds = resampled_velocity_stds[order]

    return curve.replace(
        frequencies=resampled_frequencies,
        velocities=resampled_velocities,
        velocity_stds=resampled_velocity_stds,
    )


def _crossings(
    wavelengths: np.ndarray,
    velocities: np.ndarray,
    velocity_stds: np.ndarray | None,
    grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Where a curve, its points in frequency order at `wavelengths`, meets each wavelength of
    `grid`, every time: the wavelengths met, the velocities there (and uncertainties, if given),
    interpolated linearly in wavelength between the two points around. A wavelength met at a
    point is taken once there."""
    met_wavelengths: list[np.ndarray] = []
    met_velocities: list[np.ndarray] = []
    met_velocity_stds: list[np.ndarray] = []
    last = wavelengths.size - 2
    for i in range(wavelengths.size - 1):
        start_wavelength, end_wavelength = wavelengths[i], wavelengths[i + 1]
        if start_wavelength == end_wavelength:
            continue
        meets = (grid >= min(start_wavelength, end_wavelength)) & (
            grid <= max(start_wavelength, end_wavelength)
        )
        if i < last:
            meets &= grid != end_wavelength  # the next stretch's, from its first point
        stretch_wavelengths = grid[meets]
        share = (stretch_wavelengths - start_wavelength) / (end_wavelength - start_wavelength)
        met_wavelengths.append(stretch_wavelengths)
        met_velocities.append(velocities[i] + share * (velocities[i + 1] - velocities[i]))
        if velocity_stds is not None:
            met_velocity_stds.append(
                velocity_stds[i] + share * (velocity_stds[i + 1] - velocity_stds[i])
            )
    if not met_wavelengths:
        empty = np.empty(0)
        return empty, empty, empty if velocity_stds is not None else None
    return (
        np.concatenate(met_wavelengths),
        np.concatenate(met_velocities),
        np.concatenate(met_velocity_stds) if velocity_stds is not None else None,
    )


# The most columns between two picks that a box's or a lasso's pick bridges when resampled:
# farther apart, the image has no peak between them within its bounds, and nothing is made up there.
BRIDGED_COLUMNS = 2


def resample_runs(
    curve: DispersionCurve, rows: np.ndarray, step: float = 1.0, bridged: int = BRIDGED_COLUMNS
) -> DispersionCurve:
    """`curve`, its points picked on the image's `rows`, resampled over wavelength along it
    (resample_wavelength) run by run: picks at most `bridged` columns apart in one run, a run of
    a single pick dropped. Across a wider gap a single resampling would draw a chord, off the
    ridge; each run keeps to its picks."""
    rows = np.asarray(rows)
    breaks = np.flatnonzero(np.diff(rows) > bridged) + 1
    runs = [run for run in np.split(np.arange(rows.size), breaks) if run.size >= 2]
    pieces = [
        resample_wavelength(
            curve.replace(
                frequencies=curve.frequencies[run],
                velocities=curve.velocities[run],
                velocity_stds=curve.velocity_stds[run] if curve.velocity_stds is not None else None,
            ),
            step=step,
            along=True,
        )
        for run in runs
    ]
    if not pieces:
        return resample_wavelength(curve, step=step, along=True)
    frequencies = np.concatenate([piece.frequencies for piece in pieces])
    order = np.argsort(frequencies, kind="stable")
    piece_velocity_stds = [piece.velocity_stds for piece in pieces]
    return curve.replace(
        frequencies=frequencies[order],
        velocities=np.concatenate([piece.velocities for piece in pieces])[order],
        velocity_stds=np.concatenate([one for one in piece_velocity_stds if one is not None])[order]
        if all(one is not None for one in piece_velocity_stds)
        else None,
    )


# The faintest peak a pick takes, as a share of the brightest value it may take in its column:
# fainter, a bump beside the ridge (a sidelobe, noise) where the bounds cut the ridge itself.
PEAK_SHARE = 0.5


def brightest_peaks(
    values: np.ndarray, velocities: np.ndarray, within: np.ndarray, share: float = PEAK_SHARE
) -> tuple[np.ndarray, np.ndarray]:
    """Per frequency (row) of `values` [frequency, velocity]: the brightest of the column's peaks
    `within` the bounds (a [frequency, velocity] mask), when it reaches `share` of the brightest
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
    candidates = peaks & within & (column >= share * brightest[:, None])
    rows = np.flatnonzero(candidates.any(axis=1))
    cells = np.argmax(np.where(candidates[rows], column[rows], -np.inf), axis=1)
    return rows, refined_peaks(column, velocities, rows, cells)


def column_peaks(values: np.ndarray) -> np.ndarray:
    """[frequency, velocity] mask: the cells each column of `values` rises into and falls after,
    past any flat stretch (each cell of a flat top). A column that only rises, or only falls, has
    none, whatever steps rounding leaves on its slope; nor has a flat one, nor its edges."""
    steps = np.sign(np.diff(values, axis=1))  # step j: from cell j to j + 1
    step_count = steps.shape[1]
    positions = np.arange(step_count)
    # The last step that changes the value before each cell, and the first from it on.
    before = np.maximum.accumulate(np.where(steps != 0, positions, -1), axis=1)
    after = np.minimum.accumulate(np.where(steps != 0, positions, step_count)[:, ::-1], axis=1)[
        :, ::-1
    ]
    rises = np.take_along_axis(steps, np.clip(before, 0, None), axis=1) > 0
    rises &= before >= 0
    falls = np.take_along_axis(steps, np.clip(after, None, step_count - 1), axis=1) < 0
    falls &= after < step_count
    peaks = np.zeros(values.shape, dtype=bool)
    # Cell j (inner): risen into by the steps before it (to j - 1), falling from step j on.
    peaks[:, 1:-1] = rises[:, :-1] & falls[:, 1:]
    return peaks


def refined_peaks(
    values: np.ndarray, velocities: np.ndarray, rows: np.ndarray, cells: np.ndarray
) -> np.ndarray:
    """The velocity of each peak (`rows`, `cells`: inner cells of `values`), between cells: the
    vertex of the parabola through the peak and its two neighbours, at most half a cell away."""
    if rows.size == 0:
        return np.empty(0)
    left, peak, right = (values[rows, cells + offset] for offset in (-1, 0, 1))
    curvature = left - 2 * peak + right
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where(curvature < 0, 0.5 * (left - right) / curvature, 0.0)
    shift = np.clip(np.nan_to_num(shift), -0.5, 0.5)
    step = np.where(
        shift >= 0,
        velocities[cells + 1] - velocities[cells],
        velocities[cells] - velocities[cells - 1],
    )
    return velocities[cells] + shift * step


def clean_picks(
    frequencies: np.ndarray, velocities: np.ndarray, fallback: np.ndarray | None = None
) -> np.ndarray:
    """Picked `velocities` at `frequencies`, cleaned: each point far from the median of its 5
    neighbours (beyond 2.5 times the median distance, and 1 % of its velocity) replaced, by
    `fallback` there when given (their median, for the tracker's picks), else by the others'
    interpolation, then the curve smoothed (smoothed)."""
    velocities = velocities.copy()  # its outliers replaced in place
    # The ends padded with their own values: zeros would make them outliers.
    medians = median_filter(velocities, size=5, mode="nearest")
    residual = np.abs(velocities - medians) / medians
    # On a monotonic stretch each point is its neighbours' median: with more than half the curve
    # such, the median distance is 0, and without a floor any point off it would be an outlier.
    outliers = residual > max(2.5 * float(np.median(residual)), 0.01)
    if fallback is not None:
        velocities[outliers] = fallback[outliers]
    elif np.any(outliers) and np.count_nonzero(~outliers) >= 2:
        valid = ~outliers
        velocities[outliers] = np.interp(
            frequencies[outliers], frequencies[valid], velocities[valid]
        )
    return smoothed(frequencies, velocities)


def smoothed(frequencies: np.ndarray, velocities: np.ndarray) -> np.ndarray:
    """`velocities` smoothed: the smoothing spline of ln v over ln f whose smoothness generalized
    cross-validation chooses (scipy's make_smoothing_spline), as little as the picks' own scatter
    calls for. Where they follow a steep branch and its knee, so does the curve, which one
    polynomial over much of it would cut across; where they scatter about a flat stretch, it is
    smoothed as much. Under 5 points, or frequencies not increasing, kept as picked."""
    if (
        frequencies.size < 5
        or np.any(frequencies <= 0)
        or np.any(velocities <= 0)
        or np.any(np.diff(frequencies) <= 0)
    ):
        return velocities
    log_frequencies = np.log(frequencies)
    spline = make_smoothing_spline(log_frequencies, np.log(velocities))
    return np.exp(spline(log_frequencies))


def prominences(columns: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """Each column's height at its peak index over its median height (both above the floor)."""
    heights = columns[np.arange(peaks.size), peaks]
    return heights / np.maximum(np.median(columns, axis=1), 1e-3)


def lasso_cells(image: DispersionImage, polygon: Sequence[tuple[float, float]]) -> np.ndarray:
    """[frequency, velocity] mask: the cells of `image` inside `polygon`, its (frequency, velocity)
    vertices closed as drawn."""
    lasso = Path(polygon)
    grid_frequencies, grid_velocities = np.meshgrid(
        image.frequencies, image.velocities, indexing="ij"
    )
    return lasso.contains_points(
        np.column_stack([grid_frequencies.ravel(), grid_velocities.ravel()])
    ).reshape(grid_frequencies.shape)


def lasso_picks(
    image: DispersionImage, inside: np.ndarray, floor: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """The rows of `image` whose column peaks `inside` the lasso's cells (brightest_peaks) at
    `floor` or above, and their velocities, cleaned (clean_picks) from 2 rows on. A peak under
    the noise floor, where random phases sum, is noise."""
    rows, peaks = brightest_peaks(image.energies, image.velocities, inside)
    if floor > 0 and rows.size:
        cells = np.clip(np.searchsorted(image.velocities, peaks), 0, image.velocities.size - 1)
        above = image.energies[rows, cells] >= floor
        rows, peaks = rows[above], peaks[above]
    if rows.size < 2:
        return rows, peaks
    return rows, clean_picks(image.frequencies[rows], peaks)


def lasso_curve(
    image: DispersionImage,
    rows: np.ndarray,
    velocities: np.ndarray,
    polygon: Sequence[tuple[float, float]],
    mode: int,
    step: float = 1.0,
) -> DispersionCurve | None:
    """The picks at `rows` as `mode`'s curve (curve_from_picks), resampled over
    wavelength every `step` metres run by run (resample_runs), its points kept inside `polygon`;
    None under 2.

    Between two picks the resampling may step out of a lasso drawn close to the ridge, and the
    smoothing move a pick at its edge: the curve keeps the points inside the lasso."""
    resampled = resample_runs(
        curve_from_picks(image, image.frequencies[rows], velocities, mode),
        rows,
        step=step,
    )
    lasso = Path(polygon)
    kept = lasso.contains_points(np.column_stack([resampled.frequencies, resampled.velocities]))
    if np.count_nonzero(kept) < 2:
        return None
    return resampled.replace(
        frequencies=resampled.frequencies[kept],
        velocities=resampled.velocities[kept],
        velocity_stds=resampled.velocity_stds[kept]
        if resampled.velocity_stds is not None
        else None,
    )
