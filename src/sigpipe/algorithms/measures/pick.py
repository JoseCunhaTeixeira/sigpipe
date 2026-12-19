"""Measures of mode 0's curve on its dispersion image, each over the curve sampled as a pick is,
one point on each of the image's frequencies within its band:

- sharpness: peak width at half its height above the noise floor, over the same width for a
  perfect plane wave at that frequency and velocity, through the window's receivers and on the
  same grid. A propagating wave cannot be much narrower: well below 1, the peak is a fringe or
  an edge, not a ridge.
- prominence: peak height above the floor over the column's median height above the floor,
  over the same ratio for the perfect plane wave: 1 is as prominent as the window allows.
- on_data_fraction: fraction of points on their column's brightest value, so the data and not the
  tracker's smoothing drew the curve: within ON_DATA_VELOCITY_FRACTION, or as far as the window
  resolves the velocity where the wavelength is long (RESOLVED_WAVELENGTH_FRACTION of the
  wavelength over the window's length, MAX_ON_DATA_VELOCITY_FRACTION at most).
- on_ridge_fraction: fraction of points on a crest of their column (within the same tolerance of a
  local maximum above the noise floor), the brightest or not: mode 0 under a brighter higher mode
  lies on its own ridge.
- constant_wavelength_fraction: fraction of points where velocity grows like frequency (a local
  log-log slope over CONSTANT_WAVELENGTH_SLOPE_RATIO), the signature of the edge of what the window
  resolves.
"""

import math

import numpy as np

from sigpipe.algorithms.dispersion.picking.peaks import (
    BRIDGED_COLUMNS,
    column_peaks,
    prominences,
)
from sigpipe.algorithms.dispersion.resolution import (
    max_resolvable_wavelength,
    noise_floor,
    plane_wave_columns,
)
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage, of_one_kind
from sigpipe.objects.dispersion.picking import (
    CONSTANT_WAVELENGTH_SLOPE_RATIO,
    ON_DATA_VELOCITY_FRACTION,
)
from sigpipe.objects.measures.report import PickMeasures

# A curve's points within this fraction of the image's frequency step of its rows lie on them: a
# pick as made, measured on its own points (pick_samples).
ON_ROW_MARGIN_FRACTION = 1e-3
# Where the wavelength is long, a point is on the data within this fraction of its wavelength over
# the window's length (the window resolves the velocity about that well), up to
# MAX_ON_DATA_VELOCITY_FRACTION of its velocity.
RESOLVED_WAVELENGTH_FRACTION = 0.25
# A step between two of a curve's points over this many times each step beside it is a gap in the
# pick (between a lasso's runs, around a streak), not the curve's own spacing: read so on a curve
# that keeps no picks (pick_gaps).
GAP_STEP_FACTOR = 3.0
MAX_ON_DATA_VELOCITY_FRACTION = 0.25
# The local slope is fitted over this many neighbouring points.
_SLOPE_POINTS = 7
# Prominence is counted up to this: beyond, any ridge stands out enough. A long array's perfect
# plane wave has its sidelobes under the noise floor and would rise far above it, making any
# real image look weak.
_PROMINENT_ENOUGH = 4.0


def measure_pick(image: DispersionImage, curve: DispersionCurve | None) -> PickMeasures:
    """The measures of `curve`, mode 0's, on `image`, sampled as a pick is: one point on each of
    the image's frequencies within its band (frequency 0 left out: it has no wavelength). A
    curve resampled over wavelength crowds its points into the long wavelengths, where the ridge
    is broadest: measured on them, it would read less on the data. On an image of group
    velocities (FTAN's: no phase-shift noise floor nor plane wave's peaks), its sharpness and
    prominence not measured (None). ValueError for a curve of another wave or velocity type than
    the image's."""
    if curve is None:
        return PickMeasures(point_count=0)
    rows, frequencies_hz, velocities_m_per_s = pick_samples(image, curve)
    if frequencies_hz.size < 2:
        return PickMeasures(point_count=int(frequencies_hz.size))

    grid_velocities_m_per_s = image.velocities_m_per_s
    columns = image.energies[rows].astype(float)
    sharpness = prominence = None
    if image.velocity_type == "phase":
        # A phase-shift image's: its columns above its noise floor, against a plane wave's.
        columns = np.clip(columns - noise_floor(image), 0, None)
        peaks = _peak_rows(grid_velocities_m_per_s, velocities_m_per_s)
        perfect = plane_wave_columns(image, frequencies_hz, velocities_m_per_s)
        sharpness = _sharpness(columns, perfect, peaks, grid_velocities_m_per_s)
        prominence = _prominence(columns, perfect, peaks)
    brightest_m_per_s = grid_velocities_m_per_s[np.argmax(columns, axis=1)]
    tolerances = _tolerances(image, frequencies_hz, velocities_m_per_s)
    return PickMeasures(
        point_count=int(frequencies_hz.size),
        band_hz=(float(frequencies_hz.min()), float(frequencies_hz.max())),
        sharpness=sharpness,
        prominence=prominence,
        on_data_fraction=float(
            np.mean(
                np.abs(brightest_m_per_s - velocities_m_per_s) / velocities_m_per_s < tolerances
            )
        ),
        constant_wavelength_fraction=_constant_wavelength_fraction(
            frequencies_hz, velocities_m_per_s
        ),
        on_ridge_fraction=_on_ridge_fraction(
            columns, grid_velocities_m_per_s, velocities_m_per_s, tolerances
        ),
    )


def strong_band(
    image: DispersionImage,
    curve: DispersionCurve,
    min_prominence: float,
    min_on_data_fraction: float,
    min_point_count: int,
) -> tuple[float, float] | None:
    """The widest band, in octaves, of `curve` (sampled as a pick is) over which it stands out and
    lies on its data as its measures ask: its median prominence at least `min_prominence`, a
    fraction `min_on_data_fraction` of its points on their column's brightest value, from and to
    a point that does both, of `min_point_count` points at least; the lowest of bands as wide.
    Where to pick when the whole curve fails them: a ridge weakening toward an end, a brighter
    one competing over part of it. None when no band holds, and on an image of group velocities,
    which has no prominence. ValueError for a curve of another wave or velocity type than the
    image's."""
    rows, frequencies_hz, velocities_m_per_s = pick_samples(image, curve)
    if image.velocity_type != "phase" or frequencies_hz.size < max(min_point_count, 2):
        return None
    grid_velocities_m_per_s = image.velocities_m_per_s
    above = np.clip(image.energies[rows].astype(float) - noise_floor(image), 0, None)
    peaks = _peak_rows(grid_velocities_m_per_s, velocities_m_per_s)
    perfect = plane_wave_columns(image, frequencies_hz, velocities_m_per_s)
    brightest_m_per_s = grid_velocities_m_per_s[np.argmax(above, axis=1)]
    on = np.abs(brightest_m_per_s - velocities_m_per_s) / velocities_m_per_s < _tolerances(
        image, frequencies_hz, velocities_m_per_s
    )
    prominent = _point_prominences(above, perfect, peaks)
    good = on & (prominent >= min_prominence)

    on_before = np.concatenate([[0], np.cumsum(on)])
    starts, ends = np.triu_indices(frequencies_hz.size, k=max(min_point_count, 2) - 1)
    both_good = good[starts] & good[ends]
    starts, ends = starts[both_good], ends[both_good]
    widths = np.log(frequencies_hz[ends] / frequencies_hz[starts])
    # The widest first, the lowest of those as wide.
    for index in np.lexsort(np.stack((starts.astype(float), -widths))).tolist():
        first, last = int(starts[index]), int(ends[index])
        if (on_before[last + 1] - on_before[first]) / (last - first + 1) < min_on_data_fraction:
            continue
        if float(np.median(prominent[first : last + 1])) < min_prominence:
            continue
        return float(frequencies_hz[first]), float(frequencies_hz[last])
    return None


def pick_samples(
    image: DispersionImage, curve: DispersionCurve
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`curve` sampled as a pick is, one point on each of the image's rows it covers (frequency 0
    left out: it has no wavelength), their rows, frequencies and velocities: a pick as made (its
    points on the image's rows) at its own points, the rows of its gaps left out; a curve
    resampled over wavelength at each row within its band, interpolated there (its points crowd
    into the long wavelengths, where the ridge is broadest), but inside a gap between two of its
    points (pick_gaps: between a box's or a lasso's runs, nothing picked there). ValueError for a
    curve of another wave or velocity type than the image's."""
    of_one_kind("A curve and the image it is measured on", (image, curve))
    order = np.argsort(curve.frequencies_hz)
    curve_frequencies_hz = curve.frequencies_hz[order]
    curve_velocities_m_per_s = curve.velocities_m_per_s[order]
    grid_hz = image.frequencies_hz
    if not curve_frequencies_hz.size:
        return np.empty(0, dtype=int), np.empty(0), np.empty(0)
    nearest = np.abs(grid_hz[None, :] - curve_frequencies_hz[:, None]).argmin(axis=1)
    step_hz = float(np.min(np.diff(grid_hz))) if grid_hz.size > 1 else math.inf
    on_rows = np.abs(grid_hz[nearest] - curve_frequencies_hz) <= ON_ROW_MARGIN_FRACTION * step_hz
    if on_rows.all():
        positive = grid_hz[nearest] > 0
        rows = nearest[positive]
        return rows, grid_hz[rows], curve_velocities_m_per_s[positive]
    rows = np.flatnonzero(
        (grid_hz >= curve_frequencies_hz.min())
        & (grid_hz <= curve_frequencies_hz.max())
        & (grid_hz > 0)
    )
    gaps = pick_gaps(image, curve, curve_frequencies_hz)
    if gaps.any():
        margin_hz = ON_ROW_MARGIN_FRACTION * step_hz
        after_hz, before_hz = curve_frequencies_hz[:-1][gaps], curve_frequencies_hz[1:][gaps]
        inside = (grid_hz[rows, None] > after_hz + margin_hz) & (
            grid_hz[rows, None] < before_hz - margin_hz
        )
        rows = rows[~inside.any(axis=1)]
    frequencies_hz = grid_hz[rows]
    velocities_m_per_s = (
        np.interp(frequencies_hz, curve_frequencies_hz, curve_velocities_m_per_s)
        if frequencies_hz.size
        else np.empty(0)
    )
    return rows, frequencies_hz, velocities_m_per_s


def pick_gaps(
    image: DispersionImage, curve: DispersionCurve, frequencies_hz: np.ndarray
) -> np.ndarray:
    """Which steps between `curve`'s points, its `frequencies_hz` in order, are gaps in its pick,
    nothing picked there: where it keeps the points it was picked from, a step holding more than
    BRIDGED_COLUMNS of `image`'s columns between two of them (a box's or a lasso's curve does not
    cross them, resample_runs); else a step over GAP_STEP_FACTOR times each beside it, in
    wavelength (gap_steps)."""
    picked_hz, grid_hz = curve.picked_frequencies_hz, image.frequencies_hz
    if picked_hz is None or picked_hz.size < 2 or grid_hz.size < 2:
        by_frequency = np.argsort(curve.frequencies_hz, kind="stable")
        velocities_m_per_s = curve.velocities_m_per_s[by_frequency]
        return gap_steps(np.abs(np.diff(velocities_m_per_s / frequencies_hz)))
    picked_hz = np.sort(picked_hz)
    columns = np.abs(grid_hz[None, :] - picked_hz[:, None]).argmin(axis=1)
    apart = np.flatnonzero(np.diff(columns) > BRIDGED_COLUMNS)
    margin_hz = ON_ROW_MARGIN_FRACTION * float(np.min(np.diff(grid_hz)))
    return (
        (frequencies_hz[:-1, None] <= picked_hz[apart] + margin_hz)
        & (frequencies_hz[1:, None] >= picked_hz[apart + 1] - margin_hz)
    ).any(axis=1)  # pyright: ignore[reportReturnType]


def gap_steps(steps: np.ndarray) -> np.ndarray:
    """Which of a curve's `steps` between consecutive points (in frequency order; in wavelength,
    m) are gaps in its pick: over GAP_STEP_FACTOR times each step beside it, never one of 2
    points' lone step."""
    beside = np.maximum(np.concatenate(([0.0], steps[:-1])), np.concatenate((steps[1:], [0.0])))
    return (steps.size > 1) & (steps > GAP_STEP_FACTOR * beside)


def _tolerances(
    image: DispersionImage, frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray
) -> np.ndarray:
    """How far from a column's crest each point still lies on it, a fraction of its velocity:
    ON_DATA_VELOCITY_FRACTION, or RESOLVED_WAVELENGTH_FRACTION of its wavelength over the window's
    length where that is more, MAX_ON_DATA_VELOCITY_FRACTION at most."""
    length_m = max_resolvable_wavelength(image.acquisition)
    if not length_m:
        return np.full(frequencies_hz.size, ON_DATA_VELOCITY_FRACTION)
    resolved = RESOLVED_WAVELENGTH_FRACTION * velocities_m_per_s / frequencies_hz / length_m
    return np.clip(resolved, ON_DATA_VELOCITY_FRACTION, MAX_ON_DATA_VELOCITY_FRACTION)


def _on_ridge_fraction(
    columns: np.ndarray,
    grid_velocities_m_per_s: np.ndarray,
    velocities_m_per_s: np.ndarray,
    tolerances: np.ndarray,
) -> float:
    """The fraction of the points within their `tolerances` of a crest of their column
    (`columns`: each point's, above the noise floor): its peak (column_peaks) above 0."""
    crests = column_peaks(columns) & (columns > 0)
    near = (
        np.abs(grid_velocities_m_per_s[None, :] - velocities_m_per_s[:, None])
        <= (tolerances * velocities_m_per_s)[:, None]
    )
    return float(np.mean((crests & near).any(axis=1)))


def _peak_rows(grid_velocities_m_per_s: np.ndarray, velocities_m_per_s: np.ndarray) -> np.ndarray:
    """Each point's velocity row: the first at or above its velocity, the grid's last for a point
    on its top (a column peaking on the grid's edge, a hair above it once rounded), never past
    it."""
    return np.minimum(
        np.searchsorted(grid_velocities_m_per_s, velocities_m_per_s),
        grid_velocities_m_per_s.size - 1,
    )


def half_widths(
    columns: np.ndarray, peaks: np.ndarray, grid_velocities_m_per_s: np.ndarray
) -> np.ndarray:
    """The width at half its height of each column's peak (`peaks`: its row in each): between
    the last row under that height before the peak and the first after it, the grid's ends
    where there is none."""
    rows = np.arange(columns.shape[1])
    under = columns < columns[np.arange(columns.shape[0]), peaks][:, None] / 2
    low = np.where(under & (rows < peaks[:, None]), rows, -1).max(axis=1) + 1
    high = np.where(under & (rows > peaks[:, None]), rows, rows.size).min(axis=1) - 1
    return grid_velocities_m_per_s[high] - grid_velocities_m_per_s[low]


def _sharpness(
    above: np.ndarray, perfect: np.ndarray, peaks: np.ndarray, grid_velocities_m_per_s: np.ndarray
) -> float:
    """Median peak width at half its height above the floor, over a perfect plane wave's."""
    widths = half_widths(perfect, peaks, grid_velocities_m_per_s)
    kept = widths > 0
    ratios = half_widths(above, peaks, grid_velocities_m_per_s)[kept] / widths[kept]
    return float(np.median(ratios)) if ratios.size else 1.0


def _prominence(above: np.ndarray, perfect: np.ndarray, peaks: np.ndarray) -> float:
    """Median prominence of the points (_point_prominences)."""
    return float(np.median(_point_prominences(above, perfect, peaks)))


def _point_prominences(above: np.ndarray, perfect: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """Each point's prominence (its peak's height above the floor over its column's median height
    above the floor, counted up to _PROMINENT_ENOUGH), over a perfect plane wave's."""
    measured = np.minimum(prominences(above, peaks), _PROMINENT_ENOUGH)
    reference = np.minimum(prominences(perfect, peaks), _PROMINENT_ENOUGH)
    return measured / np.maximum(reference, 1e-3)


def _constant_wavelength_fraction(
    frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray
) -> float:
    """Fraction of points where the local log-log slope of the pick is close to 1."""
    return float(
        np.mean(local_slopes(frequencies_hz, velocities_m_per_s) > CONSTANT_WAVELENGTH_SLOPE_RATIO)
    )


def constant_wavelength_start(
    frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray
) -> float | None:
    """The shortest wavelength (m) of the stretch at the pick's long-wavelength end where
    velocity grows like frequency (the edge of what the window resolves): where to cut it.
    None when the longest wavelengths do not follow it."""
    wavelengths_m = velocities_m_per_s / frequencies_hz
    along = local_slopes(frequencies_hz, velocities_m_per_s) > CONSTANT_WAVELENGTH_SLOPE_RATIO
    start: float | None = None
    for index in np.argsort(wavelengths_m)[::-1]:
        if not along[index]:
            break
        start = float(wavelengths_m[index])
    return start


def local_slopes(frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray) -> np.ndarray:
    """The pick's local log-log slope at each point, fitted over its neighbours."""
    log_frequencies, log_velocities = np.log(frequencies_hz), np.log(velocities_m_per_s)
    half = _SLOPE_POINTS // 2
    return np.array(
        [
            np.polyfit(
                log_frequencies[max(0, index - half) : index + half + 1],
                log_velocities[max(0, index - half) : index + half + 1],
                1,
            )[0]
            for index in range(frequencies_hz.size)
        ]
    )
