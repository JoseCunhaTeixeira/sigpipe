"""Measures of mode 0's curve on its dispersion image, each over the curve sampled as a pick is,
one point on each of the image's frequencies within its band:

- sharpness: peak width at half its height above the noise floor, over the same width for a
  perfect plane wave at that frequency and velocity, through the window's receivers and on the
  same grid. A propagating wave cannot be much narrower: well below 1, the peak is a fringe or
  an edge, not a ridge.
- prominence: peak height above the floor over the column's median height above the floor,
  over the same ratio for the perfect plane wave: 1 is as prominent as the window allows.
- on_data: share of points on their column's brightest value (within 10 %), so the data and not
  the tracker's smoothing drew the curve.
- constant_wavelength: share of points where velocity grows like frequency, the signature of the
  edge of what the window resolves.
"""

import numpy as np

from sigpipe.algorithms.picking.peaks import prominences
from sigpipe.algorithms.resolution import noise_floor, plane_wave_columns
from sigpipe.objects.dispersion import DispersionCurve, DispersionImage, of_one_kind
from sigpipe.objects.model import Model

# A point is on the data when its velocity is within this fraction of its column's brightest one.
_ON_DATA_TOLERANCE = 0.1
# Velocity grows like frequency when the local log-log slope of the pick is above this.
_CONSTANT_WAVELENGTH_SLOPE = 0.7
# The local slope is fitted over this many neighbouring points.
_SLOPE_POINTS = 7
# Prominence is counted up to this: beyond, any ridge stands out enough. A long array's perfect
# plane wave has its sidelobes under the noise floor and would rise far above it, making any
# real image look weak.
_PROMINENT_ENOUGH = 4.0


class PickMeasures(Model):
    """The measures of mode 0's curve on its image; with no ridge (no curve, or fewer than 2 of
    the image's frequencies within its band), only how many points it was sampled on."""

    n_points: int
    band_hz: tuple[float, float] | None = None
    sharpness: float | None = None
    prominence: float | None = None
    on_data: float | None = None
    constant_wavelength: float | None = None


def measure_pick(image: DispersionImage, curve: DispersionCurve | None) -> PickMeasures:
    """The measures of `curve`, mode 0's, on `image`, sampled as a pick is: one point on each of
    the image's frequencies within its band (frequency 0 left out: it has no wavelength). A
    curve resampled over wavelength crowds its points into the long wavelengths, where the ridge
    is broadest: measured on them, it would read less on the data. ValueError for a curve of
    another wave or velocity type than the image's."""
    if curve is None:
        return PickMeasures(n_points=0)
    of_one_kind("A curve and the image it is measured on", (image, curve))
    order = np.argsort(curve.frequencies)
    curve_frequencies = curve.frequencies[order]
    grid = image.frequencies
    rows = (
        np.flatnonzero(
            (grid >= curve_frequencies.min()) & (grid <= curve_frequencies.max()) & (grid > 0)
        )
        if curve_frequencies.size
        else np.empty(0, dtype=int)
    )
    frequencies = grid[rows]
    if frequencies.size < 2:
        return PickMeasures(n_points=int(frequencies.size))
    velocities = np.interp(frequencies, curve_frequencies, curve.velocities[order])

    grid_v = image.velocities
    peaks = _peak_rows(grid_v, velocities)
    above = np.clip(image.energies[rows].astype(float) - noise_floor(image), 0, None)
    perfect = plane_wave_columns(image, frequencies, velocities)
    brightest = grid_v[np.argmax(above, axis=1)]
    return PickMeasures(
        n_points=int(frequencies.size),
        band_hz=(float(frequencies.min()), float(frequencies.max())),
        sharpness=_sharpness(above, perfect, peaks, grid_v),
        prominence=_prominence(above, perfect, peaks),
        on_data=float(np.mean(np.abs(brightest - velocities) / velocities < _ON_DATA_TOLERANCE)),
        constant_wavelength=_constant_wavelength(frequencies, velocities),
    )


def _peak_rows(grid_v: np.ndarray, velocities: np.ndarray) -> np.ndarray:
    """Each point's velocity row: the first at or above its velocity, the grid's last for a point
    on its top (a column peaking on the grid's edge, a hair above it once rounded), never past
    it."""
    return np.minimum(np.searchsorted(grid_v, velocities), grid_v.size - 1)


def half_widths(columns: np.ndarray, peaks: np.ndarray, grid_v: np.ndarray) -> np.ndarray:
    """The width at half its height of each column's peak (`peaks`: its row in each): between
    the last row under that height before the peak and the first after it, the grid's ends
    where there is none."""
    rows = np.arange(columns.shape[1])
    under = columns < columns[np.arange(columns.shape[0]), peaks][:, None] / 2
    low = np.where(under & (rows < peaks[:, None]), rows, -1).max(axis=1) + 1
    high = np.where(under & (rows > peaks[:, None]), rows, rows.size).min(axis=1) - 1
    return grid_v[high] - grid_v[low]


def _sharpness(
    above: np.ndarray, perfect: np.ndarray, peaks: np.ndarray, grid_v: np.ndarray
) -> float:
    """Median peak width at half its height above the floor, over a perfect plane wave's."""
    widths = half_widths(perfect, peaks, grid_v)
    kept = widths > 0
    ratios = half_widths(above, peaks, grid_v)[kept] / widths[kept]
    return float(np.median(ratios)) if ratios.size else 1.0


def _prominence(above: np.ndarray, perfect: np.ndarray, peaks: np.ndarray) -> float:
    """Median prominence (peak height above the floor over its column's median height above
    the floor, counted up to _PROMINENT_ENOUGH), over a perfect plane wave's."""
    measured = np.minimum(prominences(above, peaks), _PROMINENT_ENOUGH)
    reference = np.minimum(prominences(perfect, peaks), _PROMINENT_ENOUGH)
    return float(np.median(measured / np.maximum(reference, 1e-3)))


def _constant_wavelength(frequencies: np.ndarray, velocities: np.ndarray) -> float:
    """Share of points where the local log-log slope of the pick is close to 1."""
    return float(np.mean(local_slopes(frequencies, velocities) > _CONSTANT_WAVELENGTH_SLOPE))


def constant_wavelength_start(frequencies: np.ndarray, velocities: np.ndarray) -> float | None:
    """The shortest wavelength (m) of the stretch at the pick's long-wavelength end where
    velocity grows like frequency (the edge of what the window resolves): where to cut it.
    None when the longest wavelengths do not follow it."""
    wavelengths = velocities / frequencies
    along = local_slopes(frequencies, velocities) > _CONSTANT_WAVELENGTH_SLOPE
    start: float | None = None
    for index in np.argsort(wavelengths)[::-1]:
        if not along[index]:
            break
        start = float(wavelengths[index])
    return start


def local_slopes(frequencies: np.ndarray, velocities: np.ndarray) -> np.ndarray:
    """The pick's local log-log slope at each point, fitted over its neighbours."""
    log_f, log_v = np.log(frequencies), np.log(velocities)
    half = _SLOPE_POINTS // 2
    return np.array(
        [
            np.polyfit(
                log_f[max(0, k - half) : k + half + 1], log_v[max(0, k - half) : k + half + 1], 1
            )[0]
            for k in range(frequencies.size)
        ]
    )
