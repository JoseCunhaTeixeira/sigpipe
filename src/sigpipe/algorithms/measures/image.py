"""Measures of a dispersion image before picking (measure_image): the noise floor, the coherent columns, peaks on the grid's
edges, competing ridges, and the background off the ridge with its stripes."""

import numpy as np

from sigpipe.algorithms.dispersion.resolution import (
    max_resolvable_wavelength,
    noise_floor,
    shortest_picked_wavelength,
)
from sigpipe.objects.dispersion.dispersion import DispersionImage
from sigpipe.objects.measures.limits import ImageLimits
from sigpipe.objects.measures.report import ImageReport, Measure, number_text

# How far from a column's peak (relative, in velocity) its background starts: past the ridge's
# width on any window long enough to pick.
BACKGROUND_SEPARATION = 0.25


def coherent_columns(image: DispersionImage, level: float) -> np.ndarray:
    """The frequencies (rows of fv_map) whose peak lies `level` of the way from the noise floor
    to 1."""
    floor = noise_floor(image)
    return image.energies.max(axis=1) > floor + level * (1 - floor)


def edge_peaks(
    image: DispersionImage,
    coherent_columns: np.ndarray,
    edge_fraction: float,
    min_velocity_floor_m_per_s: float = 0.0,
) -> tuple[int, int]:
    """How many coherent columns peak within `edge_fraction` of the grid's lowest velocity, and,
    looking only where a ridge can lie (from `min_velocity_floor_m_per_s` up, at wavelengths of a
    receiver spacing or more), within `edge_fraction` of its highest, among the columns where the
    window tells that velocity from an infinite one: a window of aperture L resolves slowness to
    about 1 / (f L), so below f = vmax / L a peak at vmax is energy with no moveout (noise common to
    every trace), not a ridge beyond the grid."""
    velocities_m_per_s = image.velocities_m_per_s
    frequencies_hz = image.frequencies_hz
    span_m_per_s = velocities_m_per_s.max() - velocities_m_per_s.min()
    peaks = (
        velocities_m_per_s[image.energies[coherent_columns].argmax(axis=1)]
        if coherent_columns.any()
        else np.array([])
    )
    above = np.where(_searched(image, min_velocity_floor_m_per_s), image.energies, 0.0)[
        coherent_columns
    ]
    peaks_above = (
        velocities_m_per_s[above.argmax(axis=1)] if coherent_columns.any() else np.array([])
    )
    aperture = max_resolvable_wavelength(image.acquisition) or 0.0
    resolved = (frequencies_hz * aperture > velocities_m_per_s.max())[coherent_columns]
    low_edge_column_count = int(
        np.sum(peaks <= velocities_m_per_s.min() + edge_fraction * span_m_per_s)
    )
    high_edge_column_count = int(
        np.sum((peaks_above >= velocities_m_per_s.max() - edge_fraction * span_m_per_s) & resolved)
    )
    return low_edge_column_count, high_edge_column_count


def competing_ridges(
    image: DispersionImage,
    coherent_columns: np.ndarray,
    ratio: float,
    separation: float,
    min_velocity_floor_m_per_s: float = 0.0,
) -> np.ndarray:
    """For each coherent column, whether a second local maximum reaches `ratio` of the highest
    while lying at least `separation` (relative) away from it in velocity, both where a ridge can
    lie: from `min_velocity_floor_m_per_s` up (below lie artifacts) and at wavelengths of a receiver
    spacing or more (below lie the ridges' aliases)."""
    velocities_m_per_s = image.velocities_m_per_s
    rows = np.flatnonzero(coherent_columns)
    values = image.energies[rows]
    searched = _searched(image, min_velocity_floor_m_per_s)[rows]
    above = np.where(searched, values, 0.0)
    best = above.argmax(axis=1)
    centre_m_per_s = velocities_m_per_s[best][:, None]
    # The maxima of the whole column: where the search starts, an alias's flank is no peak.
    others = (
        _peaks(values)
        & (values >= ratio * above[np.arange(rows.size), best][:, None])
        & searched
        & (np.abs(velocities_m_per_s - centre_m_per_s) >= separation * centre_m_per_s)
    )
    result = np.zeros(image.energies.shape[0], dtype=bool)
    result[rows] = others.any(axis=1)
    return result


def background(
    image: DispersionImage,
    coherent_columns: np.ndarray,
    separation: float,
    min_velocity_floor_m_per_s: float = 0.0,
) -> np.ndarray:
    """For each coherent column, the median level of the image farther than `separation`
    (relative, in velocity) from its peak, over that peak, looking only where a ridge can lie
    (from `min_velocity_floor_m_per_s` up, at wavelengths of a receiver spacing or more); NaN for
    the other columns. A clean image is quiet off its ridge: noise, a hard mute's edges or a lateral
    change under the window raise it, unevenly from column to column (stripes)."""
    velocities_m_per_s = image.velocities_m_per_s
    rows = np.flatnonzero(coherent_columns)
    values = image.energies[rows]
    searched = _searched(image, min_velocity_floor_m_per_s)[rows]
    above = np.where(searched, values, 0.0)
    best = above.argmax(axis=1)
    peak = above[np.arange(rows.size), best]
    centre_m_per_s = velocities_m_per_s[best][:, None]
    away = searched & (np.abs(velocities_m_per_s - centre_m_per_s) > separation * centre_m_per_s)
    kept = (peak > 0) & away.any(axis=1)
    levels = np.full(image.energies.shape[0], np.nan)
    levels[rows[kept]] = _medians(np.where(away, values, np.nan)[kept]) / peak[kept]
    return levels


def _medians(values: np.ndarray) -> np.ndarray:
    """Each row's median (numpy's) of its values that are not NaN, each row holding one."""
    ordered = np.sort(values, axis=1)  # NaN last
    count = np.sum(~np.isnan(values), axis=1)[:, None]
    low = np.take_along_axis(ordered, (count - 1) // 2, axis=1)[:, 0]
    high = np.take_along_axis(ordered, count // 2, axis=1)[:, 0]
    return (low + high) / 2


def _peaks(values: np.ndarray) -> np.ndarray:
    """Each row's local maxima as scipy's find_peaks finds them: a value over the one before it
    and the one after; a flat top, its middle (the left one of two)."""
    peaks = np.zeros(values.shape, dtype=bool)
    if values.shape[1] < 3:
        return peaks
    middle = values[:, 1:-1]
    rising = values[:, :-2] < middle
    peaks[:, 1:-1] = rising & (values[:, 2:] < middle)
    # Flat tops, rare on a measured image: to their end, a top when the next value is lower.
    for row, start in zip(*np.nonzero(rising & (values[:, 2:] == middle)), strict=True):
        top = start + 1
        end = top + 1
        while end < values.shape[1] - 1 and values[row, end] == values[row, top]:
            end += 1
        if values[row, end] < values[row, top]:
            peaks[row, (top + end - 1) // 2] = True
    return peaks


def _searched(image: DispersionImage, min_velocity_floor_m_per_s: float) -> np.ndarray:
    """By column and velocity, where a ridge can lie, as the picker searches: from
    `min_velocity_floor_m_per_s` up (below, a correlation's zero lag or a mute's edge puts energy no
    surface wave has) and at wavelengths of one receiver spacing or more. Under one spacing lie
    the aliases of the ridges above it, at 1 / (1 / v + n / (f dx)): on evenly spaced receivers
    as bright as the ridge itself."""
    velocities_m_per_s = image.velocities_m_per_s
    frequencies_hz = image.frequencies_hz
    min_wavelength_m = shortest_picked_wavelength(image.acquisition) or 0.0
    return (velocities_m_per_s[None, :] >= min_velocity_floor_m_per_s) & (
        velocities_m_per_s[None, :] >= min_wavelength_m * frequencies_hz[:, None]
    )


def measure_image(
    image: DispersionImage,
    limits: ImageLimits,
    usable_band_hz: tuple[float, float] | None = None,
) -> ImageReport:
    """`image`'s measures against `limits`, each saying what it covers: its coherent columns,
    those peaking on the grid's edges, the coherent band against the image's ends, the columns
    with a second ridge, and, with the records' `usable_band_hz`, the coherent band over the part
    of it the image spans. One definition for whoever reads them."""
    frequencies_hz = image.frequencies_hz
    velocities_m_per_s = image.velocities_m_per_s
    coherent = coherent_columns(image, limits.coherent_level)
    coherent_count = int(coherent.sum())
    fraction = coherent_count / max(coherent.size, 1)
    measures = [
        Measure(
            name="coherent_columns",
            value=round(fraction, 3),
            threshold=limits.min_coherent_column_fraction,
            bound="min",
            passed=fraction >= limits.min_coherent_column_fraction,
            unit="",
            of="image",
            over=f"the image's {coherent.size} columns, "
            f"{number_text(frequencies_hz.min())}-{number_text(frequencies_hz.max())} "
            f"Hz: a peak {limits.coherent_level:.0%} of the way from the noise floor to 1",
        )
    ]
    if coherent_count == 0:
        return ImageReport(measures=tuple(measures), coherent_columns=coherent)

    coherent_band_hz = (
        float(frequencies_hz[coherent].min()),
        float(frequencies_hz[coherent].max()),
    )
    low_edge_column_count, high_edge_column_count = edge_peaks(
        image, coherent, limits.edge_fraction, limits.min_velocity_floor_m_per_s
    )
    for name, count, edge in (
        ("ridge_at_min_velocity_fraction", low_edge_column_count, velocities_m_per_s.min()),
        ("ridge_at_max_velocity_fraction", high_edge_column_count, velocities_m_per_s.max()),
    ):
        measures.append(
            Measure(
                name=name,
                value=round(count / coherent_count, 3),
                threshold=limits.max_edge_column_fraction,
                bound="max",
                passed=count / coherent_count <= limits.max_edge_column_fraction,
                unit="",
                of="image",
                over=f"the {coherent_count} coherent columns: a peak within "
                f"{limits.edge_fraction:.0%} of {number_text(edge)} m/s",
            )
        )
    rows = np.flatnonzero(coherent)
    ends = (
        f"the coherent band, "
        f"{number_text(coherent_band_hz[0])}-{number_text(coherent_band_hz[1])} Hz, "
        "against the image's, "
    )
    for name, touches, end in (
        ("band_at_min_frequency", rows[0] == 0, frequencies_hz.min()),
        ("band_at_max_frequency", rows[-1] == frequencies_hz.size - 1, frequencies_hz.max()),
    ):
        measures.append(
            Measure(
                name=name,
                value=float(touches),
                threshold=0,
                bound="max",
                passed=not touches,
                unit="",
                of="image",
                over=f"{ends}{number_text(end)} Hz",
            )
        )
    competing_columns = competing_ridges(
        image,
        coherent,
        limits.competing_ratio,
        limits.competing_separation,
        limits.min_velocity_floor_m_per_s,
    )
    competing_fraction = int(competing_columns.sum()) / coherent_count
    measures.append(
        Measure(
            name="competing_ridges",
            value=round(competing_fraction, 3),
            threshold=limits.max_competing_column_fraction,
            bound="max",
            passed=competing_fraction <= limits.max_competing_column_fraction,
            unit="",
            of="image",
            over=f"the {coherent_count} coherent columns: a second peak "
            f"{limits.competing_ratio:.0%} of the first at least, "
            f"{limits.competing_separation:.0%} away, both at wavelengths "
            "of a receiver spacing or more",
        )
    )
    # Reported: how quiet the image is off its ridge, and how evenly along its frequencies.
    levels = background(image, coherent, BACKGROUND_SEPARATION, limits.min_velocity_floor_m_per_s)[
        coherent
    ]
    known = levels[~np.isnan(levels)]
    if known.size:
        jumps = np.abs(np.diff(known))
        measures += [
            Measure(
                name="background",
                value=round(float(np.median(known)), 3),
                passed=True,
                unit="",
                of="image",
                over=f"the {coherent_count} coherent columns: the median level farther than "
                f"{BACKGROUND_SEPARATION:.0%} from each one's peak, over that peak, at "
                "wavelengths of a receiver spacing or more",
            ),
            Measure(
                name="stripes",
                value=round(float(np.median(jumps)), 4) if jumps.size else 0.0,
                passed=True,
                unit="",
                of="image",
                over="that level's jumps between neighbouring coherent columns: stripes",
            ),
        ]
    coherent_band_fraction: float | None = None
    # The usable band where the image can use it: beyond its frequencies, nothing to compare.
    within = (
        (
            max(usable_band_hz[0], float(frequencies_hz.min())),
            min(usable_band_hz[1], float(frequencies_hz.max())),
        )
        if usable_band_hz is not None
        else None
    )
    if within is not None and within[1] > within[0]:
        coherent_band_fraction = (coherent_band_hz[1] - coherent_band_hz[0]) / (
            within[1] - within[0]
        )
        measures.append(
            Measure(
                name="band_fraction_of_usable",
                value=round(coherent_band_fraction, 3),
                threshold=limits.min_band_fraction,
                bound="min",
                passed=coherent_band_fraction >= limits.min_band_fraction,
                unit="",
                of="image",
                over=f"the coherent band, "
                f"{number_text(coherent_band_hz[0])}-{number_text(coherent_band_hz[1])} Hz, "
                "over the records' usable band within the image's, "
                f"{number_text(within[0])}-{number_text(within[1])} Hz",
            )
        )
    return ImageReport(
        measures=tuple(measures),
        coherent_columns=coherent,
        coherent_band_hz=coherent_band_hz,
        low_edge_column_count=low_edge_column_count,
        high_edge_column_count=high_edge_column_count,
        competing_columns=competing_columns,
        coherent_band_fraction=coherent_band_fraction,
        usable_band_hz=within if coherent_band_fraction is not None else None,
    )
