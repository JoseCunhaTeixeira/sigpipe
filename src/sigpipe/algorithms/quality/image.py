"""Measures of a dispersion image before picking (measure_image): the noise floor, the coherent columns, peaks on the grid's
edges, competing ridges, and the background off the ridge with its stripes."""

import math

import numpy as np
from pydantic import ConfigDict, Field

from sigpipe.algorithms.picking.dispersion.curve import (
    max_resolvable_wavelength,
    shortest_picked_wavelength,
)
from sigpipe.algorithms.quality.measures import Measure, Report, figure
from sigpipe.objects.dispersion import DispersionImage
from sigpipe.objects.model import Array, Model

# How far from a column's peak (relative, in velocity) its background starts: past the ridge's
# width on any window long enough to pick.
BACKGROUND_SEPARATION = 0.25


def noise_floor(image: DispersionImage) -> float:
    """Random phases sum to about 1 / sqrt(N) on a phase-shift image (the picker's floor)."""
    return 1 / math.sqrt(len(image.acquisition.receivers))


def coherent_columns(image: DispersionImage, level: float) -> np.ndarray:
    """The frequencies (rows of fv_map) whose peak lies `level` of the way from the noise floor
    to 1."""
    floor = noise_floor(image)
    return image.energies.max(axis=1) > floor + level * (1 - floor)


def edge_peaks(
    image: DispersionImage, coherent: np.ndarray, edge_share: float, floor: float = 0.0
) -> tuple[int, int]:
    """How many coherent columns peak within `edge_share` of the grid's lowest velocity, and,
    looking only where a ridge can lie (from `floor` up, at wavelengths of a receiver spacing or
    more), within `edge_share` of its highest, among the columns where the window tells that
    velocity from an infinite one: a window of aperture L resolves slowness to about 1 / (f L),
    so below f = vmax / L a peak at vmax is energy with no moveout (noise common to every
    trace), not a ridge beyond the grid."""
    vs = np.asarray(image.phase_velocities, dtype=float)
    fs = np.asarray(image.frequencies, dtype=float)
    span = vs.max() - vs.min()
    peaks = vs[image.energies[coherent].argmax(axis=1)] if coherent.any() else np.array([])
    above = np.where(_searched(image, floor), image.energies, 0.0)[coherent]
    peaks_above = vs[above.argmax(axis=1)] if coherent.any() else np.array([])
    aperture = max_resolvable_wavelength(image.acquisition) or 0.0
    resolved = (fs * aperture > vs.max())[coherent]
    low = int(np.sum(peaks <= vs.min() + edge_share * span))
    high = int(np.sum((peaks_above >= vs.max() - edge_share * span) & resolved))
    return low, high


def competing_ridges(
    image: DispersionImage,
    coherent: np.ndarray,
    ratio: float,
    separation: float,
    floor: float = 0.0,
) -> np.ndarray:
    """For each coherent column, whether a second local maximum reaches `ratio` of the highest
    while lying at least `separation` (relative) away from it in velocity, both where a ridge can
    lie: from `floor` up (below lie artifacts) and at wavelengths of a receiver spacing or more
    (below lie the ridges' aliases)."""
    vs = np.asarray(image.phase_velocities, dtype=float)
    rows = np.flatnonzero(coherent)
    values = image.energies[rows]
    searched = _searched(image, floor)[rows]
    above = np.where(searched, values, 0.0)
    best = above.argmax(axis=1)
    centre = vs[best][:, None]
    # The maxima of the whole column: where the search starts, an alias's flank is no peak.
    others = (
        _peaks(values)
        & (values >= ratio * above[np.arange(rows.size), best][:, None])
        & searched
        & (np.abs(vs - centre) >= separation * centre)
    )
    result = np.zeros(image.energies.shape[0], dtype=bool)
    result[rows] = others.any(axis=1)
    return result


def background(
    image: DispersionImage, coherent: np.ndarray, separation: float, floor: float = 0.0
) -> np.ndarray:
    """For each coherent column, the median level of the image farther than `separation`
    (relative, in velocity) from its peak, over that peak, looking only where a ridge can lie
    (from `floor` up, at wavelengths of a receiver spacing or more); NaN for the other columns. A
    clean image is quiet off its ridge: noise, a hard mute's edges or a lateral change under the
    window raise it, unevenly from column to column (stripes)."""
    vs = np.asarray(image.phase_velocities, dtype=float)
    rows = np.flatnonzero(coherent)
    values = image.energies[rows]
    searched = _searched(image, floor)[rows]
    above = np.where(searched, values, 0.0)
    best = above.argmax(axis=1)
    peak = above[np.arange(rows.size), best]
    centre = vs[best][:, None]
    away = searched & (np.abs(vs - centre) > separation * centre)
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


def _searched(image: DispersionImage, floor: float) -> np.ndarray:
    """By column and velocity, where a ridge can lie, as the picker searches: from `floor` up
    (below, a correlation's zero lag or a mute's edge puts energy no surface wave has) and at
    wavelengths of one receiver spacing or more. Under one spacing lie the aliases of the
    ridges above it, at 1 / (1 / v + n / (f dx)): on evenly spaced receivers as bright as the
    ridge itself."""
    vs = np.asarray(image.phase_velocities, dtype=float)
    fs = np.asarray(image.frequencies, dtype=float)
    shortest = shortest_picked_wavelength(image.acquisition) or 0.0
    return (vs[None, :] >= floor) & (vs[None, :] >= shortest * fs[:, None])


class ImageLimits(Model):
    """How a dispersion image is measured, and its limits, measured on test lines."""

    model_config = ConfigDict(extra="ignore")

    coherent_level: float = Field(
        default=0.3,
        gt=0,
        lt=1,
        description="A column is coherent when its peak is this far from the noise floor\n"
        "1 / sqrt(N) towards 1, the most a plane wave gives: the same for every N.",
    )
    min_coherent_columns: float = Field(
        default=0.5, ge=0, le=1, description="Share of the image's columns that must be coherent."
    )
    edge_share: float = Field(
        default=0.02,
        gt=0,
        lt=0.5,
        description="Share of the velocity range that counts as an edge.",
    )
    max_edge_columns: float = Field(
        default=0.2, ge=0, le=1, description="Share of coherent columns peaking on an edge."
    )
    competing_ratio: float = Field(
        default=0.7, gt=0, lt=1, description="A second ridge at least this share of the first."
    )
    competing_separation: float = Field(
        default=0.15, gt=0, description="Its velocity at least this share away from the first's."
    )
    max_competing_columns: float = Field(
        default=0.7,
        ge=0,
        le=1,
        description="Share of coherent columns with a second ridge: good 24-receiver windows of "
        "the\ndemo hold one in 52 to 60 % of theirs, 5-receiver ones in 87 to 95 %.",
    )
    min_band_share: float = Field(
        default=0.5, gt=0, le=1, description="Coherent band over the usable band, at least."
    )
    vmin_floor: float = Field(
        default=30.0,
        gt=0,
        description="m/s: energy peaking at a vmin below this is an artifact, not a slower wave.",
    )


class ImageReport(Report):
    """A dispersion image's measures, and what its checks act on."""

    coherent: Array  # bool, by column (frequency): its peak over the level
    band: tuple[float, float] | None = None  # the coherent columns' span, Hz
    low: int = 0  # coherent columns peaking at the grid's lowest velocity
    high: int = 0  # ...at its highest (among those the window resolves)
    competing: Array | None = None  # bool, by column: a second ridge
    band_share: float | None = None  # the coherent band over the usable band within the image
    usable: tuple[float, float] | None = None  # the records' usable band within the image


def measure_image(
    image: DispersionImage,
    limits: ImageLimits,
    usable_band: tuple[float, float] | None = None,
) -> ImageReport:
    """`image`'s measures against `limits`, each saying what it covers: its coherent columns,
    those peaking on the grid's edges, the coherent band against the image's ends, the columns
    with a second ridge, and, with the records' `usable_band`, the coherent band over the part
    of it the image spans. One definition for whoever reads them."""
    fs = np.asarray(image.frequencies, dtype=float)
    vs = np.asarray(image.phase_velocities, dtype=float)
    coherent = coherent_columns(image, limits.coherent_level)
    n_coherent = int(coherent.sum())
    share = n_coherent / max(coherent.size, 1)
    measures = [
        Measure(
            name="coherent_columns",
            value=round(share, 3),
            threshold=limits.min_coherent_columns,
            bound="min",
            passed=share >= limits.min_coherent_columns,
            of="image",
            over=f"the image's {coherent.size} columns, {figure(fs.min())}-{figure(fs.max())} "
            f"Hz: a peak {limits.coherent_level:.0%} of the way from the noise floor to 1",
        )
    ]
    if n_coherent == 0:
        return ImageReport(measures=tuple(measures), coherent=coherent)

    band = (float(fs[coherent].min()), float(fs[coherent].max()))
    low, high = edge_peaks(image, coherent, limits.edge_share, limits.vmin_floor)
    for name, count, edge in (
        ("ridge_at_vmin", low, vs.min()),
        ("ridge_at_vmax", high, vs.max()),
    ):
        measures.append(
            Measure(
                name=name,
                value=round(count / n_coherent, 3),
                threshold=limits.max_edge_columns,
                bound="max",
                passed=count / n_coherent <= limits.max_edge_columns,
                of="image",
                over=f"the {n_coherent} coherent columns: a peak within "
                f"{limits.edge_share:.0%} of {figure(edge)} m/s",
            )
        )
    rows = np.flatnonzero(coherent)
    ends = f"the coherent band, {figure(band[0])}-{figure(band[1])} Hz, against the image's, "
    for name, touches, end in (
        ("band_at_fmin", rows[0] == 0, fs.min()),
        ("band_at_fmax", rows[-1] == fs.size - 1, fs.max()),
    ):
        measures.append(
            Measure(
                name=name,
                value=float(touches),
                threshold=0,
                bound="max",
                passed=not touches,
                of="image",
                over=f"{ends}{figure(end)} Hz",
            )
        )
    competing = competing_ridges(
        image, coherent, limits.competing_ratio, limits.competing_separation, limits.vmin_floor
    )
    competing_share = int(competing.sum()) / n_coherent
    measures.append(
        Measure(
            name="competing_ridges",
            value=round(competing_share, 3),
            threshold=limits.max_competing_columns,
            bound="max",
            passed=competing_share <= limits.max_competing_columns,
            of="image",
            over=f"the {n_coherent} coherent columns: a second peak {limits.competing_ratio:.0%} "
            f"of the first at least, {limits.competing_separation:.0%} away, both at wavelengths "
            "of a receiver spacing or more",
        )
    )
    # Reported: how quiet the image is off its ridge, and how evenly along its frequencies.
    levels = background(image, coherent, BACKGROUND_SEPARATION, limits.vmin_floor)[coherent]
    known = levels[~np.isnan(levels)]
    if known.size:
        jumps = np.abs(np.diff(known))
        measures += [
            Measure(
                name="background",
                value=round(float(np.median(known)), 3),
                passed=True,
                of="image",
                over=f"the {n_coherent} coherent columns: the median level farther than "
                f"{BACKGROUND_SEPARATION:.0%} from each one's peak, over that peak, at "
                "wavelengths of a receiver spacing or more",
            ),
            Measure(
                name="stripes",
                value=round(float(np.median(jumps)), 4) if jumps.size else 0.0,
                passed=True,
                of="image",
                over="that level's jumps between neighbouring coherent columns: stripes",
            ),
        ]
    band_share: float | None = None
    # The usable band where the image can use it: beyond its frequencies, nothing to compare.
    within = (
        (max(usable_band[0], float(fs.min())), min(usable_band[1], float(fs.max())))
        if usable_band is not None
        else None
    )
    if within is not None and within[1] > within[0]:
        band_share = (band[1] - band[0]) / (within[1] - within[0])
        measures.append(
            Measure(
                name="band_share_of_usable",
                value=round(band_share, 3),
                threshold=limits.min_band_share,
                bound="min",
                passed=band_share >= limits.min_band_share,
                of="image",
                over=f"the coherent band, {figure(band[0])}-{figure(band[1])} Hz, over the "
                "records' usable band within the image's, "
                f"{figure(within[0])}-{figure(within[1])} Hz",
            )
        )
    return ImageReport(
        measures=tuple(measures),
        coherent=coherent,
        band=band,
        low=low,
        high=high,
        competing=competing,
        band_share=band_share,
        usable=within if band_share is not None else None,
    )
