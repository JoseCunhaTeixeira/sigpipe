"""Lateral consistency: each window's curve, or its inverted model, compared with its neighbours
along the profile, on either side. A window fits a side when it lies within a misfit of the side's
median; it is off a side only when that side is full, agrees with itself and the window lies beyond.
An isolated outlier is off neighbours that agree and fits no side; a change shared with one side is
geology."""

from collections.abc import Sequence
from typing import Literal

import numpy as np

from sigpipe.algorithms.measures.model import MODELS, shear_velocities_at
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.inversion.inversion import InversionResult
from sigpipe.objects.model import Array, Model

type Standing = Literal["fits", "outlier", "shared_change", "no_neighbours"]

# Coordinates within this fraction of each other are one: a grid wavelength recomputed as v / f in
# two windows differs by float noise.
SAME_COORDINATE_FRACTION = 1e-9


class Series(Model):
    """One window's values along an axis, sorted by it: a curve's velocities by wavelength, a
    model's Vs by depth."""

    unit: str  # the window's folder, xmid_<x>
    xmid_m: float
    coordinates: Array  # increasing
    values: Array


def curve_series(unit: str, xmid_m: float, curve: DispersionCurve) -> Series:
    """A dispersion curve as velocities (m/s) by wavelength (m)."""
    wavelengths_m = curve.velocities_m_per_s / curve.frequencies_hz
    order = np.argsort(wavelengths_m)
    return Series(
        unit=unit,
        xmid_m=xmid_m,
        coordinates=wavelengths_m[order],
        values=curve.velocities_m_per_s[order],
    )


def model_series(
    unit: str, xmid_m: float, result: InversionResult, depths_m: Sequence[float]
) -> Series:
    """A window's inverted model, as a profile compares it: the Vs (m/s) of its monitored model
    (MODELS' first, the kept models' median at each depth) at `depths_m` (m; a profile's own, as
    report_depths finds them)."""
    monitored = result.models[MODELS[0]]
    return Series(
        unit=unit,
        xmid_m=xmid_m,
        coordinates=np.asarray(depths_m, dtype=float),
        values=np.asarray(
            shear_velocities_at(
                monitored.thicknesses_m.tolist(),
                monitored.shear_velocities_m_per_s.tolist(),
                depths_m,
            )
        ),
    )


def values_at(series: Series, coordinates: np.ndarray) -> np.ndarray:
    """`series`' values at `coordinates`, NaN outside its range (its ends within
    SAME_COORDINATE_FRACTION)."""
    first, last = series.coordinates[0], series.coordinates[-1]
    inside = (coordinates >= first - SAME_COORDINATE_FRACTION * abs(first)) & (
        coordinates <= last + SAME_COORDINATE_FRACTION * abs(last)
    )
    return np.where(inside, np.interp(coordinates, series.coordinates, series.values), np.nan)


def median_series(series: Sequence[Series]) -> tuple[np.ndarray, np.ndarray]:
    """The median of `series` at the union of their coordinates, those within
    SAME_COORDINATE_FRACTION of the one before taken as it: (coordinates, values)."""
    found = np.unique(np.concatenate([one.coordinates for one in series]))
    grid = found[:1].tolist()
    for coordinate in found[1:].tolist():
        if coordinate - grid[-1] > SAME_COORDINATE_FRACTION * abs(grid[-1]):
            grid.append(coordinate)
    stack = np.array([values_at(one, np.asarray(grid)) for one in series])
    return np.asarray(grid), np.nanmedian(stack, axis=0)


def misfit(series: Series, coordinates: np.ndarray, median: np.ndarray) -> tuple[float, int]:
    """`series`' median misfit to `median` over the coordinates both hold, relative to the
    median, and how many they share (the misfit NaN when none)."""
    own = values_at(series, coordinates)
    shared = ~np.isnan(own) & ~np.isnan(median)
    if not shared.any():
        return float("nan"), 0
    return float(np.median(np.abs(own[shared] - median[shared]) / median[shared])), int(
        shared.sum()
    )


class SideFit(Model):
    """How a window sits against its neighbours on one side."""

    series: tuple[Series, ...]
    misfit: float  # to the side's median; NaN when nothing is shared
    shared_count: int  # coordinates shared with the side's median
    compared: bool  # enough shared coordinates to say anything
    fits: bool  # compared, and within the misfit allowed of the side's median
    off: bool  # compared, beyond it, and the side full and agreeing with itself


def fit_side(
    series: Series,
    side: Sequence[Series],
    max_misfit: float,
    min_shared_count: int,
    full_count: int,
) -> SideFit:
    """`series` against the neighbours `side`. It fits the side when it lies within `max_misfit`
    of their median; it is off the side only when the side holds `full_count` windows (a side of
    one window agrees with itself), they agree with each other (each within half of `max_misfit`
    of their median) and the series lies beyond `max_misfit`."""
    grid, median = median_series(side)
    agree = all(misfit(other, grid, median)[0] <= max_misfit / 2 for other in side)
    value, shared_count = misfit(series, grid, median)
    compared = shared_count >= min_shared_count
    return SideFit(
        series=tuple(side),
        misfit=value,
        shared_count=shared_count,
        compared=compared,
        fits=compared and value <= max_misfit,
        off=compared and len(side) >= full_count and agree and value > max_misfit,
    )


class Neighbourhood(Model):
    """A window against both its sides."""

    sides: tuple[SideFit, ...]  # the sides it has: one at the profile's ends
    standing: Standing

    @property
    def compared(self) -> tuple[SideFit, ...]:
        return tuple(side for side in self.sides if side.compared)

    @property
    def off(self) -> tuple[SideFit, ...]:
        return tuple(side for side in self.sides if side.off)

    @property
    def worst(self) -> float:
        """The largest misfit to a side it was compared with; NaN when none."""
        return max((side.misfit for side in self.compared), default=float("nan"))

    @property
    def where(self) -> str:
        """Where an outlier is off, in words."""
        if len(self.off) == 2:
            return "on both sides"
        return (
            "on its only side" if len(self.sides) == 1 else "on one side, without fitting the other"
        )


def neighbourhoods(
    ordered: Sequence[Series],
    neighbour_count: int,
    max_misfit: float,
    min_shared_count: int,
    max_distance_m: float | None = None,
) -> tuple[Neighbourhood, ...]:
    """Each of `ordered` (sorted by xmid) against `neighbour_count` / 2 windows on each side, those
    within `max_distance_m` of it when given (a profile with gaps: windows far away are not
    neighbours)."""
    per_side = max(1, neighbour_count // 2)
    found: list[Neighbourhood] = []
    for index, series in enumerate(ordered):
        left = ordered[max(0, index - per_side) : index]
        right = ordered[index + 1 : index + 1 + per_side]
        if max_distance_m is not None:
            left = [one for one in left if series.xmid_m - one.xmid_m <= max_distance_m]
            right = [one for one in right if one.xmid_m - series.xmid_m <= max_distance_m]
        sides = tuple(
            fit_side(series, side, max_misfit, min_shared_count, per_side)
            for side in (left, right)
            if side
        )
        fits = any(side.fits for side in sides)
        off = any(side.off for side in sides)
        standing: Standing = (
            "outlier"
            if off and not fits
            else "shared_change"
            if off
            else "no_neighbours"
            if not fits
            else "fits"
        )
        found.append(Neighbourhood(sides=sides, standing=standing))
    return tuple(found)


def spread(values: Sequence[float]) -> float:
    """MAD over median: how much `values` vary along the profile (0 for fewer than two)."""
    array = np.asarray(values, dtype=float)
    if array.size < 2:
        return 0.0
    return float(np.median(np.abs(array - np.median(array))) / np.median(array))
