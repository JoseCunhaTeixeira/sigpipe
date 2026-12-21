"""The measures of a picked curve: the pick on its image (measure_pick: sharpness, prominence, on
the data, constant wavelength), the points the window cannot resolve at either end, the points of
the resampled curve, the wavelengths it spans, its largest step, the air wave's fraction, the
dispersion trend, the uncertainty, and the nearest shot against the longest wavelength. Each measure
says what it describes (`of`: the curve) and what it covers."""

import numpy as np
from scipy.stats import rankdata

from sigpipe.algorithms.dispersion.picking.peaks import FLAT_MARGIN_FRACTION
from sigpipe.algorithms.dispersion.resolution import (
    longest_reached_wavelength,
    min_resolvable_wavelength,
)
from sigpipe.algorithms.measures.pick import measure_pick, pick_gaps
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.dispersion.picking import (
    BREAK_SLOPE,
    CONSTANT_WAVELENGTH_SLOPE_RATIO,
    ON_DATA_VELOCITY_FRACTION,
    REACHED_WAVELENGTH_IN_WINDOW_LENGTHS,
)
from sigpipe.objects.measures.limits import CurveLimits
from sigpipe.objects.measures.report import CurveReport, Measure, number_text
from sigpipe.objects.model import Model


def measure_curve(
    image: DispersionImage,
    curve: DispersionCurve | None,
    limits: CurveLimits,
    nearest_offset_m: float | None = None,
) -> CurveReport:
    """`curve`, mode 0's on `image` (however picked), measured against `limits`,
    each measure saying what it covers: the curve on its image, sampled as a pick is
    (measure_pick), then its own points (resampled by wavelength; its steps onto another mode on
    the points it was picked from, where it keeps them), with the distance from the window's
    nearest shot to its receivers when known. One definition for whoever reads them. ValueError
    for a curve of another wave or velocity type than the image's."""
    pick = measure_pick(image, curve)
    over = (
        f"the pick's {pick.point_count} points, "
        f"{number_text(pick.band_hz[0])}-{number_text(pick.band_hz[1])} Hz"
        if pick.band_hz is not None
        else f"the pick's {pick.point_count} points"
    )
    pick_limits = limits.pick_limits
    measures = [
        Measure(
            name="sharpness",
            kind="number",
            value=pick.sharpness,
            threshold=pick_limits.min_sharpness,
            bound="min",
            passed=pick.sharpness is None or pick.sharpness >= pick_limits.min_sharpness,
            unit="",
            of="curve",
            over=f"{over}: each peak's width against a plane wave's through the window",
        ),
        Measure(
            name="prominence",
            kind="number",
            value=pick.prominence,
            threshold=pick_limits.min_prominence,
            bound="min",
            passed=pick.prominence is None or pick.prominence >= pick_limits.min_prominence,
            unit="",
            of="curve",
            over=f"{over}: each peak over its column, against a plane wave's",
        ),
        Measure(
            name="on_data_fraction",
            kind="fraction",
            value=pick.on_data_fraction,
            threshold=pick_limits.min_on_data_fraction,
            bound="min",
            passed=pick.on_data_fraction is None
            or pick.on_data_fraction >= pick_limits.min_on_data_fraction,
            unit="",
            of="curve",
            over=f"{over}: on their column's brightest value, within "
            f"{ON_DATA_VELOCITY_FRACTION:.0%}",
        ),
        Measure(
            name="constant_wavelength_fraction",
            kind="fraction",
            value=pick.constant_wavelength_fraction,
            threshold=pick_limits.max_constant_wavelength_fraction,
            bound="max",
            passed=pick.constant_wavelength_fraction is None
            or pick.constant_wavelength_fraction <= pick_limits.max_constant_wavelength_fraction,
            unit="",
            of="curve",
            over=f"{over}: velocity growing like frequency",
        ),
        Measure(
            name="point_count",
            kind="number",
            value=pick.point_count,
            threshold=2,
            bound="min",
            passed=pick.point_count >= 2,
            unit="",
            of="curve",
            over="the pick's points kept on its ridge",
        ),
    ]
    if curve is None:
        return CurveReport(measures=tuple(measures), pick=pick)

    frequencies_hz, velocities_m_per_s = curve.frequencies_hz, curve.velocities_m_per_s
    wavelengths_m = curve.wavelengths_m
    order = np.argsort(wavelengths_m)
    frequencies_hz, velocities_m_per_s, wavelengths_m = (
        frequencies_hz[order],
        velocities_m_per_s[order],
        wavelengths_m[order],
    )
    point_count = int(velocities_m_per_s.size)
    points = f"the curve's {point_count} points"
    # The picker follows its ridge as far as it holds, at either end: its points under twice the
    # spacing (the aliasing zone, where the ridge may be its alias) are judged; those over
    # REACHED_WAVELENGTH_IN_WINDOW_LENGTHS window lengths (beyond the window's reach) are measured
    # only: a pick following its ridge there is fine, its uncertainties grow with the wavelength.
    # A point on a limit is within it (WAVELENGTH_MARGIN_FRACTION).
    # Each fraction weighs a point by the metres of wavelength it covers (_metres_covered): what
    # its limit was set on, whatever the curve's spacing.
    covered_m = _metres_covered(
        frequencies_hz, wavelengths_m, pick_gaps(image, curve, np.sort(frequencies_hz))
    )
    weighed = f"{points}, by the metres of wavelength each covers"
    min_wavelength_m = min_resolvable_wavelength(image.acquisition)
    aliased = _past(wavelengths_m, min_wavelength_m or None, below=True)
    aliased_fraction = _fraction_covered(aliased, covered_m)
    max_wavelength_m = longest_reached_wavelength(image.acquisition)
    beyond_reach = _past(wavelengths_m, max_wavelength_m or None, below=False)
    beyond_reach_fraction = _fraction_covered(beyond_reach, covered_m)
    measures += [
        Measure(
            name="aliased_fraction",
            kind="fraction",
            value=_rounded(aliased_fraction, 3),
            threshold=0,
            bound="max",
            passed=not aliased.any(),
            unit="",
            of="curve",
            over=f"{weighed}: under twice the receiver spacing"
            + (f", {number_text(min_wavelength_m)} m" if min_wavelength_m else ""),
        ),
        Measure(
            name="beyond_reach_fraction",
            kind="fraction",
            value=_rounded(beyond_reach_fraction, 3),
            passed=True,
            unit="",
            of="curve",
            over=f"{weighed}: over {REACHED_WAVELENGTH_IN_WINDOW_LENGTHS:g} window lengths"
            + (f", {max_wavelength_m:.3g} m" if max_wavelength_m else ""),
        ),
        Measure(
            name="curve_points",
            kind="number",
            value=point_count,
            threshold=limits.min_point_count,
            bound="min",
            passed=point_count >= limits.min_point_count,
            unit="",
            of="curve",
            over="the pick resampled by wavelength",
        ),
    ]
    # The wavelengths the curve spans, as a ratio: however many its points, a narrow span
    # resolves no layered model.
    wavelength_ratio = float(wavelengths_m.max() / wavelengths_m.min()) if point_count else None
    # The pick jumped onto another mode: a step between points consecutive in frequency that no
    # one mode makes (jump_steps), read on the points the curve was picked from
    # where it keeps them (smoothing spreads a step over several of the curve's points, each under
    # the limit), or a slide onto a faster one over many, on the curve (slide_of). The ridge's own
    # bumps, which rise and fall back, are neither; by wavelength their two sides would interleave
    # as a jump's do.
    by_frequency = np.argsort(frequencies_hz, kind="stable")
    sorted_frequencies_hz, sorted_velocities_m_per_s = (
        frequencies_hz[by_frequency],
        velocities_m_per_s[by_frequency],
    )
    stepped_frequencies_hz, stepped_velocities_m_per_s = _as_picked(
        curve, sorted_frequencies_hz, sorted_velocities_m_per_s
    )
    largest_jump = None
    if point_count >= 2:
        step = float(
            jump_steps(stepped_frequencies_hz, stepped_velocities_m_per_s).max(initial=0.0)
        )
        slid = slide_of(sorted_frequencies_hz, sorted_velocities_m_per_s)
        largest_jump = max(step, slid.rise if slid is not None else 0.0)
    stepped = (
        f"{points}: each step to the next in frequency"
        if stepped_frequencies_hz is sorted_frequencies_hz
        else f"{points}: each step to the next in frequency of the "
        f"{stepped_frequencies_hz.size} points it was picked from"
    )
    low_m_per_s, high_m_per_s = limits.air_wave_band_m_per_s
    air_wave_fraction = _fraction_covered(
        (velocities_m_per_s >= low_m_per_s) & (velocities_m_per_s <= high_m_per_s), covered_m
    )
    # Normal dispersion: velocity rising with wavelength.
    wavelength_trend_ratio = (
        _spearman(wavelengths_m, velocities_m_per_s) if point_count >= 3 else None
    )
    # Over the points with an uncertainty: one without must not make the median unknown.
    relative = (
        curve.velocity_stds_m_per_s[order] / velocities_m_per_s
        if curve.velocity_stds_m_per_s is not None and point_count
        else np.array([])
    )
    known = relative[np.isfinite(relative)]
    median_relative_uncertainty = float(np.median(known)) if known.size else None
    spans = (
        f"{points}, {wavelengths_m.min():.3g}-{wavelengths_m.max():.3g} m"
        if point_count
        else points
    )
    measures += [
        # A value not measured (too few points) is not judged: curve_points judges them.
        Measure(
            name="wavelength_ratio",
            kind="number",
            value=_rounded(wavelength_ratio, 2),
            threshold=limits.min_wavelength_ratio,
            bound="min",
            passed=wavelength_ratio is None or wavelength_ratio >= limits.min_wavelength_ratio,
            unit="",
            of="curve",
            over=f"{spans}: the longest wavelength over the shortest",
        ),
        Measure(
            name="max_jump",
            kind="fraction",
            value=_rounded(largest_jump, 3),
            threshold=limits.max_jump,
            bound="max",
            passed=largest_jump is None or largest_jump <= limits.max_jump,
            unit="",
            of="curve",
            over=f"{stepped}, and each slide onto a faster mode",
        ),
        Measure(
            name="air_wave_fraction",
            kind="fraction",
            value=_rounded(air_wave_fraction, 3),
            threshold=limits.max_air_wave_fraction,
            bound="max",
            passed=air_wave_fraction is None or air_wave_fraction <= limits.max_air_wave_fraction,
            unit="",
            of="curve",
            over=f"{weighed}: at {low_m_per_s:g}-{high_m_per_s:g} m/s",
        ),
        Measure(
            name="trend",
            kind="number",
            value=_rounded(wavelength_trend_ratio, 3),
            threshold=0,
            bound="min",
            passed=wavelength_trend_ratio is None or wavelength_trend_ratio >= 0,
            unit="",
            of="curve",
            over=f"{points}: velocity against wavelength, rank correlation",
        ),
        # Reported: the picker caps each point's at 0.4 of its velocity, so no limit over it could
        # fail, and the model's depth informed shows what a loose curve does to it.
        Measure(
            name="uncertainty",
            kind="fraction",
            value=(
                None
                if median_relative_uncertainty is None
                else round(median_relative_uncertainty, 3)
            ),
            passed=True,
            unit="",
            of="curve",
            over=f"the {known.size} of its points with one: over the velocity",
        ),
    ]
    # Reported, never judged: a window stacking the shots next to it (the profile's choice) has its
    # nearest within half its longest wavelength, whatever its own data.
    if nearest_offset_m is not None and point_count:
        measures.append(
            Measure(
                name="near_offset_m",
                kind="number",
                value=round(nearest_offset_m, 2),
                passed=True,
                unit="m",
                of="curve",
                over="the window's nearest shot, from its nearest receiver",
            )
        )
    return CurveReport(
        measures=tuple(measures),
        pick=pick,
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=velocities_m_per_s,
        wavelengths_m=wavelengths_m,
        min_wavelength_m=min_wavelength_m,
        max_wavelength_m=max_wavelength_m,
        aliased_fraction=aliased_fraction,
        beyond_reach_fraction=beyond_reach_fraction,
        wavelength_ratio=wavelength_ratio,
        largest_jump=largest_jump,
        air_wave_fraction=air_wave_fraction,
        wavelength_trend_ratio=wavelength_trend_ratio,
        median_relative_uncertainty=median_relative_uncertainty,
    )


# Two wavelengths within this fraction of each other are one, a limit's too: a curve can hold a
# point at exactly twice a 1.5 m spacing, which rounding puts a hair under, or two points at one
# wavelength a hair apart.
WAVELENGTH_MARGIN_FRACTION = 1e-5


def _metres_covered(
    frequencies_hz: np.ndarray, wavelengths_m: np.ndarray, gaps: np.ndarray
) -> np.ndarray:
    """The metres of wavelength each point of a curve covers along it, in frequency order: half
    the way to each neighbour, an end point as far out as in, so points every metre cover 1 m
    each. A gap between two runs of the pick (`gaps`, of the steps in frequency order: nothing
    picked there, pick_gaps): the points beside it cover their own run's side as far out as in,
    none of the gap. All alike where they cover none: a single point, or all at one wavelength."""
    covered_m = np.ones(wavelengths_m.size)
    if wavelengths_m.size < 2:
        return covered_m
    by_frequency = np.argsort(frequencies_hz, kind="stable")
    steps_m = np.abs(np.diff(wavelengths_m[by_frequency].astype(float)))
    # Each point's step on either side, None (nan) past an end or across a gap.
    before_m = np.concatenate(([np.nan], np.where(gaps, np.nan, steps_m)))
    after_m = np.concatenate((np.where(gaps, np.nan, steps_m), [np.nan]))
    sides_m = np.stack([before_m, after_m])
    counted = ~np.isnan(sides_m)
    own_m = np.where(counted, sides_m, 0.0).sum(axis=0) / np.maximum(counted.sum(axis=0), 1)
    # A point between two gaps: the nearer of its neighbours.
    nearest_m = np.minimum(np.concatenate(([np.inf], steps_m)), np.concatenate((steps_m, [np.inf])))
    covered_m[by_frequency] = np.where(counted.any(axis=0), own_m, nearest_m)
    return covered_m if covered_m.sum() > 0 else np.ones(wavelengths_m.size)


def _as_picked(
    curve: DispersionCurve, frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The points `curve` was picked from, over its band (to the first beyond each end: a curve
    cut keeps the picks it covers), in frequency order; its own points (`frequencies_hz`,
    `velocities_m_per_s`, in that order) where it keeps none, or under 2 there."""
    if (
        curve.picked_frequencies_hz is None
        or curve.picked_velocities_m_per_s is None
        or not frequencies_hz.size
    ):
        return frequencies_hz, velocities_m_per_s
    order = np.argsort(curve.picked_frequencies_hz, kind="stable")
    picked_hz = curve.picked_frequencies_hz[order]
    first = max(int(np.searchsorted(picked_hz, frequencies_hz[0], side="right")) - 1, 0)
    last = int(np.searchsorted(picked_hz, frequencies_hz[-1], side="left")) + 1
    if last - first < 2:
        return frequencies_hz, velocities_m_per_s
    return picked_hz[first:last], curve.picked_velocities_m_per_s[order][first:last]


def _fraction_covered(within: np.ndarray, covered_m: np.ndarray) -> float | None:
    """The fraction of a curve's points `within`, each weighing the metres `covered_m` it covers;
    None for a curve with no point."""
    if not within.size:
        return None
    return float(covered_m[within].sum() / covered_m.sum())


def jump_steps(frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray) -> np.ndarray:
    """The relative velocity step from each point to the next (`frequencies_hz` sorted) where no
    one mode steps so, 0 elsewhere: a rise nearly as steep as a constant wavelength or steeper
    (CONSTANT_WAVELENGTH_SLOPE_RATIO: a mode's wavelength never grows with frequency), or a fall
    steeper than a ridge's steep branch (BREAK_SLOPE), between two points however far apart.
    Empty under 2 points."""
    log_steps = np.diff(np.log(velocities_m_per_s))
    log_spans = np.diff(np.log(frequencies_hz))
    jumped = (log_steps >= CONSTANT_WAVELENGTH_SLOPE_RATIO * log_spans) | (
        log_steps < -BREAK_SLOPE * log_spans
    )
    return np.where(jumped, np.abs(np.expm1(log_steps)), 0.0)


class Slide(Model):
    """A stretch of a curve where it slides onto a faster mode (slide_of): its velocity's rise,
    as a fraction, from `start_frequency_hz` to `end_frequency_hz`."""

    rise: float
    start_frequency_hz: float  # Hz
    end_frequency_hz: float  # Hz


def slide_of(frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray) -> Slide | None:
    """The largest rise of velocity over a stretch of the curve (in frequency order) where its
    wavelength grows (the velocity rising faster than the frequency), that the curve does not
    come back from: over three times the stretch's band past it (or to the curve's end), its
    velocity stays above the stretch's start by more than half the rise, as on a faster mode,
    itself dispersive. None without one. A pick sliding over many columns onto another mode
    steps little from each to the next; the ridge's bumps fall back, more slowly than they
    rose. A wavelength held from one point to the next, to WAVELENGTH_MARGIN_FRACTION, does not
    grow."""
    order = np.argsort(frequencies_hz, kind="stable")
    frequencies_hz = np.asarray(frequencies_hz)[order]
    velocities_m_per_s = np.asarray(velocities_m_per_s)[order]
    wavelengths_m = velocities_m_per_s / frequencies_hz
    grows = np.diff(wavelengths_m) > WAVELENGTH_MARGIN_FRACTION * wavelengths_m[:-1]
    largest: Slide | None = None
    i = 0
    while i < grows.size:
        if not grows[i]:
            i += 1
            continue
        end = i
        while end < grows.size and grows[end]:
            end += 1
        rise = float(velocities_m_per_s[end] / velocities_m_per_s[i] - 1)
        reach_hz = frequencies_hz[end] + 3 * (frequencies_hz[end] - frequencies_hz[i])
        after_m_per_s = velocities_m_per_s[end:][frequencies_hz[end:] <= reach_hz]
        if (largest is None or rise > largest.rise) and after_m_per_s.min() > velocities_m_per_s[
            i
        ] * (1 + rise / 2):
            largest = Slide(
                rise=rise,
                start_frequency_hz=float(frequencies_hz[i]),
                end_frequency_hz=float(frequencies_hz[end]),
            )
        i = end
    return largest


def _past(wavelengths_m: np.ndarray, limit_m: float | None, below: bool) -> np.ndarray:
    """The points past `limit_m` (under it with `below`, else over it) by more than
    WAVELENGTH_MARGIN_FRACTION of it: a point on the limit, to rounding, is within it. None past no
    limit."""
    if limit_m is None:
        return np.zeros(wavelengths_m.size, dtype=bool)
    margin_m = WAVELENGTH_MARGIN_FRACTION * limit_m
    return wavelengths_m < limit_m - margin_m if below else wavelengths_m > limit_m + margin_m


def flat(values: np.ndarray) -> bool:
    """Whether `values` are one value, apart by FLAT_MARGIN_FRACTION of their largest at most:
    float noise, never a curve's dispersion (a part of an image's step at least) nor a chain's
    move."""
    return bool(np.ptp(values) <= FLAT_MARGIN_FRACTION * np.max(np.abs(values)))


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    """Spearman's rank correlation; None when either input is flat: no ranks to correlate."""
    if flat(x) or flat(y):
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def _rounded(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)
