"""The measures of a picked curve: the pick on its image (measure_pick: sharpness, prominence, on
the data, constant wavelength), the points the window cannot resolve at either end, the points of
the resampled curve, the wavelengths it spans, its largest step, the air wave's share, the
dispersion trend, the uncertainty, and the nearest shot against the longest wavelength. Each measure
says what it describes (`of`: the curve) and what it covers."""

import numpy as np
from pydantic import ConfigDict, Field
from scipy.stats import rankdata

from sigpipe.algorithms.picking.dispersion.curve import (
    longest_reached_wavelength,
    min_resolvable_wavelength,
)
from sigpipe.algorithms.picking.dispersion.tracking import PickedMode
from sigpipe.algorithms.quality.image import noise_floor
from sigpipe.algorithms.quality.measures import Measure, Report, figure
from sigpipe.algorithms.quality.pick import PickMeasures, measure_pick
from sigpipe.objects.dispersion import DispersionCurve, DispersionImage, of_one_kind
from sigpipe.objects.model import Array, Model


class PickLimits(Model):
    """Limits past which a measure of the pick on its image fails.

    Tuned on the demo windows only, so recalibrate them on a reference set of windows judged by
    hand before trusting them. Sharpness and prominence are measured against a perfect plane
    wave for the same window, frequency and velocity: the demo's windows score 1.00 on both at
    every length from 5 to 24 receivers, where fixed limits would measure the array, not the
    data (a 5-receiver window cannot be as prominent as a 24-receiver one).
    """

    model_config = ConfigDict(extra="ignore")

    min_sharpness: float = Field(
        default=0.8,
        gt=0,
        description="Flag when the median peak width is below this multiple of a perfect plane "
        "wave's width for the same window (a plane wave scores 1).",
    )
    min_prominence: float = Field(
        default=0.5,
        gt=0,
        description="Flag when the median peak prominence (height above the noise floor over "
        "its column's median height) is below this multiple of a perfect plane wave's for the "
        "same window (a plane wave scores 1).",
    )
    min_on_data: float = Field(
        default=0.6,
        ge=0,
        le=1,
        description="Flag when a smaller share of the points sit on their column's brightest "
        "value (within 10 %).",
    )
    max_constant_wavelength: float = Field(
        default=0.4,
        ge=0,
        le=1,
        description="Flag when a larger share of the points have a velocity growing like "
        "frequency: the edge of what the window resolves, not a dispersion curve.",
    )


class CurveLimits(Model):
    """How a picked curve is measured, and its limits, measured on test lines."""

    model_config = ConfigDict(extra="ignore")

    metrics: PickLimits = Field(
        default_factory=PickLimits,
        description="Sharpness, prominence, on_data and constant wavelength.",
    )
    max_jump: float = Field(
        default=0.3,
        gt=0,
        description="Relative velocity step between points of the resampled curve consecutive "
        "in frequency, steeper than a ridge turns, or rise over a stretch where it slides onto a "
        "faster mode and does not come back, at most: beyond it the pick jumped onto another "
        "mode.",
    )
    air_wave_band: tuple[float, float] = Field(
        default=(330.0, 345.0), description="m/s, where the air wave sits"
    )
    max_air_share: float = Field(
        default=0.5, gt=0, le=1, description="Share of the points in the air wave's band, at most."
    )
    min_points: int = Field(
        default=4,
        ge=2,
        description="Points of the resampled curve, at least: fewer, the pick is resampled finer "
        "or keeps more of the ridge.",
    )
    min_wavelength_ratio: float = Field(
        default=1.34,
        gt=1,
        description="The curve's longest wavelength over its shortest, at least: the inversion "
        "needs over 4/3 for its 3 layers, each at least a third of the shortest wavelength, "
        "down to half the longest. More points on a narrow span do not help.",
    )


class CurveReport(Report):
    """A picked curve's measures, and what its checks act on: its points by wavelength."""

    pick: PickMeasures  # the pick on its image
    fs: Array = Field(default_factory=lambda: np.array([]))  # the curve's, by wavelength
    vs: Array = Field(default_factory=lambda: np.array([]))
    wavelengths: Array = Field(default_factory=lambda: np.array([]))
    shortest: float | None = None  # λmin, twice the receiver spacing
    longest: float | None = None  # λmax, three window lengths
    aliased: float = 0.0  # share of the points under λmin
    beyond: float = 0.0  # ...over λmax
    ratio: float = 0.0  # the longest wavelength over the shortest
    jump: float = 0.0  # the largest relative step between points by wavelength
    air: float = 0.0  # share of the points in the air wave's band
    trend: float = float("nan")  # velocity against wavelength, rank correlation
    uncertainty: float | None = None  # median over the velocity, over the points with one


def pick_of(curve: DispersionCurve, image: DispersionImage) -> PickedMode:
    """A saved curve as a pick on `image` (a curve saved, picked by hand or automatically: the
    picker's own is gone): sampled as a pick is, one point on each of the image's frequencies
    within the curve's band, every point kept. A curve resampled over wavelength crowds its
    points into the long wavelengths, where the ridge is broadest: measured on them, a pick
    would read less on the data than the picker's own. ValueError for a curve of another wave
    or velocity type than the image's."""
    of_one_kind("A curve and the image it is measured on", (image, curve))
    order = np.argsort(curve.frequencies)
    fs = curve.frequencies[order]
    vs = curve.velocities[order]
    grid = image.frequencies
    frequencies = grid[(grid >= fs.min()) & (grid <= fs.max())] if fs.size else grid[:0]
    velocities = np.interp(frequencies, fs, vs) if fs.size else frequencies
    return PickedMode(
        number=curve.mode,
        frequencies=frequencies,
        velocities=velocities,
        coherence=np.zeros(frequencies.size),
        pinned=np.zeros(frequencies.size, dtype=bool),
        kept=np.ones(frequencies.size, dtype=bool),
        noise_floor=noise_floor(image),
        curve=curve,
    )


def measure_curve(
    image: DispersionImage,
    mode_0: PickedMode | None,
    limits: CurveLimits,
    nearest_offset: float | None = None,
) -> CurveReport:
    """`image`'s mode 0 pick `mode_0` measured against `limits`, each measure saying what it covers:
    the pick on its image (its kept points), then its curve (resampled by wavelength), with the
    distance from the window's nearest shot to its receivers when known. One definition for
    whoever reads them."""
    pick = measure_pick(image, mode_0)
    over = (
        f"the pick's {pick.n_points} points, {figure(pick.band_hz[0])}-{figure(pick.band_hz[1])} Hz"
        if pick.band_hz is not None
        else f"the pick's {pick.n_points} points"
    )
    pick_limits = limits.metrics
    measures = [
        Measure(
            name="sharpness",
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
            value=pick.prominence,
            threshold=pick_limits.min_prominence,
            bound="min",
            passed=pick.prominence is None or pick.prominence >= pick_limits.min_prominence,
            unit="",
            of="curve",
            over=f"{over}: each peak over its column, against a plane wave's",
        ),
        Measure(
            name="on_data",
            value=pick.on_data,
            threshold=pick_limits.min_on_data,
            bound="min",
            passed=pick.on_data is None or pick.on_data >= pick_limits.min_on_data,
            unit="",
            of="curve",
            over=f"{over}: on their column's brightest value, within 10 %",
        ),
        Measure(
            name="constant_wavelength",
            value=pick.constant_wavelength,
            threshold=pick_limits.max_constant_wavelength,
            bound="max",
            passed=pick.constant_wavelength is None
            or pick.constant_wavelength <= pick_limits.max_constant_wavelength,
            unit="",
            of="curve",
            over=f"{over}: velocity growing like frequency",
        ),
        Measure(
            name="n_points",
            value=pick.n_points,
            threshold=2,
            bound="min",
            passed=pick.n_points >= 2,
            unit="",
            of="curve",
            over="the pick's points kept on its ridge",
        ),
    ]
    if mode_0 is None or mode_0.curve is None:
        return CurveReport(measures=tuple(measures), pick=pick)

    curve = mode_0.curve
    fs, vs = curve.frequencies, curve.velocities
    lengths = vs / fs
    order = np.argsort(lengths)
    fs, vs, lengths = fs[order], vs[order], lengths[order]
    n_points = int(vs.size)
    points = f"the curve's {n_points} points"
    # The picker follows its ridge as far as it holds, at either end: its points under twice the
    # spacing (the aliasing zone, where the ridge may be its alias) and over three window lengths
    # (beyond the window's reach, where it resolves no velocity). A point on a limit is within it:
    # resampled every metre, a curve can hold one at exactly twice a 1.5 m spacing, which
    # rounding puts a hair under.
    shortest = min_resolvable_wavelength(image.acquisition)
    aliased = float(np.mean(_past(lengths, shortest, below=True))) if shortest else 0.0
    longest = longest_reached_wavelength(image.acquisition)
    beyond = float(np.mean(_past(lengths, longest, below=False))) if longest else 0.0
    measures += [
        Measure(
            name="aliased_points",
            value=round(aliased, 3),
            threshold=0,
            bound="max",
            passed=aliased == 0,
            unit="",
            of="curve",
            over=f"{points}: under twice the receiver spacing"
            + (f", {figure(shortest)} m" if shortest else ""),
        ),
        Measure(
            name="beyond_reach_points",
            value=round(beyond, 3),
            threshold=0,
            bound="max",
            passed=beyond == 0,
            unit="",
            of="curve",
            over=f"{points}: over three window lengths" + (f", {longest:.3g} m" if longest else ""),
        ),
        Measure(
            name="curve_points",
            value=n_points,
            threshold=limits.min_points,
            bound="min",
            passed=n_points >= limits.min_points,
            unit="",
            of="curve",
            over="the pick resampled by wavelength",
        ),
    ]
    # The wavelengths the curve spans, as a ratio: however many its points, a narrow span
    # resolves no layered model.
    ratio = float(lengths.max() / lengths.min()) if n_points else 0.0
    # The pick jumped onto another mode: a steep step between points consecutive in frequency
    # (jump_steps), or a slide onto a faster one over many (slide_of). The ridge's own bumps, which
    # rise and fall back, are neither; by wavelength their two sides would interleave as a jump's
    # do.
    by_frequency = np.argsort(fs, kind="stable")
    along_f, along_v = fs[by_frequency], vs[by_frequency]
    step = float(jump_steps(along_f, along_v).max(initial=0.0))
    slid = slide_of(along_f, along_v)
    jump = max(step, slid.rise if slid is not None else 0.0)
    low, high = limits.air_wave_band
    air = float(np.mean((vs >= low) & (vs <= high))) if n_points else 0.0
    # Normal dispersion: velocity rising with wavelength.
    trend = _spearman(lengths, vs) if n_points >= 3 else float("nan")
    # Over the points with an uncertainty: one without must not make the median unknown.
    relative = (
        curve.velocity_stds[order] / vs
        if curve.velocity_stds is not None and n_points
        else np.array([])
    )
    known = relative[np.isfinite(relative)]
    uncertainty = float(np.median(known)) if known.size else None
    spans = f"{points}, {lengths.min():.3g}-{lengths.max():.3g} m" if n_points else points
    measures += [
        Measure(
            name="wavelength_ratio",
            value=round(ratio, 2),
            threshold=limits.min_wavelength_ratio,
            bound="min",
            passed=ratio >= limits.min_wavelength_ratio,
            unit="",
            of="curve",
            over=f"{spans}: the longest wavelength over the shortest",
        ),
        Measure(
            name="max_jump",
            value=round(jump, 3),
            threshold=limits.max_jump,
            bound="max",
            passed=jump <= limits.max_jump,
            unit="",
            of="curve",
            over=f"{points}: each step to the next in frequency, and each slide onto a faster mode",
        ),
        Measure(
            name="air_wave_share",
            value=round(air, 3),
            threshold=limits.max_air_share,
            bound="max",
            passed=air <= limits.max_air_share,
            unit="",
            of="curve",
            over=f"{points}: at {low:g}-{high:g} m/s",
        ),
        Measure(
            name="trend",
            value=None if not np.isfinite(trend) else round(trend, 3),
            threshold=0,
            bound="min",
            passed=not (np.isfinite(trend) and trend < 0),
            unit="",
            of="curve",
            over=f"{points}: velocity against wavelength, rank correlation",
        ),
        # Reported: the picker caps each point's at 0.4 of its velocity, so no limit over it could
        # fail, and the model's depth informed shows what a loose curve does to it.
        Measure(
            name="uncertainty",
            value=None if uncertainty is None else round(uncertainty, 3),
            passed=True,
            unit="",
            of="curve",
            over=f"the {known.size} of its points with one: over the velocity",
        ),
    ]
    # Reported, never judged: a window stacking the shots next to it (the line's choice) has its
    # nearest within half its longest wavelength, whatever its own data.
    if nearest_offset is not None and n_points:
        measures.append(
            Measure(
                name="near_offset",
                value=round(nearest_offset, 2),
                passed=True,
                unit="m",
                of="curve",
                over="the window's nearest shot, from its nearest receiver",
            )
        )
    return CurveReport(
        measures=tuple(measures),
        pick=pick,
        fs=fs,
        vs=vs,
        wavelengths=lengths,
        shortest=shortest,
        longest=longest,
        aliased=aliased,
        beyond=beyond,
        ratio=ratio,
        jump=jump,
        air=air,
        trend=trend,
        uncertainty=uncertainty,
    )


# A step between neighbouring points is a jump only steeper than this |d ln v / d ln f|: across a
# gap in the picks (a lasso's, around a streak), the ridge's own dispersion changes the velocity.
JUMP_SLOPE = 2.0


def jump_steps(frequencies: np.ndarray, velocities: np.ndarray) -> np.ndarray:
    """The relative velocity step from each point to the next (`frequencies` sorted), where it is
    steeper than JUMP_SLOPE, 0 elsewhere: a step onto another mode, not the ridge's dispersion
    across a gap in the picks. Empty under 2 points."""
    log_f = np.log(frequencies)
    log_v = np.log(velocities)
    steps = np.abs(np.expm1(np.diff(log_v)))
    slopes = np.abs(np.diff(log_v)) / np.maximum(np.diff(log_f), 1e-9)
    return np.where(slopes > JUMP_SLOPE, steps, 0.0)


class Slide(Model):
    """A stretch of a curve where it slides onto a faster mode (slide_of): its velocity's rise,
    as a share, from `start_hz` to `end_hz`."""

    rise: float
    start_hz: float
    end_hz: float


def slide_of(frequencies: np.ndarray, velocities: np.ndarray) -> Slide | None:
    """The largest rise of velocity over a stretch of the curve (in frequency order) where its
    wavelength grows (the velocity rising faster than the frequency), that the curve does not
    come back from: over three times the stretch's band past it (or to the curve's end), its
    velocity stays above the stretch's start by more than half the rise, as on a faster mode,
    itself dispersive. None without one. A pick sliding over many columns onto another mode
    steps little from each to the next; the ridge's bumps fall back, more slowly than they
    rose."""
    order = np.argsort(frequencies, kind="stable")
    frequencies = np.asarray(frequencies)[order]
    velocities = np.asarray(velocities)[order]
    grows = np.diff(velocities / frequencies) > 0
    largest: Slide | None = None
    i = 0
    while i < grows.size:
        if not grows[i]:
            i += 1
            continue
        end = i
        while end < grows.size and grows[end]:
            end += 1
        rise = float(velocities[end] / velocities[i] - 1)
        reach = frequencies[end] + 3 * (frequencies[end] - frequencies[i])
        after = velocities[end:][frequencies[end:] <= reach]
        if (largest is None or rise > largest.rise) and after.min() > velocities[i] * (
            1 + rise / 2
        ):
            largest = Slide(
                rise=rise, start_hz=float(frequencies[i]), end_hz=float(frequencies[end])
            )
        i = end
    return largest


def _past(wavelengths: np.ndarray, limit: float | None, below: bool) -> np.ndarray:
    """The points strictly past `limit` (under it with `below`, else over it): a point on the
    limit, to rounding, is within it."""
    if limit is None:
        return np.zeros(wavelengths.size, dtype=bool)
    past = wavelengths < limit if below else wavelengths > limit
    return past & ~np.isclose(wavelengths, limit)


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman's rank correlation; NaN when either input is constant."""
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
