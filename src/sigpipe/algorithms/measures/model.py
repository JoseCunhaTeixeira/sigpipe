"""The measures of an inverted model: what a window's inversion says about its models, and those
measures against their limits.

What it says (measure_inversion): the fit of the monitored model (the kept models' median at
each depth, the ensemble) and of the layered median, by band of wavelength; how the chains agree,
how many independent samples they hold and how autocorrelated they are, on the models' Vs at
depths the curve resolves (the one measure of both layerings: a layer's own values mean nothing
when the data choose the layers); how much of the posterior sits on the prior's bounds; down to
which depth the data inform the model; where the kept models put interfaces; and the monitored
model's Vs at given depths.

Against their limits (measure_model): its forward curve against the pick by band of wavelength
(the fit), how its chains agree and what they hold (the chains), how deep the data inform it and
how distinct its layers are (the model). Each measure says what it describes and what it
covers."""

import itertools
import statistics
from collections.abc import Sequence
from functools import partial
from typing import Literal

import numpy as np
from scipy.stats import norm, rankdata

from sigpipe.algorithms.dispersion.picking.peaks import FLAT_MARGIN_FRACTION
from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.inversion.dispersion.seismic.posterior import (
    SPREAD_PERCENTILES,
    by_depth,
    predicted_curve,
    sampled_values,
)
from sigpipe.algorithms.measures.curve import flat
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.grounds.velocity_model import VelocityModel, cell_count, layers_at, steps_at
from sigpipe.objects.inversion.chains import LAYER_COUNT, depth_of, depth_series
from sigpipe.objects.inversion.inversion import (
    AnyPrior,
    FixedLayers,
    FreeLayers,
    InversionResult,
    KeptModels,
    ModelName,
    ShearVelocitySpread,
)
from sigpipe.objects.measures.limits import ModelLimits
from sigpipe.objects.measures.report import (
    INTERFACE_DEPTH_STEP_M,
    BandFit,
    BoundFraction,
    InversionMeasures,
    Measure,
    ModeCheck,
    ModelFit,
    ModelReport,
    number_text,
)

# The monitored model first (the default view: at each depth, the kept models' median Vs), then
# the layered median (the kept model nearest it).
MODELS: tuple[ModelName, ...] = ("ensemble", "median")
# Depths the chains' agreement is measured at, between a third of the shortest and of the longest
# picked wavelength.
WATCHED = 5
# A stretch where the kept models' uncertainty is too high is only an interface they place at
# depths a little apart when at least this fraction of their Vs in it is each one's own Vs just
# above it or just below it: about all of them then, a fifth to a third when a layer lies in it
# whose Vs they leave open.
EXPLAINED_FRACTION = 0.8
# The fit's bands of wavelength, by name, as many as `band_count`: short to long.
BAND_NAMES = {3: ("short", "middle", "long")}
# A model's curve is computed at the picked frequencies: a frequency of its within this fraction of
# a picked one is that one, float noise (a file's round trip, about 1e-16 of it) never another
# pick, which lies a part of an image's step away at least.
FREQUENCY_MARGIN_FRACTION = 1e-9


def informed_depth_or_bottom(measures: InversionMeasures) -> float:
    """How deep the data inform the model (m), its bottom when all of it."""
    return measures.max_depth_m if measures.informed_depth_m is None else measures.informed_depth_m


def interface_fractions(
    kept_models: KeptModels, bottom_depth_m: float, depth_step_m: float = INTERFACE_DEPTH_STEP_M
) -> tuple[float, ...]:
    """Per `depth_step_m` from the surface down to `bottom_depth_m`: the fraction of the kept models
    with an interface there (once a model), where the data put the layering."""
    bin_count = cell_count(bottom_depth_m, depth_step_m)
    depths_m = kept_models.interface_depths_m
    rows, columns = np.nonzero(~np.isnan(depths_m))
    which = steps_at(depths_m[rows, columns], depth_step_m)
    inside = (which >= 0) & (which < bin_count)
    hit = np.zeros((depths_m.shape[0], bin_count), dtype=bool)
    hit[rows[inside], which[inside]] = True
    return tuple(round(float(fraction), 3) for fraction in hit.mean(axis=0))


def convergence_depths(
    picked: DispersionCurve, bottom_depth_m: float, count: int = WATCHED
) -> tuple[float, ...]:
    """`count` depths (m) evenly spaced in their logarithm, from a third of the shortest to a
    third of the longest picked wavelength (the bottom of the models at most): where the curve
    resolves the models for sure, and so where the chains must agree. Deeper, down to half the
    longest wavelength, the curve still says something, but the deepest interfaces allowed sit
    there, and the Vs of a depth an interface may be above or below takes two values."""
    wavelengths_m = picked.wavelengths_m
    top_depth_m = max(0.1, float(np.min(wavelengths_m)) / 3)
    base_depth_m = max(top_depth_m * 1.5, min(float(np.max(wavelengths_m)) / 3, bottom_depth_m))
    return tuple(
        sorted(
            {round(float(depth_m), 1) for depth_m in np.geomspace(top_depth_m, base_depth_m, count)}
        )
    )


def fit_by_band(
    model: ModelName | Literal["petro"],
    picked: DispersionCurve,
    modeled: DispersionCurve | None,
    band_count: int,
) -> ModelFit:
    """`modeled`, the model's mode 0 at the picked frequencies where it exists (None: nowhere),
    against `picked`, over bands holding equal numbers of points, from the short wavelengths up.
    A point without an uncertainty (none, NaN or 0) is left out of the normalized RMS: nothing
    weighs it."""
    frequencies_hz, velocities_m_per_s = picked.frequencies_hz, picked.velocities_m_per_s
    errors_m_per_s = _uncertainties(picked)
    predicted = _at_frequencies(modeled, frequencies_hz)
    wavelengths_m = picked.wavelengths_m
    order = np.argsort(wavelengths_m)
    bands = tuple(
        _band(velocities_m_per_s[band], predicted[band], errors_m_per_s[band], wavelengths_m[band])
        for band in np.array_split(order, min(band_count, velocities_m_per_s.size))
    )
    known = ~np.isnan(predicted)
    weighed = known & _weighable(errors_m_per_s)
    return ModelFit(
        model=model,
        normalized_rms=_rms(
            velocities_m_per_s[weighed], predicted[weighed], errors_m_per_s[weighed]
        )
        if weighed.any()
        else None,
        missing_point_count=int((~known).sum()),
        bands=bands,
        lowest_missing_frequency_hz=(
            round(float(frequencies_hz[~known].min()), 2) if (~known).any() else None
        ),
    )


def split_rhat(chains: np.ndarray) -> float | None:
    """Gelman and Rubin's R-hat on `chains` (chains x samples), each chain split in halves: near
    1 when the chains sample the same distribution. None with fewer than 2 samples a half; with
    halves that never moved (each flat), 1 at one value, None at several."""
    half = chains.shape[1] // 2
    if half < 2:
        return None
    parts = np.concatenate([chains[:, :half], chains[:, half : 2 * half]])
    if all(flat(part) for part in parts):
        return 1.0 if flat(parts.mean(axis=1)) else None
    within = float(parts.var(axis=1, ddof=1).mean())
    between = half * float(parts.mean(axis=1).var(ddof=1))
    pooled = (half - 1) / half * within + between / half
    return round(float(np.sqrt(pooled / within)), 3)


def effective_sample_size(chains: np.ndarray) -> float | None:
    """The bulk effective sample size of `chains` (chains x samples): the draws rank-normalized
    and each chain split in halves, then Geyer's initial positive sequence of the chains'
    combined autocorrelations (Vehtari et al. 2021, as Stan and ArviZ compute it). About the
    number of samples when they are independent, far fewer when each repeats the one before.
    None with fewer than 4 samples a half."""
    half = chains.shape[1] // 2
    if half < 4:
        return None
    parts = np.concatenate([chains[:, :half], chains[:, half : 2 * half]])
    chain_count, sample_count = parts.shape
    ranks = rankdata(parts, method="average").reshape(chain_count, sample_count)
    z = norm.ppf((ranks - 0.375) / (chain_count * sample_count + 0.25))
    centred = z - z.mean(axis=1, keepdims=True)
    # Each half's autocovariance by FFT, biased (divided by the sample count), lags 0 to the
    # sample count - 1.
    size = 1 << (2 * sample_count - 1).bit_length()
    spectrum = np.fft.rfft(centred, size, axis=1)
    autocovariances = (
        np.fft.irfft(spectrum * np.conj(spectrum), size, axis=1)[:, :sample_count] / sample_count
    )
    within = float(np.mean(autocovariances[:, 0] * sample_count / (sample_count - 1)))
    variance = (
        within * (sample_count - 1) / sample_count + float(np.var(z.mean(axis=1), ddof=1))
        if chain_count > 1
        else within
    )
    if variance <= 0:
        return None
    autocorrelations = 1 - (within - autocovariances.mean(axis=0)) / variance
    autocorrelations[0] = 1.0
    # Sums of consecutive pairs while positive, never increasing.
    total, previous = 0.0, np.inf
    for lag in range(0, sample_count - 1, 2):
        pair = float(autocorrelations[lag] + autocorrelations[lag + 1])
        if pair <= 0:
            break
        pair = min(pair, previous)
        total += pair
        previous = pair
    autocorrelation_time = max(-1 + 2 * total, 1 / np.log10(chain_count * sample_count))
    return round(float(chain_count * sample_count / autocorrelation_time), 1)


def lag1_autocorrelation(chains: np.ndarray) -> float | None:
    """The chains' mean correlation between each saved sample and the next; None with fewer
    than 3 samples a chain or a chain that never moved (flat)."""
    if chains.shape[1] < 3 or any(flat(chain) for chain in chains):
        return None
    centred = chains - chains.mean(axis=1, keepdims=True)
    variance = (centred**2).sum(axis=1)
    lagged = (centred[:, 1:] * centred[:, :-1]).sum(axis=1)
    return round(float(np.mean(lagged / variance)), 3)


def bound_fractions(
    samples: dict[str, np.ndarray], prior: FixedLayers, edge: float
) -> tuple[BoundFraction, ...]:
    """For each value sampled and each bound of its prior, the fraction of the samples within
    `edge` of the prior's range from that bound; the most piled first."""
    fixed = prior.fixed_values()  # not sampled: no prior to pile against
    priors = {name: bound for name, bound in prior.bounds().items() if name not in fixed}
    fractions: list[BoundFraction] = []
    for name, (low, high) in priors.items():
        values = np.asarray(samples[name])
        width = edge * (high - low)
        fractions += [
            BoundFraction(
                parameter=name,
                bound="min",
                value=low,
                fraction=round(float((values <= low + width).mean()), 3),
            ),
            BoundFraction(
                parameter=name,
                bound="max",
                value=high,
                fraction=round(float((values >= high - width).mean()), 3),
            ),
        ]
    return tuple(sorted(fractions, key=lambda fraction: -fraction.fraction))


def free_bound_fractions(
    kept_models: KeptModels, prior: FreeLayers, edge: float
) -> tuple[BoundFraction, ...]:
    """When the data chose the layers: the fractions of the models whose top layer's or
    half-space's Vs lies within `edge` of the Vs prior's range (in its logarithm, as it is
    sampled) from a bound, whose deepest interface lies as close to the deepest allowed, and
    which hold as many layers as allowed; the most piled first (`prior` resolved)."""
    assert (
        prior.min_shear_velocity_m_per_s is not None
        and prior.max_shear_velocity_m_per_s is not None
    )
    assert prior.min_depth_m is not None and prior.max_depth_m is not None
    low, high = np.log(prior.min_shear_velocity_m_per_s), np.log(prior.max_shear_velocity_m_per_s)
    width = edge * (high - low)
    layer_counts = kept_models.layer_counts
    top = np.log(kept_models.shear_velocities_m_per_s[:, 0])
    half_space = np.log(
        kept_models.shear_velocities_m_per_s[np.arange(layer_counts.size), layer_counts - 1]
    )
    fractions = [
        BoundFraction(
            parameter=name,
            bound=bound,
            value=round(float(np.exp(limit)), 1),
            fraction=round(
                float(
                    np.mean(values <= limit + width if bound == "min" else values >= limit - width)
                ),
                3,
            ),
        )
        for name, values in (
            ("shear_velocity_m_per_s_of_top_layer", top),
            ("shear_velocity_m_per_s_of_half_space", half_space),
        )
        for bound, limit in _ends(low, high)
    ]
    depths_m = kept_models.interface_depths_m
    deepest = np.nanmax(np.where(np.isnan(depths_m), -np.inf, depths_m), axis=1, initial=-np.inf)
    reach = np.log(prior.max_depth_m) - edge * np.log(prior.max_depth_m / prior.min_depth_m)
    fractions.append(
        BoundFraction(
            parameter="depth_m_of_deepest_interface",
            bound="max",
            value=prior.max_depth_m,
            fraction=round(float(np.mean(deepest >= np.exp(reach))), 3),
        )
    )
    fractions.append(
        BoundFraction(
            parameter=LAYER_COUNT,
            bound="max",
            value=float(prior.max_layer_count),
            fraction=round(float(np.mean(layer_counts >= prior.max_layer_count)), 3),
        )
    )
    return tuple(sorted(fractions, key=lambda fraction: -fraction.fraction))


def _ends(low: float, high: float) -> tuple[tuple[Literal["min", "max"], float], ...]:
    """A range's two bounds, each named."""
    return (("min", low), ("max", high))


def informed_depth(
    spread: ShearVelocitySpread,
    kept_models: KeptModels,
    max_uncertainty: float,
    explained: float = EXPLAINED_FRACTION,
) -> float | None:
    """How deep `kept_models` (their Vs spread `spread`) inform Vs, from them alone
    (no prior, no wavelength): from the surface down, past a top they leave open, to the first
    stretch where their relative uncertainty U(z) = (P90 - P10) / (2 P50) gets above
    `max_uncertainty` that an interface does not explain: it reaches their bottom, or less than
    `explained` of their Vs in it is each one's own Vs just above it or just below it (a layer lies
    in it, whose Vs they disagree on). Where that much is, they only place an interface at depths a
    little apart, the layers either side pinned, and the depth informed goes on past it. 0 when U
    is never that low, None when no stretch ends it."""
    narrow = spread.uncertainties() <= max_uncertainty
    first = int(np.argmax(narrow))
    if not narrow[first]:
        return 0.0
    cell_m = float(spread.depths_m[1] - spread.depths_m[0]) if spread.depths_m.size > 1 else 0.0
    wide = ~narrow
    wide[:first] = False
    # Each stretch too wide: its first cell, then the one past its last.
    edges = np.flatnonzero(np.diff(np.concatenate(([0], wide.astype(int), [0]))))
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        top_m = float(spread.depths_m[start]) - cell_m / 2
        if end == wide.size:
            return round(top_m, 2)
        # Every model's Vs in the stretch, against its own just above it and just below it.
        own_counts = by_depth(
            kept_models,
            spread.depths_m[start:end],
            partial(_own_counts, ends_m_per_s=kept_models.at(spread.depths_m[[start - 1, end]])),
        )
        if own_counts.sum() / (kept_models.rms_m_per_s.size * own_counts.size) < explained:
            return round(top_m, 2)
    return None


def _own_counts(shear_velocities_m_per_s: np.ndarray, ends_m_per_s: np.ndarray) -> np.ndarray:
    """At each depth, the models whose Vs there (models x depths) is their own at the first or the
    second of `ends_m_per_s` (models x 2), the same within FLAT_MARGIN_FRACTION."""
    above, below = (
        np.isclose(shear_velocities_m_per_s, end_m_per_s, rtol=FLAT_MARGIN_FRACTION, atol=0.0)
        for end_m_per_s in (ends_m_per_s[:, :1], ends_m_per_s[:, 1:])
    )
    return np.count_nonzero(above | below, axis=0)


def shear_velocities_at(
    thicknesses_m: Sequence[float],
    shear_velocities_m_per_s: Sequence[float],
    depths_m: Sequence[float],
) -> tuple[float, ...]:
    """A layered model's Vs at `depths_m` (a depth on an interface belongs to the layer below)."""
    index = np.minimum(
        layers_at(np.cumsum(thicknesses_m), np.asarray(depths_m)), len(shear_velocities_m_per_s) - 1
    )
    return tuple(round(float(shear_velocities_m_per_s[i]), 1) for i in index)


def report_depths(longest_wavelengths_m: Sequence[float], count: int = 5) -> tuple[float, ...]:
    """Round depths, at most `count`, down to half the median of `longest_wavelengths_m` (the
    depth a profile's curves resolve): where a profile's models are compared and reported."""
    if not longest_wavelengths_m:
        return ()
    reach_m = float(np.median(longest_wavelengths_m)) / 2
    for step_m in (0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 25.0, 50.0):
        if steps_at(reach_m, step_m) <= count:
            break
    else:
        step_m = reach_m / count
    return tuple(
        round(step_m * multiple, 2) for multiple in range(1, int(steps_at(reach_m, step_m)) + 1)
    )


def mode_checks(
    model: VelocityModel, curves: Sequence[DispersionCurve], mode_count: int = 3
) -> tuple[ModeCheck, ...]:
    """Each of `curves` against `model`'s modes of its wave and velocity type, its first
    `mode_count` (and the one past its own): its normalized RMS to each, where the mode exists at
    half its frequencies at least, and the one it fits best."""
    checks: list[ModeCheck] = []
    for curve in curves:
        velocities_m_per_s = curve.velocities_m_per_s
        velocity_stds_m_per_s = _uncertainties(curve)
        normalized_rms_by_mode: dict[int, float | None] = {}
        modes = mode_velocities(
            model,
            curve.frequencies_hz,
            wave_type=curve.wave_type,
            velocity_type=curve.velocity_type,
            mode_count=max(mode_count, curve.mode + 2),
        )
        for mode, predicted in enumerate(modes):
            known = np.isfinite(predicted) & _weighable(velocity_stds_m_per_s)
            normalized_rms_by_mode[mode] = (
                _rms(velocities_m_per_s[known], predicted[known], velocity_stds_m_per_s[known])
                if known.sum() * 2 >= curve.frequencies_hz.size and known.any()
                else None
            )
        found = {mode: value for mode, value in normalized_rms_by_mode.items() if value is not None}
        checks.append(
            ModeCheck(
                mode=curve.mode,
                normalized_rms_by_mode=normalized_rms_by_mode,
                best_mode=min(found, key=lambda mode: found[mode]) if found else None,
            )
        )
    return tuple(checks)


def _band(
    picked: np.ndarray, predicted: np.ndarray, errors: np.ndarray, wavelengths_m: np.ndarray
) -> BandFit:
    known = ~np.isnan(predicted)
    weighed = known & _weighable(errors)
    return BandFit(
        wavelength_band_m=(
            round(float(wavelengths_m.min()), 2),
            round(float(wavelengths_m.max()), 2),
        ),
        point_count=int(picked.size),
        normalized_rms=_rms(picked[weighed], predicted[weighed], errors[weighed])
        if weighed.any()
        else None,
        residual=(
            round(float(np.median((predicted[known] - picked[known]) / predicted[known])), 3)
            if known.any()
            else None
        ),
    )


def _uncertainties(curve: DispersionCurve) -> np.ndarray:
    """`curve`'s picks' uncertainties (m/s), NaN where it has none (a group curve, one made by
    code): no pick then weighs, nothing is made up."""
    if curve.velocity_stds_m_per_s is None:
        return np.full(curve.frequencies_hz.size, np.nan)
    return curve.velocity_stds_m_per_s


def _at_frequencies(modeled: DispersionCurve | None, frequencies_hz: np.ndarray) -> np.ndarray:
    """`modeled`'s velocities at `frequencies_hz`, NaN where it has none (None: nowhere): a
    frequency of its within FREQUENCY_MARGIN_FRACTION of one asked is that one."""
    if modeled is None:
        return np.full(frequencies_hz.size, np.nan)
    close = np.abs(frequencies_hz[:, None] - modeled.frequencies_hz[None, :]) <= (
        FREQUENCY_MARGIN_FRACTION * frequencies_hz[:, None]
    )
    found = close.any(axis=1)
    return np.where(found, modeled.velocities_m_per_s[close.argmax(axis=1)], np.nan)


def _weighable(errors: np.ndarray) -> np.ndarray:
    return np.isfinite(errors) & (errors > 0)


def _rms(picked: np.ndarray, predicted: np.ndarray, errors: np.ndarray) -> float:
    return round(float(np.sqrt(np.mean(((picked - predicted) / errors) ** 2))), 3)


def measure_model(
    measures: InversionMeasures, limits: ModelLimits, depth_m: float, free: bool
) -> ModelReport:
    """A window's inversion (`measures`; `depth_m`, the deepest its half-space's top may be,
    model_depth_m; `free`, the data chose its layers) measured against `limits`, each measure
    saying what it covers: the monitored model's fit by band and the layered median's (the
    fit), the chains' agreement, samples, acceptance and bounds (the chains), the depth informed
    and the layers' contrast (the model; both reported with no limit where the data chose the
    layers). One definition for whoever reads them."""
    monitored, layered = measures.fits[0], measures.fits[1]
    result = band_measures(
        monitored,
        limits.max_normalized_rms,
        f"the {monitored.model.replace('_', ' ')} model's curve",
    )
    result.append(
        Measure(
            name="normalized_rms_layered",
            kind="number",
            value=layered.normalized_rms,
            threshold=limits.max_normalized_rms,
            bound="max",
            passed=fits_within(layered, limits.max_normalized_rms),
            unit="",
            of="fit",
            over=f"the layered median's curve against every picked point, "
            f"{layered.missing_point_count} without its mode",
        )
    )
    judged = judged_series(measures)
    rhats = [
        value for name, value in measures.rhats.items() if value is not None and name in judged
    ]
    worst_rhat = max(rhats) if rhats else None
    esses = [
        value
        for name, value in measures.effective_sample_sizes.items()
        if value is not None and name in judged
    ]
    min_ess = min(esses) if esses else None
    correlations = [
        value
        for name, value in measures.autocorrelations.items()
        if value is not None and name in judged
    ]
    most_at_bound = measures.bound_fractions[0] if measures.bound_fractions else None
    median_acceptance_fraction = (
        round(statistics.median(measures.acceptance_fractions), 4)
        if measures.acceptance_fractions
        else None
    )
    # The chains agree on one posterior: what it says of the data can be judged. Converged,
    # they also hold enough independent samples for its uncertainties.
    chains_agree = (
        worst_rhat is not None
        and worst_rhat <= limits.max_rhat
        and measures.chain_sample_count >= limits.min_chain_sample_count
    )
    converged = chains_agree and (min_ess is None or min_ess >= limits.min_ess)
    informed_m = measures.informed_depth_m
    informed = informed_m is None or informed_m >= limits.min_informed_fraction * depth_m
    contrast = least_contrast(measures.layered_shear_velocities_m_per_s)
    chain_count = len(measures.acceptance_fractions)
    watched = f"the models' Vs at the {len(judged)} depths watched, over the {chain_count} chains"
    result += [
        Measure(
            name="rhat",
            kind="number",
            value=worst_rhat,
            threshold=limits.max_rhat,
            bound="max",
            passed=worst_rhat is not None and worst_rhat <= limits.max_rhat,
            unit="",
            of="chains",
            over=f"{watched}: the worst",
        ),
        Measure(
            name="ess",
            kind="number",
            value=min_ess,
            threshold=limits.min_ess,
            bound="min",
            passed=min_ess is None or min_ess >= limits.min_ess,
            unit="",
            of="chains",
            over=f"{watched}: the fewest",
        ),
        Measure(
            name="autocorrelation",
            kind="number",
            value=max(correlations) if correlations else None,
            passed=True,
            unit="",
            of="chains",
            over=f"{watched}: lag 1, the most",
        ),
        *_acceptance(
            median_acceptance_fraction,
            limits.acceptance_fraction_band if free else None,
            chain_count,
        ),
        Measure(
            name="sample_count_per_chain",
            kind="number",
            value=measures.chain_sample_count,
            threshold=limits.min_chain_sample_count,
            bound="min",
            passed=measures.chain_sample_count >= limits.min_chain_sample_count,
            unit="",
            of="chains",
            over=f"each of the {chain_count} chains, after its burn-in",
        ),
        Measure(
            name="at_bound",
            kind="fraction",
            value=most_at_bound.fraction if most_at_bound else None,
            threshold=limits.max_bound_fraction,
            bound="max",
            passed=most_at_bound is None or most_at_bound.fraction <= limits.max_bound_fraction,
            unit="",
            of="chains",
            over=f"each parameter's samples within {limits.bound_edge:.0%} of a prior's bound"
            + (
                f": the most, {most_at_bound.parameter} at its {most_at_bound.bound}"
                if most_at_bound
                else ""
            ),
        ),
    ]
    # When the data choose the layers, the deepest allowed is the curve's reach whatever the data
    # inform: reported with no limit, the model's depth is not shrunk.
    result.append(
        Measure(
            name="informed_depth_m",
            kind="whole_model",
            value=informed_m,
            threshold=None if free else round(limits.min_informed_fraction * depth_m, 2),
            bound=None if free else "min",
            passed=informed or free,
            unit="m",
            of="model",
            over=f"from the surface down, where the models' Vs spread U stays under "
            f"{limits.max_informed_uncertainty:.0%}; of the {number_text(depth_m)} m the half-space's "
            "top "
            "may reach",
        )
    )
    # Nor two alike layers of the layered median one too many: the chains chose how many.
    result.append(
        Measure(
            name="contrast",
            kind="fraction",
            value=None if contrast is None else round(contrast[0], 3),
            threshold=None if free else round(limits.min_contrast, 3),
            bound=None if free else "min",
            passed=free or contrast is None or contrast[0] >= limits.min_contrast,
            unit="",
            of="model",
            over=f"the layered median's {len(measures.layered_shear_velocities_m_per_s)} layers: "
            "adjacent "
            "Vs over their mean, the least",
        )
    )
    return ModelReport(
        measures=tuple(result),
        inversion=measures,
        worst_rhat=worst_rhat,
        min_ess=min_ess,
        median_acceptance_fraction=median_acceptance_fraction,
        chains_agree=chains_agree,
        converged=converged,
        model_depth_m=depth_m,
        informed=informed,
        least_contrast=None if contrast is None else contrast[0],
        least_contrast_layer=None if contrast is None else contrast[1],
        most_at_bound=most_at_bound,
    )


def model_depth(prior: AnyPrior) -> float:
    """The deepest the half-space's top may be: every layer given at its thickest (a thickness
    fixed, its own); the deepest interface allowed when the data choose the layers."""
    if isinstance(prior, FreeLayers):
        return round(prior.max_depth_m or 0.0, 2)
    return round(sum(layer.thickness_bounds_m[1] for layer in prior.layers[:-1]), 2)


def judged_series(measures: InversionMeasures) -> set[str]:
    """The series the chains are judged on: the models' Vs at the depths watched; every one for
    windows measured by older versions."""
    return set(measures.watched_series) or set(measures.rhats)


def least_contrast(shear_velocities_m_per_s: tuple[float, ...]) -> tuple[float, int] | None:
    """The smallest difference of Vs between adjacent layers, relative to their mean, and the
    upper layer's index; None with fewer than two layers."""
    pairs = [
        (abs(below - above) / ((above + below) / 2), index)
        for index, (above, below) in enumerate(itertools.pairwise(shear_velocities_m_per_s))
        if above + below > 0
    ]
    return min(pairs) if pairs else None


def fits_within(fit: ModelFit, max_normalized_rms: float) -> bool:
    """Whether a model fits every point within `max_normalized_rms`: it has a mode at each, and no
    band's normalized RMS is beyond it."""
    return (
        fit.missing_point_count == 0
        and fit.normalized_rms is not None
        and all(
            band.normalized_rms is not None and band.normalized_rms <= max_normalized_rms
            for band in fit.bands
        )
    )


def band_measures(fit: ModelFit, max_normalized_rms: float, curve: str) -> list[Measure]:
    """`fit`'s bands measured against `max_normalized_rms`, each saying what it covers (`curve`:
    the curve fit to the picks, "the median model's curve"): each band's normalized RMS (a band
    with no point to weigh, no mode or no uncertainty, is not measured: a picked point without a
    mode is the fit's missing points' to judge), then each band's residual, (modeled - picked) /
    modeled, reported, never judged (the normalized RMS divides by the picks' uncertainties)."""
    names = BAND_NAMES.get(len(fit.bands), tuple(f"band{i + 1}" for i in range(len(fit.bands))))
    overs = [
        f"the {band.point_count} picked points at {number_text(band.wavelength_band_m[0])}-"
        f"{number_text(band.wavelength_band_m[1])} m of wavelength, against {curve}"
        for band in fit.bands
    ]
    return [
        Measure(
            name=f"normalized_rms_{name}",
            kind="number",
            value=band.normalized_rms,
            threshold=max_normalized_rms,
            bound="max",
            passed=band.normalized_rms is None or band.normalized_rms <= max_normalized_rms,
            unit="",
            of="fit",
            over=over,
        )
        for name, band, over in zip(names, fit.bands, overs, strict=True)
    ] + [
        Measure(
            name=f"residual_{name}",
            kind="fraction",
            value=band.residual,
            passed=True,
            unit="",
            of="fit",
            over=f"{over}: (modeled - picked) / modeled, median",
        )
        for name, band, over in zip(names, fit.bands, overs, strict=True)
    ]


def _acceptance(
    value: float | None, band: tuple[float, float] | None, chain_count: int
) -> tuple[Measure, ...]:
    """The chains' median acceptance (a fraction): with a band, a floor and a ceiling (one row of
    two, a warning outside it), else reported."""
    over = f"the {chain_count} chains' moves accepted, median"
    if band is None:
        return (
            Measure(
                name="acceptance",
                kind="fraction",
                value=value,
                passed=True,
                unit="",
                of="chains",
                over=over,
            ),
        )
    low, high = band
    return (
        Measure(
            name="acceptance",
            kind="fraction",
            value=value,
            threshold=low,
            bound="min",
            passed=value is None or value >= low,
            unit="",
            of="chains",
            over=over,
        ),
        Measure(
            name="acceptance",
            kind="fraction",
            value=value,
            threshold=high,
            bound="max",
            passed=value is None or value <= high,
            unit="",
            of="chains",
            over=over,
        ),
    )


def measure_inversion(
    result: InversionResult,
    curves: Sequence[DispersionCurve],
    limits: ModelLimits,
    depths_m: Sequence[float] = (),
) -> InversionMeasures:
    """The measures of `result`, an inversion, against `curves`, the curves it inverted (mode 0
    among them): the fits over `limits.band_count` bands of mode 0's wavelengths, the fraction of
    each parameter's samples within `limits.bound_edge` of its prior's range from each bound, the
    depth informed (informed_depth_m), down to where the kept models' relative uncertainty of Vs,
    U(z) = (P90 - P10) / (2 P50), gets above `limits.max_informed_uncertainty`, where they put
    interfaces, and the monitored model's Vs at `depths_m`. Raises ValueError when no curve is of mode 0."""
    picked = tuple(sorted(curves, key=lambda curve: curve.mode))
    mode_0 = next((curve for curve in picked if curve.mode == 0), None)
    if mode_0 is None:
        raise ValueError("No curve of mode 0 among the inverted curves. Invert mode 0 too.")
    fits = tuple(
        fit_by_band(model, mode_0, predicted_curve(result, mode_0, model), limits.band_count)
        for model in MODELS
    )
    ran, kept_models = result.prior, result.kept_models
    spread = result.shear_velocity_spread
    watched = watched_series(mode_0, ran.bottom_depth_m)
    at_depths_m = kept_models.at(np.asarray([depth_of(name) for name in watched]))
    series = {name: at_depths_m[:, j] for j, name in enumerate(watched)}
    # The convergence of what was sampled: a value fixed has none to measure.
    fixed = ran.fixed_values()
    samples = sampled_values(kept_models, ran)
    series |= {name: values for name, values in samples.items() if name not in fixed}
    chains = {name: kept_models.per_chain(np.asarray(values)) for name, values in series.items()}
    chain_sample_count = kept_models.rms_m_per_s.size // kept_models.chain_count
    monitored, median = result.models[MODELS[0]], result.models["median"]
    return InversionMeasures(
        fits=fits,
        rhats={name: split_rhat(values) for name, values in chains.items()},
        watched_series=watched,
        effective_sample_sizes={
            name: effective_sample_size(values) for name, values in chains.items()
        },
        autocorrelations={name: lag1_autocorrelation(values) for name, values in chains.items()},
        acceptance_fractions=result.acceptance_fractions,
        percentiles={name: _percentiles(values) for name, values in series.items()},
        chain_sample_count=chain_sample_count,
        bound_fractions=(
            bound_fractions(samples, ran, limits.bound_edge)
            if isinstance(ran, FixedLayers)
            else free_bound_fractions(kept_models, ran, limits.bound_edge)
        ),
        informed_depth_m=informed_depth(spread, kept_models, limits.max_informed_uncertainty),
        max_depth_m=ran.bottom_depth_m,
        depths_m=tuple(float(depth_m) for depth_m in depths_m),
        shear_velocities_m_per_s=shear_velocities_at(
            monitored.thicknesses_m.tolist(), monitored.shear_velocities_m_per_s.tolist(), depths_m
        ),
        layered_shear_velocities_m_per_s=tuple(
            round(float(value), 1) for value in median.shear_velocities_m_per_s
        ),
        layered_interface_depths_m=tuple(
            round(float(depth_m), 2) for depth_m in np.cumsum(median.thicknesses_m[:-1])
        ),
        interface_fractions=interface_fractions(kept_models, ran.bottom_depth_m),
        mode_checks=mode_checks(median, picked),
    )


def watched_series(mode_0: DispersionCurve, bottom_depth_m: float) -> tuple[str, ...]:
    """The series of Vs at depths the chains' agreement is judged on (depth_series'): at
    convergence_depths of the picked mode 0 `mode_0`, over models `bottom_depth_m` m deep."""
    return tuple(depth_series(depth_m) for depth_m in convergence_depths(mode_0, bottom_depth_m))


def _percentiles(values: np.ndarray) -> tuple[float, float, float]:
    """`values`' SPREAD_PERCENTILES (the kept models' spread: low, median, high), to 3
    decimals."""
    low, median, high = (round(float(one), 3) for one in np.percentile(values, SPREAD_PERCENTILES))
    return low, median, high
