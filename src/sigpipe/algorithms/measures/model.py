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
import warnings
from collections.abc import Sequence
from typing import Literal

import numpy as np
from scipy.stats import norm, rankdata

from sigpipe.algorithms.forward.dispersion import mode_velocities
from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.objects.inversion import (
    AnyPrior,
    DispersionSpread,
    FixedLayers,
    FreeLayers,
    InversionResult,
    KeptModels,
    ModelName,
    ShearVelocitySpread,
)
from sigpipe.objects.limits import ModelLimits
from sigpipe.objects.report import (
    BandFit,
    BoundShare,
    InversionMeasures,
    Measure,
    ModeCheck,
    ModelFit,
    ModelReport,
    figure,
)
from sigpipe.objects.velocity_model import VelocityModel, layers_at

# The monitored model first (the default view: at each depth, the kept models' median Vs), then
# the layered median (the kept model nearest it).
MODELS: tuple[ModelName, ...] = ("ensemble", "median")
# The depth bins the kept models' interfaces are counted in (m).
INTERFACE_DEPTH_STEP = 0.5
# Depths the chains' agreement is measured at, between a third of the shortest and of the longest
# picked wavelength.
WATCHED = 5
# A stretch where the kept models' uncertainty is too high is only an interface they place at
# depths a little apart when at least this share of their Vs in it is each one's own Vs just above
# it or just below it: about all of them then, a fifth to a third when a layer lies in it whose Vs
# they leave open.
EXPLAINED_SHARE = 0.8
# The kept models' spread, at each depth (ShearVelocitySpread) and along the picked curves: their
# 10th, 50th and 90th percentiles.
SPREAD_PERCENTILES = (10.0, 50.0, 90.0)
SHEAR_VELOCITY_SPREAD_DEPTH_STEP = 0.05  # m between the depths of a ShearVelocitySpread
# The fit's bands of wavelength, by name, as many as `band_count`: short to long.
BAND_NAMES = {3: ("short", "middle", "long")}


def informed_depth(measures: InversionMeasures) -> float:
    """How deep the data inform the model (m), its bottom when all of it."""
    return measures.max_depth if measures.useful_depth is None else measures.useful_depth


def sampled_values(kept_models: KeptModels, prior: AnyPrior) -> dict[str, np.ndarray]:
    """The kept models' values by the names the chains' series give them (one value per model,
    chain after chain): each layer's Vs and thickness when the layers are given (vs1, ...,
    thick1, ..., from the top, a value fixed included), the number of layers when the data chose
    them (layers); the noise factor (noise)."""
    values: dict[str, np.ndarray]
    if isinstance(prior, FixedLayers):
        layer_count = len(prior.layers)
        thicknesses = np.diff(kept_models.interface_depths, axis=1, prepend=0.0)
        values = {
            f"vs{place}": kept_models.shear_velocities[:, place - 1]
            for place in range(1, layer_count + 1)
        }
        values |= {f"thick{place}": thicknesses[:, place - 1] for place in range(1, layer_count)}
    else:
        values = {"layers": kept_models.layer_counts.astype(float)}
    return values | {"noise": kept_models.noise_factors}


def interface_shares(
    kept_models: KeptModels, bottom: float, depth_step: float = INTERFACE_DEPTH_STEP
) -> tuple[float, ...]:
    """Per `depth_step` from the surface down to `bottom`: the share of the kept models with an
    interface there (once a model), where the data put the layering."""
    bin_count = int(np.ceil(bottom / depth_step))
    depths = kept_models.interface_depths
    rows, columns = np.nonzero(~np.isnan(depths))
    which = np.floor(depths[rows, columns] / depth_step).astype(int)
    inside = (which >= 0) & (which < bin_count)
    hit = np.zeros((depths.shape[0], bin_count), dtype=bool)
    hit[rows[inside], which[inside]] = True
    return tuple(round(float(share), 3) for share in hit.mean(axis=0))


def convergence_depths(
    picked: DispersionCurve, bottom: float, count: int = WATCHED
) -> tuple[float, ...]:
    """`count` depths (m) evenly spaced in their logarithm, from a third of the shortest to a
    third of the longest picked wavelength (the bottom of the models at most): where the curve
    resolves the models for sure, and so where the chains must agree. Deeper, down to half the
    longest wavelength, the curve still says something, but the deepest interfaces allowed sit
    there, and the Vs of a depth an interface may be above or below takes two values."""
    wavelengths = picked.velocities / picked.frequencies
    top = max(0.1, float(np.min(wavelengths)) / 3)
    base = max(top * 1.5, min(float(np.max(wavelengths)) / 3, bottom))
    return tuple(sorted({round(float(depth), 1) for depth in np.geomspace(top, base, count)}))


def fit_by_band(
    model: str, picked: DispersionCurve, modelled: DispersionCurve | None, band_count: int
) -> ModelFit:
    """`modelled`, the model's mode 0 at the picked frequencies where it exists (None: nowhere),
    against `picked`, over bands holding equal numbers of points, from the short wavelengths up.
    A point without an uncertainty (NaN, or 0) is left out of the misfits: nothing weighs it."""
    frequencies, velocities = picked.frequencies, picked.velocities
    errors = picked.velocity_stds if picked.velocity_stds is not None else velocities
    found = (
        dict(zip(modelled.frequencies.tolist(), modelled.velocities.tolist(), strict=True))
        if modelled is not None
        else {}
    )
    predicted = np.array([found.get(frequency, np.nan) for frequency in frequencies.tolist()])
    order = np.argsort(velocities / frequencies)
    bands = tuple(
        _band(velocities[band], predicted[band], errors[band], (velocities / frequencies)[band])
        for band in np.array_split(order, min(band_count, velocities.size))
    )
    known = ~np.isnan(predicted)
    weighed = known & _weighable(errors)
    return ModelFit(
        model=model,
        misfit=_rms(velocities[weighed], predicted[weighed], errors[weighed])
        if weighed.any()
        else None,
        missing_point_count=int((~known).sum()),
        bands=bands,
        lowest_missing_frequency=(
            round(float(frequencies[~known].min()), 2) if (~known).any() else None
        ),
    )


def split_rhat(chains: np.ndarray) -> float | None:
    """Gelman and Rubin's R-hat on `chains` (chains x samples), each chain split in halves: near
    1 when the chains sample the same distribution. None with fewer than 2 samples a half."""
    half = chains.shape[1] // 2
    if half < 2:
        return None
    parts = np.concatenate([chains[:, :half], chains[:, half : 2 * half]])
    within = float(parts.var(axis=1, ddof=1).mean())
    between = half * float(parts.mean(axis=1).var(ddof=1))
    if within == 0:
        return 1.0 if between == 0 else None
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
    than 3 samples a chain or a chain that never moved."""
    if chains.shape[1] < 3:
        return None
    centred = chains - chains.mean(axis=1, keepdims=True)
    variance = (centred**2).sum(axis=1)
    if np.any(variance == 0):
        return None
    lagged = (centred[:, 1:] * centred[:, :-1]).sum(axis=1)
    return round(float(np.mean(lagged / variance)), 3)


def bound_shares(
    samples: dict[str, np.ndarray], prior: FixedLayers, edge: float
) -> tuple[BoundShare, ...]:
    """For each value sampled and each bound of its prior, the share of the samples within
    `edge` of the prior's range from that bound; the most piled first."""
    bounds = {
        f"vs{place}": (layer.min_shear_velocity, layer.max_shear_velocity)
        for place, layer in enumerate(prior.layers, 1)
    }
    bounds |= {
        f"thick{place}": layer.thickness_bounds for place, layer in enumerate(prior.layers[:-1], 1)
    }
    fixed = prior.fixed_values()  # not sampled: no prior to pile against
    priors = {name: bound for name, bound in bounds.items() if name not in fixed}
    shares: list[BoundShare] = []
    for name, (low, high) in priors.items():
        values = np.asarray(samples[name])
        width = edge * (high - low)
        shares += [
            BoundShare(
                parameter=name,
                bound="min",
                value=low,
                share=round(float((values <= low + width).mean()), 3),
            ),
            BoundShare(
                parameter=name,
                bound="max",
                value=high,
                share=round(float((values >= high - width).mean()), 3),
            ),
        ]
    return tuple(sorted(shares, key=lambda share: -share.share))


def free_bound_shares(
    kept_models: KeptModels, prior: FreeLayers, edge: float
) -> tuple[BoundShare, ...]:
    """When the data chose the layers: the shares of the models whose top layer's or
    half-space's Vs lies within `edge` of the Vs prior's range (in its logarithm, as it is
    sampled) from a bound, whose deepest interface lies as close to the deepest allowed, and
    which hold as many layers as allowed; the most piled first (`prior` resolved)."""
    assert prior.min_shear_velocity is not None and prior.max_shear_velocity is not None
    assert prior.min_depth is not None and prior.max_depth is not None
    low, high = np.log(prior.min_shear_velocity), np.log(prior.max_shear_velocity)
    width = edge * (high - low)
    layer_counts = kept_models.layer_counts
    top = np.log(kept_models.shear_velocities[:, 0])
    half_space = np.log(
        kept_models.shear_velocities[np.arange(layer_counts.size), layer_counts - 1]
    )
    shares = [
        BoundShare(
            parameter=name,
            bound=bound,
            value=round(float(np.exp(limit)), 1),
            share=round(
                float(
                    np.mean(values <= limit + width if bound == "min" else values >= limit - width)
                ),
                3,
            ),
        )
        for name, values in (("top_vs", top), ("half_space_vs", half_space))
        for bound, limit in _ends(low, high)
    ]
    depths = kept_models.interface_depths
    deepest = np.nanmax(np.where(np.isnan(depths), -np.inf, depths), axis=1, initial=-np.inf)
    reach = np.log(prior.max_depth) - edge * np.log(prior.max_depth / prior.min_depth)
    shares.append(
        BoundShare(
            parameter="deepest_interface",
            bound="max",
            value=prior.max_depth,
            share=round(float(np.mean(deepest >= np.exp(reach))), 3),
        )
    )
    shares.append(
        BoundShare(
            parameter="layers",
            bound="max",
            value=float(prior.max_layer_count),
            share=round(float(np.mean(layer_counts >= prior.max_layer_count)), 3),
        )
    )
    return tuple(sorted(shares, key=lambda share: -share.share))


def _ends(low: float, high: float) -> tuple[tuple[Literal["min", "max"], float], ...]:
    """A range's two bounds, each named."""
    return (("min", low), ("max", high))


def useful_depth(
    spread: ShearVelocitySpread,
    kept_models: KeptModels,
    max_uncertainty: float,
    explained: float = EXPLAINED_SHARE,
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
    cell = float(spread.depths[1] - spread.depths[0]) if spread.depths.size > 1 else 0.0
    wide = ~narrow
    wide[:first] = False
    # Each stretch too wide: its first cell, then the one past its last.
    edges = np.flatnonzero(np.diff(np.concatenate(([0], wide.astype(int), [0]))))
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        top = float(spread.depths[start]) - cell / 2
        if end == wide.size:
            return round(top, 2)
        # Every model's Vs in the stretch, against its own just above it and just below it.
        shear_velocities = kept_models.at(spread.depths[start:end])
        ends = kept_models.at(spread.depths[[start - 1, end]])
        if (
            (shear_velocities == ends[:, :1]) | (shear_velocities == ends[:, 1:])
        ).mean() < explained:
            return round(top, 2)
    return None


def shear_velocities_at(
    thicknesses: Sequence[float], shear_velocities: Sequence[float], depths: Sequence[float]
) -> tuple[float, ...]:
    """A layered model's Vs at `depths` (a depth on an interface belongs to the layer below)."""
    index = np.minimum(
        layers_at(np.cumsum(thicknesses), np.asarray(depths)), len(shear_velocities) - 1
    )
    return tuple(round(float(shear_velocities[i]), 1) for i in index)


def report_depths(longest_wavelengths: Sequence[float], count: int = 5) -> tuple[float, ...]:
    """Round depths, at most `count`, down to half the median of `longest_wavelengths` (the
    depth a line's curves resolve): where a line's models are compared and reported."""
    if not longest_wavelengths:
        return ()
    reach = float(np.median(longest_wavelengths)) / 2
    for step in (0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 25.0, 50.0):
        if int(reach / step + 1e-9) <= count:
            break
    else:
        step = reach / count
    return tuple(round(step * multiple, 2) for multiple in range(1, int(reach / step + 1e-9) + 1))


def mode_checks(
    model: VelocityModel, curves: Sequence[DispersionCurve], mode_count: int = 3
) -> tuple[ModeCheck, ...]:
    """Each of `curves` against `model`'s modes of its wave and velocity type, its first
    `mode_count` (and the one past its own): its misfit to each, where the mode exists at half its
    frequencies at least, and the one it fits best."""
    checks: list[ModeCheck] = []
    for curve in curves:
        velocities = curve.velocities
        velocity_stds = curve.velocity_stds if curve.velocity_stds is not None else 0.1 * velocities
        misfits: dict[int, float | None] = {}
        modes = mode_velocities(
            model,
            curve.frequencies,
            wave_type=curve.wave_type,
            velocity_type=curve.velocity_type,
            mode_count=max(mode_count, curve.mode + 2),
        )
        for mode, predicted in enumerate(modes):
            known = np.isfinite(predicted) & _weighable(velocity_stds)
            misfits[mode] = (
                _rms(velocities[known], predicted[known], velocity_stds[known])
                if known.sum() * 2 >= curve.frequencies.size and known.any()
                else None
            )
        found = {mode: value for mode, value in misfits.items() if value is not None}
        checks.append(
            ModeCheck(
                mode=curve.mode,
                misfits=misfits,
                best_mode=min(found, key=lambda mode: found[mode]) if found else None,
            )
        )
    return tuple(checks)


def _band(
    picked: np.ndarray, predicted: np.ndarray, errors: np.ndarray, wavelengths: np.ndarray
) -> BandFit:
    known = ~np.isnan(predicted)
    weighed = known & _weighable(errors)
    return BandFit(
        wavelength_band=(round(float(wavelengths.min()), 2), round(float(wavelengths.max()), 2)),
        point_count=int(picked.size),
        misfit=_rms(picked[weighed], predicted[weighed], errors[weighed])
        if weighed.any()
        else None,
        residual=(
            round(float(np.median((predicted[known] - picked[known]) / predicted[known])), 3)
            if known.any()
            else None
        ),
    )


def _weighable(errors: np.ndarray) -> np.ndarray:
    return np.isfinite(errors) & (errors > 0)


def _rms(picked: np.ndarray, predicted: np.ndarray, errors: np.ndarray) -> float:
    return round(float(np.sqrt(np.mean(((picked - predicted) / errors) ** 2))), 3)


def shear_velocity_spread(
    kept_models: KeptModels,
    bottom: float,
    depth_step: float = SHEAR_VELOCITY_SPREAD_DEPTH_STEP,
) -> ShearVelocitySpread:
    """`kept_models`' shear velocities in cells `depth_step` thick down to `bottom` (m), at each
    cell's middle, as their SPREAD_PERCENTILES."""
    depths = (np.arange(max(int(np.ceil(bottom / depth_step)), 1)) + 0.5) * depth_step
    low, median, high = np.percentile(kept_models.at(depths), SPREAD_PERCENTILES, axis=0)
    return ShearVelocitySpread(
        depths=depths,
        low_shear_velocities=low,
        median_shear_velocities=median,
        high_shear_velocities=high,
    )


def dispersion_spread(curve: DispersionCurve, velocities: np.ndarray) -> DispersionSpread:
    """The kept models' `velocities` at `curve`'s frequencies (a row per model, a column per
    frequency, NaN where a model's mode does not exist) as their SPREAD_PERCENTILES: NaN at a
    frequency no model reaches."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a frequency no model reaches
        low, median, high = np.nanpercentile(velocities, SPREAD_PERCENTILES, axis=0)
    return DispersionSpread(
        wave_type=curve.wave_type,
        velocity_type=curve.velocity_type,
        mode=curve.mode,
        frequencies=curve.frequencies,
        low_velocities=low,
        median_velocities=median,
        high_velocities=high,
    )


def measure_model(
    measures: InversionMeasures, limits: ModelLimits, depth: float, free: bool
) -> ModelReport:
    """A window's inversion (`measures`; `depth`, the deepest its half-space's top may be,
    model_depth; `free`, the data chose its layers) measured against `limits`, each measure
    saying what it covers: the monitored model's fit by band and the layered median's (the
    fit), the chains' agreement, samples, acceptance and bounds (the chains), the depth informed
    and the layers' contrast (the model). One definition for whoever reads them."""
    monitored, layered = measures.fits[0], measures.fits[1]
    names = BAND_NAMES.get(
        len(monitored.bands), tuple(f"band{i + 1}" for i in range(len(monitored.bands)))
    )
    result = [
        Measure(
            name=f"misfit_{name}",
            value=band.misfit,
            threshold=limits.max_misfit,
            bound="max",
            # A band with no point to weigh (no mode, no uncertainty) is not measured: a picked
            # point without a mode is no_mode's to judge.
            passed=band.misfit is None or band.misfit <= limits.max_misfit,
            unit="",
            of="fit",
            over=_band_over(band.point_count, band.wavelength_band, monitored.model),
        )
        for name, band in zip(names, monitored.bands, strict=True)
    ]
    # The residual, (modelled - picked) / modelled in %, by band: reported, never judged (the
    # misfit divides by the Lorentzian uncertainties).
    result += [
        Measure(
            name=f"residual_{name}",
            value=None if band.residual is None else round(100 * band.residual, 1),
            passed=True,
            unit="%",
            of="fit",
            over=_band_over(band.point_count, band.wavelength_band, monitored.model)
            + ": (modelled - picked) / modelled, median",
        )
        for name, band in zip(names, monitored.bands, strict=True)
    ]
    result.append(
        Measure(
            name="misfit_layered",
            value=layered.misfit,
            threshold=limits.max_misfit,
            bound="max",
            passed=fits_within(layered, limits.max_misfit),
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
    most_at_bound = measures.bound_shares[0] if measures.bound_shares else None
    median_acceptance = (
        round(statistics.median(measures.acceptance_rates), 2)
        if measures.acceptance_rates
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
    useful = measures.useful_depth
    informed = useful is None or useful >= limits.min_useful_share * depth
    contrast = least_contrast(measures.layered_shear_velocities)
    chain_count = len(measures.acceptance_rates)
    watched = f"the models' Vs at the {len(judged)} depths watched, over the {chain_count} chains"
    result += [
        Measure(
            name="rhat",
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
            value=max(correlations) if correlations else None,
            passed=True,
            unit="",
            of="chains",
            over=f"{watched}: lag 1, the most",
        ),
        *_acceptance(median_acceptance, limits.acceptance_band if free else None, chain_count),
        Measure(
            name="samples_per_chain",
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
            value=most_at_bound.share if most_at_bound else None,
            threshold=limits.max_bound_share,
            bound="max",
            passed=most_at_bound is None or most_at_bound.share <= limits.max_bound_share,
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
    # inform: reported, the model's depth is not shrunk.
    result.append(
        Measure(
            name="depth_informed",
            value=useful,
            threshold=round(limits.min_useful_share * depth, 2),
            bound="min",
            passed=informed or free,
            unit="m",
            of="model",
            over=f"from the surface down, where the models' Vs spread U stays under "
            f"{limits.useful_uncertainty:.0%}; of the {figure(depth)} m the half-space's top "
            "may reach",
        )
    )
    result.append(
        Measure(
            name="contrast",
            value=None if contrast is None else round(100 * contrast[0], 1),
            threshold=round(100 * limits.min_contrast, 1),
            bound="min",
            passed=contrast is None or contrast[0] >= limits.min_contrast,
            unit="%",
            of="model",
            over=f"the layered median's {len(measures.layered_shear_velocities)} layers: adjacent "
            "Vs over their mean, the least",
        )
    )
    return ModelReport(
        measures=tuple(result),
        inversion=measures,
        worst_rhat=worst_rhat,
        min_ess=min_ess,
        median_acceptance=median_acceptance,
        chains_agree=chains_agree,
        converged=converged,
        model_depth=depth,
        useful_depth=useful,
        informed=informed,
        least_contrast=None if contrast is None else contrast[0],
        least_contrast_layer=None if contrast is None else contrast[1],
        most_at_bound=most_at_bound,
    )


def model_depth(prior: AnyPrior) -> float:
    """The deepest the half-space's top may be: every layer given at its thickest (a thickness
    fixed, its own); the deepest interface allowed when the data choose the layers."""
    if isinstance(prior, FreeLayers):
        return round(prior.max_depth or 0.0, 2)
    return round(sum(layer.thickness_bounds[1] for layer in prior.layers[:-1]), 2)


def judged_series(measures: InversionMeasures) -> set[str]:
    """The series the chains are judged on: the models' Vs at the depths watched; every one for
    windows measured by older versions."""
    return set(measures.watched_series) or set(measures.rhats)


def least_contrast(shear_velocities: tuple[float, ...]) -> tuple[float, int] | None:
    """The smallest difference of Vs between adjacent layers, relative to their mean, and the
    upper layer's index; None with fewer than two layers."""
    pairs = [
        (abs(below - above) / ((above + below) / 2), index)
        for index, (above, below) in enumerate(itertools.pairwise(shear_velocities))
        if above + below > 0
    ]
    return min(pairs) if pairs else None


def fits_within(fit: ModelFit, max_misfit: float) -> bool:
    """Whether a model fits every point within `max_misfit`: it has a mode at each, and no band
    misfits beyond it."""
    return (
        fit.missing_point_count == 0
        and fit.misfit is not None
        and all(band.misfit is not None and band.misfit <= max_misfit for band in fit.bands)
    )


def _band_over(point_count: int, wavelengths: tuple[float, float], model: str) -> str:
    return (
        f"the {point_count} picked points at {figure(wavelengths[0])}-"
        f"{figure(wavelengths[1])} m of wavelength, against the {model.replace('_', ' ')} "
        "model's curve"
    )


def _acceptance(
    value: float | None, band: tuple[float, float] | None, chain_count: int
) -> tuple[Measure, ...]:
    """The chains' median acceptance (%): with a band, a floor and a ceiling (one row of two, a
    warning outside it), else reported."""
    over = f"the {chain_count} chains' moves accepted, median"
    if band is None:
        return (
            Measure(name="acceptance", value=value, passed=True, unit="%", of="chains", over=over),
        )
    low, high = band
    return (
        Measure(
            name="acceptance",
            value=value,
            threshold=low,
            bound="min",
            passed=value is None or value >= low,
            unit="%",
            of="chains",
            over=over,
        ),
        Measure(
            name="acceptance",
            value=value,
            threshold=high,
            bound="max",
            passed=value is None or value <= high,
            unit="%",
            of="chains",
            over=over,
        ),
    )


def measure_inversion(
    result: InversionResult,
    curves: Sequence[DispersionCurve],
    limits: ModelLimits,
    depths: Sequence[float] = (),
) -> InversionMeasures:
    """The measures of `result`, an inversion, against `curves`, the curves it inverted (mode 0
    among them): the fits over `limits.band_count` bands of mode 0's wavelengths, the share of
    each parameter's samples within `limits.bound_edge` of its prior's range from each bound, the
    useful depth where the kept models' relative uncertainty of Vs, U(z) = (P90 - P10) / (2 P50),
    gets above `limits.useful_uncertainty` (useful_depth), where they put interfaces, and the
    monitored model's Vs at `depths`. Raises ValueError when no curve is of mode 0."""
    picked = tuple(sorted(curves, key=lambda curve: curve.mode))
    mode_0 = next((curve for curve in picked if curve.mode == 0), None)
    if mode_0 is None:
        raise ValueError("No curve of mode 0 among the curves inverted")
    fits = tuple(
        fit_by_band(model, mode_0, _forward(result, model, mode_0), limits.band_count)
        for model in MODELS
    )
    ran, kept_models = result.prior, result.kept_models
    spread = result.shear_velocity_spread
    watched = watched_series(mode_0, ran.bottom)
    at_depths = kept_models.at(np.asarray([depth_of(name) for name in watched]))
    series = {name: at_depths[:, j] for j, name in enumerate(watched)}
    # The convergence of what was sampled: a value fixed has none to measure.
    fixed = ran.fixed_values()
    samples = sampled_values(kept_models, ran)
    series |= {name: values for name, values in samples.items() if name not in fixed}
    chains = {name: kept_models.per_chain(np.asarray(values)) for name, values in series.items()}
    chain_sample_count = kept_models.misfits.size // kept_models.chain_count
    monitored, median = result.model(MODELS[0]), result.median
    return InversionMeasures(
        fits=fits,
        rhats={name: split_rhat(values) for name, values in chains.items()},
        watched_series=watched,
        effective_sample_sizes={
            name: effective_sample_size(values) for name, values in chains.items()
        },
        autocorrelations={name: lag1_autocorrelation(values) for name, values in chains.items()},
        acceptance_rates=result.acceptance_rates,
        percentiles={name: _percentiles(values) for name, values in series.items()},
        step_sizes=dict(result.steps),
        chain_sample_count=chain_sample_count,
        bound_shares=(
            bound_shares(samples, ran, limits.bound_edge)
            if isinstance(ran, FixedLayers)
            else free_bound_shares(kept_models, ran, limits.bound_edge)
        ),
        useful_depth=useful_depth(spread, kept_models, limits.useful_uncertainty),
        max_depth=ran.bottom,
        depths=tuple(float(depth) for depth in depths),
        shear_velocities=shear_velocities_at(
            monitored.thicknesses.tolist(), monitored.shear_velocities.tolist(), depths
        ),
        layered_shear_velocities=tuple(round(float(value), 1) for value in median.shear_velocities),
        layered_interface_depths=tuple(
            round(float(depth), 2) for depth in np.cumsum(median.thicknesses[:-1])
        ),
        interface_shares=interface_shares(kept_models, ran.bottom),
        mode_checks=mode_checks(median, picked),
    )


def watched_series(mode_0: DispersionCurve, bottom: float) -> tuple[str, ...]:
    """The series of Vs at depths the chains' agreement is judged on ("vs@2.5m", ...): at
    convergence_depths of the picked mode 0 `mode_0`, over models `bottom` m deep."""
    return tuple(f"vs@{depth:g}m" for depth in convergence_depths(mode_0, bottom))


def depth_of(name: str) -> float:
    """The depth of a series of Vs at a depth (watched_series'): "vs@2.5m" is 2.5."""
    return float(name.removeprefix("vs@").removesuffix("m"))


def _percentiles(values: np.ndarray) -> tuple[float, float, float]:
    """`values`' 10th, 50th and 90th percentiles, to 3 decimals."""
    low, median, high = (round(float(one), 3) for one in np.percentile(values, [10, 50, 90]))
    return low, median, high


def _forward(
    result: InversionResult, model: ModelName, picked: DispersionCurve
) -> DispersionCurve | None:
    """Model `model`'s curve of `picked`'s kind (its wave, velocity type and mode); None where
    the model holds none."""
    kind = (picked.wave_type, picked.velocity_type, picked.mode)
    return next(
        (
            curve
            for curve in result.predicted_curves[model]
            if (curve.wave_type, curve.velocity_type, curve.mode) == kind
        ),
        None,
    )
