"""What a window's inversion says about its models: the fit of the monitored model (the
kept models' median at each depth, the ensemble) and of the layered median, by band of
wavelength; how the chains agree, how many independent samples they hold and how autocorrelated
they are, on the models' Vs at depths the curve resolves (the one measure of both layerings: a
layer's own values mean nothing when the data choose the layers); how much of the posterior sits
on the prior's bounds; down to which depth the data inform the model; where the kept models put
interfaces; and the monitored model's Vs at given depths. Measurements only."""

import re
from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import ConfigDict, Field
from scipy.stats import norm, rankdata
from sigpipe_core import DispersionError

from sigpipe.algorithms.forward.surf96 import fwd_seismic_phase
from sigpipe.algorithms.inversion.seismic.parameters import InversionParameters
from sigpipe.base.inversion import LayeredSamples
from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.objects.model import Array, Model

# The monitored model first (the default view: at each depth, the kept models' median Vs), then
# the layered median (the kept model nearest it).
MODELS = ("ensemble", "median")
# The depth bins the kept models' interfaces are counted in (m).
INTERFACE_DEPTH_STEP = 0.5
# The acceptance rates in the log of runs saved by older versions, which their parameters lack.
_RATE = re.compile(r"ACCEPTANCE RATE: \d+/\d+ \(([\d.]+) %\)")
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


class BandFit(Model):
    """A model's fit to the picked curve over one band of wavelengths."""

    model_config = ConfigDict(extra="ignore")

    wavelength_m: tuple[float, float]
    n_points: int
    misfit: float | None  # RMS of (picked - modelled) / uncertainty; None: no mode there
    residual: float | None  # median (modelled - picked) / modelled: the residual, signed


class ModelFit(Model):
    """A model's forward-modelled M0 against the picked curve."""

    model_config = ConfigDict(extra="ignore")

    model: str  # one of MODELS
    misfit: float | None  # over every point the model has a mode at; None: at none
    n_missing: int  # picked points at which the model has no fundamental mode
    bands: tuple[BandFit, ...]  # short wavelengths first
    lowest_missing_hz: float | None = None  # the lowest of those points' frequencies


class BoundShare(Model):
    """How much of the posterior of one parameter lies at one of its prior's bounds."""

    model_config = ConfigDict(extra="ignore")

    # vs1, ..., thick1, ... (layers from the top) when the layers are given; when the data chose
    # them: top_vs, half_space_vs, deepest_interface, layers
    parameter: str
    bound: Literal["min", "max"]
    value: float  # the bound
    share: float  # of the samples within the watched edge of the prior's range


# How the useful depth was read: from the kept models' relative uncertainty U(z), past the
# interfaces they place at depths a little apart (useful_depth). Older measures say "band" (a
# stretch of it too high ended it once a fifth of its depth thick, an interface's too), "curve"
# (against one prior for every window, drawn from the picked curve) or nothing (against the run's
# own prior).
USEFUL_REFERENCE = "band past interfaces"


class ModeCheck(Model):
    """A picked curve against the modes of the layered median: its misfit to each (rms in its
    picks' uncertainties; None where the mode does not exist over half its points), and the mode
    it fits best: a curve that fits another mode far better than its own may be that mode."""

    model_config = ConfigDict(extra="ignore")

    mode: int
    misfits: dict[int, float | None]
    best: int | None


class InversionMeasures(Model):
    """One window's inversion, measured."""

    model_config = ConfigDict(extra="ignore")

    fits: tuple[ModelFit, ...]  # in the order of MODELS
    # Split R-hat per series: Vs at depths (vs@2.5m, ...), the layers' own values when given
    # (vs1, ..., thick1, ...), the number of layers, the noise factor; None: not measurable.
    rhat: dict[str, float | None]
    watched: tuple[str, ...] = ()  # the series whose agreement judges the chains: Vs at depths
    # Effective samples per parameter over every chain (rank-normalized, split chains), and the
    # chains' mean lag-1 autocorrelation of the saved samples; None: not measurable.
    ess: dict[str, float | None] = Field(default_factory=dict)
    autocorrelation: dict[str, float | None] = Field(default_factory=dict)
    acceptance: tuple[float, ...]  # per chain, %
    # Each series' 10th, 50th and 90th percentiles over every chain: its median and where the
    # middle 80 % of its samples lie (empty in older measures).
    percentiles: dict[str, tuple[float, float, float]] = Field(default_factory=dict)
    # Each parameter's step as the sampler ran it.
    steps: dict[str, float] = Field(default_factory=dict)
    samples_per_chain: int
    at_bounds: tuple[BoundShare, ...]  # the most piled first
    # Where the kept models' uncertainty of Vs gets too high (useful_depth); None: nowhere.
    useful_depth_m: float | None
    # How the useful depth was read: USEFUL_REFERENCE; "curve" or empty in older measures (see
    # USEFUL_REFERENCE).
    useful_reference: str = ""
    depth_max_m: float  # the bottom of the models sigpipe builds
    vs_at_depths: tuple[tuple[float, float], ...]  # (depth m, the monitored model's Vs m/s)
    vs_layers: tuple[float, ...]  # the layered median, top down
    interfaces_m: tuple[float, ...]  # the layered median's interface depths
    # Per INTERFACE_DEPTH_STEP from the surface down to the bottom, the share of the kept models
    # with an interface there; empty in older measures.
    interfaces: tuple[float, ...] = ()
    # Each picked curve against the layered median's modes (mode_checks); empty in older
    # measures.
    modes: tuple[ModeCheck, ...] = ()

    def fit(self, model: str) -> ModelFit:
        return next(fit for fit in self.fits if fit.model == model)


def informed_depth(measures: InversionMeasures) -> float | None:
    """How deep the data inform the model (m), its bottom when all of it; None when `measures`
    read it by an older rule than USEFUL_REFERENCE's (not shown)."""
    if measures.useful_reference != USEFUL_REFERENCE:
        return None
    return measures.depth_max_m if measures.useful_depth_m is None else measures.useful_depth_m


def interface_shares(
    profiles: LayeredSamples, bottom: float, depth_step: float = INTERFACE_DEPTH_STEP
) -> tuple[float, ...]:
    """Per `depth_step` from the surface down to `bottom`: the share of the kept models with an
    interface there (once a model), where the data put the layering."""
    bins = int(np.ceil(bottom / depth_step))
    depths = np.asarray(profiles.depths, dtype=float)
    rows, columns = np.nonzero(~np.isnan(depths))
    which = np.floor(depths[rows, columns] / depth_step).astype(int)
    inside = (which >= 0) & (which < bins)
    hit = np.zeros((depths.shape[0], bins), dtype=bool)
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
    wavelengths = np.asarray(picked.velocities, dtype=float) / np.asarray(
        picked.frequencies, dtype=float
    )
    top = max(0.1, float(np.min(wavelengths)) / 3)
    base = max(top * 1.5, min(float(np.max(wavelengths)) / 3, bottom))
    return tuple(sorted({round(float(depth), 1) for depth in np.geomspace(top, base, count)}))


def fit_by_band(
    model: str, picked: DispersionCurve, modelled: DispersionCurve | None, n_bands: int
) -> ModelFit:
    """`modelled`, the model's M0 at the picked frequencies (None: no mode at all), against
    `picked`, over bands holding equal numbers of points, from the short wavelengths up. A
    point without an uncertainty (NaN, or 0) is left out of the misfits: nothing weighs it."""
    fs, vs = (
        np.asarray(picked.frequencies, dtype=float),
        np.asarray(picked.velocities, dtype=float),
    )
    errors = np.asarray(
        picked.velocity_stds if picked.velocity_stds is not None else vs, dtype=float
    )
    predicted = np.full_like(vs, np.nan)
    if modelled is not None:
        predicted = np.interp(
            fs,
            np.asarray(modelled.frequencies, dtype=float),
            np.asarray(modelled.velocities, dtype=float),
        )
    order = np.argsort(vs / fs)
    bands = tuple(
        _band(vs[band], predicted[band], errors[band], (vs / fs)[band])
        for band in np.array_split(order, min(n_bands, vs.size))
    )
    known = ~np.isnan(predicted)
    weighed = known & _weighable(errors)
    return ModelFit(
        model=model,
        misfit=_rms(vs[weighed], predicted[weighed], errors[weighed]) if weighed.any() else None,
        n_missing=int((~known).sum()),
        bands=bands,
        lowest_missing_hz=round(float(fs[~known].min()), 2) if (~known).any() else None,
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
    m, n = parts.shape
    ranks = rankdata(parts, method="average").reshape(m, n)
    z = norm.ppf((ranks - 0.375) / (m * n + 0.25))
    centred = z - z.mean(axis=1, keepdims=True)
    # Each half's autocovariance by FFT, biased (divided by n), lags 0 to n - 1.
    size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(centred, size, axis=1)
    autocov = np.fft.irfft(spectrum * np.conj(spectrum), size, axis=1)[:, :n] / n
    within = float(np.mean(autocov[:, 0] * n / (n - 1)))
    variance = within * (n - 1) / n + float(np.var(z.mean(axis=1), ddof=1)) if m > 1 else within
    if variance <= 0:
        return None
    rho = 1 - (within - autocov.mean(axis=0)) / variance
    rho[0] = 1.0
    # Sums of consecutive pairs while positive, never increasing.
    total, previous = 0.0, np.inf
    for k in range(0, n - 1, 2):
        pair = float(rho[k] + rho[k + 1])
        if pair <= 0:
            break
        pair = min(pair, previous)
        total += pair
        previous = pair
    tau = max(-1 + 2 * total, 1 / np.log10(m * n))
    return round(float(m * n / tau), 1)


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


def acceptance_rates(log: str) -> tuple[float, ...]:
    """Each chain's acceptance rate in %, from the sampler's statistics in the log."""
    return tuple(float(rate) for rate in _RATE.findall(log))


def bound_shares(
    samples: dict[str, np.ndarray], parameters: InversionParameters, edge: float
) -> tuple[BoundShare, ...]:
    """For each parameter and each bound of its prior, the share of the samples within `edge` of
    the prior's range from that bound; the most piled first."""
    priors = {
        f"vs{i + 1}": (layer.vs_min, layer.vs_max) for i, layer in enumerate(parameters.vs_layers)
    }
    priors |= {
        f"thick{i + 1}": (layer.thickness_min, layer.thickness_max)
        for i, layer in enumerate(parameters.thickness_layers)
    }
    fixed = parameters.fixed()  # not sampled: no prior to pile against
    priors = {name: prior for name, prior in priors.items() if name not in fixed}
    shares: list[BoundShare] = []
    for name, (low, high) in priors.items():
        values = np.asarray(samples[name], dtype=float)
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
    profiles: LayeredSamples, parameters: InversionParameters, edge: float
) -> tuple[BoundShare, ...]:
    """When the data chose the layers: the shares of the models whose top layer's or
    half-space's Vs lies within `edge` of the Vs prior's range (in its logarithm, as it is
    sampled) from a bound, whose deepest interface lies as close to the deepest allowed, and
    which hold as many layers as allowed; the most piled first."""
    free = parameters.free
    assert free.vs_min is not None and free.vs_max is not None and free.depth_max is not None
    assert free.depth_min is not None
    low, high = np.log(free.vs_min), np.log(free.vs_max)
    width = edge * (high - low)
    count = profiles.layers
    top = np.log(profiles.vs[:, 0])
    half_space = np.log(profiles.vs[np.arange(count.size), count - 1])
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
    deepest = np.nanmax(
        np.where(np.isnan(profiles.depths), -np.inf, profiles.depths), axis=1, initial=-np.inf
    )
    reach = np.log(free.depth_max) - edge * np.log(free.depth_max / free.depth_min)
    shares.append(
        BoundShare(
            parameter="deepest_interface",
            bound="max",
            value=free.depth_max,
            share=round(float(np.mean(deepest >= np.exp(reach))), 3),
        )
    )
    shares.append(
        BoundShare(
            parameter="layers",
            bound="max",
            value=float(free.max_layers),
            share=round(float(np.mean(count >= free.max_layers)), 3),
        )
    )
    return tuple(sorted(shares, key=lambda share: -share.share))


def _ends(low: float, high: float) -> tuple[tuple[Literal["min", "max"], float], ...]:
    """A range's two bounds, each named."""
    return (("min", low), ("max", high))


def useful_depth(
    spread: ShearVelocitySpread,
    profiles: LayeredSamples,
    max_uncertainty: float,
    explained: float = EXPLAINED_SHARE,
) -> float | None:
    """How deep the kept models (`profiles`, their Vs spread `spread`) inform Vs, from them alone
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
        vs = profiles.at(spread.depths[start:end])
        ends = profiles.at(spread.depths[[start - 1, end]])
        if ((vs == ends[:, :1]) | (vs == ends[:, 1:])).mean() < explained:
            return round(top, 2)
    return None


def parameter_steps(parameters: InversionParameters) -> dict[str, float]:
    """Each sampled parameter's step in `parameters`, by name (vs1, ..., thick1, ...): the
    steps older runs give in their parameters; none when the data chose the layers."""
    if parameters.layering != "fixed":
        return {}
    steps = {f"vs{i + 1}": layer.vs_perturb_std for i, layer in enumerate(parameters.vs_layers)}
    steps |= {
        f"thick{i + 1}": layer.thickness_perturb_std
        for i, layer in enumerate(parameters.thickness_layers)
    }
    fixed = parameters.fixed()
    return {name: step for name, step in steps.items() if name not in fixed}


def depth_bottom(parameters: InversionParameters) -> float:
    """The bottom of the models sigpipe builds (the parameters resolved): InversionParameters'
    own."""
    return parameters.bottom


def vs_at(
    thicknesses: Sequence[float], vs: Sequence[float], depths: Sequence[float]
) -> tuple[float, ...]:
    """A layered model's Vs at `depths` (a depth on an interface belongs to the layer below)."""
    bottoms = np.cumsum(np.asarray(thicknesses, dtype=float))
    index = np.minimum(np.searchsorted(bottoms, np.asarray(depths), side="right"), len(vs) - 1)
    return tuple(round(float(vs[i]), 1) for i in index)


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
    return tuple(round(step * k, 2) for k in range(1, int(reach / step + 1e-9) + 1))


def mode_checks(
    thicknesses: Sequence[float],
    vs: Sequence[float],
    curves: Sequence[DispersionCurve],
    vp_vs: float,
    modes: int = 3,
) -> tuple[ModeCheck, ...]:
    """Each of `curves` against the modes of the layered model (`thicknesses`, the last the
    half-space's, and `vs`, top down) up to `modes` (and the one past its own): its misfit to
    each and the one it fits best."""
    checks: list[ModeCheck] = []
    for curve in curves:
        fs = np.asarray(curve.frequencies, dtype=float)
        picked = np.asarray(curve.velocities, dtype=float)
        errors = (
            np.asarray(curve.velocity_stds, dtype=float)
            if curve.velocity_stds is not None
            else 0.1 * picked
        )
        misfits: dict[int, float | None] = {}
        for number in range(max(modes, curve.mode.number + 2)):
            try:
                predicted = np.asarray(
                    fwd_seismic_phase(list(thicknesses), list(vs), number, fs, vp_vs).velocities,
                    dtype=float,
                )
            except DispersionError:
                misfits[number] = None
                continue
            known = np.isfinite(predicted) & _weighable(errors)
            misfits[number] = (
                _rms(picked[known], predicted[known], errors[known])
                if known.sum() * 2 >= fs.size and known.any()
                else None
            )
        found = {number: value for number, value in misfits.items() if value is not None}
        checks.append(
            ModeCheck(
                mode=curve.mode.number,
                misfits=misfits,
                best=min(found, key=lambda number: found[number]) if found else None,
            )
        )
    return tuple(checks)


def _band(
    picked: np.ndarray, predicted: np.ndarray, errors: np.ndarray, wavelengths: np.ndarray
) -> BandFit:
    known = ~np.isnan(predicted)
    weighed = known & _weighable(errors)
    return BandFit(
        wavelength_m=(round(float(wavelengths.min()), 2), round(float(wavelengths.max()), 2)),
        n_points=int(picked.size),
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


class ShearVelocitySpread(Model):
    """The kept models' shear velocities at depths from the surface down: their
    SPREAD_PERCENTILES."""

    depths: Array  # m, each cell's middle, SHEAR_VELOCITY_SPREAD_DEPTH_STEP apart
    low_shear_velocities: Array  # m/s, the 10th percentile
    median_shear_velocities: Array  # the 50th
    high_shear_velocities: Array  # the 90th

    def uncertainties(self) -> np.ndarray:
        """U(z), the relative uncertainty of the shear velocity at each depth:
        (P90 - P10) / (2 P50)."""
        return (self.high_shear_velocities - self.low_shear_velocities) / (
            2 * self.median_shear_velocities
        )


def shear_velocity_spread(
    profiles: LayeredSamples,
    bottom: float,
    depth_step: float = SHEAR_VELOCITY_SPREAD_DEPTH_STEP,
) -> ShearVelocitySpread:
    """The kept models' (`profiles`) shear velocities in cells `depth_step` thick down to `bottom`
    (m), at each cell's middle, as their SPREAD_PERCENTILES."""
    depths = (np.arange(max(int(np.ceil(bottom / depth_step)), 1)) + 0.5) * depth_step
    low, median, high = np.percentile(profiles.at(depths), SPREAD_PERCENTILES, axis=0)
    return ShearVelocitySpread(
        depths=depths,
        low_shear_velocities=low,
        median_shear_velocities=median,
        high_shear_velocities=high,
    )
