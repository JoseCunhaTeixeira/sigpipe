"""The seismic inversion: layered Vs models sampled against picked dispersion curves, one of each
wave (Rayleigh or Love), velocity type (phase or group) and mode, each predicted as its own kind,
the layers chosen by the data (transdimensional.py) or given (dream.py), and the models it keeps.

Both samplers keep models as layers (sigpipe.base.inversion.LayeredSamples). From them:
- the ensemble model, each depth's median and spread of the kept models' Vs;
- the median model, the kept model nearest the ensemble (least mean squared difference of the
  logarithm of Vs over the depths): a model the chains kept, which fits as they do, where the
  median of each layer's values would glue different models' layers together;
- the best model, the least misfit of every model the chains visited;
- the smooth best and median, their layers' steps eased (VelocityModel.smoothed).

An inversion runs in parts (inversion_parts): the free layering's chains each on its own,
the fixed layering's chains as one, as DREAM's chains propose from each other's states. A part
runs in any process; inversion_result makes the models of the parts' outputs. inversion_mcmc
runs the parts itself; a caller inverting many windows runs all their parts on whichever of its
workers is free (sigpipe.runs.scheduling).
"""

import math
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import sigpipe_core
from pydantic import Field

from sigpipe.base.inversion import InversionResult, LayeredSamples
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.objects.inversion import (
    HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO,
    SAVE_EVERY,
    AnyPrior,
    FixedLayers,
    FreeLayers,
    Sampling,
)
from sigpipe.objects.model import Array, Model
from sigpipe.objects.velocity_model import VelocityModel
from sigpipe.workers import one_thread_each

from . import dream, transdimensional
from .data import HALF_SPACE_M, CoreCurve, Curve, core_curves, curves_of

# The free layering's tempered copies of each chain, and the hottest one's temperature.
TEMPERATURE_COUNT = 5
MAX_TEMPERATURE = 100.0
# The medians' distance is measured every so many rows of the depth grid.
_EVERY = 10


class _Run(Model):
    """What either sampler kept, in one form."""

    profiles: LayeredSamples
    samples: dict[str, Array]
    rms: Array
    best: tuple[Array, Array]  # interfaces' depths, layers' Vs
    acceptance: tuple[float, ...]
    steps: dict[str, float]
    log: str
    # The layers chosen by the data: each move's acceptance and the exchanges between tempered
    # copies, %, the medians of the chains.
    moves: dict[str, float] = Field(default_factory=dict)
    exchanges: float | None = None


# What a part of an inversion gives: a chain of the free layering, or the fixed layering's chains.
type Ran = transdimensional.Chain | dream.Sampled


class InversionParts(Model):
    """An inversion before its chains ran: its `parts`, each run on its own, called without
    arguments, in this process or pickled to another, and what inversion_result needs to make the
    models of their outputs."""

    prior: AnyPrior  # the free layering's bounds found from the curves
    sampling: Sampling
    picked: tuple[DispersionCurve, ...]
    position: Coordinate
    depth_step: float
    parts: tuple[Callable[[], Ran], ...]
    # A part's expected time, relative to other inversions' parts: the forward models it
    # computes, its curves' points at each iteration of each of its chains or tempered copies.
    cost: float


def inversion_mcmc(
    dispersion_curves: Sequence[DispersionCurve],
    position: Coordinate,
    *,
    prior: AnyPrior = FreeLayers(),
    sampling: Sampling = Sampling(),
    depth_step: float = 0.01,
    chain_jobs: int = 1,
    seed: int | None = None,
) -> InversionResult:
    """The layered Vs models that fit `dispersion_curves`, sampled by Markov chains: one curve of
    each wave, velocity type and mode (ValueError for a kind given twice), each predicted as its
    own kind.

    `prior`: the layers the data choose within bounds, or those given, the Vs drop allowed and the
    Vp/Vs ratio Vp and density follow Vs by; `sampling`: the chains' effort. The free layering's
    chains run in `chain_jobs` processes (1: one after the other, in this process, as when a
    caller already runs windows in parallel); the fixed layering's run together in this one. The
    smooth and ensemble models are sampled every `depth_step` metres. `seed` makes a run
    repeatable.
    """
    parts = inversion_parts(
        dispersion_curves,
        position,
        prior=prior,
        sampling=sampling,
        depth_step=depth_step,
        seed=seed,
    )
    return inversion_result(parts, run_parts(parts.parts, chain_jobs))


def inversion_parts(
    dispersion_curves: Sequence[DispersionCurve],
    position: Coordinate,
    *,
    prior: AnyPrior = FreeLayers(),
    sampling: Sampling = Sampling(),
    depth_step: float = 0.01,
    seed: int | None = None,
) -> InversionParts:
    """inversion_mcmc's inversion before its chains run, for a caller that runs its parts where
    it chooses, then hands their outputs to inversion_result: the bounds the free layering leaves
    out found from the curves, as inversion_mcmc does. The parts of a `seed` run the chains
    inversion_mcmc runs with it."""
    if prior.compressional_to_shear_ratio > HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO:
        warnings.warn(
            f"Vp/Vs {prior.compressional_to_shear_ratio:g} is above "
            f"{HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO:g}: modes may be misidentified.",
            UserWarning,
            stacklevel=2,
        )
    picked = tuple(dispersion_curves)
    curves = curves_of(picked)
    seeds = np.random.SeedSequence(seed).generate_state(sampling.chain_count + 1).tolist()
    parts: tuple[Callable[[], Ran], ...]
    if isinstance(prior, FixedLayers):
        problem = _problem(prior, curves)
        parts = (partial(dream.sample, problem, _dream_settings(sampling), seeds[0]),)
        copies = sampling.chain_count
    else:
        prior = prior.resolved(
            np.concatenate([curve.frequencies for curve in picked]),
            np.concatenate([curve.velocities for curve in picked]),
        )
        space = _space(prior, curves)
        chain_settings = _chain_settings(sampling)
        parts = tuple(
            partial(transdimensional.run_chain, space, chain_settings, chain_seed)
            for chain_seed in seeds[1:]
        )
        copies = TEMPERATURE_COUNT
    points = sum(curve.velocities.size for curve in curves)
    return InversionParts(
        prior=prior,
        sampling=sampling,
        picked=picked,
        position=position,
        depth_step=depth_step,
        parts=parts,
        cost=float(sampling.iteration_count * copies * points),
    )


def run_parts(parts: Sequence[Callable[[], Ran]], chain_jobs: int = 1) -> list[Ran]:
    """`parts`' outputs, in their order, run in `chain_jobs` processes (1: one after the other,
    in this process)."""
    if chain_jobs < 1:
        raise ValueError(f"chain_jobs must be at least 1, not {chain_jobs}")
    jobs = min(chain_jobs, len(parts))
    if jobs > 1:
        one_thread_each()  # each part's process a core
        with ProcessPoolExecutor(jobs) as executor:
            futures = [executor.submit(part) for part in parts]
            return [future.result() for future in futures]
    return [part() for part in parts]


def inversion_result(parts: InversionParts, ran: Sequence[Ran]) -> InversionResult:
    """The models made of the outputs of `parts`' parts, in their order."""
    if len(ran) != len(parts.parts):
        raise ValueError(f"One output for each of the {len(parts.parts)} parts, not {len(ran)}")
    prior, sampling = parts.prior, parts.sampling
    if isinstance(prior, FixedLayers):
        (sampled,) = ran
        if not isinstance(sampled, dream.Sampled):
            raise TypeError(f"The fixed layering's chains ran as one, not as {type(sampled)}")
        problem = _problem(prior, curves_of(parts.picked))
        run = _fixed(prior, sampling, problem, sampled)
    else:
        chains = [chain for chain in ran if isinstance(chain, transdimensional.Chain)]
        if len(chains) != len(ran):
            raise TypeError("The free layering's parts are its chains, one each")
        run = _free(prior, sampling, chains)
    return _result(prior, sampling, run, parts.picked, parts.depth_step, parts.position)


def _problem(prior: FixedLayers, curves: tuple[Curve, ...]) -> dream.Problem:
    """The layers given: the values sampled, their priors, and the values fixed."""
    fixed = prior.fixed_values()
    bounds = {
        f"vs{place}": (layer.min_shear_velocity, layer.max_shear_velocity)
        for place, layer in enumerate(prior.layers, 1)
    } | {
        f"thick{place}": layer.thickness_bounds for place, layer in enumerate(prior.layers[:-1], 1)
    }
    bounds = {name: bound for name, bound in bounds.items() if name not in fixed}
    return dream.Problem(
        curves=curves,
        names=tuple(bounds),
        min_values=np.array([min_value for min_value, _ in bounds.values()]),
        max_values=np.array([max_value for _, max_value in bounds.values()]),
        fixed=fixed,
        layer_count=len(prior.layers),
        compressional_to_shear_ratio=prior.compressional_to_shear_ratio,
        min_shear_velocity_ratio=prior.min_shear_velocity_ratio,
    )


def _dream_settings(sampling: Sampling) -> dream.Settings:
    return dream.Settings(
        iteration_count=sampling.iteration_count,
        burn_in_count=sampling.burn_in_count,
        save_every=SAVE_EVERY,
        chain_count=sampling.chain_count,
    )


def _fixed(
    prior: FixedLayers, sampling: Sampling, problem: dream.Problem, sampled: dream.Sampled
) -> _Run:
    """The layers given, sampled together by DREAM(ZS): what its chains kept."""
    layer_count = len(prior.layers)
    values = np.concatenate([chain.values for chain in sampled.chains])
    layered = [problem.layers(row) for row in values]
    thicknesses = np.array([model_thicknesses for model_thicknesses, _ in layered])
    shear_velocities = np.array([model_velocities for _, model_velocities in layered])
    samples = {f"vs{i + 1}": shear_velocities[:, i] for i in range(layer_count)}
    samples |= {f"thick{i + 1}": thicknesses[:, i] for i in range(layer_count - 1)}
    samples["noise"] = np.concatenate([chain.noise_factors for chain in sampled.chains])
    best_thicknesses, best_shear_velocities = problem.layers(sampled.best_values)
    acceptance = tuple(
        round(100 * chain.accepted / max(chain.proposed, 1), 2) for chain in sampled.chains
    )
    steps = np.mean([chain.steps for chain in sampled.chains], axis=0)
    log = (
        f"DREAM(ZS), {sampling.chain_count} chains of {_grouped(sampling.iteration_count)} "
        f"iterations ({_grouped(sampling.burn_in_count)} burn-in), {layer_count} layers given; "
        f"acceptance {', '.join(f'{rate:g} %' for rate in acceptance)}; crossover "
        f"probabilities "
        f"{', '.join(f'{probability:.2f}' for probability in sampled.crossover_probabilities)}; "
        "noise factor, "
        f"median {float(np.median(samples['noise'])):.3g}.\n"
    )
    return _Run(
        profiles=LayeredSamples(
            depths=np.cumsum(thicknesses[:, :-1], axis=1),
            vs=shear_velocities,
            n_chains=sampling.chain_count,
        ),
        samples=samples,
        rms=np.concatenate([chain.rms for chain in sampled.chains]),
        best=(np.cumsum(best_thicknesses[:-1]), best_shear_velocities),
        acceptance=acceptance,
        steps={
            name: round(float(step), 4) for name, step in zip(problem.names, steps, strict=True)
        },
        log=log,
    )


def _space(prior: FreeLayers, curves: tuple[Curve, ...]) -> transdimensional.Space:
    """The layers chosen by the data: the data and the priors (`prior` resolved)."""
    assert prior.min_shear_velocity is not None and prior.max_shear_velocity is not None
    assert prior.min_depth is not None and prior.max_depth is not None
    return transdimensional.Space(
        curves=curves,
        min_shear_velocity=prior.min_shear_velocity,
        max_shear_velocity=prior.max_shear_velocity,
        min_depth=prior.min_depth,
        max_depth=prior.max_depth,
        max_layer_count=prior.max_layer_count,
        min_shear_velocity_ratio=prior.min_shear_velocity_ratio,
        compressional_to_shear_ratio=prior.compressional_to_shear_ratio,
    )


def _chain_settings(sampling: Sampling) -> transdimensional.Settings:
    return transdimensional.Settings(
        iteration_count=sampling.iteration_count,
        burn_in_count=sampling.burn_in_count,
        save_every=SAVE_EVERY,
        temperature_count=TEMPERATURE_COUNT,
        max_temperature=MAX_TEMPERATURE,
    )


def _free(prior: FreeLayers, sampling: Sampling, chains: Sequence[transdimensional.Chain]) -> _Run:
    """The layers chosen by the data: what its reversible-jump chains (one each, and its
    tempered copies) kept."""
    best = min(chains, key=lambda chain: chain.best_misfit)
    layer_counts = np.concatenate([chain.layer_counts for chain in chains])
    noise_factors = np.concatenate([chain.noise_factors for chain in chains])
    lines = [
        f"Transdimensional, {sampling.chain_count} chains of "
        f"{_grouped(sampling.iteration_count)} iterations ({_grouped(sampling.burn_in_count)} "
        f"burn-in), each with {TEMPERATURE_COUNT - 1} hotter copies up to {MAX_TEMPERATURE:g}; "
        f"Vs {prior.min_shear_velocity:g}-{prior.max_shear_velocity:g} m/s, interfaces "
        f"{prior.min_depth:g}-{prior.max_depth:g} m, at most {prior.max_layer_count} layers."
    ]
    lines += [
        f"Chain {i + 1}: acceptance {chain.accepted:g} % "
        f"({', '.join(f'{move} {rate:g} %' for move, rate in chain.acceptance.items())}), "
        f"exchanges {chain.exchanges:g} %."
        for i, chain in enumerate(chains)
    ]
    counts = np.bincount(layer_counts, minlength=prior.max_layer_count + 1)[1:]
    lines.append(
        "Layers kept: "
        + ", ".join(
            f"{layer_count} in {100 * count / layer_counts.size:.0f} %"
            for layer_count, count in enumerate(counts, 1)
            if count
        )
        + f"; noise factor, median {float(np.median(noise_factors)):.3g}."
    )
    return _Run(
        profiles=LayeredSamples(
            depths=np.concatenate([chain.depths for chain in chains]),
            vs=np.concatenate([chain.shear_velocities for chain in chains]),
            n_chains=sampling.chain_count,
        ),
        samples={"layers": layer_counts.astype(float), "noise": noise_factors},
        rms=np.concatenate([chain.rms for chain in chains]),
        best=(best.best_depths, best.best_shear_velocities),
        acceptance=tuple(chain.accepted for chain in chains),
        # Each move's step as it ran after the burn-in (in the logarithm of the values moved).
        steps={
            move: round(float(np.median([chain.steps[move] for chain in chains])), 4)
            for move in chains[0].steps
        },
        log="\n".join(lines) + "\n",
        moves={
            move: round(float(np.median([chain.acceptance[move] for chain in chains])), 1)
            for move in chains[0].acceptance
        },
        exchanges=round(float(np.median([chain.exchanges for chain in chains])), 1),
    )


def _result(
    prior: AnyPrior,
    sampling: Sampling,
    run: _Run,
    picked: Sequence[DispersionCurve],
    depth_step: float,
    position: Coordinate,
) -> InversionResult:
    """The models the kept ones make, and each one's curves at the picked frequencies."""
    compressional_to_shear_ratio = prior.compressional_to_shear_ratio
    bottom = prior.bottom
    rows = int(np.ceil(bottom / depth_step))
    grid = (np.arange(rows) + 0.5) * depth_step
    rasters = run.profiles.at(grid)  # models x depths
    median_shear_velocities = np.median(rasters, axis=0)
    spread = np.std(rasters, axis=0)
    ensemble = VelocityModel.from_shear_velocities(
        np.full(rows, depth_step),
        median_shear_velocities,
        compressional_to_shear_ratio,
        shear_velocity_stds=spread,
        position=position,
    )
    coarse = np.log(rasters[:, ::_EVERY])
    nearest = int(
        np.argmin(np.mean((coarse - np.log(median_shear_velocities[::_EVERY])) ** 2, axis=1))
    )
    median = _layered(
        *run.profiles.model(nearest), spread, grid, bottom, compressional_to_shear_ratio, position
    )
    best = _layered(*run.best, spread, grid, bottom, compressional_to_shear_ratio, position)

    full = curves_of(picked, max_points=None)
    core = core_curves(full)
    predictions = [
        _predicted(core, run.profiles, index, compressional_to_shear_ratio)
        for index in range(len(run.rms))
    ]
    predicted_velocities = tuple(
        np.array(
            [
                prediction[curve_index][curve.order]
                if prediction is not None
                else np.full(curve.order.size, np.nan)
                for prediction in predictions
            ]
        )
        for curve_index, curve in enumerate(full)
    )

    return InversionResult(
        best=best,
        smooth_best=best.smoothed(depth_step, bottom),
        median=median,
        smooth_median=median.smoothed(depth_step, bottom),
        ensemble=ensemble,
        n_layers=median.layer_count,
        samples=run.samples,
        misfits=run.rms,
        predicted_velocities=predicted_velocities,
        log=run.log,
        profiles=run.profiles,
        steps=run.steps,
        acceptance=run.acceptance,
        moves=run.moves,
        exchanges=run.exchanges,
        prior=prior,
        sampling=sampling,
    )


def _layered(
    depths: np.ndarray,
    shear_velocities: np.ndarray,
    spread: np.ndarray,
    grid: np.ndarray,
    bottom: float,
    compressional_to_shear_ratio: float,
    position: Coordinate,
) -> VelocityModel:
    """A layered model, each layer's spread the ensemble's mean spread over its depths; the
    half-space drawn half way down to `bottom`, as the smoothing extends it."""
    tops = np.concatenate(([0.0], depths))
    thicknesses = np.diff(np.append(tops, bottom))
    thicknesses[-1] = max((bottom - float(tops[-1])) / 2, float(grid[1] - grid[0]))
    below = np.append(tops[1:], math.inf)
    shear_velocity_stds = np.array(
        [
            float(np.mean(spread[(grid >= top) & (grid < base)]))
            if np.any((grid >= top) & (grid < base))
            else 0.0
            for top, base in zip(tops, below, strict=True)
        ]
    )
    return VelocityModel.from_shear_velocities(
        thicknesses,
        shear_velocities,
        compressional_to_shear_ratio,
        shear_velocity_stds=shear_velocity_stds,
        position=position,
    )


def _predicted(
    curves: list[CoreCurve],
    profiles: LayeredSamples,
    index: int,
    compressional_to_shear_ratio: float,
) -> list[np.ndarray] | None:
    """Each curve's velocities (by increasing period) for kept model `index`, its half-space
    drawn HALF_SPACE_M deep, by the samplers' forward model; None where a curve's mode or mode 0
    does not exist over its periods."""
    depths, shear_velocities = profiles.model(index)
    thicknesses = np.append(np.diff(np.concatenate(([0.0], depths))), HALF_SPACE_M)
    return sigpipe_core.predicted_velocities(
        curves, thicknesses, shear_velocities, compressional_to_shear_ratio
    )


def _grouped(value: int) -> str:
    """A whole number as SI writes it: 2500, 12 500 (a narrow space from five digits on)."""
    text = f"{value:,}"
    return text.replace(",", "\u202f" if abs(value) >= 10_000 else "")
