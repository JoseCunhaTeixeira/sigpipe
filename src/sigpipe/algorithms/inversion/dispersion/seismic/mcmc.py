"""The seismic inversion: layered Vs models sampled against picked dispersion curves, one of each
wave (Rayleigh or Love), velocity type (phase or group) and mode, each predicted as its own kind,
the layers chosen by the data (transdimensional.py) or given (dream.py), and the models it keeps.

Both samplers keep models as layers (sigpipe.objects.inversion.inversion.KeptModels). From them:
- the ensemble model, each depth's median and spread of the kept models' Vs;
- the median model, the kept model nearest the ensemble (least mean squared difference of the
  logarithm of Vs over the depths): a model the chains kept, which fits as they do, where the
  median of each layer's values would glue different models' layers together;
- the best model, the least chi-square (its squared residuals over the uncertainties, summed) of
  every model the chains visited;
- the smooth best and median, their layers' steps eased (smoothed_column);
- each model's curves at the observed frequencies, and the spreads of the kept models' curves and
  shear velocities.

An inversion runs in parts (inversion_parts): the free layering's chains each on its own,
the fixed layering's chains as one, as DREAM's chains propose from each other's states. A part
runs in any process; inversion_result makes the models of the parts' outputs. inversion_mcmc
runs the parts itself; a caller inverting many windows runs all their parts on whichever of its
workers is free (sigpipe.running.scheduling).
"""

import math
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import sigpipe_core
from pydantic import Field

from sigpipe.algorithms.forward.dispersion.seismic import mode_curve
from sigpipe.algorithms.grounds.columns.smoothing import smoothed_column
from sigpipe.algorithms.inversion.dispersion.seismic.free_layers import resolve_free_layers
from sigpipe.algorithms.inversion.dispersion.seismic.posterior import (
    by_depth,
    by_model,
    dispersion_spread,
    shear_velocity_spread,
)
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.grounds.velocity_model import (
    HALF_SPACE_THICKNESS_M,
    VelocityModel,
    cell_count,
)
from sigpipe.objects.inversion.inversion import (
    HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO,
    MODEL_DEPTH_STEP_M,
    MODEL_NAMES,
    SAVE_EVERY,
    AnyPrior,
    FixedLayers,
    FreeLayers,
    InversionResult,
    KeptModels,
    ModelName,
    Sampling,
)
from sigpipe.objects.model import Array, Model
from sigpipe.running.workers import one_thread_each

from . import dream, transdimensional
from .curves import CoreCurve, Curve, core_curves, curves_of

# The free layering's tempered copies of each chain, and the hottest one's temperature.
TEMPERATURE_COUNT = 5
MAX_TEMPERATURE = 100.0
# The medians' distance is measured every so many rows of the depth grid.
_EVERY = 10


class _Run(Model):
    """What either sampler kept, in one form."""

    kept_models: KeptModels
    best: tuple[Array, Array]  # interfaces' depths, layers' Vs
    acceptance_fractions: tuple[float, ...]
    step_sizes: dict[str, float]
    # The layers chosen by the data: each move's acceptance and the exchanges between tempered
    # copies, the medians of the chains.
    move_acceptance_fractions: dict[str, float] = Field(default_factory=dict)
    exchange_fraction: float | None = None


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
    depth_step_m: float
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
    depth_step_m: float = MODEL_DEPTH_STEP_M,
    chain_jobs: int = 1,
    seed: int | None = None,
) -> InversionResult:
    """The layered Vs models that fit `dispersion_curves`, sampled by Markov chains: one curve of
    each wave, velocity type and mode (ValueError for a kind given twice), each predicted as its
    own kind.

    `prior`: the layers the data choose within bounds, or those given, the Vs drop allowed and the
    Vp/Vs ratio Vp follows Vs by (the densities, which a curve does not tell, none: the columns
    hold none); `sampling`: the chains' effort. The free layering's
    chains run in `chain_jobs` processes (1: one after the other, in this process, as when a
    caller already runs windows in parallel); the fixed layering's run together in this one. The
    smooth and ensemble models are sampled every `depth_step_m` metres. `seed` makes a run
    repeatable.
    """
    parts = inversion_parts(
        dispersion_curves,
        position,
        prior=prior,
        sampling=sampling,
        depth_step_m=depth_step_m,
        seed=seed,
    )
    return inversion_result(parts, run_parts(parts.parts, chain_jobs))


def inversion_parts(
    dispersion_curves: Sequence[DispersionCurve],
    position: Coordinate,
    *,
    prior: AnyPrior = FreeLayers(),
    sampling: Sampling = Sampling(),
    depth_step_m: float = MODEL_DEPTH_STEP_M,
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
        prior = resolve_free_layers(
            prior,
            np.concatenate([curve.frequencies_hz for curve in picked]),
            np.concatenate([curve.velocities_m_per_s for curve in picked]),
        )
        space = _space(prior, curves)
        chain_settings = _chain_settings(sampling)
        parts = tuple(
            partial(transdimensional.run_chain, space, chain_settings, chain_seed)
            for chain_seed in seeds[1:]
        )
        copies = TEMPERATURE_COUNT
    points = sum(curve.velocities_m_per_s.size for curve in curves)
    return InversionParts(
        prior=prior,
        sampling=sampling,
        picked=picked,
        position=position,
        depth_step_m=depth_step_m,
        parts=parts,
        cost=float(sampling.iteration_count * copies * points),
    )


def run_parts(parts: Sequence[Callable[[], Ran]], chain_jobs: int = 1) -> list[Ran]:
    """`parts`' outputs, in their order, run in `chain_jobs` processes (1: one after the other,
    in this process)."""
    if chain_jobs < 1:
        raise ValueError(f"chain_jobs must be at least 1. Got {chain_jobs}.")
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
        raise ValueError(
            f"There must be one output for each of the {len(parts.parts)} parts. Got {len(ran)}."
        )
    prior, sampling = parts.prior, parts.sampling
    if isinstance(prior, FixedLayers):
        (sampled,) = ran
        if not isinstance(sampled, dream.Sampled):
            raise TypeError(
                f"The fixed layering's chains must run as one part. Got {type(sampled)}."
            )
        problem = _problem(prior, curves_of(parts.picked))
        run = _fixed(sampling, problem, sampled)
    else:
        chains = [chain for chain in ran if isinstance(chain, transdimensional.Chain)]
        if len(chains) != len(ran):
            raise TypeError("Each part of the free layering must be one chain.")
        run = _free(sampling, chains)
    return _result(prior, sampling, run, parts.picked, parts.depth_step_m, parts.position)


def _problem(prior: FixedLayers, curves: tuple[Curve, ...]) -> dream.Problem:
    """The layers given: the values sampled, their priors, and the values fixed."""
    fixed = prior.fixed_values()
    bounds = {name: bound for name, bound in prior.bounds().items() if name not in fixed}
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
        burn_in_count=sampling.discarded_count,
        save_every=SAVE_EVERY,
        chain_count=sampling.chain_count,
    )


def _fixed(sampling: Sampling, problem: dream.Problem, sampled: dream.Sampled) -> _Run:
    """The layers given, sampled together by DREAM(ZS): what its chains kept."""
    values = np.concatenate([chain.values for chain in sampled.chains])
    layered = [problem.layers(row) for row in values]
    thicknesses_m = np.array([model_thicknesses_m for model_thicknesses_m, _ in layered])
    best_thicknesses_m, best_shear_velocities_m_per_s = problem.layers(sampled.best_values)
    steps = np.mean([chain.steps for chain in sampled.chains], axis=0)
    return _Run(
        kept_models=KeptModels(
            interface_depths_m=np.cumsum(thicknesses_m[:, :-1], axis=1),
            shear_velocities_m_per_s=np.array(
                [model_velocities_m_per_s for _, model_velocities_m_per_s in layered]
            ),
            noise_factors=np.concatenate([chain.noise_factors for chain in sampled.chains]),
            rms_m_per_s=np.concatenate([chain.rms_m_per_s for chain in sampled.chains]),
            chain_count=sampling.chain_count,
        ),
        best=(np.cumsum(best_thicknesses_m[:-1]), best_shear_velocities_m_per_s),
        acceptance_fractions=tuple(
            round(chain.accepted / max(chain.proposed, 1), 4) for chain in sampled.chains
        ),
        step_sizes={name: _step(step) for name, step in zip(problem.names, steps, strict=True)},
    )


def _space(prior: FreeLayers, curves: tuple[Curve, ...]) -> transdimensional.Space:
    """The layers chosen by the data: the data and the priors (`prior` resolved)."""
    assert (
        prior.min_shear_velocity_m_per_s is not None
        and prior.max_shear_velocity_m_per_s is not None
    )
    assert prior.min_depth_m is not None and prior.max_depth_m is not None
    return transdimensional.Space(
        curves=curves,
        min_shear_velocity_m_per_s=prior.min_shear_velocity_m_per_s,
        max_shear_velocity_m_per_s=prior.max_shear_velocity_m_per_s,
        min_depth_m=prior.min_depth_m,
        max_depth_m=prior.max_depth_m,
        max_layer_count=prior.max_layer_count,
        min_shear_velocity_ratio=prior.min_shear_velocity_ratio,
        compressional_to_shear_ratio=prior.compressional_to_shear_ratio,
    )


def _chain_settings(sampling: Sampling) -> transdimensional.Settings:
    return transdimensional.Settings(
        iteration_count=sampling.iteration_count,
        burn_in_count=sampling.discarded_count,
        save_every=SAVE_EVERY,
        temperature_count=TEMPERATURE_COUNT,
        max_temperature=MAX_TEMPERATURE,
    )


def _free(sampling: Sampling, chains: Sequence[transdimensional.Chain]) -> _Run:
    """The layers chosen by the data: what its reversible-jump chains (one each, and its
    tempered copies) kept."""
    best = min(chains, key=lambda chain: chain.best_chi_square)
    return _Run(
        kept_models=KeptModels(
            interface_depths_m=np.concatenate([chain.depths_m for chain in chains]),
            shear_velocities_m_per_s=np.concatenate(
                [chain.shear_velocities_m_per_s for chain in chains]
            ),
            noise_factors=np.concatenate([chain.noise_factors for chain in chains]),
            rms_m_per_s=np.concatenate([chain.rms_m_per_s for chain in chains]),
            chain_count=sampling.chain_count,
        ),
        best=(best.best_depths_m, best.best_shear_velocities_m_per_s),
        acceptance_fractions=tuple(chain.accepted_fraction for chain in chains),
        # Each move's step as it ran after the burn-in (in the logarithm of the values moved).
        step_sizes={
            move: _step(float(np.median([chain.steps[move] for chain in chains])))
            for move in chains[0].steps
        },
        move_acceptance_fractions={
            move: round(
                float(np.median([chain.move_acceptance_fractions[move] for chain in chains])), 3
            )
            for move in chains[0].move_acceptance_fractions
        },
        exchange_fraction=round(float(np.median([chain.exchange_fraction for chain in chains])), 3),
    )


def _result(
    prior: AnyPrior,
    sampling: Sampling,
    run: _Run,
    picked: Sequence[DispersionCurve],
    depth_step_m: float,
    position: Coordinate,
) -> InversionResult:
    """The models the kept ones make, each one's curves at the picked frequencies, and the
    spreads of the kept models' curves and shear velocities."""
    compressional_to_shear_ratio = prior.compressional_to_shear_ratio
    bottom_depth_m = prior.bottom_depth_m
    kept_models = run.kept_models
    rows = cell_count(bottom_depth_m, depth_step_m)
    grid_m = (np.arange(rows) + 0.5) * depth_step_m
    median_shear_velocities_m_per_s, spread_m_per_s = by_depth(
        kept_models,
        grid_m,
        lambda block: np.stack((np.median(block, axis=0), np.std(block, axis=0))),
    )
    ensemble = VelocityModel(
        thicknesses_m=np.full(rows, depth_step_m),
        shear_velocities_m_per_s=median_shear_velocities_m_per_s,
        compressional_velocities_m_per_s=compressional_to_shear_ratio
        * median_shear_velocities_m_per_s,
        shear_velocity_stds_m_per_s=spread_m_per_s,
        position=position,
    )
    log_medians = np.log(median_shear_velocities_m_per_s[::_EVERY])
    nearest = int(
        np.argmin(
            by_model(
                kept_models,
                grid_m[::_EVERY],
                lambda block: np.mean((np.log(block) - log_medians) ** 2, axis=1),
            )
        )
    )
    median = _layered(
        *kept_models.layers(nearest),
        kept_models,
        spread_m_per_s,
        grid_m,
        bottom_depth_m,
        compressional_to_shear_ratio,
        position,
    )
    best = _layered(
        *run.best,
        kept_models,
        spread_m_per_s,
        grid_m,
        bottom_depth_m,
        compressional_to_shear_ratio,
        position,
    )
    models: dict[ModelName, VelocityModel] = {
        "best": best,
        "smooth_best": smoothed_column(best, depth_step_m, bottom_depth_m),
        "median": median,
        "smooth_median": smoothed_column(median, depth_step_m, bottom_depth_m),
        "ensemble": ensemble,
    }

    # Each kept model's curves at the picks, by the samplers' forward model: their spread.
    full = curves_of(picked, max_point_count=None)
    core = core_curves(full)
    predictions = [
        _predicted(core, kept_models, index, compressional_to_shear_ratio)
        for index in range(kept_models.rms_m_per_s.size)
    ]
    dispersion_spreads = tuple(
        dispersion_spread(
            observed,
            np.array(
                [
                    prediction[curve_index][curve.order]
                    if prediction is not None
                    else np.full(curve.order.size, np.nan)
                    for prediction in predictions
                ]
            ),
        )
        for curve_index, (observed, curve) in enumerate(zip(picked, full, strict=True))
    )

    return InversionResult(
        observed_curves=tuple(picked),
        prior=prior,
        sampling=sampling,
        models=models,
        predicted_curves={name: _model_curves(models[name], picked) for name in MODEL_NAMES},
        kept_models=kept_models,
        dispersion_spreads=dispersion_spreads,
        shear_velocity_spread=shear_velocity_spread(kept_models, bottom_depth_m),
        acceptance_fractions=run.acceptance_fractions,
        move_acceptance_fractions=run.move_acceptance_fractions,
        exchange_fraction=run.exchange_fraction,
        step_sizes=run.step_sizes,
    )


def _model_curves(
    model: VelocityModel, observed_curves: Sequence[DispersionCurve]
) -> tuple[DispersionCurve, ...]:
    """`model`'s curves, of its own columns, found as the samplers found theirs (their located
    roots): each observed curve's mode, wave and velocity type at its frequencies, where the mode
    exists; none for a mode it does not hold."""
    curves = (
        mode_curve(
            model,
            observed.frequencies_hz,
            wave_type=observed.wave_type,
            velocity_type=observed.velocity_type,
            mode=observed.mode,
            method="located",
        )
        for observed in observed_curves
    )
    return tuple(curve for curve in curves if curve is not None)


def _layered(
    depths_m: np.ndarray,
    shear_velocities_m_per_s: np.ndarray,
    kept_models: KeptModels,
    spread_m_per_s: np.ndarray,
    grid_m: np.ndarray,
    bottom_depth_m: float,
    compressional_to_shear_ratio: float,
    position: Coordinate,
) -> VelocityModel:
    """A layered model, each layer's spread the ensemble's mean spread over its depths
    (`spread_m_per_s`, the kept models' at `grid_m`), a layer holding none of them (thinner
    than the grid's step) the kept models' at its middle; the half-space drawn half way down to
    `bottom_depth_m`, as the smoothing extends it."""
    tops_m = np.concatenate(([0.0], depths_m))
    thicknesses_m = np.diff(np.append(tops_m, bottom_depth_m))
    thicknesses_m[-1] = max((bottom_depth_m - float(tops_m[-1])) / 2, float(grid_m[1] - grid_m[0]))
    below = np.append(tops_m[1:], math.inf)
    spreads_m_per_s: list[float] = []
    for top_m, base_m, middle_m in zip(tops_m, below, tops_m + thicknesses_m / 2, strict=True):
        inside = (grid_m >= top_m) & (grid_m < base_m)
        spreads_m_per_s.append(
            float(np.mean(spread_m_per_s[inside]))
            if inside.any()
            else float(np.std(kept_models.at(np.array([middle_m]))))
        )
    shear_velocity_stds_m_per_s = np.array(spreads_m_per_s)
    return VelocityModel(
        thicknesses_m=thicknesses_m,
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        compressional_velocities_m_per_s=compressional_to_shear_ratio * shear_velocities_m_per_s,
        shear_velocity_stds_m_per_s=shear_velocity_stds_m_per_s,
        position=position,
    )


def _predicted(
    curves: list[CoreCurve],
    kept_models: KeptModels,
    index: int,
    compressional_to_shear_ratio: float,
) -> list[np.ndarray] | None:
    """Each curve's velocities (by increasing period) for kept model `index`, its half-space
    drawn HALF_SPACE_THICKNESS_M deep, by the samplers' forward model; None where a curve's mode or
    mode 0 does not exist over its periods."""
    depths_m, shear_velocities_m_per_s = kept_models.layers(index)
    thicknesses_m = np.append(np.diff(np.concatenate(([0.0], depths_m))), HALF_SPACE_THICKNESS_M)
    return sigpipe_core.predicted_velocities(
        curves, thicknesses_m, shear_velocities_m_per_s, compressional_to_shear_ratio
    )


def _step(value: float) -> float:
    """A move's step to 3 significant digits: never rounded to 0."""
    return float(f"{value:.3g}")
