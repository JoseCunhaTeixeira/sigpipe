"""Layered Vs models whose number of layers the data choose: reversible-jump Markov chains
(Green 1995; for surface waves, Bodin et al. 2012), with parallel tempering.

The model: k layers (1 to `max_layer_count`, the half-space included), their interfaces' depths
and each layer's Vs, and the noise factor of the picks' uncertainties (curves.py). The priors:

- k uniform, the models breaking a constraint below then left out: the constraints remove a
  growing fraction of the models as layers are added, a parsimony on top of the data's own (made
  uniform over the models allowed instead, the prior on the count favours as many layers as
  allowed: each constraint's toll outweighs the Occam factor of a new layer);
- the interfaces uniform in the logarithm of depth, between `min_depth_m` and `max_depth_m`: a
  shallow interface as likely as a deep one relative to its depth, as the wavelengths resolve
  them; a layer at least `MIN_THICKNESS_RATIO` of its top's depth thick;
- each Vs uniform in its logarithm between `min_shear_velocity_m_per_s` and
  `max_shear_velocity_m_per_s`, each at least `min_shear_velocity_ratio` of the one above it;
- the noise factor uniform in its logarithm (curves.NOISE_BOUNDS).

A chain moves by births (an interface anywhere, the new layer's Vs near the one it splits from)
and deaths (the reverse), an interface's or a layer's own move, an interface drawn anew between
its neighbours (between two places the data leave it, at once), a shift of every Vs together or
a stretch of every depth together (the trade-offs of depth and velocity), and the noise
factor's move; each move accepted with its exact ratio. Hotter copies of each chain, whose
likelihood is flattened, cross between the posterior's modes and exchange models with it
(parallel tempering). The steps adapt during the burn-in, then stay.

The chains run in sigpipe-core (Rust, core/src/transdimensional.rs), which holds the moves'
probabilities (birth and death 0.12 each, an interface's step 0.15, an interface anywhere 0.06,
a Vs 0.29, the noise factor 0.08, every Vs and every depth 0.09 each), a new layer's Vs spread
(0.25 on the logarithm) and the acceptance the steps aim at (0.3). A seed gives the same chain
from run to run.

References:
- Green, P. J. (1995). Reversible jump Markov chain Monte Carlo computation and Bayesian model
  determination. Biometrika, 82(4), 711-732. https://doi.org/10.1093/biomet/82.4.711
- Bodin, T., Sambridge, M., Tkalcic, H., Arroucau, P., Gallagher, K., & Rawlinson, N. (2012).
  Transdimensional inversion of receiver functions and surface wave dispersion. Journal of
  Geophysical Research: Solid Earth, 117, B02301. https://doi.org/10.1029/2011JB008560
- Earl, D. J., & Deem, M. W. (2005). Parallel tempering: Theory, applications, and new
  perspectives. Physical Chemistry Chemical Physics, 7(23), 3910-3916.
  https://doi.org/10.1039/B509983H
"""

import math
from collections.abc import Mapping
from typing import Annotated

import sigpipe_core

from sigpipe.objects.inversion.inversion import FreeLayers
from sigpipe.objects.model import Array, Model, array_schema

from .curves import NOISE_BOUNDS, Curve, core_curves

# A layer is at least this fraction of its top's depth thick (a gap in the logarithm of depth).
MIN_THICKNESS_RATIO = 0.15
# The parameter each move whose step adapts moves (sigpipe-core's Steps): a layer's Vs or every
# Vs together, an interface's depth or every depth together, the noise factor.
STEPPED_PARAMETERS = {
    "shear_velocity": "shear_velocity",
    "shift": "shear_velocity",
    "interface": "depth",
    "stretch": "depth",
    "noise_factor": "noise_factor",
}


def whole_range_moves(prior: FreeLayers, steps: Mapping[str, float]) -> tuple[str, ...]:
    """The moves whose step (`steps`, in the logarithm of the value moved, as the chains ran
    them) spans their parameter's whole range in `prior` (STEPPED_PARAMETERS; the noise factor's
    NOISE_BOUNDS): their draws then as good as uniform there, their step no fraction of the
    value. A range not known spans nothing."""
    log_spans = {
        "shear_velocity": _log_span(
            prior.min_shear_velocity_m_per_s, prior.max_shear_velocity_m_per_s
        ),
        "depth": _log_span(prior.min_depth_m, prior.max_depth_m),
        "noise_factor": _log_span(*NOISE_BOUNDS),
    }
    return tuple(
        move
        for move, step in steps.items()
        if (span := log_spans[STEPPED_PARAMETERS[move]]) is not None and step >= span
    )


def _log_span(low: float | None, high: float | None) -> float | None:
    """The span of a range from `low` to `high` in the logarithm of its values; None where a
    bound is not known."""
    return None if low is None or high is None else math.log(high / low)


class Space(Model):
    """The data and the priors."""

    curves: tuple[Curve, ...]
    min_shear_velocity_m_per_s: float  # m/s
    max_shear_velocity_m_per_s: float
    min_depth_m: float  # m: the shallowest and deepest interface
    max_depth_m: float
    max_layer_count: int  # the half-space included
    min_shear_velocity_ratio: float  # a layer's Vs over the one above it, at least (0: any)
    compressional_to_shear_ratio: float


class Settings(Model):
    iteration_count: int
    burn_in_count: int
    save_every: int
    temperature_count: int  # copies of the chain, the first at the posterior
    max_temperature: float  # the hottest copy's temperature


class Chain(Model):
    """One chain's kept models (padded with NaN beyond their layers) and how it ran."""

    layer_counts: Array  # (kept,) the half-space included
    # (kept, max_layer_count - 1) m, the interfaces' depths; (kept, max_layer_count) m/s
    depths_m: Annotated[Array, array_schema(2, nullable=True)]
    shear_velocities_m_per_s: Annotated[Array, array_schema(2, nullable=True)]
    noise_factors: Array  # (kept,)
    predicted_velocities_m_per_s: tuple[
        Annotated[Array, array_schema(2)], ...
    ]  # per curve: (kept, points), in the picked order
    rms_m_per_s: Array  # (kept,)
    move_acceptance_fractions: dict[str, float]  # the fraction each move is accepted, first copy
    accepted_fraction: float  # the fraction of every move accepted, of the first copy
    exchange_fraction: float  # the fraction of the exchanges accepted
    steps: dict[str, float]  # each move's step after the burn-in, of the first copy (log units)
    best_depths_m: Array  # the best model visited (least chi-square), at any temperature
    best_shear_velocities_m_per_s: Array
    best_chi_square: float  # its squared residuals over the uncertainties, summed


def run_chain(space: Space, settings: Settings, seed: int) -> Chain:
    """One chain and its hotter copies, from random models of the priors."""
    ran = sigpipe_core.transdimensional_chain(
        core_curves(space.curves),
        min_shear_velocity_m_per_s=space.min_shear_velocity_m_per_s,
        max_shear_velocity_m_per_s=space.max_shear_velocity_m_per_s,
        min_depth_m=space.min_depth_m,
        max_depth_m=space.max_depth_m,
        max_layer_count=space.max_layer_count,
        min_shear_velocity_ratio=space.min_shear_velocity_ratio,
        compressional_to_shear_ratio=space.compressional_to_shear_ratio,
        min_noise_factor=NOISE_BOUNDS[0],
        max_noise_factor=NOISE_BOUNDS[1],
        min_thickness_ratio=MIN_THICKNESS_RATIO,
        iteration_count=settings.iteration_count,
        burn_in_count=settings.burn_in_count,
        save_every=settings.save_every,
        temperature_count=settings.temperature_count,
        max_temperature=settings.max_temperature,
        seed=seed,
    )
    proposed, accepted = ran["proposed"], ran["accepted"]
    exchanged, tried = ran["exchanges"]
    return Chain(
        layer_counts=ran["layer_counts"],
        depths_m=ran["depths_m"],
        shear_velocities_m_per_s=ran["shear_velocities_m_per_s"],
        noise_factors=ran["noise_factors"],
        predicted_velocities_m_per_s=tuple(
            velocities_m_per_s[:, curve.order]
            for velocities_m_per_s, curve in zip(
                ran["predicted_velocities_m_per_s"], space.curves, strict=True
            )
        ),
        rms_m_per_s=ran["rms_m_per_s"],
        move_acceptance_fractions={
            move: round(accepted[move] / max(proposed[move], 1), 3) for move in proposed
        },
        accepted_fraction=round(sum(accepted.values()) / max(sum(proposed.values()), 1), 4),
        exchange_fraction=round(exchanged / max(tried, 1), 3),
        steps=dict(ran["steps"]),
        best_depths_m=ran["best_depths_m"],
        best_shear_velocities_m_per_s=ran["best_shear_velocities_m_per_s"],
        best_chi_square=ran["best_chi_square"],
    )
