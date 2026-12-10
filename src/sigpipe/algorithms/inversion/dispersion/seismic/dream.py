"""Layered Vs models with the layers given (the fixed layering): each layer's Vs and thickness
sampled within its prior, or fixed; the chains run together (DREAM(ZS): ter Braak and Vrugt
2008, Vrugt 2016).

Each chain proposes along differences of past states of all chains, kept in an archive: the
proposals follow the posterior's trade-offs (a layer thicker and faster, or thinner and slower)
without a step to tune, and one in five takes a whole difference, a jump between the
posterior's modes. A proposal moves a fraction of the parameters, the fractions that move the chains
furthest chosen more often during the burn-in; one in ten moves along the line through an
archived state (snooker), across the posterior. Once the burn-in is over, the differences are
drawn from the states archived since its middle: the priors' draws and the chains' first
wanderings, far wider than the posterior, would have most proposals land far off it.

The values are sampled as their logarithms: a layer thicker and faster fits as one thinner and
slower (their travel time), a curved trade-off that turns nearly straight, along which the
differences propose; the priors stay uniform in the values (a Jacobian term). Every value moves
within its prior's bounds, reflected at them, so that the proposals stay symmetric. The data,
the forward model, the noise factor and the Vs-drop limit are curves.py's.

The chains run in sigpipe-core (Rust, core/src/dream.rs), which holds DREAM(ZS)'s settings
(Vrugt 2016): up to 3 pairs of past states summed in a proposal, a jump every 5 iterations, a
snooker in 10 proposals, a state archived every 10 iterations, 3 crossover values, each
difference scaled by 1 +- 0.1, and 1e-6 added to each move on the unit cube. A seed gives the
same chains from run to run.

References:
- ter Braak, C. J. F., & Vrugt, J. A. (2008). Differential Evolution Markov Chain with snooker
  updater and fewer chains. Statistics and Computing, 18(4), 435-446.
  https://doi.org/10.1007/s11222-008-9104-9
- Vrugt, J. A., ter Braak, C. J. F., Diks, C. G. H., Robinson, B. A., Hyman, J. M., & Higdon, D.
  (2009). Accelerating Markov chain Monte Carlo simulation by differential evolution with
  self-adaptive randomized subspace sampling. International Journal of Nonlinear Sciences and
  Numerical Simulation, 10(3), 273-290. https://doi.org/10.1515/IJNSNS.2009.10.3.273
- Vrugt, J. A. (2016). Markov chain Monte Carlo simulation using the DREAM software package:
  Theory, concepts, and MATLAB implementation. Environmental Modelling & Software, 75, 273-316.
  https://doi.org/10.1016/j.envsoft.2015.08.013
"""

import math
from collections.abc import Mapping
from typing import Annotated

import numpy as np
import sigpipe_core
from pydantic import PrivateAttr

from sigpipe.objects.grounds.velocity_model import HALF_SPACE_THICKNESS_M
from sigpipe.objects.inversion.chains import layer_shear_velocity_series, layer_thickness_series
from sigpipe.objects.model import Array, Model, array_schema

from .curves import NOISE_BOUNDS, Curve, core_curves


class Placement(Model):
    """Where each value goes, as sigpipe-core takes it (its fields, by name): the layers' Vs and
    thicknesses with the fixed ones in place (NaN where sampled), then the sampled Vs' places in
    the values and in the layers, and the sampled thicknesses'."""

    shear_velocities_m_per_s: tuple[float, ...]
    thicknesses_m: tuple[float, ...]
    shear_velocity_indices: tuple[int, ...]
    shear_velocity_layer_indices: tuple[int, ...]
    thickness_indices: tuple[int, ...]
    thickness_layer_indices: tuple[int, ...]


class Problem(Model):
    """The curves, the parameters sampled and their priors, and the values fixed."""

    curves: tuple[Curve, ...]
    names: tuple[str, ...]  # the values sampled, by their series' names (FixedLayers.bounds')
    min_values: Array  # each one's prior bounds
    max_values: Array
    fixed: Mapping[str, float]  # the values not sampled, by name
    layer_count: int  # the half-space included
    compressional_to_shear_ratio: float
    min_shear_velocity_ratio: float = 0.0  # a layer's Vs over the one above it, at least (0: any)
    # Where each value goes: the layers' Vs and thicknesses with the fixed ones in place, and
    # the sampled ones' places in the values and in the layers.
    _shear_velocities_m_per_s: np.ndarray = PrivateAttr()
    _thicknesses_m: np.ndarray = PrivateAttr()
    _shear_velocity_indices: np.ndarray = PrivateAttr()
    _shear_velocity_layer_indices: np.ndarray = PrivateAttr()
    _thickness_indices: np.ndarray = PrivateAttr()
    _thickness_layer_indices: np.ndarray = PrivateAttr()

    def model_post_init(self, _context: object, /) -> None:
        shear_velocity_names = [
            layer_shear_velocity_series(layer + 1) for layer in range(self.layer_count)
        ]
        thickness_names = [
            layer_thickness_series(layer + 1) for layer in range(self.layer_count - 1)
        ]
        self._shear_velocities_m_per_s = np.array(
            [self.fixed.get(name, np.nan) for name in shear_velocity_names]
        )
        self._thicknesses_m = np.array(
            [self.fixed.get(name, np.nan) for name in thickness_names] + [HALF_SPACE_THICKNESS_M]
        )
        indices = {name: index for index, name in enumerate(self.names)}
        shear_velocity_layer_indices = [
            layer for layer, name in enumerate(shear_velocity_names) if name in indices
        ]
        thickness_layer_indices = [
            layer for layer, name in enumerate(thickness_names) if name in indices
        ]
        self._shear_velocity_indices = np.array(
            [indices[shear_velocity_names[layer]] for layer in shear_velocity_layer_indices],
            dtype=int,
        )
        self._shear_velocity_layer_indices = np.array(shear_velocity_layer_indices, dtype=int)
        self._thickness_indices = np.array(
            [indices[thickness_names[layer]] for layer in thickness_layer_indices], dtype=int
        )
        self._thickness_layer_indices = np.array(thickness_layer_indices, dtype=int)

    def layers(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each layer's thickness and Vs (m, m/s), top down, from the values sampled."""
        shear_velocities_m_per_s = self._shear_velocities_m_per_s.copy()
        shear_velocities_m_per_s[self._shear_velocity_layer_indices] = values[
            self._shear_velocity_indices
        ]
        thicknesses_m = self._thicknesses_m.copy()
        thicknesses_m[self._thickness_layer_indices] = values[self._thickness_indices]
        return thicknesses_m, shear_velocities_m_per_s

    def placement(self) -> Placement:
        return Placement(
            shear_velocities_m_per_s=tuple(self._shear_velocities_m_per_s.tolist()),
            thicknesses_m=tuple(self._thicknesses_m.tolist()),
            shear_velocity_indices=tuple(self._shear_velocity_indices.tolist()),
            shear_velocity_layer_indices=tuple(self._shear_velocity_layer_indices.tolist()),
            thickness_indices=tuple(self._thickness_indices.tolist()),
            thickness_layer_indices=tuple(self._thickness_layer_indices.tolist()),
        )


class Settings(Model):
    iteration_count: int  # each chain's
    burn_in_count: int
    save_every: int
    chain_count: int


class ChainResult(Model):
    """One chain's kept models, their noise factors and predicted curves, and how it ran."""

    values: Annotated[Array, array_schema(2)]  # (kept, parameters)
    noise_factors: Array  # (kept,)
    predicted_velocities_m_per_s: tuple[
        Annotated[Array, array_schema(2)], ...
    ]  # per curve: (kept, points), by increasing period
    rms_m_per_s: Array  # (kept,)
    accepted: int  # moves accepted, the burn-in included
    proposed: int
    steps: Array  # each parameter's typical accepted move, in its own unit


class Sampled(Model):
    """The chains, and the best model any of them visited."""

    chains: tuple[ChainResult, ...]
    best_values: Array
    best_predicted_velocities_m_per_s: tuple[Array, ...]
    crossover_probabilities: tuple[float, ...]  # each crossover value's, final


def sample(problem: Problem, settings: Settings, seed: int) -> Sampled:
    """The chains together, from models of the priors (DREAM(ZS))."""
    parameter_count = len(problem.names)
    min_logs = np.append(np.log(problem.min_values), math.log(NOISE_BOUNDS[0]))
    max_logs = np.append(np.log(problem.max_values), math.log(NOISE_BOUNDS[1]))
    spans = max_logs - min_logs
    ran = sigpipe_core.dream_chains(
        core_curves(problem.curves),
        min_values=problem.min_values.tolist(),
        max_values=problem.max_values.tolist(),
        **dict(problem.placement()),
        min_shear_velocity_ratio=problem.min_shear_velocity_ratio,
        compressional_to_shear_ratio=problem.compressional_to_shear_ratio,
        min_noise_factor=NOISE_BOUNDS[0],
        max_noise_factor=NOISE_BOUNDS[1],
        iteration_count=settings.iteration_count,
        burn_in_count=settings.burn_in_count,
        save_every=settings.save_every,
        chain_count=settings.chain_count,
        seed=seed,
    )

    def from_unit(unit_values: np.ndarray) -> np.ndarray:
        """The values, then the noise factor's logarithm (rows of states on the unit cube)."""
        log_values = min_logs + unit_values * spans
        return np.concatenate(
            (np.exp(log_values[..., :parameter_count]), log_values[..., -1:]), axis=-1
        )

    chains: list[ChainResult] = []
    for chain in ran["chains"]:
        values = from_unit(chain["unit_values"])
        # A typical accepted move, relative (on the logarithms), in each value's own unit.
        relative = (
            np.sqrt(chain["squared_moves"] / max(chain["accepted"], 1))[:parameter_count]
            * spans[:parameter_count]
        )
        typical = (
            np.median(values[:, :parameter_count], axis=0)
            if len(values)
            else np.exp(min_logs[:parameter_count])
        )
        chains.append(
            ChainResult(
                values=values[:, :parameter_count],
                noise_factors=np.exp(values[:, -1]),
                predicted_velocities_m_per_s=tuple(chain["predicted_velocities_m_per_s"]),
                rms_m_per_s=chain["rms_m_per_s"],
                accepted=chain["accepted"],
                proposed=settings.iteration_count,
                steps=relative * typical,
            )
        )
    return Sampled(
        chains=tuple(chains),
        best_values=from_unit(ran["best_unit_values"])[:parameter_count],
        best_predicted_velocities_m_per_s=tuple(ran["best_predicted_velocities_m_per_s"]),
        crossover_probabilities=tuple(ran["crossover_probabilities"]),
    )
