"""The seismic inversion's objects: its prior, the layers the data choose (FreeLayers) or those
given (FixedLayers, of LayerPrior, the half-space last), on what both share (Prior: the Vs drop
allowed, the Vp/Vs ratio); its chains' effort (Sampling); and what it gives (InversionResult): its
models (MODEL_NAMES) and their curves, the models its chains kept (KeptModels) and the spreads of
their curves (DispersionSpread) and shear velocities (ShearVelocitySpread). The descriptions say
what each value is, for whoever sets it."""

from collections.abc import Sequence
from typing import Annotated, ClassVar, Literal, Self, get_args

import numpy as np
from pydantic import Field, model_validator

from sigpipe.objects.dispersion.dispersion import DispersionCurve, VelocityType, WaveType, mode_name
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.inversion.chains import layer_shear_velocity_series, layer_thickness_series
from sigpipe.objects.model import Finite, Float64Array, Model, NonNegative, Positive, array_schema

# The depths a run's smooth and ensemble models are sampled at, so many metres apart.
MODEL_DEPTH_STEP_M = 0.01


# Each chain keeps one model every SAVE_EVERY iterations after the burn-in: iteration i when
# i > the burn-in and (i - the burn-in) is a multiple of SAVE_EVERY.
SAVE_EVERY = 150
# The highest Vp/Vs the samplers' forward model (sigpipe_core's located_curves) is checked at, Vp
# following Vs by it in every layer (test_core_located.py): locating its roots from the period
# before, it finds the count's whatever the Vs drop. Above it, a deep Vs drop can fold a mode's
# branch back, a pair of roots it can skip: a mode misidentified. On 10,000 grounds drawn as the
# samplers draw them at each Vs drop (2026-12-06): none up to 2.25 at 20 to 100 %; mode 2 from 2.5
# (1 or 2 of them at 20 %), modes 1 and 2 from 2.75 at 80 % (up to 7 at 4); mode 0 never, to 5.
HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO = 2.25


class LayerPrior(Model):
    """A layer of the fixed layering: the range of its shear velocity (m/s) and of its thickness
    (m), each sampled within it, or its value fixed, not sampled (its range then not read). The
    half-space, the last layer, has no thickness: its range None."""

    min_shear_velocity_m_per_s: Positive = Field(default=100.0, description="m/s")
    max_shear_velocity_m_per_s: Positive = Field(default=1_000.0, description="m/s")
    fixed_shear_velocity_m_per_s: Positive | None = Field(
        default=None, description="m/s: the layer's Vs, fixed, not sampled (its bounds then unused)"
    )
    min_thickness_m: Positive | None = Field(default=1.0, description="m; the half-space: none")
    max_thickness_m: Positive | None = Field(default=10.0, description="m; the half-space: none")
    fixed_thickness_m: Positive | None = Field(
        default=None,
        description="m: the layer's thickness, fixed, not sampled (its bounds then unused)",
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.max_shear_velocity_m_per_s <= self.min_shear_velocity_m_per_s:
            raise ValueError(
                "max_shear_velocity_m_per_s must be greater than min_shear_velocity_m_per_s"
            )
        if (self.min_thickness_m is None) != (self.max_thickness_m is None):
            raise ValueError(
                "Give both min_thickness_m and max_thickness_m, or neither for the half-space."
            )
        if self.min_thickness_m is None:
            if self.fixed_thickness_m is not None:
                raise ValueError("the half-space has no thickness to fix")
        elif self.max_thickness_m is not None and self.max_thickness_m <= self.min_thickness_m:
            raise ValueError("max_thickness_m must be greater than min_thickness_m")
        return self

    @property
    def is_half_space(self) -> bool:
        """Whether it is the half-space: no thickness."""
        return self.min_thickness_m is None

    @property
    def shear_velocity_bounds_m_per_s(self) -> tuple[float, float]:
        """The range its Vs takes: its prior's, or its fixed value's own."""
        if self.fixed_shear_velocity_m_per_s is not None:
            return self.fixed_shear_velocity_m_per_s, self.fixed_shear_velocity_m_per_s
        return self.min_shear_velocity_m_per_s, self.max_shear_velocity_m_per_s

    @property
    def thickness_bounds_m(self) -> tuple[float, float]:
        """The range its thickness takes: its prior's, or its fixed value's own. ValueError for
        the half-space, which has none."""
        if self.fixed_thickness_m is not None:
            return self.fixed_thickness_m, self.fixed_thickness_m
        if self.min_thickness_m is None or self.max_thickness_m is None:
            raise ValueError("the half-space has no thickness")
        return self.min_thickness_m, self.max_thickness_m


class Prior(Model):
    """What both layerings share: how far a layer's Vs may fall below the one above it, and Vp
    over Vs in every layer."""

    max_shear_velocity_drop_fraction: NonNegative = Field(
        default=0.2,
        le=1,
        description="The fraction by which a layer's Vs may fall below the one above it (0: never, "
        "1: any). A layer much stiffer than the one below lets the forward model's fundamental "
        "mode be a wave trapped in the soft layer, which fits slow picks the surface never "
        "recorded.",
    )
    # 1.77 unless chosen (a Poisson's ratio of 0.27), as every run saved before it was a
    # setting ran with; above √2: a positive Poisson's ratio, as an elastic material's (Elastic).
    compressional_to_shear_ratio: Finite = Field(
        default=1.77,
        gt=2**0.5,
        description="Vp over Vs in every layer. Above "
        f"{HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO:g}, modes may be misidentified.",
    )

    @property
    def min_shear_velocity_ratio(self) -> float:
        """A layer's Vs over the one above it, at least."""
        return 1.0 - self.max_shear_velocity_drop_fraction


# A free layering's bounds left out, found from the picks (resolve_free_layers): every layer's Vs
# from this fraction of the slowest pick to this many times the fastest; its interfaces from the
# shortest picked wavelength over this divisor (thinner is not resolved) to the longest over this
# one. Its models are built this many times as deep as its deepest interface.
SLOWEST_PICK_FRACTION = 0.5
FASTEST_PICK_FACTOR = 3.0
SHORTEST_WAVELENGTH_DIVISOR = 3
LONGEST_WAVELENGTH_DIVISOR = 2
BOTTOM_DEPTH_FACTOR = 1.25


class FreeLayers(Prior):
    """The layers the data choose: their number, and each one's Vs and interface, within these
    bounds; each bound left out is found from the curves (resolve_free_layers)."""

    kind: Literal["free"] = "free"
    min_shear_velocity_m_per_s: Positive | None = Field(
        default=None,
        description=f"m/s, every layer's least Vs. Left out: {SLOWEST_PICK_FRACTION:g} times the "
        "slowest pick.",
    )
    max_shear_velocity_m_per_s: Positive | None = Field(
        default=None,
        description=f"m/s, every layer's greatest Vs. Left out: {FASTEST_PICK_FACTOR:g} times the "
        "fastest pick.",
    )
    min_depth_m: Positive | None = Field(
        default=None,
        description="m, the shallowest interface. Left out: the shortest picked wavelength over "
        f"{SHORTEST_WAVELENGTH_DIVISOR} (thinner is not resolved).",
    )
    max_depth_m: Positive | None = Field(
        default=None,
        description="m, the deepest interface. Left out: the longest picked wavelength over "
        f"{LONGEST_WAVELENGTH_DIVISOR}.",
    )
    max_layer_count: int = Field(
        default=8, ge=1, le=20, description="Layers at most, the half-space included."
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        if (
            self.min_shear_velocity_m_per_s is not None
            and self.max_shear_velocity_m_per_s is not None
            and self.max_shear_velocity_m_per_s <= self.min_shear_velocity_m_per_s
        ):
            raise ValueError(
                "max_shear_velocity_m_per_s must be greater than min_shear_velocity_m_per_s"
            )
        if (
            self.min_depth_m is not None
            and self.max_depth_m is not None
            and self.max_depth_m <= self.min_depth_m
        ):
            raise ValueError("max_depth_m must be greater than min_depth_m")
        return self

    @property
    def bottom_depth_m(self) -> float:
        """The bottom of the models built (m): BOTTOM_DEPTH_FACTOR times the deepest interface (its
        bounds resolved)."""
        if self.max_depth_m is None:
            raise ValueError(
                "The free layering's depth comes from the curves. Resolve it first with "
                "resolve_free_layers."
            )
        return round(BOTTOM_DEPTH_FACTOR * self.max_depth_m, 2)

    def fixed_values(self) -> dict[str, float]:
        """The values fixed: none, the data choose the layers."""
        return {}


class FixedLayers(Prior):
    """The layers given, top down, the half-space last: each one's Vs and thickness sampled
    within its bounds, or fixed."""

    kind: Literal["fixed"] = "fixed"
    layers: tuple[LayerPrior, ...] = Field(
        default=(
            LayerPrior(),
            # The half-space may be faster than the layers above.
            LayerPrior(
                max_shear_velocity_m_per_s=2_000.0, min_thickness_m=None, max_thickness_m=None
            ),
        ),
        description="Top down, the half-space last (its thickness none).",
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        if len(self.layers) < 2:
            raise ValueError("Give at least two layers, a layer over the half-space.")
        *above, half_space = self.layers
        if not half_space.is_half_space:
            raise ValueError(
                "The last layer must be the half-space, with no thickness. Set its "
                "min_thickness_m and max_thickness_m to none."
            )
        for place, layer in enumerate(above, 1):
            if layer.is_half_space:
                raise ValueError(
                    f"Layer {place} needs a thickness. Only the half-space, the last layer, has "
                    "none."
                )
        if len(self.fixed_values()) == 2 * len(self.layers) - 1:
            raise ValueError(
                "Every layer's Vs and thickness are fixed, so nothing is left to sample. Free one."
            )
        return self

    @property
    def bottom_depth_m(self) -> float:
        """The bottom of the models built (m): the deepest interface the prior allows (a
        thickness fixed, its own) plus 1 m."""
        return float(sum(layer.thickness_bounds_m[1] for layer in self.layers[:-1])) + 1.0

    def bounds(self) -> dict[str, tuple[float, float]]:
        """Each layer's Vs and thickness bounds (m/s, m; the half-space none), by the name the
        samplers give them (layer_shear_velocity_series, layer_thickness_series), a value fixed
        included."""
        found = {
            layer_shear_velocity_series(place): (
                layer.min_shear_velocity_m_per_s,
                layer.max_shear_velocity_m_per_s,
            )
            for place, layer in enumerate(self.layers, 1)
        }
        return found | {
            layer_thickness_series(place): layer.thickness_bounds_m
            for place, layer in enumerate(self.layers[:-1], 1)
        }

    def fixed_values(self) -> dict[str, float]:
        """The values fixed, by the name the samplers give them (layer_shear_velocity_series,
        layer_thickness_series): not sampled."""
        found = {
            layer_shear_velocity_series(place): layer.fixed_shear_velocity_m_per_s
            for place, layer in enumerate(self.layers, 1)
            if layer.fixed_shear_velocity_m_per_s is not None
        }
        return found | {
            layer_thickness_series(place): layer.fixed_thickness_m
            for place, layer in enumerate(self.layers[:-1], 1)
            if layer.fixed_thickness_m is not None
        }


# A prior of either layering, read back as its kind.
AnyPrior = Annotated[FreeLayers | FixedLayers, Field(discriminator="kind")]


class Sampling(Model):
    """The chains' effort: each chain's iterations, the first of them burnt in (discarded), and
    the chains, compared to judge them."""

    iteration_count: int = Field(
        default=200_000,
        gt=0,
        description=f"Iterations of each chain; one model is kept every {SAVE_EVERY} after the "
        "burn-in.",
    )
    burn_in_count: int | None = Field(
        default=None,
        gt=0,
        description="First iterations of each chain, discarded. Left out: a quarter of the "
        "iterations.",
    )
    # Two at least: one chain's halves agree even where two chains would settle on two solutions
    # (an interface above or below, another count of layers).
    chain_count: int = Field(
        default=5, ge=2, description="Chains per window, compared to judge them."
    )

    @property
    def discarded_count(self) -> int:
        """The first iterations each chain discards (its burn-in): burn_in_count, or a quarter of
        iteration_count when it is not given (discarded_count)."""
        return discarded_count(self.iteration_count, self.burn_in_count)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.iteration_count - self.discarded_count < SAVE_EVERY:
            raise ValueError(
                f"iteration_count ({self.iteration_count}) must exceed the burn-in "
                f"({self.discarded_count}) by at least {SAVE_EVERY}. Each chain keeps one model "
                f"every {SAVE_EVERY} iterations after the burn-in."
            )
        return self


def discarded_count(iteration_count: int, burn_in_count: int | None) -> int:
    """The first of `iteration_count` iterations a chain discards: `burn_in_count`, or a quarter
    of them, one at least, when it is not given."""
    if burn_in_count is not None:
        return burn_in_count
    return max(1, iteration_count // 4)


def fewest_iteration_count(burn_in_count: int | None) -> int:
    """The fewest iterations Sampling takes with `burn_in_count` (None: a quarter of them): those
    that leave SAVE_EVERY after the burn-in, one model kept."""
    count = SAVE_EVERY + (burn_in_count or 1)
    while count - discarded_count(count, burn_in_count) < SAVE_EVERY:
        count += 1
    return count


def one_curve_of_each_kind(curves: Sequence[DispersionCurve]) -> None:
    """Raises ValueError naming the kinds given twice unless `curves` hold one curve of each
    wave, velocity type and mode, as an inversion takes them."""
    kinds: list[tuple[WaveType, VelocityType, int]] = [
        (curve.wave_type, curve.velocity_type, curve.mode) for curve in curves
    ]
    if twice := [kind for index, kind in enumerate(kinds) if kind in kinds[:index]]:
        given = ", ".join(
            f"{mode_name(wave_type, mode)} {velocity_type}"
            for wave_type, velocity_type, mode in dict.fromkeys(twice)
        )
        raise ValueError(
            f"An inversion takes one curve per wave, velocity type and mode. Given twice: {given} "
            "velocities."
        )


# The models an inversion gives, by name: the best (the least chi-square the chains visited), the
# median (the kept model nearest the ensemble), each smoothed, and the ensemble (each depth's
# median of the kept models).
type ModelName = Literal["best", "smooth_best", "median", "smooth_median", "ensemble"]
MODEL_NAMES: tuple[ModelName, ...] = get_args(ModelName.__value__)


class KeptModels(Model):
    """The models the chains kept, chain after chain (as many from each), as layers: a row per
    model, its interfaces' depths (m) and its layers' shear velocities (m/s) top down, the
    half-space last, NaN beyond its layers; each one's noise factor (its picks' uncertainties
    scaled by it) and its curves' residuals' RMS (m/s). The one form of both layerings'
    models."""

    # (models, most layers - 1) and (models, most layers)
    interface_depths_m: Annotated[Float64Array, array_schema(2, nullable=True)]
    shear_velocities_m_per_s: Annotated[Float64Array, array_schema(2, nullable=True)]
    noise_factors: Float64Array  # (models,)
    rms_m_per_s: Float64Array  # (models,)
    chain_count: int = Field(ge=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        model_count, layer_count = self.shear_velocities_m_per_s.shape
        if self.interface_depths_m.shape != (model_count, layer_count - 1):
            raise ValueError(
                "A kept model has one interface fewer than layers. Got interface_depths_m "
                f"{self.interface_depths_m.shape} and shear_velocities_m_per_s "
                f"{self.shear_velocities_m_per_s.shape}."
            )
        if self.noise_factors.shape != (model_count,) or self.rms_m_per_s.shape != (model_count,):
            raise ValueError(
                f"noise_factors and rms_m_per_s need one value per kept model ({model_count})."
            )
        return self

    @property
    def layer_counts(self) -> np.ndarray:
        """Each model's layers, the half-space included."""
        return np.sum(~np.isnan(self.shear_velocities_m_per_s), axis=1)

    def layers(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Model `index`'s interfaces' depths and layers' shear velocities."""
        depths_m, shear_velocities_m_per_s = (
            self.interface_depths_m[index],
            self.shear_velocities_m_per_s[index],
        )
        return depths_m[~np.isnan(depths_m)], shear_velocities_m_per_s[
            ~np.isnan(shear_velocities_m_per_s)
        ]

    def at(self, depths_m: np.ndarray, models: slice = slice(None)) -> np.ndarray:
        """The shear velocity of each of `models` (every model by default) at `depths_m`
        (models x depths); a depth on an interface belongs to the layer below."""
        depths_m = np.asarray(depths_m)
        # The interfaces at or above each depth; the padding (NaN) never is.
        interfaces = np.nan_to_num(self.interface_depths_m[models], nan=np.inf)
        above = np.sum(interfaces[:, None, :] <= depths_m[None, :, None], axis=2)
        return np.take_along_axis(self.shear_velocities_m_per_s[models], above, axis=1)

    def per_chain(self, values: np.ndarray) -> np.ndarray:
        """`values` (one per model, or models x anything) split by chain: chains x models x
        ..."""
        per = values.shape[0] // self.chain_count
        return values[: per * self.chain_count].reshape(self.chain_count, per, *values.shape[1:])


class DispersionSpread(Model):
    """The kept models' velocities at one observed curve's frequencies (mode `mode` of
    `wave_type` waves, its `velocity_type` velocities): their 10th, 50th and 90th percentiles,
    NaN at a frequency no kept model reaches."""

    wave_type: WaveType
    velocity_type: VelocityType
    mode: int = Field(ge=0)
    frequencies_hz: Float64Array  # Hz, in the curve's order
    # m/s: the 10th, 50th and 90th percentiles
    low_velocities_m_per_s: Annotated[Float64Array, array_schema(nullable=True)]
    median_velocities_m_per_s: Annotated[Float64Array, array_schema(nullable=True)]
    high_velocities_m_per_s: Annotated[Float64Array, array_schema(nullable=True)]

    def reached(self) -> Self:
        """This spread at the frequencies some kept model reaches, those where its 10th and 90th
        percentiles are known (not NaN)."""
        known = np.isfinite(self.low_velocities_m_per_s) & np.isfinite(self.high_velocities_m_per_s)
        return self.replace(
            frequencies_hz=self.frequencies_hz[known],
            low_velocities_m_per_s=self.low_velocities_m_per_s[known],
            median_velocities_m_per_s=self.median_velocities_m_per_s[known],
            high_velocities_m_per_s=self.high_velocities_m_per_s[known],
        )


class ShearVelocitySpread(Model):
    """The kept models' shear velocities at depths from the surface down: their 10th, 50th and
    90th percentiles."""

    depths_m: Float64Array  # m, each cell's middle
    low_shear_velocities_m_per_s: Float64Array  # m/s, the 10th percentile
    median_shear_velocities_m_per_s: Float64Array  # the 50th
    high_shear_velocities_m_per_s: Float64Array  # the 90th

    def uncertainties(self) -> np.ndarray:
        """U(z), the relative uncertainty of the shear velocity at each depth:
        (P90 - P10) / (2 P50)."""
        return (self.high_shear_velocities_m_per_s - self.low_shear_velocities_m_per_s) / (
            2 * self.median_shear_velocities_m_per_s
        )


class InversionResult(Model):
    """A seismic inversion: the curves it inverted (`observed_curves`, as given, one of each
    kind), its prior and sampling as its chains ran them (the free layering's bounds found from
    the curves), the models it gives (`models`, each of MODEL_NAMES) and each one's curves at the observed
    frequencies (`predicted_curves`, none where none of its modes exists), the models the chains
    kept and the spreads of their curves (one per observed curve; none in an inversion saved
    before they were) and of their shear velocities, and how the chains ran: each chain's
    acceptance over the run (a fraction, the burn-in included), each value's typical move (by its
    series' name, sigpipe.objects.inversion.chains', when the layers are given) or each move's step
    after the burn-in (the core's moves: vs, interface, noise, shift, stretch, in the logarithm of
    the values moved) when the data chose them, with
    each move's acceptance and the exchanges between tempered copies (fractions, the chains'
    medians).
    Its file is HDF5."""

    HDF5: ClassVar[bool] = True

    observed_curves: tuple[DispersionCurve, ...] = Field(min_length=1)
    prior: AnyPrior
    sampling: Sampling
    models: dict[ModelName, VelocityModel]
    predicted_curves: dict[ModelName, tuple[DispersionCurve, ...]]
    kept_models: KeptModels
    dispersion_spreads: tuple[DispersionSpread, ...]
    shear_velocity_spread: ShearVelocitySpread
    acceptance_fractions: tuple[float, ...]
    move_acceptance_fractions: dict[str, float]
    exchange_fraction: float | None
    step_sizes: dict[str, float]

    @model_validator(mode="after")
    def _check(self) -> Self:
        one_curve_of_each_kind(self.observed_curves)
        if missing := [name for name in MODEL_NAMES if name not in self.models]:
            raise ValueError(f"models must hold every model. Missing: {', '.join(missing)}.")
        if missing := [name for name in MODEL_NAMES if name not in self.predicted_curves]:
            raise ValueError(
                f"predicted_curves must hold every model's curves. Missing: {', '.join(missing)}."
            )
        kinds = [(one.wave_type, one.velocity_type, one.mode) for one in self.observed_curves]
        spread = [(one.wave_type, one.velocity_type, one.mode) for one in self.dispersion_spreads]
        if spread and spread != kinds:
            raise ValueError(
                "dispersion_spreads needs one spread per observed curve, in the curves' order."
            )
        return self
