"""The seismic inversion's objects: its prior, the layers the data choose (FreeLayers) or those
given (FixedLayers, of LayerPrior, the half-space last), on what both share (Prior: the Vs drop
allowed, the Vp/Vs ratio); and its chains' effort (Sampling). The descriptions say what each
value is, for whoever sets it."""

from typing import Annotated, Any, Literal, Self, cast

import numpy as np
from pydantic import Field, model_validator

from sigpipe.objects.model import Model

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

    min_shear_velocity: float = Field(default=100.0, gt=0, description="m/s")
    max_shear_velocity: float = Field(default=1_000.0, gt=0, description="m/s")
    fixed_shear_velocity: float | None = Field(
        default=None,
        gt=0,
        description="m/s: the layer's Vs, fixed, not sampled (its bounds then unused)",
    )
    min_thickness: float | None = Field(default=1.0, gt=0, description="m; the half-space: none")
    max_thickness: float | None = Field(default=10.0, gt=0, description="m; the half-space: none")
    fixed_thickness: float | None = Field(
        default=None,
        gt=0,
        description="m: the layer's thickness, fixed, not sampled (its bounds then unused)",
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.max_shear_velocity <= self.min_shear_velocity:
            raise ValueError("max_shear_velocity must be greater than min_shear_velocity")
        if (self.min_thickness is None) != (self.max_thickness is None):
            raise ValueError(
                "min_thickness and max_thickness are both given, or both none (the half-space)"
            )
        if self.min_thickness is None:
            if self.fixed_thickness is not None:
                raise ValueError("the half-space has no thickness to fix")
        elif self.max_thickness is not None and self.max_thickness <= self.min_thickness:
            raise ValueError("max_thickness must be greater than min_thickness")
        return self

    @property
    def is_half_space(self) -> bool:
        """Whether it is the half-space: no thickness."""
        return self.min_thickness is None

    @property
    def shear_velocity_bounds(self) -> tuple[float, float]:
        """The range its Vs takes: its prior's, or its fixed value's own."""
        if self.fixed_shear_velocity is not None:
            return self.fixed_shear_velocity, self.fixed_shear_velocity
        return self.min_shear_velocity, self.max_shear_velocity

    @property
    def thickness_bounds(self) -> tuple[float, float]:
        """The range its thickness takes: its prior's, or its fixed value's own. ValueError for
        the half-space, which has none."""
        if self.fixed_thickness is not None:
            return self.fixed_thickness, self.fixed_thickness
        if self.min_thickness is None or self.max_thickness is None:
            raise ValueError("the half-space has no thickness")
        return self.min_thickness, self.max_thickness


class Prior(Model):
    """What both layerings share: how far a layer's Vs may fall below the one above it, and Vp
    over Vs in every layer."""

    max_shear_velocity_drop: float = Field(
        default=0.2,
        ge=0,
        le=1,
        description="The share by which a layer's Vs may fall below the one above it (0: never, "
        "1: any). A layer much stiffer than the one below lets the forward model's fundamental "
        "mode be a wave trapped in the soft layer, which fits slow picks the surface never "
        "recorded.",
    )
    # 1.77 unless chosen (a Poisson's ratio of 0.27), as every run saved before it was a
    # setting ran with; above √2: a positive Poisson's ratio, as an elastic material's (Elastic).
    compressional_to_shear_ratio: float = Field(
        default=1.77,
        gt=2**0.5,
        description="Vp over Vs in every layer. Above "
        f"{HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO:g}, modes may be misidentified.",
    )

    @property
    def min_shear_velocity_ratio(self) -> float:
        """A layer's Vs over the one above it, at least."""
        return 1.0 - self.max_shear_velocity_drop


class FreeLayers(Prior):
    """The layers the data choose: their number, and each one's Vs and interface, within these
    bounds; each bound left out is found from the curves (resolved)."""

    layering: Literal["free"] = "free"
    min_shear_velocity: float | None = Field(
        default=None,
        gt=0,
        description="m/s, every layer's least Vs. Left out: half the slowest pick.",
    )
    max_shear_velocity: float | None = Field(
        default=None,
        gt=0,
        description="m/s, every layer's greatest Vs. Left out: three times the fastest pick.",
    )
    min_depth: float | None = Field(
        default=None,
        gt=0,
        description="m, the shallowest interface. Left out: a third of the shortest picked "
        "wavelength (thinner is not resolved).",
    )
    max_depth: float | None = Field(
        default=None,
        gt=0,
        description="m, the deepest interface. Left out: half the longest picked wavelength.",
    )
    max_layer_count: int = Field(
        default=8, ge=1, le=20, description="Layers at most, the half-space included."
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        if (
            self.min_shear_velocity is not None
            and self.max_shear_velocity is not None
            and self.max_shear_velocity <= self.min_shear_velocity
        ):
            raise ValueError("max_shear_velocity must be greater than min_shear_velocity")
        if (
            self.min_depth is not None
            and self.max_depth is not None
            and self.max_depth <= self.min_depth
        ):
            raise ValueError("max_depth must be greater than min_depth")
        return self

    def resolved(self, frequencies: np.ndarray, velocities: np.ndarray) -> Self:
        """Each bound left out, from the picks of every curve (frequencies Hz, velocities m/s)."""
        wavelengths = velocities / frequencies
        min_shear_velocity = (
            self.min_shear_velocity
            if self.min_shear_velocity is not None
            else round(0.5 * float(np.min(velocities)))
        )
        max_shear_velocity = (
            self.max_shear_velocity
            if self.max_shear_velocity is not None
            else round(3.0 * float(np.max(velocities)))
        )
        min_depth = (
            self.min_depth
            if self.min_depth is not None
            else round(float(np.min(wavelengths)) / 3, 2)
        )
        max_depth = (
            self.max_depth
            if self.max_depth is not None
            else round(float(np.max(wavelengths)) / 2, 2)
        )
        return self.replace(
            min_shear_velocity=max(1.0, min_shear_velocity),
            max_shear_velocity=max(max_shear_velocity, min_shear_velocity + 1.0),
            min_depth=min_depth,
            max_depth=max(max_depth, 1.5 * min_depth),
        )

    @property
    def bottom(self) -> float:
        """The bottom of the models built (m): a quarter below the deepest interface (its bounds
        resolved)."""
        if self.max_depth is None:
            raise ValueError("the free layering's depth is found from the curves: resolve it")
        return round(1.25 * self.max_depth, 2)

    def fixed_values(self) -> dict[str, float]:
        """The values fixed: none, the data choose the layers."""
        return {}


class FixedLayers(Prior):
    """The layers given, top down, the half-space last: each one's Vs and thickness sampled
    within its bounds, or fixed."""

    layering: Literal["fixed"] = "fixed"
    layers: tuple[LayerPrior, ...] = Field(
        default=(
            LayerPrior(),
            # The half-space may be faster than the layers above.
            LayerPrior(max_shear_velocity=2_000.0, min_thickness=None, max_thickness=None),
        ),
        description="Top down, the half-space last (its thickness none).",
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        if len(self.layers) < 2:
            raise ValueError("two layers at least: a layer over the half-space")
        *above, half_space = self.layers
        if not half_space.is_half_space:
            raise ValueError(
                "the half-space, the last layer, has no thickness: its min_thickness and "
                "max_thickness none"
            )
        for place, layer in enumerate(above, 1):
            if layer.is_half_space:
                raise ValueError(
                    f"layer {place} needs a thickness: only the half-space, the last layer, "
                    "has none"
                )
        if len(self.fixed_values()) == 2 * len(self.layers) - 1:
            raise ValueError(
                "every layer's Vs and thickness are fixed: nothing is left to sample; free one"
            )
        return self

    @property
    def bottom(self) -> float:
        """The bottom of the models built (m): the deepest interface the prior allows (a
        thickness fixed, its own) plus 1 m."""
        return float(sum(layer.thickness_bounds[1] for layer in self.layers[:-1])) + 1.0

    def fixed_values(self) -> dict[str, float]:
        """The values fixed, by the name the samplers give them (vs1, ..., thick1, ...): not
        sampled."""
        found = {
            f"vs{place}": layer.fixed_shear_velocity
            for place, layer in enumerate(self.layers, 1)
            if layer.fixed_shear_velocity is not None
        }
        return found | {
            f"thick{place}": layer.fixed_thickness
            for place, layer in enumerate(self.layers[:-1], 1)
            if layer.fixed_thickness is not None
        }


# A prior of either layering, read back as its kind by its layering.
AnyPrior = Annotated[FreeLayers | FixedLayers, Field(discriminator="layering")]


class Sampling(Model):
    """The chains' effort: each chain's iterations, the first of them burnt in (discarded), and
    the chains, compared to judge them."""

    iteration_count: int = Field(
        default=200_000,
        gt=0,
        description=f"Iterations of each chain; one model is kept every {SAVE_EVERY} after the "
        "burn-in.",
    )
    burn_in_count: int = Field(
        default=50_000,
        gt=0,
        description="First iterations of each chain, discarded. Left out: a quarter of the "
        "iterations.",
    )
    # Two at least: one chain's halves agree even where two chains would settle on two solutions
    # (an interface above or below, another count of layers).
    chain_count: int = Field(
        default=5, ge=2, description="Chains per window, compared to judge them."
    )

    @model_validator(mode="before")
    @classmethod
    def _quarter_burnt_in(cls, data: Any) -> Any:  # noqa: ANN401
        """A quarter of the iterations burnt in when only the iterations are given."""
        if not isinstance(data, dict):
            return data
        values = cast(dict[str, Any], data)
        iterations = values.get("iteration_count")
        if "burn_in_count" not in values and isinstance(iterations, int | float):
            return values | {"burn_in_count": max(1, int(iterations) // 4)}
        return values

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.iteration_count - self.burn_in_count < SAVE_EVERY:
            raise ValueError(
                f"iteration_count ({self.iteration_count}) must exceed burn_in_count "
                f"({self.burn_in_count}) by at least {SAVE_EVERY}: each chain keeps one model "
                f"every {SAVE_EVERY} iterations after the burn-in"
            )
        return self
