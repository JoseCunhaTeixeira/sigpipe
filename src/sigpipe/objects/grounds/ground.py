"""A seismic ground along a line, as the forward models read it (Ground): its column under any
position. One column everywhere (VelocityModel), a section's nearest column (VelocitySection), a
grid's (VelocityGrid), or a line's two columns and the change between them (LineGround: varying
along the line or not). Beyond the span a ground changes within, its column is its end's. A grid
or a section may be a file (GridFile, SectionFile)."""

import math
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, Protocol, Self

import numpy as np
from pydantic import Field, model_validator

from sigpipe.objects.grounds.velocity_model import VelocityGrid, VelocityModel, VelocitySection
from sigpipe.objects.model import Model


class Ground(Protocol):
    """A ground along a line: its column under any position (m along the line), the span beyond
    which it does not change, and its slowest shear velocity."""

    def column(self, position_m: float) -> VelocityModel: ...

    @property
    def span_m(self) -> tuple[float, float] | None:
        """The span (m along the line) the ground changes within: beyond it, on either side, one
        column (None: one column everywhere)."""
        ...

    @property
    def slowest_shear_velocity_m_per_s(self) -> float:
        """Its slowest shear velocity (m/s), what a record's length is made for."""
        ...


class LateralChange(StrEnum):
    """How a line's ground changes along it."""

    NONE = "none"  # it does not
    VARYING = "varying"  # smoothly, along all of it
    FAULT = "fault"  # varying, with a fault at its change's start to another ground
    CHANNEL = "channel"  # varying, with a softer lens over its change's span


# One term of a factor's curve: its wavelength (m), phase and weight; a curve is its amplitude
# (ln of the factor at most) and its terms, their weights summing to 1.
type Term = tuple[float, float, float]
type FactorCurve = tuple[float, tuple[Term, ...]]


def deeper_layers(layer_count: int) -> range:
    """The indices of a ground's deeper layers: the nearer half to the half-space of the layers
    above it, one at least (none for a half-space alone)."""
    above = layer_count - 1
    count = min(above, max(1, math.ceil(above / 2)))
    return range(above - count, above)


class Variation(Model):
    """A ground's smooth variation along a line: each layer's thickness (above the half-space) and
    velocities times a factor that changes with the position, the same beyond `span_m` (m) as at its
    nearer end. A factor is exp(A·Σ w·sin(2πx/λ + φ)), its curve's terms' weights summing to 1:
    within e^±A of 1, and its logarithm changing by A·2π/λ a metre at most. `thickness_curves`
    holds a curve for each layer above the half-space, `velocity_curves` one for each layer, the
    half-space last. `strength` is how strongly the deeper layers' bounds were widened (0 to 1);
    `trend` the logarithm of how many times the deeper layers' thickness changes from the span's
    start to its end, log-linearly, half of it either side of its middle (negative: they thin; 0:
    none)."""

    span_m: tuple[float, float]
    thickness_curves: tuple[FactorCurve, ...]
    velocity_curves: tuple[FactorCurve, ...]
    strength: float = 0.0
    trend: float = 0.0

    def factors(self, position_m: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Each layer's thickness factor (the half-space's 1) and velocity factor at `position_m`
        (m)."""
        thickness_factors, velocity_factors = self.factors_at(np.array([position_m]))
        return tuple(thickness_factors[:, 0].tolist()), tuple(velocity_factors[:, 0].tolist())

    def factors_at(self, positions_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each layer's thickness factors (the half-space's 1) and velocity factors at each of
        `positions_m` (m): (layers, positions) each."""
        start, end = self.span_m
        at = np.clip(np.asarray(positions_m, dtype=float), start, end)

        def factors_of(curve: FactorCurve) -> np.ndarray:
            amplitude, terms = curve
            wave = np.zeros_like(at)
            for wavelength_m, phase, weight in terms:
                wave += weight * np.sin(2 * np.pi * at / wavelength_m + phase)
            return np.exp(amplitude * wave)

        along = 2 * (at - start) / (end - start) - 1 if end > start else np.zeros_like(at)
        tilt = np.exp(self.trend * along / 2)
        deep = deeper_layers(len(self.thickness_curves) + 1)
        return (
            np.array(
                [
                    *(
                        factors_of(curve) * (tilt if i in deep else 1.0)
                        for i, curve in enumerate(self.thickness_curves)
                    ),
                    np.ones_like(at),
                ]
            ),
            np.array([factors_of(curve) for curve in self.velocity_curves]),
        )

    def within(self, half_space: float) -> Variation:
        """This variation with the half-space's velocity factor within e^±`half_space`."""
        amplitude, terms = self.velocity_curves[-1]
        last = (min(amplitude, half_space), terms)
        return self.replace(velocity_curves=(*self.velocity_curves[:-1], last))


class LineGround(Model):
    """The ground along a line: `left` at its start and `right` where it has changed, the `change`
    at `change_start_m` or between `change_start_m` and `change_end_m` (m along the line), and its
    smooth `variation` (None: none) over all of it. The variation's layers are those of `left` and
    `right`, the grounds the change is between: the column under a position is the variation's
    there."""

    kind: Literal["line"] = "line"
    change: LateralChange
    left: VelocityModel
    right: VelocityModel
    change_start_m: float
    change_end_m: float
    variation: Variation | None = None

    @model_validator(mode="after")
    def _checks(self) -> Self:
        if not self.change_start_m <= self.change_end_m:
            raise ValueError(
                "A change needs change_start_m <= change_end_m, got "
                f"{self.change_start_m} and {self.change_end_m}"
            )
        if self.variation is not None:
            layer_count = len(self.variation.velocity_curves)
            if not layer_count == self.left.layer_count == self.right.layer_count:
                raise ValueError(
                    f"A variation of {layer_count} layers cannot vary grounds of "
                    f"{self.left.layer_count} and {self.right.layer_count}"
                )
        return self

    def column(self, position_m: float) -> VelocityModel:
        """The column under `position_m` (m along the line): `left` before the change and `right`
        after it, a channel's `right` over its span only; varied there (Variation), each layer's
        density its own (no relation ties it to the velocities). It stands at `position_m` on
        that ground's elevation, as every ground's column does, with no spread (None: a truth has
        none)."""
        base = self.base(position_m)
        thicknesses_m = base.thicknesses_m
        shear_velocities_m_per_s = base.shear_velocities_m_per_s
        compressional_velocities_m_per_s = base.compressional_velocities_m_per_s
        densities_kg_per_m3 = base.densities_kg_per_m3
        if self.variation is not None:
            thickness_factors, velocity_factors = map(np.array, self.variation.factors(position_m))
            thicknesses_m = thicknesses_m * thickness_factors
            shear_velocities_m_per_s = shear_velocities_m_per_s * velocity_factors
            compressional_velocities_m_per_s = compressional_velocities_m_per_s * velocity_factors
        return VelocityModel(
            thicknesses_m=thicknesses_m,
            shear_velocities_m_per_s=shear_velocities_m_per_s,
            compressional_velocities_m_per_s=compressional_velocities_m_per_s,
            densities_kg_per_m3=densities_kg_per_m3,
            position=base.position.replace(x_m=position_m),
        )

    def base(self, position_m: float) -> VelocityModel:
        """The ground the change puts under `position_m`, before the variation: `left`, `right`
        past a fault or inside a channel."""
        if self.change is LateralChange.FAULT:
            return self.left if position_m < self.change_start_m else self.right
        if self.change is LateralChange.CHANNEL:
            return (
                self.right if self.change_start_m <= position_m <= self.change_end_m else self.left
            )
        return self.left

    @property
    def span_m(self) -> tuple[float, float]:
        """The change's span and its variation's: beyond them, its ends' ground."""
        ends = (
            self.change_start_m,
            self.change_end_m,
            *(() if self.variation is None else self.variation.span_m),
        )
        return min(ends), max(ends)

    @property
    def slowest_shear_velocity_m_per_s(self) -> float:
        """Its two grounds' slowest shear velocity, before the variation, which slows a layer 1.6
        times at most, well within the tenth a record is made for."""
        return float(
            min(self.left.shear_velocities_m_per_s.min(), self.right.shear_velocities_m_per_s.min())
        )


# Any of the kinds of ground, as a model's field holds one (a modeler's, a line's truth), read
# back as its kind.
type AnyGround = Annotated[
    VelocityModel | VelocitySection | VelocityGrid | LineGround, Field(discriminator="kind")
]


class GridFile(Model):
    """A ground on a grid, its file (a VelocityGrid, saved in HDF5): `path`, relative to whatever
    names the file (a line's description, a drawing's folder) or absolute."""

    kind: Literal["grid"] = "grid"
    path: Path

    def read(self) -> VelocityGrid:
        """The grid the file holds."""
        return VelocityGrid.load(self.path)


class SectionFile(Model):
    """A ground from a section of layered columns, its file (a VelocitySection, saved as its
    JSON): `path`, relative to whatever names the file or absolute."""

    kind: Literal["section"] = "section"
    path: Path

    def read(self) -> VelocitySection:
        """The section the file holds."""
        return VelocitySection.load(self.path)
