"""A seismic ground along a line, as the forward models read it (Ground): its column under any
position. One column everywhere (VelocityModel), a section's nearest column (VelocitySection), a
grid's (VelocityGrid), or a line's two columns and the change between them (LineGround: varying
along the line or not, under a water table or dry). Beyond the span a ground changes within, its
column is its end's."""

import math
from enum import StrEnum
from typing import Protocol, Self

import numpy as np
from pydantic import NonNegativeFloat, model_validator

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.velocity_model import VelocityGrid, VelocityModel, VelocitySection
from sigpipe.objects.model import Model

# How a layer's density follows a change of its velocities: times the change to this power
# (Gardner's rule, density ∝ Vp^0.25).
GARDNER_EXPONENT = 0.25


class Ground(Protocol):
    """A ground along a line: its column under any position (m along the line), the span beyond
    which it does not change, and its slowest shear velocity."""

    def column(self, position: float) -> VelocityModel: ...

    @property
    def span(self) -> tuple[float, float] | None:
        """The span (m along the line) the ground changes within: beyond it, on either side, one
        column (None: one column everywhere)."""
        ...

    @property
    def slowest_shear_velocity(self) -> float:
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
type Curve = tuple[float, tuple[Term, ...]]


def deeper_layers(layer_count: int) -> range:
    """The indices of a ground's deeper layers: the nearer half to the half-space of the layers
    above it, one at least (none for a half-space alone)."""
    above = layer_count - 1
    count = min(above, max(1, math.ceil(above / 2)))
    return range(above - count, above)


class Variation(Model):
    """A ground's smooth variation along a line: each layer's thickness (above the half-space) and
    velocities times a factor that changes with the position, the same beyond `span` (m) as at its
    nearer end. A factor is exp(A·Σ w·sin(2πx/λ + φ)), its curve's terms' weights summing to 1:
    within e^±A of 1, and its logarithm changing by A·2π/λ a metre at most. `thickness_curves`
    holds a curve for each layer above the half-space, `velocity_curves` one for each layer, the
    half-space last. `strength` is how strongly the deeper layers' bounds were widened (0 to 1);
    `trend` the logarithm of how many times the deeper layers' thickness changes from the span's
    start to its end, log-linearly, half of it either side of its middle (negative: they thin; 0:
    none)."""

    span: tuple[float, float]
    thickness_curves: tuple[Curve, ...]
    velocity_curves: tuple[Curve, ...]
    strength: float = 0.0
    trend: float = 0.0

    def factors(self, position: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Each layer's thickness factor (the half-space's 1) and velocity factor at `position`
        (m)."""
        start, end = self.span
        at = min(max(position, start), end)

        def factor(curve: Curve) -> float:
            amplitude, terms = curve
            wave = sum(
                weight * math.sin(2 * math.pi * at / wavelength + phase)
                for wavelength, phase, weight in terms
            )
            return math.exp(amplitude * wave)

        along = 2 * (at - start) / (end - start) - 1 if end > start else 0.0
        tilt = math.exp(self.trend * along / 2)
        deep = deeper_layers(len(self.thickness_curves) + 1)
        return (
            (
                *(
                    factor(curve) * (tilt if i in deep else 1.0)
                    for i, curve in enumerate(self.thickness_curves)
                ),
                1.0,
            ),
            tuple(factor(curve) for curve in self.velocity_curves),
        )

    def within(self, half_space: float) -> Variation:
        """This variation with the half-space's velocity factor within e^±`half_space`."""
        amplitude, terms = self.velocity_curves[-1]
        last = (min(amplitude, half_space), terms)
        return self.replace(velocity_curves=(*self.velocity_curves[:-1], last))


class LineGround(Model):
    """The ground along a line: `left` at its start and `right` where it has changed, the `change`
    at `change_start` or between `change_start` and `change_end` (m along the line), its smooth
    `variation` (None: none) over all of it, and its water table `water_table_depth` (m down;
    None: dry) under all of it. `left` and `right` are the dry grounds the change is between, and
    the variation's layers are theirs: the column under a position is the variation's there, then
    the table's (VelocityModel.with_water_table)."""

    change: LateralChange
    left: VelocityModel
    right: VelocityModel
    change_start: float
    change_end: float
    water_table_depth: NonNegativeFloat | None = None
    variation: Variation | None = None

    @model_validator(mode="after")
    def _checks(self) -> Self:
        if not self.change_start <= self.change_end:
            raise ValueError(
                "A change needs change_start <= change_end, got "
                f"{self.change_start} and {self.change_end}"
            )
        if self.variation is not None:
            layer_count = len(self.variation.velocity_curves)
            if not layer_count == self.left.layer_count == self.right.layer_count:
                raise ValueError(
                    f"A variation of {layer_count} layers cannot vary grounds of "
                    f"{self.left.layer_count} and {self.right.layer_count}"
                )
        return self

    def column(self, position: float) -> VelocityModel:
        """The column under `position` (m along the line): `left` before the change and `right`
        after it, a channel's `right` over its span only; varied there (Variation), the density
        with the velocities by Gardner's rule; then the water table, in whatever ground that is (a
        lens's included). It stands at (position, 0, 0), with no spread."""
        dry = self._dry(position)
        if self.water_table_depth is None:
            return dry
        return dry.with_water_table(self.water_table_depth)

    def _dry(self, position: float) -> VelocityModel:
        """The column under `position` before the water table."""
        base = self.base(position)
        thicknesses = base.thicknesses
        shear_velocities = base.shear_velocities
        compressional_velocities = base.compressional_velocities
        densities = base.densities
        if self.variation is not None:
            thickness_factors, velocity_factors = map(np.array, self.variation.factors(position))
            thicknesses = thicknesses * thickness_factors
            shear_velocities = shear_velocities * velocity_factors
            compressional_velocities = compressional_velocities * velocity_factors
            densities = densities * velocity_factors**GARDNER_EXPONENT
        return VelocityModel(
            thicknesses=thicknesses,
            shear_velocities=shear_velocities,
            compressional_velocities=compressional_velocities,
            densities=densities,
            shear_velocity_stds=np.zeros(base.layer_count),
            position=Coordinate(x=position, y=0.0, z=0.0),
        )

    def base(self, position: float) -> VelocityModel:
        """The ground the change puts under `position`, before the variation and the water
        table: `left`, `right` past a fault or inside a channel."""
        if self.change is LateralChange.FAULT:
            return self.left if position < self.change_start else self.right
        if self.change is LateralChange.CHANNEL:
            return self.right if self.change_start <= position <= self.change_end else self.left
        return self.left

    @property
    def span(self) -> tuple[float, float]:
        """The change's span and its variation's: beyond them, its ends' ground."""
        ends = (
            self.change_start,
            self.change_end,
            *(() if self.variation is None else self.variation.span),
        )
        return min(ends), max(ends)

    @property
    def slowest_shear_velocity(self) -> float:
        """Its two grounds' slowest shear velocity, before the variation: the water table leaves
        shear velocities as they are, and the variation slows a layer 1.6 times at most, well
        within the tenth a record is made for."""
        return float(min(self.left.shear_velocities.min(), self.right.shear_velocities.min()))


# Any of the kinds of ground, as a model's field holds one (a modeller's, a line's truth).
type AnyGround = VelocityModel | VelocitySection | VelocityGrid | LineGround


def to_grid(
    ground: Ground, positions: np.ndarray, depth_step: float, max_depth: float
) -> VelocityGrid:
    """`ground` on a grid: the columns under `positions` (m along the line), each sampled every
    `depth_step` m from elevation 0 to just above `max_depth` (m), as sigpipe samples a column (a
    sample on an interface takes the layer under it, so that a sample holds the cell below it; NaN
    above its surface), with their compressional velocities and densities, the grid's ground at
    each column's surface."""
    elevations = -depth_step * np.arange(round(max_depth / depth_step))
    found = [ground.column(float(position)) for position in positions]
    shear_velocities = np.array([one.sample_shear_velocities(elevations) for one in found])
    return VelocityGrid(
        positions=np.asarray(positions),
        elevations=elevations,
        shear_velocities=shear_velocities,
        shear_velocity_stds=np.zeros_like(shear_velocities),
        ground_elevations=np.array([one.position.z for one in found]),
        floor_elevations=np.full(len(found), elevations[-1]),
        compressional_velocities=np.array(
            [one.sample_compressional_velocities(elevations) for one in found]
        ),
        densities=np.array([one.sample_densities(elevations) for one in found]),
    )
