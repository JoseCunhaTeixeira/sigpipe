"""A profile's ground as a section: the windows' columns (SectionWindow) smoothed along it
(AlongProfile), its shear velocities on a grid with what the data inform (ProfileSection),
and a rock-physics quantity on a grid (RockPhysicsGrid)."""

from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from sigpipe.objects.grounds.velocity_model import VelocityGrid
from sigpipe.objects.inversion.inversion import ShearVelocitySpread
from sigpipe.objects.model import (
    Array,
    Float32Array,
    Float64Array,
    Model,
    array_schema,
    check_shapes,
)

# A rock-physics quantity of a soil section, named with its SI unit.
type RockPhysicsQuantity = Literal["shear_modulus_pa", "shear_velocity_m_per_s"]


class AlongProfile(Model):
    """A section's columns smoothed along the profile
    (sigpipe.algorithms.grounds.sections.velocity's `along_profile`): their positions, ground and
    floor elevations, the cells outside them, and the smoothing's window length."""

    HDF5: ClassVar[bool] = True

    positions_m: Float64Array
    ground_elevations_m: Float64Array
    floor_elevations_m: Float64Array
    empty: Annotated[Array, array_schema(2, "boolean")]  # (positions, elevations)
    window_length_m: float


class SectionWindow(Model):
    """A window's column in the sections: its middle, its ground's elevation, how deep its model
    reaches and how deep its data inform it (m; None when its measures do not say)."""

    position_m: float
    ground_elevation_m: float
    max_depth_m: float
    informed_depth_m: float | None
    # Per INTERFACE_DEPTH_STEP_M from its ground, the fraction of its kept models with an interface
    # there (None when its measures do not say).
    interface_fractions: tuple[float, ...] | None = None
    # Its kept models' shear velocities at each depth, as their 10th, 50th and 90th percentiles
    # (None: none).
    shear_velocity_spread: ShearVelocitySpread | None = None


class ProfileSection(Model):
    """A profile's shear velocities on a grid (`grid`, smoothed along the profile), its `windows`'
    columns, and what the data inform on it: down to where in each column, the fraction of the kept
    models with an interface, their relative uncertainty."""

    HDF5: ClassVar[bool] = True

    grid: VelocityGrid
    windows: tuple[SectionWindow, ...]  # by position
    # Per column of the grid, the elevation down to which the data inform it (NaN: not known),
    # smoothed across positions as the grid is.
    informed_elevations_m: Annotated[Array, array_schema(nullable=True)]
    # On the grid, the fraction of the kept models with an interface (NaN: not known).
    interface_fractions: Annotated[Float32Array, array_schema(2, nullable=True)]
    # On the grid, the kept models' relative uncertainty of their shear velocities,
    # U(z) = (P90 - P10) / (2 P50) (NaN: not known): what the depth informed is read from.
    shear_velocity_uncertainties: Annotated[Float32Array, array_schema(2, nullable=True)]

    @model_validator(mode="after")
    def _on_its_grid(self) -> Self:
        cells = self.grid.shear_velocities_m_per_s.shape
        names = ("interface_fractions", "shear_velocity_uncertainties")
        check_shapes(self, cells, names, "grid's positions and elevations")
        check_shapes(self, cells[:1], ("informed_elevations_m",), "grid's positions")
        return self


class RockPhysicsGrid(Model):
    """A rock-physics `quantity` along the profile, in its SI unit (Pa, m/s, as its name says): one
    column per inverted window, on the elevations its maker chose."""

    HDF5: ClassVar[bool] = True

    positions_m: Float64Array
    elevations_m: Float64Array
    values: Annotated[Float32Array, array_schema(2, nullable=True)]  # NaN outside its columns
    quantity: RockPhysicsQuantity

    @model_validator(mode="after")
    def _on_its_axes(self) -> Self:
        cells = (self.positions_m.size, self.elevations_m.size)
        check_shapes(self, cells, ("values",), "positions and elevations")
        return self
