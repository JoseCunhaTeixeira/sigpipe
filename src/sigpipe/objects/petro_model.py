"""The petrophysical ground: a soil's type and properties (SoilType, SoilProperties, SOILS), a soil
of a type or of its own properties (AnySoil; its properties and its name, soil_properties and
soil_name) and with its grains' contacts (Soil), a column of soil layers under a position over
the elastic column under it (PetroModel), columns along a line (PetroSection) and a section on a
grid (PetroGrid); in m. The rock physics
by which a soil column gives its velocities and density (Solazzi et al., 2021):
sigpipe.algorithms.forward.rock_physics, its constants in
sigpipe.objects.rock_physics."""

from enum import StrEnum
from typing import Annotated, ClassVar, Literal, Self

import numpy as np
from pydantic import (
    Discriminator,
    Field,
    NonNegativeFloat,
    Tag,
    field_validator,
    model_validator,
)

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.model import Array, Float64Array, Model
from sigpipe.objects.velocity_model import VelocityModel


class SoilType(StrEnum):
    """A soil's type: Carsel and Parrish's (1988) classes and a clean sand, each one's
    properties in SOILS; NONE, no soil (a cell outside a column)."""

    NONE = ""
    CLAY = "clay"
    SILT = "silt"
    CLAY_LOAM = "clayloam"
    LOAM = "loam"
    LOAMY_SAND = "loamysand"
    CLEAN_SAND = "cleansand"
    SAND = "sand"
    SANDY_CLAY = "sandyclay"
    SANDY_CLAY_LOAM = "sandyclayloam"
    SANDY_LOAM = "sandyloam"


class SoilProperties(Model):
    """A soil's grains and pores: its grains' shares of sand and clay (the silt the rest), its
    porosity, van Genuchten's alpha (1/m, the inverse of its air-entry suction head) and n (how
    spread its pores are), and its residual water content (the water its pores keep however dry,
    a share of its volume)."""

    sand_fraction: float = Field(ge=0, le=1)
    clay_fraction: float = Field(ge=0, le=1)
    porosity: float = Field(gt=0, lt=1)
    van_genuchten_alpha: float = Field(gt=0)
    van_genuchten_n: float = Field(gt=1)
    residual_water_content: float = Field(ge=0)

    @model_validator(mode="after")
    def _checks(self) -> Self:
        if self.sand_fraction + self.clay_fraction > 1:
            raise ValueError(
                "sand_fraction and clay_fraction are shares of the grains, together 1 at most, "
                f"got {self.sand_fraction:g} and {self.clay_fraction:g}"
            )
        if self.residual_water_content >= self.porosity:
            raise ValueError(
                "residual_water_content must be under the porosity, got "
                f"{self.residual_water_content:g} and {self.porosity:g}"
            )
        return self

    @property
    def silt_fraction(self) -> float:
        return 1 - self.sand_fraction - self.clay_fraction


# Each type's properties (Carsel and Parrish, 1988; Solazzi et al., 2021).
SOILS: dict[SoilType, SoilProperties] = {
    soil: SoilProperties(sand_fraction=sand, clay_fraction=clay, porosity=porosity,
                         van_genuchten_alpha=alpha, van_genuchten_n=n,
                         residual_water_content=residual)
    for soil, (sand, clay, porosity, alpha, n, residual) in {
        SoilType.CLAY: (0.149, 0.552, 0.38, 0.8, 1.09, 0.068),
        SoilType.SILT: (0.058, 0.095, 0.46, 1.6, 1.37, 0.034),
        SoilType.CLAY_LOAM: (0.298, 0.326, 0.41, 1.9, 1.31, 0.095),
        SoilType.LOAM: (0.4, 0.197, 0.43, 3.6, 1.56, 0.078),
        SoilType.LOAMY_SAND: (0.809, 0.064, 0.41, 12.4, 1.28, 0.057),
        SoilType.CLEAN_SAND: (1.0, 0.0, 0.43, 14.5, 2.68, 0.045),
        SoilType.SAND: (0.927, 0.029, 0.43, 14.5, 2.68, 0.045),
        SoilType.SANDY_CLAY: (0.52, 0.43, 0.38, 2.7, 1.23, 0.1),
        SoilType.SANDY_CLAY_LOAM: (0.543, 0.274, 0.43, 1.0, 1.23, 0.089),
        SoilType.SANDY_LOAM: (0.634, 0.111, 0.41, 7.5, 1.89, 0.065),
    }.items()
}  # fmt: skip


def _soil_kind(soil: object) -> str:
    """Which a soil is: a type, by its name; else its own properties."""
    return "type" if isinstance(soil, str) else "properties"


# A soil: one of the types (its name in a file), or its own properties.
AnySoil = Annotated[
    Annotated[SoilType, Tag("type")] | Annotated[SoilProperties, Tag("properties")],
    Discriminator(_soil_kind),
]


def soil_properties(soil: AnySoil) -> SoilProperties:
    """`soil`'s grains' and pores' properties: its type's (SOILS), or its own."""
    return soil if isinstance(soil, SoilProperties) else SOILS[soil]


def soil_name(soil: AnySoil) -> str:
    """`soil`'s name, in a grid's cells and a figure's legend: its type's, or its own properties'
    ("own soil (sand 0.6, clay 0.1, porosity 0.4, alpha 2, n 1.5, residual 0.05)", each soil of
    its own properties its own name)."""
    if isinstance(soil, SoilType):
        return soil.value
    return (
        f"own soil (sand {soil.sand_fraction:g}, clay {soil.clay_fraction:g}, porosity "
        f"{soil.porosity:g}, alpha {soil.van_genuchten_alpha:g}, n {soil.van_genuchten_n:g}, "
        f"residual {soil.residual_water_content:g})"
    )


class Soil(Model):
    """A soil of one of the types (its properties SOILS') or of its own properties, its grains'
    coordination number (their contacts a grain) and the share of those contacts that do not
    slip."""

    kind: Literal["soil"] = "soil"
    soil: AnySoil
    coordination_number: float = Field(default=9.0, ge=1, allow_inf_nan=False)
    non_slipping_fraction: float = Field(default=0.3, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _a_type(self) -> Self:
        if self.soil is SoilType.NONE:
            kinds = [kind.value for kind in SoilType if kind is not SoilType.NONE]
            raise ValueError(
                f"A soil is of a type, one of {', '.join(kinds)}, or of its own properties, "
                "got none"
            )
        return self

    @property
    def properties(self) -> SoilProperties:
        """Its grains' and pores' properties: its type's, or its own."""
        return soil_properties(self.soil)


class PetroModel(Model):
    """A column of soil layers under `position` (its ground; z its elevation), the top layer
    first: each one's thickness (m, above 0), soil (a type, or its own properties), its grains'
    coordination number (1 or more) and the share of their contacts that do not slip; the water
    table's depth under its ground (m); and the elastic column under its last soil
    (`substratum`, its last layer the half-space), None when that soil reaches down for ever."""

    thicknesses: Float64Array
    soils: tuple[AnySoil, ...]
    coordination_numbers: Float64Array
    non_slipping_fractions: Float64Array
    water_table_depth: NonNegativeFloat
    substratum: VelocityModel | None = None
    position: Coordinate = Coordinate(x=0.0, y=0.0, z=0.0)

    @model_validator(mode="after")
    def _layers(self) -> Self:
        columns = {
            "thicknesses": self.thicknesses,
            "coordination_numbers": self.coordination_numbers,
            "non_slipping_fractions": self.non_slipping_fractions,
        }
        if any(values.ndim != 1 for values in columns.values()) or (
            len({len(self.soils), *(values.size for values in columns.values())}) != 1
        ):
            sizes = ", ".join(f"{name} {values.shape}" for name, values in columns.items())
            raise ValueError(
                f"one value a layer in each column, got soils {len(self.soils)}, {sizes}"
            )
        if not self.soils:
            raise ValueError("a column holds one layer at least")
        if SoilType.NONE in self.soils:
            raise ValueError(
                "every layer holds a soil, a type or its own properties, got soils "
                f"{[soil_name(soil) for soil in self.soils]}"
            )
        if not np.all(self.thicknesses > 0):
            raise ValueError(f"thicknesses must be above 0, got {self.thicknesses.tolist()}")
        if not np.all(self.coordination_numbers >= 1):
            raise ValueError(
                f"coordination_numbers must be 1 or more, got {self.coordination_numbers.tolist()}"
            )
        fractions = self.non_slipping_fractions
        if not np.all((fractions >= 0) & (fractions <= 1)):
            raise ValueError(
                f"non_slipping_fractions must be from 0 to 1, got {fractions.tolist()}"
            )
        return self

    @property
    def layer_count(self) -> int:
        return self.thicknesses.size

    @property
    def depths(self) -> np.ndarray:
        """Each layer's bottom, its depth (m) under the ground."""
        return np.cumsum(self.thicknesses)

    @property
    def properties(self) -> tuple[SoilProperties, ...]:
        """Each layer's grains' and pores' properties: its type's, or its own."""
        return tuple(soil_properties(soil) for soil in self.soils)

    def _sample(self, elevations: np.ndarray, values: np.ndarray, outside: object) -> np.ndarray:
        """`values`, one a layer, at `elevations` (float32): `outside` above its ground and below
        its last soil, a column never read past what it describes."""
        elevations = np.asarray(elevations, dtype=np.float32)
        depths = self.position.z - elevations
        bottoms = np.cumsum(np.asarray(self.thicknesses, dtype=np.float32))
        index = np.minimum(np.searchsorted(bottoms, depths, side="right"), values.size - 1)
        sampled = np.full(elevations.shape, outside, dtype=values.dtype)
        inside = (depths >= 0) & (depths <= bottoms[-1])
        sampled[inside] = values[index[inside]]
        return sampled

    def sample_soil_names(self, elevations: np.ndarray) -> np.ndarray:
        """Its soils' names at `elevations` (soil_name): "" outside the column."""
        return self._sample(elevations, np.array([soil_name(soil) for soil in self.soils]), "")

    def sample_coordination_numbers(self, elevations: np.ndarray) -> np.ndarray:
        """Its coordination numbers at `elevations` (float32): NaN outside the column."""
        return self._sample(
            elevations, np.asarray(self.coordination_numbers, dtype=np.float32), np.nan
        )


class PetroGrid(Model):
    """A petrophysical section on a grid: the soils (their names, soil_name; "" outside a
    column's model) and coordination numbers (NaN outside) by position and elevation, and each
    column's water table's elevation."""

    HDF5: ClassVar[bool] = True

    positions: Array
    elevations: Array
    soil_names: Array  # (positions, elevations)
    coordination_numbers: Array  # (positions, elevations)
    water_table_elevations: Array  # per column

    @field_validator("soil_names", mode="after")
    @classmethod
    def _names(cls, soil_names: np.ndarray) -> np.ndarray:
        if soil_names.dtype.kind != "U":
            raise ValueError(f"soil_names holds the soils' names as text, got {soil_names.dtype}")
        return soil_names


class PetroSection(Model):
    """Soil columns along a line (PetroModel), one at least, sorted by their position's x, each
    x once."""

    models: tuple[PetroModel, ...]

    @field_validator("models", mode="after")
    @classmethod
    def _by_position(cls, models: tuple[PetroModel, ...]) -> tuple[PetroModel, ...]:
        if not models:
            raise ValueError("a section holds one model at least")
        positions = [model.position.x for model in models]
        if len(set(positions)) != len(positions):
            raise ValueError(f"a section holds one model a position, got positions x {positions}")
        return tuple(sorted(models, key=lambda model: model.position.x))

    @property
    def positions(self) -> np.ndarray:
        return np.array([model.position.x for model in self.models], dtype=np.float32)

    @property
    def ground_elevations(self) -> np.ndarray:
        return np.array([model.position.z for model in self.models], dtype=np.float32)

    def to_grid(self, depth_step: float | None, position_step: float | None = None) -> PetroGrid:
        """The section on a grid `depth_step` m by `position_step` m (by default a hundredth of
        the thinnest layer and of the closest models' spacing), from the highest ground to the
        deepest floor: each column its nearest model's values."""
        model_positions = self.positions
        if position_step is None:
            if len(model_positions) < 2:
                raise ValueError("position_step must be given when there is only one model")
            position_step = float(np.min(np.diff(model_positions))) / 100

        min_thickness = min(float(np.min(model.thicknesses)) for model in self.models)
        if depth_step is None:
            depth_step = min_thickness / 100
        if depth_step > min_thickness:
            raise ValueError(
                f"depth_step ({depth_step}) must be smaller than the minimum layer thickness "
                f"({min_thickness})"
            )

        ground_elevations = [model.position.z for model in self.models]
        floor_elevations = [
            model.position.z - float(np.sum(np.asarray(model.thicknesses, dtype=np.float32)))
            for model in self.models
        ]
        top = max(ground_elevations)
        bottom = min(floor_elevations)
        elevation_count = int(np.floor((top - bottom) / depth_step)) + 1
        elevations = (top - np.arange(elevation_count, dtype=np.float32) * depth_step).astype(
            np.float32
        )
        position_count = (
            int(np.floor((model_positions.max() - model_positions.min()) / position_step)) + 1
        )
        positions = (
            model_positions.min() + np.arange(position_count, dtype=np.float32) * position_step
        ).astype(np.float32)
        nearest = np.abs(positions[:, None] - model_positions[None, :]).argmin(axis=1)
        water_table_elevations = np.array(
            [model.position.z - model.water_table_depth for model in self.models],
            dtype=np.float32,
        )
        soil_names = np.array([model.sample_soil_names(elevations) for model in self.models])
        coordination_numbers = np.array(
            [model.sample_coordination_numbers(elevations) for model in self.models],
            dtype=np.float32,
        )
        return PetroGrid(
            positions=positions,
            elevations=elevations,
            soil_names=soil_names[nearest],
            coordination_numbers=coordination_numbers[nearest],
            water_table_elevations=water_table_elevations[nearest],
        )
