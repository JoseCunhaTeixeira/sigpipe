"""The petrophysical ground: a soil's type and properties (SoilType, SoilProperties, SOILS), a soil
of a type or of its own properties (AnySoil; its properties and its name, soil_properties and
soil_name) and with its grains' contacts (Soil), a column of soil layers under a position over
the elastic column under it (PetroModel), columns along a line (PetroSection) and a section on a
grid (PetroGrid); in m. The rock physics
by which a soil column gives its velocities and density (Solazzi et al., 2021):
sigpipe.algorithms.inversion.rayleigh.petro.rock_physics, its constants in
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

    sand: float = Field(ge=0, le=1)
    clay: float = Field(ge=0, le=1)
    porosity: float = Field(gt=0, lt=1)
    vg_alpha: float = Field(gt=0)
    vg_n: float = Field(gt=1)
    residual_water: float = Field(ge=0)

    @model_validator(mode="after")
    def _checks(self) -> Self:
        if self.sand + self.clay > 1:
            raise ValueError(
                f"sand and clay are shares of the grains, together 1 at most, got {self.sand:g}"
                f" and {self.clay:g}"
            )
        if self.residual_water >= self.porosity:
            raise ValueError(
                f"residual_water must be under the porosity, got {self.residual_water:g} and "
                f"{self.porosity:g}"
            )
        return self

    @property
    def silt(self) -> float:
        return 1 - self.sand - self.clay


# Each type's properties (Carsel and Parrish, 1988; Solazzi et al., 2021).
SOILS: dict[SoilType, SoilProperties] = {
    soil: SoilProperties(sand=sand, clay=clay, porosity=porosity, vg_alpha=alpha, vg_n=n,
                         residual_water=residual)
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
        f"own soil (sand {soil.sand:g}, clay {soil.clay:g}, porosity {soil.porosity:g}, "
        f"alpha {soil.vg_alpha:g}, n {soil.vg_n:g}, residual {soil.residual_water:g})"
    )


class Soil(Model):
    """A soil of one of the types (its properties SOILS') or of its own properties, its grains'
    coordination number `n` (their contacts a grain) and the share `frac` of those contacts that
    do not slip."""

    kind: Literal["soil"] = "soil"
    soil: AnySoil
    n: float = Field(default=9.0, ge=1, allow_inf_nan=False)
    frac: float = Field(default=0.3, ge=0.0, le=1.0)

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
    coordination number `n` (1 or more) and the share `frac` of their contacts that do not slip;
    the water table's depth under its ground (m); and the elastic column under its last soil
    (`under`, its last layer the half-space), None when that soil reaches down for ever."""

    thickness: Float64Array
    soil: tuple[AnySoil, ...]
    n: Float64Array
    frac: Float64Array
    water_table: NonNegativeFloat
    under: VelocityModel | None = None
    position: Coordinate = Coordinate(x=0.0, y=0.0, z=0.0)

    @model_validator(mode="after")
    def _layers(self) -> Self:
        columns = {"thickness": self.thickness, "n": self.n, "frac": self.frac}
        if any(values.ndim != 1 for values in columns.values()) or (
            len({len(self.soil), *(values.size for values in columns.values())}) != 1
        ):
            sizes = ", ".join(f"{name} {values.shape}" for name, values in columns.items())
            raise ValueError(
                f"one value a layer in each column, got soil {len(self.soil)}, {sizes}"
            )
        if not self.soil:
            raise ValueError("a column holds one layer at least")
        if SoilType.NONE in self.soil:
            raise ValueError(
                "every layer holds a soil, a type or its own properties, got soil "
                f"{[soil_name(soil) for soil in self.soil]}"
            )
        if not np.all(self.thickness > 0):
            raise ValueError(f"thickness must be above 0, got {self.thickness.tolist()}")
        if not np.all(self.n >= 1):
            raise ValueError(f"n must be 1 or more, got {self.n.tolist()}")
        if not np.all((self.frac >= 0) & (self.frac <= 1)):
            raise ValueError(f"frac must be from 0 to 1, got {self.frac.tolist()}")
        return self

    @property
    def n_layers(self) -> int:
        return self.thickness.size

    @property
    def depths(self) -> np.ndarray:
        """Each layer's bottom, its depth (m) under the ground."""
        return np.cumsum(self.thickness)

    @property
    def properties(self) -> tuple[SoilProperties, ...]:
        """Each layer's grains' and pores' properties: its type's, or its own."""
        return tuple(soil_properties(soil) for soil in self.soil)

    def _sample(self, elevations: np.ndarray, values: np.ndarray, outside: object) -> np.ndarray:
        """`values`, one a layer, at `elevations` (float32): `outside` above its ground and below
        its last soil, a column never read past what it describes."""
        elevations = np.asarray(elevations, dtype=np.float32)
        depths = self.position.z - elevations
        bottoms = np.cumsum(np.asarray(self.thickness, dtype=np.float32))
        index = np.minimum(np.searchsorted(bottoms, depths, side="right"), values.size - 1)
        sampled = np.full(elevations.shape, outside, dtype=values.dtype)
        inside = (depths >= 0) & (depths <= bottoms[-1])
        sampled[inside] = values[index[inside]]
        return sampled

    def sample_soil(self, elevations: np.ndarray) -> np.ndarray:
        """Its soils' names at `elevations` (soil_name): "" outside the column."""
        return self._sample(elevations, np.array([soil_name(soil) for soil in self.soil]), "")

    def sample_n(self, elevations: np.ndarray) -> np.ndarray:
        """Its coordination numbers at `elevations` (float32): NaN outside the column."""
        return self._sample(elevations, np.asarray(self.n, dtype=np.float32), np.nan)


class PetroGrid(Model):
    """A petrophysical section on a grid: the soils (their names, soil_name; "" outside a
    column's model) and coordination numbers (NaN outside) by position and elevation, and each
    column's water table's elevation."""

    HDF5: ClassVar[bool] = True

    positions: Array
    elevations: Array
    soil: Array  # (positions, elevations)
    n: Array  # (positions, elevations)
    water_table: Array  # per column

    @field_validator("soil", mode="after")
    @classmethod
    def _names(cls, soil: np.ndarray) -> np.ndarray:
        if soil.dtype.kind != "U":
            raise ValueError(f"soil holds the soils' names as text, got {soil.dtype}")
        return soil


class PetroSection(Model):
    """Soil columns along a line (PetroModel), one at least, sorted by their position's x, each
    x once."""

    models: tuple[PetroModel, ...]

    @field_validator("models", mode="after")
    @classmethod
    def _by_x(cls, models: tuple[PetroModel, ...]) -> tuple[PetroModel, ...]:
        if not models:
            raise ValueError("a section holds one model at least")
        xs = [model.position.x for model in models]
        if len(set(xs)) != len(xs):
            raise ValueError(f"a section holds one model a position, got positions x {xs}")
        return tuple(sorted(models, key=lambda model: model.position.x))

    @property
    def xs(self) -> np.ndarray:
        return np.array([model.position.x for model in self.models], dtype=np.float32)

    @property
    def topography(self) -> np.ndarray:
        return np.array([model.position.z for model in self.models], dtype=np.float32)

    def to_grid(self, dz: float | None, dx: float | None = None) -> PetroGrid:
        """The section on a grid `dz` m by `dx` m (by default a hundredth of the thinnest layer
        and of the closest models' spacing), from the highest ground to the deepest floor: each
        column its nearest model's values."""
        profile_xs = self.xs
        if dx is None:
            if len(profile_xs) < 2:
                raise ValueError("dx must be given when there is only one profile")
            dx = float(np.min(np.diff(profile_xs))) / 100

        min_thickness = min(float(np.min(model.thickness)) for model in self.models)
        if dz is None:
            dz = min_thickness / 100
        if dz > min_thickness:
            raise ValueError(
                f"dz ({dz}) must be smaller than the minimum layer thickness ({min_thickness})"
            )

        tops = [model.position.z for model in self.models]
        bases = [
            model.position.z - float(np.sum(np.asarray(model.thickness, dtype=np.float32)))
            for model in self.models
        ]
        top = max(tops)
        bottom = min(bases)
        nz = int(np.floor((top - bottom) / dz)) + 1
        zs = (top - np.arange(nz, dtype=np.float32) * dz).astype(np.float32)
        nx = int(np.floor((profile_xs.max() - profile_xs.min()) / dx)) + 1
        xs = (profile_xs.min() + np.arange(nx, dtype=np.float32) * dx).astype(np.float32)
        nearest = np.abs(xs[:, None] - profile_xs[None, :]).argmin(axis=1)
        water_table = np.array(
            [model.position.z - model.water_table for model in self.models], dtype=np.float32
        )
        return PetroGrid(
            positions=xs,
            elevations=zs,
            soil=np.array([model.sample_soil(zs) for model in self.models])[nearest],
            n=np.array([model.sample_n(zs) for model in self.models], dtype=np.float32)[nearest],
            water_table=water_table[nearest],
        )
