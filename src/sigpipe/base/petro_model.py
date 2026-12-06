"""A soil column (PetroModel) and its sections; a soil's type and properties, its grains' and
pore fluids' (Solazzi et al., 2021: the rock physics their profile is computed by,
sigpipe.algorithms.inversion.rayleigh.petro.rock_physics); the layers set under a column."""

from collections.abc import Iterator, Sequence
from enum import StrEnum
from typing import Self

import numpy as np
import numpy.typing as npt
from pydantic import Field, field_validator, model_validator

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.model import Array, Model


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


class GrainProperties(Model):
    """The shear and bulk moduli (GPa) and densities (kg/m³) of a soil's grains of clay, silt and
    sand."""

    mu_clay: float = 6.8
    mu_silt: float = 45.0
    mu_sand: float = 45.0
    k_clay: float = 25.0
    k_silt: float = 37.0
    k_sand: float = 37.0
    rho_clay: float = 2_580.0
    rho_silt: float = 2_600.0
    rho_sand: float = 2_600.0


DEFAULT_GRAIN_PROPERTIES = GrainProperties()


class FluidProperties(Model):
    """The densities (kg/m³) and bulk moduli (Pa) of the water and the air in a soil's pores."""

    rhow: float = 1_000.0
    rhoa: float = 1.0
    kw: float = 2.3e9
    ka: float = 1.01e5


DEFAULT_FLUID_PROPERTIES = FluidProperties()


class RockPhysicsResult(Model):
    """A soil column's rock physics, sampled every `dz` (m) from `dz` down (`zs`, m, negative
    down; `thks`, the samples' spacings): each sample's pressure head `hs` (m, its height over
    the water table, 0 or less under it), saturation `Sws` and effective saturation `Swes`, its
    pore fluid's bulk modulus `kfs` (Pa) and density `rhofs`, its bulk density `rhobs` (kg/m³),
    its frame's bulk and shear moduli `KHMs` and `muHMs` (Pa) and its P and S velocities `VPs`
    and `VSs` (m/s); each layer's grains' shear and bulk moduli `mus` and `ks` (Pa), density
    `rhos` and Poisson's ratio `nus`."""

    zs: Array
    dz: float
    thks: Array
    hs: Array
    Sws: Array
    Swes: Array
    mus: Array
    ks: Array
    rhos: Array
    nus: Array
    kfs: Array
    rhofs: Array
    rhobs: Array
    KHMs: Array
    muHMs: Array
    VPs: Array
    VSs: Array


class UnderLayer(Model):
    """A layer set under a soil column (m, m/s, kg/m³), its thickness 0 for the half-space that
    ends the ground."""

    thickness: float
    vp: float
    vs: float
    rho: float


class PetroModel(Model):
    soils: tuple[SoilType, ...]
    thicknesses: tuple[float, ...]
    Ns: tuple[int, ...]
    water_table_depth: float
    position: Coordinate

    @model_validator(mode="after")
    def _checks(self) -> Self:
        if not (len(self.soils) == len(self.thicknesses) == len(self.Ns)):
            raise ValueError(
                "soils, thicknesses, and Ns arrays must have the same length, "
                f"got {len(self.soils)}, {len(self.thicknesses)}, and {len(self.Ns)}"
            )

        if any(t <= 0 for t in self.thicknesses):
            raise ValueError(f"All thicknesses must be > 0, got {self.thicknesses}")

        if self.water_table_depth <= 0:
            raise ValueError(f"water_table_depth must be > 0, got {self.water_table_depth}")

        total_depth = np.sum(self.depths)
        if self.water_table_depth > total_depth:
            raise ValueError(
                "water table depth must be less than total depth, "
                f"got {self.water_table_depth}, and {total_depth}"
            )
        return self

    @property
    def n_layers(self) -> int:
        return len(self.soils)

    @property
    def depths(self) -> tuple[float, ...]:
        """Depth of the bottom of each layer (cumulative thickness)."""
        return tuple(float(d) for d in np.cumsum(self.thicknesses))

    def _sample_values(
        self,
        elevations: np.ndarray,
        values: tuple[SoilType, ...] | tuple[int, ...],
        fill_value: SoilType | float,
        dtype: npt.DTypeLike,
    ) -> np.ndarray:
        """
        Piecewise-constant sampling of layer values at given elevations.

        `fill_value` is used above the surface and below this profile's own
        total depth -- a profile is never extended past what it actually
        describes, so a shorter log next to deeper ones in a section reads
        as missing data there, not as a repeat of its last layer.
        """
        elevations = np.asarray(elevations, dtype=np.float32)
        depths = self.position.z - elevations

        bottoms = np.cumsum(np.asarray(self.thicknesses, dtype=np.float32))
        arr_values = np.asarray(values, dtype=dtype)

        idx = np.searchsorted(bottoms, depths, side="right")
        idx = np.minimum(idx, len(arr_values) - 1)

        out = np.full(elevations.shape, fill_value, dtype=dtype)
        valid = (depths >= 0) & (depths <= bottoms[-1])
        out[valid] = arr_values[idx[valid]]

        return out

    def sample_soil(self, elevations: np.ndarray) -> np.ndarray:
        """Sample soil types at elevations."""
        return self._sample_values(elevations, self.soils, SoilType.NONE, object)

    def sample_N(self, elevations: np.ndarray) -> np.ndarray:
        """Sample N values at elevations."""
        return self._sample_values(elevations, self.Ns, np.nan, np.float32)


class PetroModels(Model):
    petro_models: tuple[PetroModel, ...]

    @field_validator("petro_models", mode="before")
    @classmethod
    def _petro_models(cls, petro_models: Sequence[object]) -> Sequence[object]:
        if len(petro_models) == 0:
            raise ValueError("At least one petro model is required")
        return petro_models

    def __iter__(self) -> Iterator[PetroModel]:  # pyright: ignore[reportIncompatibleMethodOverride]
        return iter(self.petro_models)

    def __len__(self) -> int:
        return len(self.petro_models)

    def __getitem__(self, item: int) -> PetroModel:
        return self.petro_models[item]


class PetroGrid(Model):
    """A petrophysical section on a grid: the soils and N values by position and elevation (a
    cell outside its column's model: SoilType.NONE and NaN), and each column's water table's
    elevation."""

    positions: Array
    elevations: Array
    soil_grid: Array  # (positions, elevations), SoilType
    n_grid: Array  # (positions, elevations)
    water_table_elevations: Array  # per column

    @field_validator("soil_grid", mode="after")
    @classmethod
    def _soils(cls, soil_grid: np.ndarray) -> np.ndarray:
        """Its soils as SoilTypes: a grid read back from a file holds their names."""
        if soil_grid.dtype == object:
            return soil_grid
        return np.vectorize(SoilType, otypes=[object])(soil_grid)


class PetroModelsSection(PetroModels):
    @field_validator("petro_models", mode="after")
    @classmethod
    def _by_x(cls, petro_models: tuple[PetroModel, ...]) -> tuple[PetroModel, ...]:
        xs = [pm.position.x for pm in petro_models]
        if len(xs) != len(set(xs)):
            raise ValueError("All petro profiles must have unique x coordinate")

        return tuple(
            sorted(
                petro_models,
                key=lambda pm: pm.position.x,
            )
        )

    @property
    def xs(self) -> np.ndarray:
        return np.array(
            [pm.position.x for pm in self.petro_models],
            dtype=np.float32,
        )

    @property
    def topography(self) -> np.ndarray:
        return np.array(
            [pm.position.z for pm in self.petro_models],
            dtype=np.float32,
        )

    def to_grid(self, dz: float | None, dx: float | None = None) -> PetroGrid:
        """The section on a grid `dz` m by `dx` m (by default a hundredth of the thinnest layer
        and of the closest models' spacing), from the highest ground to the deepest floor: each
        column its nearest model's values."""
        profile_xs = np.array(
            [pm.position.x for pm in self.petro_models],
            dtype=np.float32,
        )

        if dx is None:
            if len(profile_xs) < 2:
                raise ValueError("dx must be given when there is only one profile")
            dx = float(np.min(np.diff(profile_xs))) / 100

        min_thickness = min(float(np.min(pm.thicknesses)) for pm in self.petro_models)

        if dz is None:
            dz = min_thickness / 100

        if dz > min_thickness:
            raise ValueError(
                f"dz ({dz}) must be smaller than the minimum layer thickness ({min_thickness})"
            )

        tops = [pm.position.z for pm in self.petro_models]

        bases = [
            pm.position.z
            - float(
                np.sum(
                    np.asarray(
                        pm.thicknesses,
                        dtype=np.float32,
                    )
                )
            )
            for pm in self.petro_models
        ]

        top = max(tops)
        bottom = min(bases)

        nz = int(np.floor((top - bottom) / dz)) + 1
        zs = (top - np.arange(nz, dtype=np.float32) * dz).astype(np.float32)

        per_profile_soils = np.array(
            [pm.sample_soil(zs) for pm in self.petro_models],
            dtype=object,
        )

        per_profile_Ns = np.array(
            [pm.sample_N(zs) for pm in self.petro_models],
            dtype=np.float32,
        )

        nx = int(np.floor((profile_xs.max() - profile_xs.min()) / dx)) + 1

        xs = (profile_xs.min() + np.arange(nx, dtype=np.float32) * dx).astype(np.float32)

        nearest = np.abs(xs[:, None] - profile_xs[None, :]).argmin(axis=1)

        # Water table depths are per-profile scalars, not layered like soils/Ns;
        # convert to elevation so callers can overlay it directly against zs.
        water_table_elevations = np.array(
            [pm.position.z - pm.water_table_depth for pm in self.petro_models],
            dtype=np.float32,
        )
        return PetroGrid(
            positions=xs,
            elevations=zs,
            soil_grid=per_profile_soils[nearest],
            n_grid=per_profile_Ns[nearest],
            water_table_elevations=water_table_elevations[nearest],
        )
