"""A soil column's rock physics (Solazzi et al., 2021): its constants (RockPhysics, in SI units)
and its profile with depth (RockPhysicsProfile), as
sigpipe.algorithms.inversion.rayleigh.petro.rock_physics computes it."""

from typing import ClassVar, Literal, Self

from pydantic import PositiveFloat, model_validator

from sigpipe.objects.model import Float64Array, Model


class RockPhysics(Model):
    """The rock physics' constants, in SI units: the shear and bulk moduli (Pa) and the densities
    (kg/m³) of a soil's grains of clay, silt and sand; the water's and the air's densities and
    bulk moduli; the gravity (m/s²); and the effective pressure on the frame: the atmosphere's
    (constant), the weight of the column over it less the air's pressure (overburden), and that
    with the suction above the water table (suction)."""

    clay_shear_modulus: PositiveFloat = 6.8e9
    silt_shear_modulus: PositiveFloat = 45e9
    sand_shear_modulus: PositiveFloat = 45e9
    clay_bulk_modulus: PositiveFloat = 25e9
    silt_bulk_modulus: PositiveFloat = 37e9
    sand_bulk_modulus: PositiveFloat = 37e9
    clay_density: PositiveFloat = 2_580.0
    silt_density: PositiveFloat = 2_600.0
    sand_density: PositiveFloat = 2_600.0
    water_density: PositiveFloat = 1_000.0
    air_density: PositiveFloat = 1.0
    water_bulk_modulus: PositiveFloat = 2.3e9
    air_bulk_modulus: PositiveFloat = 1.01e5
    gravity: PositiveFloat = 9.82
    effective_pressure: Literal["constant", "overburden", "suction"] = "suction"


# A profile's values by the sample, and by the layer.
SAMPLED = (
    "depth",
    "pressure_head",
    "saturation",
    "effective_saturation",
    "fluid_bulk_modulus",
    "fluid_density",
    "bulk_density",
    "frame_bulk_modulus",
    "frame_shear_modulus",
    "vp",
    "vs",
)
LAYERED = ("grain_shear_modulus", "grain_bulk_modulus", "grain_density", "grain_poisson_ratio")


class RockPhysicsProfile(Model):
    """A soil column's rock physics, sampled from its first sample's depth down (`depth`, m
    under its ground, every sample as deep again): each sample's pressure head (m, its height
    over the water table, 0 or less under it), saturation and effective saturation, its pore
    fluid's bulk modulus (Pa) and density (kg/m³), its bulk density, its frame's bulk and shear
    moduli (Pa) and its P and S velocities (m/s); each layer's grains' shear and bulk moduli
    (Pa), density and Poisson's ratio."""

    HDF5: ClassVar[bool] = True

    depth: Float64Array
    pressure_head: Float64Array
    saturation: Float64Array
    effective_saturation: Float64Array
    fluid_bulk_modulus: Float64Array
    fluid_density: Float64Array
    bulk_density: Float64Array
    frame_bulk_modulus: Float64Array
    frame_shear_modulus: Float64Array
    vp: Float64Array
    vs: Float64Array
    grain_shear_modulus: Float64Array
    grain_bulk_modulus: Float64Array
    grain_density: Float64Array
    grain_poisson_ratio: Float64Array

    @model_validator(mode="after")
    def _sizes(self) -> Self:
        for names in (SAMPLED, LAYERED):
            shapes = {getattr(self, name).shape for name in names}
            if len(shapes) != 1 or len(shapes.pop()) != 1:
                found = ", ".join(f"{name} {getattr(self, name).shape}" for name in names)
                raise ValueError(f"one value a sample, or one a layer, in each, got {found}")
        return self
