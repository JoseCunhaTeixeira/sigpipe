"""A soil column's rock physics (Solazzi et al., 2021): its constants (RockPhysics, in SI units)
and its profile with depth (RockPhysicsProfile), as
sigpipe.algorithms.forward.rock_physics computes it."""

from typing import ClassVar, Literal, Self

from pydantic import PositiveFloat, model_validator

from sigpipe.objects.model import Float64Array, Model

# The effective pressure on a soil's frame (RockPhysics.effective_pressure).
type EffectivePressure = Literal["constant", "overburden", "suction"]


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
    effective_pressure: EffectivePressure = "suction"


# A profile's values by the sample, and by the layer.
SAMPLED = (
    "depths",
    "pressure_heads",
    "saturations",
    "effective_saturations",
    "fluid_bulk_moduli",
    "fluid_densities",
    "bulk_densities",
    "frame_bulk_moduli",
    "frame_shear_moduli",
    "compressional_velocities",
    "shear_velocities",
)
LAYERED = ("grain_shear_moduli", "grain_bulk_moduli", "grain_densities", "grain_poisson_ratios")


class RockPhysicsProfile(Model):
    """A soil column's rock physics, sampled from its first sample's depth down (`depths`, m
    under its ground, every sample as deep again): each sample's pressure head (m, its height
    over the water table, 0 or less under it), saturation and effective saturation, its pore
    fluid's bulk modulus (Pa) and density (kg/m³), its bulk density, its frame's bulk and shear
    moduli (Pa) and its compressional and shear velocities (m/s); each layer's grains' shear and
    bulk moduli (Pa), density and Poisson's ratio."""

    HDF5: ClassVar[bool] = True

    depths: Float64Array
    pressure_heads: Float64Array
    saturations: Float64Array
    effective_saturations: Float64Array
    fluid_bulk_moduli: Float64Array
    fluid_densities: Float64Array
    bulk_densities: Float64Array
    frame_bulk_moduli: Float64Array
    frame_shear_moduli: Float64Array
    compressional_velocities: Float64Array
    shear_velocities: Float64Array
    grain_shear_moduli: Float64Array
    grain_bulk_moduli: Float64Array
    grain_densities: Float64Array
    grain_poisson_ratios: Float64Array

    @model_validator(mode="after")
    def _sizes(self) -> Self:
        for names in (SAMPLED, LAYERED):
            shapes = {getattr(self, name).shape for name in names}
            if len(shapes) != 1 or len(shapes.pop()) != 1:
                found = ", ".join(f"{name} {getattr(self, name).shape}" for name in names)
                raise ValueError(f"one value a sample, or one a layer, in each, got {found}")
        return self
