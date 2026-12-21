"""A soil column's rock physics (Solazzi et al., 2021): its constants (RockPhysics, in SI units)
and its values with depth (RockPhysicsColumn), as
sigpipe.algorithms.grounds.rock_physics computes it."""

from typing import ClassVar, Literal, Self

from pydantic import model_validator

from sigpipe.objects.model import Float64Array, Model, Positive

# The depth step (m) a soil column's rock physics is sampled at, 1 cm: its RockPhysicsColumns, its
# elastic columns and the sections of a profile's soils.
SOIL_DEPTH_STEP_M = 0.01
# The effective pressure on a soil's frame (RockPhysics.effective_pressure).
type EffectivePressure = Literal["constant", "overburden", "suction"]


class RockPhysics(Model):
    """The rock physics' constants, in SI units: the shear and bulk moduli (Pa) and the densities
    (kg/m³) of a soil's grains of clay, silt and sand; the water's and the air's densities and
    bulk moduli; the gravity (m/s²); and the effective pressure on the frame: the atmosphere's
    (constant), the weight of the column over it less the air's pressure (overburden), and that
    with the suction above the water table (suction)."""

    clay_shear_modulus_pa: Positive = 6.8e9
    silt_shear_modulus_pa: Positive = 45e9
    sand_shear_modulus_pa: Positive = 45e9
    clay_bulk_modulus_pa: Positive = 25e9
    silt_bulk_modulus_pa: Positive = 37e9
    sand_bulk_modulus_pa: Positive = 37e9
    clay_density_kg_per_m3: Positive = 2_580.0
    silt_density_kg_per_m3: Positive = 2_600.0
    sand_density_kg_per_m3: Positive = 2_600.0
    water_density_kg_per_m3: Positive = 1_000.0
    air_density_kg_per_m3: Positive = 1.0
    water_bulk_modulus_pa: Positive = 2.3e9
    air_bulk_modulus_pa: Positive = 1.01e5
    gravity_m_per_s2: Positive = 9.82
    effective_pressure: EffectivePressure = "suction"


# A RockPhysicsColumn's values by the sample, and by the layer.
SAMPLED = (
    "depths_m",
    "pressure_heads_m",
    "saturations",
    "effective_saturations",
    "fluid_bulk_moduli_pa",
    "fluid_densities_kg_per_m3",
    "bulk_densities_kg_per_m3",
    "frame_bulk_moduli_pa",
    "frame_shear_moduli_pa",
    "compressional_velocities_m_per_s",
    "shear_velocities_m_per_s",
)
LAYERED = (
    "grain_shear_moduli_pa",
    "grain_bulk_moduli_pa",
    "grain_densities_kg_per_m3",
    "grain_poisson_ratios",
)


class RockPhysicsColumn(Model):
    """A soil column's rock physics, sampled from its first sample's depth down (`depths_m`, m
    under its ground, every sample as deep again): each sample's pressure head (m, its height
    over the water table, 0 or less under it), saturation and effective saturation, its pore
    fluid's bulk modulus (Pa) and density (kg/m³), its bulk density, its frame's bulk and shear
    moduli (Pa) and its compressional and shear velocities (m/s); each layer's grains' shear and
    bulk moduli (Pa), density and Poisson's ratio."""

    HDF5: ClassVar[bool] = True

    depths_m: Float64Array
    pressure_heads_m: Float64Array
    saturations: Float64Array
    effective_saturations: Float64Array
    fluid_bulk_moduli_pa: Float64Array
    fluid_densities_kg_per_m3: Float64Array
    bulk_densities_kg_per_m3: Float64Array
    frame_bulk_moduli_pa: Float64Array
    frame_shear_moduli_pa: Float64Array
    compressional_velocities_m_per_s: Float64Array
    shear_velocities_m_per_s: Float64Array
    grain_shear_moduli_pa: Float64Array
    grain_bulk_moduli_pa: Float64Array
    grain_densities_kg_per_m3: Float64Array
    grain_poisson_ratios: Float64Array

    @model_validator(mode="after")
    def _sizes(self) -> Self:
        for names in (SAMPLED, LAYERED):
            shapes = {getattr(self, name).shape for name in names}
            if len(shapes) != 1 or len(shapes.pop()) != 1:
                found = ", ".join(f"{name} {getattr(self, name).shape}" for name in names)
                raise ValueError(f"one value a sample, or one a layer, in each, got {found}")
        return self
