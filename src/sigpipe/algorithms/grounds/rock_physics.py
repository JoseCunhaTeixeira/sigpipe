"""The rock physics of a partially saturated soil column (Solazzi et al., 2021): each sample's
saturation by van Genuchten's retention over the water table, its grains' moduli by Hill's
average of their clay, silt and sand, its pore fluid by Wood's mix of water and air, its frame by
Hertz and Mindlin's contacts under the column's weight (and, above the table, its suction), its
P and S velocities by Biot and Gassmann's equations. A soil column's elastic column, its samples
as layers over its substratum, and its dispersion, that column's (forward.dispersion).

Solazzi, S. G., Bodet, L., Holliger, K., & Jougnot, D. (2021). Surface-wave dispersion in
partially saturated soils: the role of capillary forces. Journal of Geophysical Research: Solid
Earth, 126, e2021JB022074. https://doi.org/10.1029/2021JB022074
"""

from collections.abc import Sequence

import numpy as np

from sigpipe.objects.grounds.petro_model import PetroModel, SoilProperties
from sigpipe.objects.grounds.rock_physics import SOIL_DEPTH_STEP_M, RockPhysics, RockPhysicsProfile
from sigpipe.objects.grounds.velocity_model import VelocityModel

# The effective pressure on the frame when it is held constant (Zyserman et al., 2017), Pa.
CONSTANT_PRESSURE_PA = 101_325.0


def van_genuchten(
    pressure_heads_m: np.ndarray,
    alphas_per_m: np.ndarray,
    ns: np.ndarray,
    residual_saturations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The effective saturations and the saturations of soil at `pressure_heads_m` (m, its height
    over the water table; 0 or less, saturated), by van Genuchten's (1980) retention of its
    `alphas_per_m` (1/m) and `ns`, `residual_saturations` its residual water content over its
    porosity."""
    over = alphas_per_m * np.maximum(pressure_heads_m, 0.0)
    effective_saturations = np.where(pressure_heads_m <= 0, 1.0, (1 + over**ns) ** -(1 - 1 / ns))
    saturations = effective_saturations * (1 - residual_saturations) + residual_saturations
    return effective_saturations, saturations


def hill_average(
    soils: Sequence[SoilProperties], constants: RockPhysics
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Each soil's grains' shear and bulk moduli (Pa), density (kg/m³) and Poisson's ratio: of
    their clay, silt and sand by their fractions, Hill's average of the Voigt and Reuss bounds
    for the moduli."""
    clay_fractions, silt_fractions, sand_fractions = (
        np.array([getattr(soil, fraction) for soil in soils])
        for fraction in ("clay_fraction", "silt_fraction", "sand_fraction")
    )

    def hill(of_clay_pa: float, of_silt_pa: float, of_sand_pa: float) -> np.ndarray:
        reuss_pa = 1 / (
            clay_fractions / of_clay_pa + silt_fractions / of_silt_pa + sand_fractions / of_sand_pa
        )
        voigt_pa = (
            clay_fractions * of_clay_pa + silt_fractions * of_silt_pa + sand_fractions * of_sand_pa
        )
        return 0.5 * (reuss_pa + voigt_pa)

    c = constants
    shear_moduli_pa = hill(
        c.clay_shear_modulus_pa, c.silt_shear_modulus_pa, c.sand_shear_modulus_pa
    )
    bulk_moduli_pa = hill(c.clay_bulk_modulus_pa, c.silt_bulk_modulus_pa, c.sand_bulk_modulus_pa)
    densities_kg_per_m3 = (
        clay_fractions * c.clay_density_kg_per_m3
        + silt_fractions * c.silt_density_kg_per_m3
        + sand_fractions * c.sand_density_kg_per_m3
    )
    poisson_ratios = (3 * bulk_moduli_pa - 2 * shear_moduli_pa) / (
        2 * (3 * bulk_moduli_pa + shear_moduli_pa)
    )
    return shear_moduli_pa, bulk_moduli_pa, densities_kg_per_m3, poisson_ratios


def effective_fluid(
    saturations: np.ndarray,
    porosities: np.ndarray,
    grain_densities_kg_per_m3: np.ndarray,
    constants: RockPhysics,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pore fluid's bulk moduli (Pa, Wood's: its water's and air's by their volumes) and
    densities (kg/m³) at `saturations`, and the bulk densities of a soil of `porosities` between
    grains of `grain_densities_kg_per_m3`."""
    c = constants
    bulk_moduli_pa = 1.0 / (
        saturations / c.water_bulk_modulus_pa + (1.0 - saturations) / c.air_bulk_modulus_pa
    )
    densities_kg_per_m3 = (
        saturations * c.water_density_kg_per_m3 + (1.0 - saturations) * c.air_density_kg_per_m3
    )
    return (
        bulk_moduli_pa,
        densities_kg_per_m3,
        (1.0 - porosities) * grain_densities_kg_per_m3 + porosities * densities_kg_per_m3,
    )


def hertz_mindlin(
    depths_m: np.ndarray,
    pressure_heads_m: np.ndarray,
    effective_saturations: np.ndarray,
    bulk_densities_kg_per_m3: np.ndarray,
    porosities: np.ndarray,
    grain_shear_moduli_pa: np.ndarray,
    grain_poisson_ratios: np.ndarray,
    coordination_numbers: np.ndarray,
    non_slipping_fractions: np.ndarray,
    *,
    depth_step_m: float,
    constants: RockPhysics,
) -> tuple[np.ndarray, np.ndarray]:
    """The frame's bulk and shear moduli (Pa) at `depths_m` (m, sampled every `depth_step_m` from
    `depth_step_m` down), Hertz and Mindlin's: grains of `grain_shear_moduli_pa` (Pa) and
    `grain_poisson_ratios`, `coordination_numbers` contacts a grain, a fraction
    `non_slipping_fractions` of them not slipping, under the constants' effective pressure:
    constant (CONSTANT_PRESSURE_PA); the weight of the column over them less the air's pressure
    (overburden); or that with the suction above the water table too (suction: `pressure_heads_m`
    over it, `effective_saturations`)."""
    g = constants.gravity_m_per_s2
    if constants.effective_pressure == "constant":
        pressures_pa = np.full(depths_m.shape, CONSTANT_PRESSURE_PA)
    else:
        pressures_pa = (
            np.cumsum(bulk_densities_kg_per_m3 * g * depth_step_m)
            - constants.air_density_kg_per_m3 * g * depths_m
        )
        if constants.effective_pressure == "suction":
            suctions = np.where(
                pressure_heads_m <= 0,
                0.0,
                effective_saturations * constants.water_density_kg_per_m3 * g * pressure_heads_m,
            )
            pressures_pa = pressures_pa + suctions
    stresses_pa = (
        coordination_numbers**2
        * (1 - porosities) ** 2
        * grain_shear_moduli_pa**2
        * pressures_pa
        / (np.pi**2 * (1 - grain_poisson_ratios) ** 2)
    )
    slip_factors = (
        2 + 3 * non_slipping_fractions - (1 + 3 * non_slipping_fractions) * grain_poisson_ratios
    ) / (5 * (2 - grain_poisson_ratios))
    return (stresses_pa / 18) ** (1 / 3), slip_factors * (3 * stresses_pa / 2) ** (1 / 3)


def biot_gassmann(
    frame_bulk_moduli_pa: np.ndarray,
    frame_shear_moduli_pa: np.ndarray,
    grain_bulk_moduli_pa: np.ndarray,
    fluid_bulk_moduli_pa: np.ndarray,
    porosities: np.ndarray,
    bulk_densities_kg_per_m3: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The compressional and shear velocities (m/s) of a frame of `frame_bulk_moduli_pa` and
    `frame_shear_moduli_pa` (Pa), its `porosities` holding a fluid of `fluid_bulk_moduli_pa` between
    grains of `grain_bulk_moduli_pa`, its bulk densities `bulk_densities_kg_per_m3`: Biot and
    Gassmann's."""
    biot_coefficients = 1 - frame_bulk_moduli_pa / grain_bulk_moduli_pa
    bulk_moduli_pa = frame_bulk_moduli_pa + biot_coefficients**2 / (
        porosities / fluid_bulk_moduli_pa
        + (1 - porosities) / grain_bulk_moduli_pa
        - frame_bulk_moduli_pa / grain_bulk_moduli_pa**2
    )
    return (
        np.sqrt((bulk_moduli_pa + 4 / 3 * frame_shear_moduli_pa) / bulk_densities_kg_per_m3),
        np.sqrt(frame_shear_moduli_pa / bulk_densities_kg_per_m3),
    )


def rock_physics(
    model: PetroModel,
    *,
    depth_step_m: float = SOIL_DEPTH_STEP_M,
    constants: RockPhysics = RockPhysics(),
) -> RockPhysicsProfile:
    """The rock physics of soil column `model`, each layer its soil's properties (its type's or
    its own), its coordination number and its non-slipping fraction, under its water table's
    head: sampled every `depth_step_m` from `depth_step_m` to its bottom, a layer holding a sample
    for each `depth_step_m` of its thickness (rounded), the deepest any left; under `constants`."""
    soils = model.properties
    bottom_depth_m = float(np.sum(model.thicknesses_m))
    elevations_m = -np.arange(depth_step_m, bottom_depth_m + depth_step_m, depth_step_m)
    depths_m = np.abs(elevations_m)
    counts = np.floor(model.thicknesses_m / depth_step_m + 0.5)
    layers = np.searchsorted(np.cumsum(counts), np.arange(elevations_m.size), side="right")
    layers = np.minimum(layers, len(soils) - 1)

    def by_sample(values: Sequence[float] | np.ndarray) -> np.ndarray:
        return np.asarray(values)[layers]

    porosities = by_sample([soil.porosity for soil in soils])
    pressure_heads_m = elevations_m + model.water_table_depth_m
    effective_saturations, saturations = van_genuchten(
        pressure_heads_m,
        by_sample([soil.van_genuchten_alpha_per_m for soil in soils]),
        by_sample([soil.van_genuchten_n for soil in soils]),
        by_sample([soil.residual_water_content / soil.porosity for soil in soils]),
    )
    grain_shear_moduli_pa, grain_bulk_moduli_pa, grain_densities_kg_per_m3, grain_poisson_ratios = (
        hill_average(soils, constants)
    )
    fluid_bulk_moduli_pa, fluid_densities_kg_per_m3, bulk_densities_kg_per_m3 = effective_fluid(
        saturations, porosities, grain_densities_kg_per_m3[layers], constants
    )
    frame_bulk_moduli_pa, frame_shear_moduli_pa = hertz_mindlin(
        depths_m,
        pressure_heads_m,
        effective_saturations,
        bulk_densities_kg_per_m3,
        porosities,
        grain_shear_moduli_pa[layers],
        grain_poisson_ratios[layers],
        by_sample(model.coordination_numbers),
        by_sample(model.non_slipping_fractions),
        depth_step_m=depth_step_m,
        constants=constants,
    )
    compressional_velocities_m_per_s, shear_velocities_m_per_s = biot_gassmann(
        frame_bulk_moduli_pa,
        frame_shear_moduli_pa,
        grain_bulk_moduli_pa[layers],
        fluid_bulk_moduli_pa,
        porosities,
        bulk_densities_kg_per_m3,
    )
    return RockPhysicsProfile(
        depths_m=depths_m,
        pressure_heads_m=pressure_heads_m,
        saturations=saturations,
        effective_saturations=effective_saturations,
        fluid_bulk_moduli_pa=fluid_bulk_moduli_pa,
        fluid_densities_kg_per_m3=fluid_densities_kg_per_m3,
        bulk_densities_kg_per_m3=bulk_densities_kg_per_m3,
        frame_bulk_moduli_pa=frame_bulk_moduli_pa,
        frame_shear_moduli_pa=frame_shear_moduli_pa,
        compressional_velocities_m_per_s=compressional_velocities_m_per_s,
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        grain_shear_moduli_pa=grain_shear_moduli_pa,
        grain_bulk_moduli_pa=grain_bulk_moduli_pa,
        grain_densities_kg_per_m3=grain_densities_kg_per_m3,
        grain_poisson_ratios=grain_poisson_ratios,
    )


def elastic_column(
    model: PetroModel,
    *,
    depth_step_m: float = SOIL_DEPTH_STEP_M,
    constants: RockPhysics = RockPhysics(),
) -> VelocityModel:
    """Soil column `model`'s elastic column under its position: its rock physics sampled every
    `depth_step_m` under `constants`, each sample's spacing (one fewer than the samples) a layer of
    the first samples' velocities and density, the very last sample dropped, over its
    substratum's layers. Without a substratum the last sample's layer is the half-space: whatever
    soil is at the column's bottom reaches down for ever, which a ground seldom does, so a column
    compared with a model that assumes what is under it (Silex's, trained over a fixed bedrock)
    must hold that substratum, or the curve's low frequencies will not match."""
    profile = rock_physics(model, depth_step_m=depth_step_m, constants=constants)
    spacings_m = np.diff(profile.depths_m)
    layers = (
        spacings_m,
        profile.shear_velocities_m_per_s[: spacings_m.size],
        profile.compressional_velocities_m_per_s[: spacings_m.size],
        profile.bulk_densities_kg_per_m3[: spacings_m.size],
    )
    under = model.substratum
    if under is not None:
        assert (
            under.densities_kg_per_m3 is not None
        )  # a soil column's substratum holds them (PetroModel)
        below = (
            under.thicknesses_m,
            under.shear_velocities_m_per_s,
            under.compressional_velocities_m_per_s,
            under.densities_kg_per_m3,
        )
        layers = tuple(
            np.concatenate((values, deeper)) for values, deeper in zip(layers, below, strict=True)
        )
    (
        thicknesses_m,
        shear_velocities_m_per_s,
        compressional_velocities_m_per_s,
        densities_kg_per_m3,
    ) = layers
    return VelocityModel(
        thicknesses_m=thicknesses_m,
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        compressional_velocities_m_per_s=compressional_velocities_m_per_s,
        densities_kg_per_m3=densities_kg_per_m3,
        position=model.position,
    )
