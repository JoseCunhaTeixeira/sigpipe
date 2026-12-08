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
from numpy.typing import ArrayLike

from sigpipe.algorithms.forward.dispersion import mode_curve
from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.objects.petro_model import PetroModel, SoilProperties
from sigpipe.objects.rock_physics import RockPhysics, RockPhysicsProfile
from sigpipe.objects.velocity_model import VelocityModel

# The effective pressure on the frame when it is held constant (Zyserman et al., 2017), Pa.
CONSTANT_PRESSURE_PA = 101_325.0


def van_genuchten(
    pressure_heads: np.ndarray,
    alphas: np.ndarray,
    ns: np.ndarray,
    residual_saturations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The effective saturations and the saturations of soil at `pressure_heads` (m, its height
    over the water table; 0 or less, saturated), by van Genuchten's (1980) retention of its
    `alphas` (1/m) and `ns`, `residual_saturations` its residual water content over its
    porosity."""
    over = alphas * np.maximum(pressure_heads, 0.0)
    effective_saturations = np.where(pressure_heads <= 0, 1.0, (1 + over**ns) ** -(1 - 1 / ns))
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

    def hill(of_clay: float, of_silt: float, of_sand: float) -> np.ndarray:
        reuss = 1 / (clay_fractions / of_clay + silt_fractions / of_silt + sand_fractions / of_sand)
        voigt = clay_fractions * of_clay + silt_fractions * of_silt + sand_fractions * of_sand
        return 0.5 * (reuss + voigt)

    c = constants
    shear_moduli = hill(c.clay_shear_modulus, c.silt_shear_modulus, c.sand_shear_modulus)
    bulk_moduli = hill(c.clay_bulk_modulus, c.silt_bulk_modulus, c.sand_bulk_modulus)
    densities = (
        clay_fractions * c.clay_density
        + silt_fractions * c.silt_density
        + sand_fractions * c.sand_density
    )
    poisson_ratios = (3 * bulk_moduli - 2 * shear_moduli) / (2 * (3 * bulk_moduli + shear_moduli))
    return shear_moduli, bulk_moduli, densities, poisson_ratios


def effective_fluid(
    saturations: np.ndarray,
    porosities: np.ndarray,
    grain_densities: np.ndarray,
    constants: RockPhysics,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pore fluid's bulk moduli (Pa, Wood's: its water's and air's by their volumes) and
    densities (kg/m³) at `saturations`, and the bulk densities of a soil of `porosities` between
    grains of `grain_densities`."""
    c = constants
    bulk_moduli = 1.0 / (
        saturations / c.water_bulk_modulus + (1.0 - saturations) / c.air_bulk_modulus
    )
    densities = saturations * c.water_density + (1.0 - saturations) * c.air_density
    return bulk_moduli, densities, (1.0 - porosities) * grain_densities + porosities * densities


def hertz_mindlin(
    depths: np.ndarray,
    pressure_heads: np.ndarray,
    effective_saturations: np.ndarray,
    bulk_densities: np.ndarray,
    porosities: np.ndarray,
    grain_shear_moduli: np.ndarray,
    grain_poisson_ratios: np.ndarray,
    coordination_numbers: np.ndarray,
    non_slipping_fractions: np.ndarray,
    *,
    depth_step: float,
    constants: RockPhysics,
) -> tuple[np.ndarray, np.ndarray]:
    """The frame's bulk and shear moduli (Pa) at `depths` (m, sampled every `depth_step` from
    `depth_step` down), Hertz and Mindlin's: grains of `grain_shear_moduli` (Pa) and
    `grain_poisson_ratios`, `coordination_numbers` contacts a grain, a share
    `non_slipping_fractions` of them not slipping, under the constants' effective pressure:
    constant (CONSTANT_PRESSURE_PA); the weight of the column over them less the air's pressure
    (overburden); or that with the suction above the water table too (suction: `pressure_heads`
    over it, `effective_saturations`)."""
    g = constants.gravity
    if constants.effective_pressure == "constant":
        pressures = np.full(depths.shape, CONSTANT_PRESSURE_PA)
    else:
        pressures = np.cumsum(bulk_densities * g * depth_step) - constants.air_density * g * depths
        if constants.effective_pressure == "suction":
            suctions = np.where(
                pressure_heads <= 0,
                0.0,
                effective_saturations * constants.water_density * g * pressure_heads,
            )
            pressures = pressures + suctions
    stresses = (
        coordination_numbers**2
        * (1 - porosities) ** 2
        * grain_shear_moduli**2
        * pressures
        / (np.pi**2 * (1 - grain_poisson_ratios) ** 2)
    )
    slip_factors = (
        2 + 3 * non_slipping_fractions - (1 + 3 * non_slipping_fractions) * grain_poisson_ratios
    ) / (5 * (2 - grain_poisson_ratios))
    return (stresses / 18) ** (1 / 3), slip_factors * (3 * stresses / 2) ** (1 / 3)


def biot_gassmann(
    frame_bulk_moduli: np.ndarray,
    frame_shear_moduli: np.ndarray,
    grain_bulk_moduli: np.ndarray,
    fluid_bulk_moduli: np.ndarray,
    porosities: np.ndarray,
    bulk_densities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The compressional and shear velocities (m/s) of a frame of `frame_bulk_moduli` and
    `frame_shear_moduli` (Pa), its `porosities` holding a fluid of `fluid_bulk_moduli` between
    grains of `grain_bulk_moduli`, its bulk densities `bulk_densities`: Biot and Gassmann's."""
    biot_coefficients = 1 - frame_bulk_moduli / grain_bulk_moduli
    bulk_moduli = frame_bulk_moduli + biot_coefficients**2 / (
        porosities / fluid_bulk_moduli
        + (1 - porosities) / grain_bulk_moduli
        - frame_bulk_moduli / grain_bulk_moduli**2
    )
    return (
        np.sqrt((bulk_moduli + 4 / 3 * frame_shear_moduli) / bulk_densities),
        np.sqrt(frame_shear_moduli / bulk_densities),
    )


def rock_physics(
    model: PetroModel, *, depth_step: float = 0.01, constants: RockPhysics = RockPhysics()
) -> RockPhysicsProfile:
    """The rock physics of soil column `model`, each layer its soil's properties (its type's or
    its own), its coordination number and its non-slipping fraction, under its water table's
    head: sampled every `depth_step` from `depth_step` to its bottom, a layer holding a sample
    for each `depth_step` of its thickness (rounded), the deepest any left; under `constants`."""
    soils = model.properties
    bottom = float(np.sum(model.thicknesses))
    elevations = -np.arange(depth_step, bottom + depth_step, depth_step)
    depths = np.abs(elevations)
    counts = np.floor(model.thicknesses / depth_step + 0.5)
    layers = np.searchsorted(np.cumsum(counts), np.arange(elevations.size), side="right")
    layers = np.minimum(layers, len(soils) - 1)

    def by_sample(values: Sequence[float] | np.ndarray) -> np.ndarray:
        return np.asarray(values)[layers]

    porosities = by_sample([soil.porosity for soil in soils])
    pressure_heads = elevations + model.water_table_depth
    effective_saturations, saturations = van_genuchten(
        pressure_heads,
        by_sample([soil.van_genuchten_alpha for soil in soils]),
        by_sample([soil.van_genuchten_n for soil in soils]),
        by_sample([soil.residual_water_content / soil.porosity for soil in soils]),
    )
    grain_shear_moduli, grain_bulk_moduli, grain_densities, grain_poisson_ratios = hill_average(
        soils, constants
    )
    fluid_bulk_moduli, fluid_densities, bulk_densities = effective_fluid(
        saturations, porosities, grain_densities[layers], constants
    )
    frame_bulk_moduli, frame_shear_moduli = hertz_mindlin(
        depths,
        pressure_heads,
        effective_saturations,
        bulk_densities,
        porosities,
        grain_shear_moduli[layers],
        grain_poisson_ratios[layers],
        by_sample(model.coordination_numbers),
        by_sample(model.non_slipping_fractions),
        depth_step=depth_step,
        constants=constants,
    )
    compressional_velocities, shear_velocities = biot_gassmann(
        frame_bulk_moduli,
        frame_shear_moduli,
        grain_bulk_moduli[layers],
        fluid_bulk_moduli,
        porosities,
        bulk_densities,
    )
    return RockPhysicsProfile(
        depths=depths,
        pressure_heads=pressure_heads,
        saturations=saturations,
        effective_saturations=effective_saturations,
        fluid_bulk_moduli=fluid_bulk_moduli,
        fluid_densities=fluid_densities,
        bulk_densities=bulk_densities,
        frame_bulk_moduli=frame_bulk_moduli,
        frame_shear_moduli=frame_shear_moduli,
        compressional_velocities=compressional_velocities,
        shear_velocities=shear_velocities,
        grain_shear_moduli=grain_shear_moduli,
        grain_bulk_moduli=grain_bulk_moduli,
        grain_densities=grain_densities,
        grain_poisson_ratios=grain_poisson_ratios,
    )


def elastic_column(
    model: PetroModel, *, depth_step: float = 0.01, constants: RockPhysics = RockPhysics()
) -> VelocityModel:
    """Soil column `model`'s elastic column under its position: its rock physics sampled every
    `depth_step` under `constants`, each sample's spacing (one fewer than the samples) a layer of
    the first samples' velocities and density, the very last sample dropped, over its
    substratum's layers. Without a substratum the last sample's layer is the half-space: whatever
    soil is at the column's bottom reaches down for ever, which a ground seldom does, so a column
    compared with a model that assumes what is under it (Silex's, trained over a fixed bedrock)
    must hold that substratum, or the curve's low frequencies will not match."""
    profile = rock_physics(model, depth_step=depth_step, constants=constants)
    spacings = np.diff(profile.depths)
    layers = (
        spacings,
        profile.shear_velocities[: spacings.size],
        profile.compressional_velocities[: spacings.size],
        profile.bulk_densities[: spacings.size],
    )
    under = model.substratum
    if under is not None:
        below = (
            under.thicknesses,
            under.shear_velocities,
            under.compressional_velocities,
            under.densities,
        )
        layers = tuple(
            np.concatenate((values, deeper)) for values, deeper in zip(layers, below, strict=True)
        )
    thicknesses, shear_velocities, compressional_velocities, densities = layers
    return VelocityModel(
        thicknesses=thicknesses,
        shear_velocities=shear_velocities,
        compressional_velocities=compressional_velocities,
        densities=densities,
        position=model.position,
    )


def soil_dispersion(
    model: PetroModel,
    frequencies: ArrayLike,
    *,
    depth_step: float,
    min_depth_step: float,
    constants: RockPhysics,
) -> DispersionCurve | None:
    """Soil column `model`'s fundamental mode of Rayleigh waves, its phase velocities at
    `frequencies` (Hz), as Silex's training computes its curves: its elastic column's (`elastic_column`)
    at `depth_step`, or a tenth of it while the mode lacks a frequency, down to `min_depth_step`;
    the finest step's curve of the frequencies it holds. None where it holds none."""
    step = depth_step
    while True:
        curve = mode_curve(
            elastic_column(model, depth_step=step, constants=constants),
            frequencies,
            wave_type="rayleigh",
            velocity_type="phase",
            mode=0,
        )
        resolved = curve is not None and curve.frequencies.size == np.size(frequencies)
        if resolved or step / 10 < min_depth_step:
            return curve
        step /= 10
