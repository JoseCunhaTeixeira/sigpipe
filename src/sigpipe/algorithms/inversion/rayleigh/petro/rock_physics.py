"""The rock physics of a partially saturated soil column (Solazzi et al., 2021): each sample's
saturation by van Genuchten's retention over the water table, its grains' moduli by Hill's
average of their clay, silt and sand, its pore fluid by Wood's mix of water and air, its frame by
Hertz and Mindlin's contacts under the column's weight (and, above the table, its suction), its
P and S velocities by Biot and Gassmann's equations.

Solazzi, S. G., Bodet, L., Holliger, K., & Jougnot, D. (2021). Surface-wave dispersion in
partially saturated soils: the role of capillary forces. Journal of Geophysical Research: Solid
Earth, 126, e2021JB022074. https://doi.org/10.1029/2021JB022074
"""

from collections.abc import Sequence

import numpy as np

from sigpipe.objects.petro_model import PetroModel, SoilProperties
from sigpipe.objects.rock_physics import RockPhysics, RockPhysicsProfile

# The effective pressure on the frame when it is held constant (Zyserman et al., 2017), Pa.
CONSTANT_PRESSURE_PA = 101_325.0


def van_genuchten(
    heads: np.ndarray, alpha: np.ndarray, n: np.ndarray, residual_saturation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The effective saturation and the saturation of soil at pressure heads `heads` (m, its
    height over the water table; 0 or less, saturated), by van Genuchten's (1980) retention of
    its `alpha` (1/m) and `n`, `residual_saturation` its residual water over its porosity."""
    over = alpha * np.maximum(heads, 0.0)
    effective = np.where(heads <= 0, 1.0, (1 + over**n) ** -(1 - 1 / n))
    return effective, effective * (1 - residual_saturation) + residual_saturation


def hill_average(
    soils: Sequence[SoilProperties], constants: RockPhysics
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Each soil's grains' shear and bulk moduli (Pa), density (kg/m³) and Poisson's ratio: of
    their clay, silt and sand by their shares, Hill's average of the Voigt and Reuss bounds for
    the moduli."""
    clay, silt, sand = (np.array([getattr(soil, share) for soil in soils])
                        for share in ("clay", "silt", "sand"))  # fmt: skip

    def hill(of_clay: float, of_silt: float, of_sand: float) -> np.ndarray:
        reuss = 1 / (clay / of_clay + silt / of_silt + sand / of_sand)
        voigt = clay * of_clay + silt * of_silt + sand * of_sand
        return 0.5 * (reuss + voigt)

    c = constants
    shear = hill(c.clay_shear_modulus, c.silt_shear_modulus, c.sand_shear_modulus)
    bulk = hill(c.clay_bulk_modulus, c.silt_bulk_modulus, c.sand_bulk_modulus)
    density = clay * c.clay_density + silt * c.silt_density + sand * c.sand_density
    return shear, bulk, density, (3 * bulk - 2 * shear) / (2 * (3 * bulk + shear))


def effective_fluid(
    saturation: np.ndarray, porosity: np.ndarray, grain_density: np.ndarray, constants: RockPhysics
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pore fluid's bulk modulus (Pa, Wood's: its water's and air's by their volumes) and
    density (kg/m³) at `saturation`, and the bulk density of a soil of `porosity` between grains
    of `grain_density`."""
    c = constants
    bulk = 1.0 / (saturation / c.water_bulk_modulus + (1.0 - saturation) / c.air_bulk_modulus)
    density = saturation * c.water_density + (1.0 - saturation) * c.air_density
    return bulk, density, (1.0 - porosity) * grain_density + porosity * density


def hertz_mindlin(
    depths: np.ndarray,
    heads: np.ndarray,
    effective_saturation: np.ndarray,
    bulk_density: np.ndarray,
    porosity: np.ndarray,
    grain_shear: np.ndarray,
    grain_poisson: np.ndarray,
    contacts: np.ndarray,
    frac: np.ndarray,
    *,
    dz: float,
    constants: RockPhysics,
) -> tuple[np.ndarray, np.ndarray]:
    """The frame's bulk and shear moduli (Pa) at `depths` (m, sampled every `dz` from `dz`
    down), Hertz and Mindlin's: grains of `grain_shear` (Pa) and `grain_poisson`, `contacts` a
    grain, a share `frac` of them not slipping, under the constants' effective pressure:
    constant (CONSTANT_PRESSURE_PA); the weight of the column over them less the air's pressure
    (overburden); or that with the suction above the water table too (suction: `heads` over it,
    `effective_saturation`)."""
    g = constants.gravity
    if constants.effective_pressure == "constant":
        pressure = np.full(depths.shape, CONSTANT_PRESSURE_PA)
    else:
        pressure = np.cumsum(bulk_density * g * dz) - constants.air_density * g * depths
        if constants.effective_pressure == "suction":
            suction = np.where(
                heads <= 0, 0.0, effective_saturation * constants.water_density * g * heads
            )
            pressure = pressure + suction
    stress = (contacts**2 * (1 - porosity) ** 2 * grain_shear**2 * pressure
              / (np.pi**2 * (1 - grain_poisson) ** 2))  # fmt: skip
    slipping = (2 + 3 * frac - (1 + 3 * frac) * grain_poisson) / (5 * (2 - grain_poisson))
    return (stress / 18) ** (1 / 3), slipping * (3 * stress / 2) ** (1 / 3)


def biot_gassmann(
    frame_bulk: np.ndarray,
    frame_shear: np.ndarray,
    grain_bulk: np.ndarray,
    fluid_bulk: np.ndarray,
    porosity: np.ndarray,
    bulk_density: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The P and S velocities (m/s) of a frame of `frame_bulk` and `frame_shear` (Pa), its
    `porosity` holding a fluid of `fluid_bulk` between grains of `grain_bulk`, its bulk density
    `bulk_density`: Biot and Gassmann's."""
    biot = 1 - frame_bulk / grain_bulk
    bulk = frame_bulk + biot**2 / (
        porosity / fluid_bulk + (1 - porosity) / grain_bulk - frame_bulk / grain_bulk**2
    )
    return np.sqrt((bulk + 4 / 3 * frame_shear) / bulk_density), np.sqrt(frame_shear / bulk_density)


def soil_rock_physics(
    soils: Sequence[SoilProperties],
    thickness: Sequence[float] | np.ndarray,
    n: Sequence[float] | np.ndarray,
    frac: Sequence[float] | np.ndarray,
    water_table: float,
    *,
    dz: float = 0.01,
    constants: RockPhysics = RockPhysics(),
) -> RockPhysicsProfile:
    """The rock physics of a column of `soils`, each layer `thickness` (m) thick from its surface
    down, its grains' contacts `n` and the share `frac` of them not slipping, its water table
    `water_table` (m) down: sampled every `dz` from `dz` to its bottom, a layer holding a sample
    for each `dz` of its thickness (rounded), the deepest any left; under `constants`."""
    if not soils:
        raise ValueError("A soil column needs a layer at least")
    if not len(soils) == len(thickness) == len(n) == len(frac):
        raise ValueError(
            "soils, thickness, n and frac must have one value a layer, got "
            f"{len(soils)}, {len(thickness)}, {len(n)} and {len(frac)}"
        )
    zs = -np.arange(dz, float(np.sum(thickness)) + dz, dz)
    depths = np.abs(zs)
    counts = np.floor(np.asarray(thickness, dtype=float) / dz + 0.5)
    layer = np.searchsorted(np.cumsum(counts), np.arange(zs.size), side="right")
    layer = np.minimum(layer, len(soils) - 1)

    def by_sample(values: Sequence[float] | np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=float)[layer]

    porosity = by_sample([soil.porosity for soil in soils])
    heads = zs + water_table
    effective, saturation = van_genuchten(
        heads,
        by_sample([soil.vg_alpha for soil in soils]),
        by_sample([soil.vg_n for soil in soils]),
        by_sample([soil.residual_water / soil.porosity for soil in soils]),
    )
    mus, ks, rhos, nus = hill_average(soils, constants)
    kfs, rhofs, rhobs = effective_fluid(saturation, porosity, rhos[layer], constants)
    frame_bulk, frame_shear = hertz_mindlin(
        depths,
        heads,
        effective,
        rhobs,
        porosity,
        mus[layer],
        nus[layer],
        by_sample(n),
        by_sample(frac),
        dz=dz,
        constants=constants,
    )
    vps, vss = biot_gassmann(frame_bulk, frame_shear, ks[layer], kfs, porosity, rhobs)
    return RockPhysicsProfile(
        depth=depths,
        pressure_head=heads,
        saturation=saturation,
        effective_saturation=effective,
        fluid_bulk_modulus=kfs,
        fluid_density=rhofs,
        bulk_density=rhobs,
        frame_bulk_modulus=frame_bulk,
        frame_shear_modulus=frame_shear,
        vp=vps,
        vs=vss,
        grain_shear_modulus=mus,
        grain_bulk_modulus=ks,
        grain_density=rhos,
        grain_poisson_ratio=nus,
    )


def rock_physics(
    model: PetroModel, *, dz: float = 0.01, constants: RockPhysics = RockPhysics()
) -> RockPhysicsProfile:
    """The rock physics of `model`'s column (soil_rock_physics): each layer its type's
    properties (SOILS), its n and its frac."""
    return soil_rock_physics(
        model.properties,
        model.thickness,
        model.n,
        model.frac,
        model.water_table,
        dz=dz,
        constants=constants,
    )
