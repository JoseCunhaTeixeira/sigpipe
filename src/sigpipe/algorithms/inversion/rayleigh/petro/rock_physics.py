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

from sigpipe.base.petro_model import (
    DEFAULT_FLUID_PROPERTIES,
    DEFAULT_GRAIN_PROPERTIES,
    SOILS,
    FluidProperties,
    GrainProperties,
    PetroModel,
    RockPhysicsResult,
    SoilProperties,
)

# The effective pressure on the frame when it is held constant (kk 1, Zyserman et al., 2017), Pa.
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
    soils: Sequence[SoilProperties], grains: GrainProperties
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Each soil's grains' shear and bulk moduli (Pa), density (kg/m³) and Poisson's ratio: of
    their clay, silt and sand by their shares, Hill's average of the Voigt and Reuss bounds for
    the moduli."""
    clay, silt, sand = (np.array([getattr(soil, share) for soil in soils])
                        for share in ("clay", "silt", "sand"))  # fmt: skip

    def hill(of_clay: float, of_silt: float, of_sand: float) -> np.ndarray:
        reuss = 1 / (clay / of_clay + silt / of_silt + sand / of_sand)
        voigt = clay * of_clay + silt * of_silt + sand * of_sand
        return 0.5 * (reuss + voigt) * 1e9  # GPa to Pa

    shear = hill(grains.mu_clay, grains.mu_silt, grains.mu_sand)
    bulk = hill(grains.k_clay, grains.k_silt, grains.k_sand)
    density = clay * grains.rho_clay + silt * grains.rho_silt + sand * grains.rho_sand
    return shear, bulk, density, (3 * bulk - 2 * shear) / (2 * (3 * bulk + shear))


def effective_fluid(
    saturation: np.ndarray, porosity: np.ndarray, grain_density: np.ndarray, fluids: FluidProperties
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pore fluid's bulk modulus (Pa, Wood's: its water's and air's by their volumes) and
    density (kg/m³) at `saturation`, and the bulk density of a soil of `porosity` between grains
    of `grain_density`."""
    bulk = 1.0 / (saturation / fluids.kw + (1.0 - saturation) / fluids.ka)
    density = saturation * fluids.rhow + (1.0 - saturation) * fluids.rhoa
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
    kk: int,
    dz: float,
    fluids: FluidProperties,
    g: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The frame's bulk and shear moduli (Pa) at `depths` (m, sampled every `dz` from `dz`
    down), Hertz and Mindlin's: grains of `grain_shear` (Pa) and `grain_poisson`, `contacts` a
    grain, a share `frac` of them not slipping, under the effective pressure `kk`: 1, constant
    (CONSTANT_PRESSURE_PA); 2, the weight of the column over them less the air's pressure; 3,
    with the suction above the water table too (`heads` over it, `effective_saturation`)."""
    if kk == 1:
        pressure = np.full(depths.shape, CONSTANT_PRESSURE_PA)
    else:
        pressure = np.cumsum(bulk_density * g * dz) - fluids.rhoa * g * depths
        if kk == 3:
            suction = np.where(heads <= 0, 0.0, effective_saturation * fluids.rhow * g * heads)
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
    thicknesses: Sequence[float],
    ns: Sequence[float],
    fracs: Sequence[float],
    water_table_depth: float,
    *,
    dz: float = 0.01,
    kk: int = 3,
    grain_properties: GrainProperties = DEFAULT_GRAIN_PROPERTIES,
    fluid_properties: FluidProperties = DEFAULT_FLUID_PROPERTIES,
    g: float = 9.82,
) -> RockPhysicsResult:
    """The rock physics of a column of `soils`, `thicknesses` (m) thick from its surface down,
    each its grains' contacts `ns` and the share `fracs` of them not slipping, its water table
    `water_table_depth` (m) down: sampled every `dz` from `dz` to its bottom, a layer holding a
    sample for each `dz` of its thickness (rounded), the deepest any left; `kk` the effective
    pressure on the frame (hertz_mindlin)."""
    if not soils:
        raise ValueError("A soil column needs a layer at least")
    if not len(soils) == len(thicknesses) == len(ns) == len(fracs):
        raise ValueError(
            "soils, thicknesses, ns and fracs must have one value a layer, got "
            f"{len(soils)}, {len(thicknesses)}, {len(ns)} and {len(fracs)}"
        )
    if kk not in (1, 2, 3):
        raise ValueError(f"kk must be 1, 2 or 3, got {kk}")
    zs = -np.arange(dz, float(np.sum(thicknesses)) + dz, dz)
    depths = np.abs(zs)
    counts = np.floor(np.asarray(thicknesses, dtype=float) / dz + 0.5)
    layer = np.searchsorted(np.cumsum(counts), np.arange(zs.size), side="right")
    layer = np.minimum(layer, len(soils) - 1)

    def by_sample(values: Sequence[float] | np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=float)[layer]

    porosity = by_sample([soil.porosity for soil in soils])
    heads = zs + water_table_depth
    effective, saturation = van_genuchten(
        heads,
        by_sample([soil.vg_alpha for soil in soils]),
        by_sample([soil.vg_n for soil in soils]),
        by_sample([soil.residual_water / soil.porosity for soil in soils]),
    )
    mus, ks, rhos, nus = hill_average(soils, grain_properties)
    kfs, rhofs, rhobs = effective_fluid(saturation, porosity, rhos[layer], fluid_properties)
    frame_bulk, frame_shear = hertz_mindlin(
        depths,
        heads,
        effective,
        rhobs,
        porosity,
        mus[layer],
        nus[layer],
        by_sample(ns),
        by_sample(fracs),
        kk=kk,
        dz=dz,
        fluids=fluid_properties,
        g=g,
    )
    vps, vss = biot_gassmann(frame_bulk, frame_shear, ks[layer], kfs, porosity, rhobs)
    return RockPhysicsResult(
        zs=zs,
        dz=dz,
        thks=np.diff(depths),
        hs=heads,
        Sws=saturation,
        Swes=effective,
        mus=mus,
        ks=ks,
        rhos=rhos,
        nus=nus,
        kfs=kfs,
        rhofs=rhofs,
        rhobs=rhobs,
        KHMs=frame_bulk,
        muHMs=frame_shear,
        VPs=vps,
        VSs=vss,
    )


def rock_physics(
    petro_model: PetroModel,
    *,
    dz: float = 0.01,
    kk: int = 3,
    frac: float = 0.3,
    grain_properties: GrainProperties = DEFAULT_GRAIN_PROPERTIES,
    fluid_properties: FluidProperties = DEFAULT_FLUID_PROPERTIES,
    g: float = 9.82,
) -> RockPhysicsResult:
    """The rock physics of `petro_model`'s column (soil_rock_physics): each layer its type's
    properties (SOILS) and its N, a share `frac` of every layer's contacts not slipping."""
    return soil_rock_physics(
        [SOILS[soil] for soil in petro_model.soils],
        petro_model.thicknesses,
        petro_model.Ns,
        [frac] * petro_model.n_layers,
        petro_model.water_table_depth,
        dz=dz,
        kk=kk,
        grain_properties=grain_properties,
        fluid_properties=fluid_properties,
        g=g,
    )
