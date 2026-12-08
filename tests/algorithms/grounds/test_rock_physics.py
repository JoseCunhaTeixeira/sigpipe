"""The rock physics of a soil column (forward.rock_physics): van Genuchten's saturation, Hill's
average of the grains, the pore fluid's mix, Hertz-Mindlin's frame and Biot-Gassmann's velocities,
each step as santiludo 0.2.0 gave it on its ten soil types, sigpipe's (santiludo_reference.json,
pinned from it: two columns of the ten, 0.5 m each, in its order and reversed, the water table
2.5 m down, its three effective pressures); a soil's own properties, and their refusals; the
profile saved by its full names and loaded as it was."""

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from data_folder import DATA
from pydantic import ValidationError

from sigpipe.algorithms.grounds.rock_physics import rock_physics
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.petro_model import SOILS, PetroModel, SoilProperties, SoilType
from sigpipe.objects.grounds.rock_physics import EffectivePressure, RockPhysics, RockPhysicsProfile

REFERENCE: dict[str, Any] = json.loads(
    (DATA / "santiludo_reference.json").read_text(encoding="utf-8")
)
CASES = {f"{case['column']}, kk {case['kk']}": case for case in REFERENCE["cases"]}
# santiludo's effective pressures, by its kk.
PRESSURES: dict[int, EffectivePressure] = {1: "constant", 2: "overburden", 3: "suction"}
# Each step's outputs, by the profile's field and santiludo's name: by the sample (van
# Genuchten's, the fluid's, the frame's, the velocities), and by the layer (Hill's average of the
# grains). The depths are santiludo's zs, negated.
SAMPLED = {
    "pressure_heads_m": "hs",
    "saturations": "Sws",
    "effective_saturations": "Swes",
    "fluid_bulk_moduli_pa": "kfs",
    "fluid_densities_kg_per_m3": "rhofs",
    "bulk_densities_kg_per_m3": "rhobs",
    "frame_bulk_moduli_pa": "KHMs",
    "frame_shear_moduli_pa": "muHMs",
    "compressional_velocities_m_per_s": "VPs",
    "shear_velocities_m_per_s": "VSs",
}
LAYERED = {
    "grain_shear_moduli_pa": "mus",
    "grain_bulk_moduli_pa": "ks",
    "grain_densities_kg_per_m3": "rhos",
    "grain_poisson_ratios": "nus",
}
LOAM = SOILS[SoilType.LOAM]


@pytest.mark.parametrize("name", CASES)
def test_the_rock_physics_is_santiludos_on_its_ten_soil_types(name: str) -> None:
    case = CASES[name]
    column = PetroModel(
        thicknesses_m=np.array([REFERENCE["thickness_m"]] * len(case["soils"])),
        soils=tuple(SoilType(soil) for soil in case["soils"]),
        coordination_numbers=case["N"],
        non_slipping_fractions=case["frac"],
        water_table_depth_m=REFERENCE["water_table_m"],
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )
    found = rock_physics(
        column,
        depth_step_m=REFERENCE["dz"],
        constants=RockPhysics(effective_pressure=PRESSURES[case["kk"]]),
    )
    np.testing.assert_allclose(found.depths_m, -np.asarray(case["zs"]), rtol=1e-9, atol=1e-9)
    for field, name in (SAMPLED | LAYERED).items():
        np.testing.assert_allclose(getattr(found, field), case[name], rtol=1e-9, atol=1e-9)


def test_each_sample_is_its_layers_where_a_thickness_is_no_whole_number_of_samples() -> None:
    # 1.234 m of sand over 2 m of clay, sampled every 0.01 m: santiludo left the last sample
    # empty (Vs 0); here the sand holds the samples down to 1.23 m, the clay the rest.
    sand, clay = SOILS[SoilType.SAND], SOILS[SoilType.CLAY]
    column = PetroModel(
        thicknesses_m=np.array([1.234, 2.0]),
        soils=(SoilType.SAND, SoilType.CLAY),
        coordination_numbers=np.array([9.0, 9.0]),
        non_slipping_fractions=np.array([0.3, 0.3]),
        water_table_depth_m=1.0,
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )
    found = rock_physics(column, depth_step_m=0.01)
    depths_m = found.depths_m
    assert (found.shear_velocities_m_per_s > 0).all() and depths_m[-1] >= 3.234 - 1e-9
    wet = 1_000.0  # the water's density, every sample under the table saturated
    sand_density_kg_per_m3, clay_density_kg_per_m3 = found.grain_densities_kg_per_m3
    np.testing.assert_allclose(
        found.bulk_densities_kg_per_m3[depths_m > 1.235],
        (1 - clay.porosity) * clay_density_kg_per_m3 + clay.porosity * wet,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        found.bulk_densities_kg_per_m3[(depths_m > 1.0 + 1e-9) & (depths_m < 1.235)],
        (1 - sand.porosity) * sand_density_kg_per_m3 + sand.porosity * wet,
        rtol=1e-12,
    )


def _column(soil: SoilProperties) -> RockPhysicsProfile:
    # A column of one soil of its own properties.
    column = PetroModel(
        thicknesses_m=np.array([4.0]),
        soils=(soil,),
        coordination_numbers=np.array([9.0]),
        non_slipping_fractions=np.array([0.3]),
        water_table_depth_m=2.0,
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )
    return rock_physics(column, depth_step_m=0.05)


def test_a_soils_own_properties_move_its_profile() -> None:
    loam = _column(LOAM)
    depths_m = loam.depths_m  # the table 2 m down
    above, under = depths_m < 1.9, depths_m > 2.1
    # Its own properties, a type's: the type's profile.
    for field in SAMPLED:
        np.testing.assert_array_equal(
            getattr(_column(LOAM.model_copy()), field), getattr(loam, field)
        )
    porous = _column(LOAM.model_copy(update={"porosity": 0.5}))
    assert (porous.bulk_densities_kg_per_m3 < loam.bulk_densities_kg_per_m3).all()
    # Drains at a lower suction.
    drained = _column(LOAM.model_copy(update={"van_genuchten_alpha_per_m": 10.0}))
    assert (drained.saturations[above] < loam.saturations[above]).all()
    np.testing.assert_array_equal(drained.saturations[under], loam.saturations[under])  # alike
    sandy = _column(LOAM.model_copy(update={"sand_fraction": 0.6, "clay_fraction": 0.1}))
    assert sandy.grain_shear_moduli_pa[0] > loam.grain_shear_moduli_pa[0]  # the sand's, stiffer
    assert (sandy.shear_velocities_m_per_s > loam.shear_velocities_m_per_s).all()


@pytest.mark.parametrize(
    "changes",
    [
        {"sand_fraction": 0.7, "clay_fraction": 0.4},  # the grains' fractions over 1
        {"sand_fraction": -0.1},
        {"clay_fraction": 1.2},
        {"porosity": 0.0},
        {"porosity": 1.0},
        {"residual_water_content": 0.43},  # all its pores
        {"residual_water_content": -0.01},
        {"van_genuchten_alpha_per_m": 0.0},
        {"van_genuchten_n": 1.0},
    ],
)
def test_a_soils_properties_are_refused_outside_their_ranges(changes: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        SoilProperties.model_validate(LOAM.model_dump() | changes)


def test_each_soil_type_is_carsel_and_parrishs() -> None:
    # santiludo's ten, in its order, every type but NONE (no soil) one of them.
    assert [str(soil) for soil in SOILS] == ["clay", "silt", "clayloam", "loam", "loamysand",
                                             "cleansand", "sand", "sandyclay", "sandyclayloam",
                                             "sandyloam"]  # fmt: skip
    assert list(SOILS) == [soil for soil in SoilType if soil is not SoilType.NONE]
    assert SOILS[SoilType.CLAY] == SoilProperties(
        sand_fraction=0.149,
        clay_fraction=0.552,
        porosity=0.38,
        van_genuchten_alpha_per_m=0.8,
        van_genuchten_n=1.09,
        residual_water_content=0.068,
    )
    assert SOILS[SoilType.CLEAN_SAND].silt_fraction == 0.0
    assert SOILS[SoilType.SANDY_CLAY].silt_fraction == pytest.approx(0.05)


def test_a_soil_columns_rock_physics_is_its_soils_properties() -> None:
    model = PetroModel(
        thicknesses_m=np.array([2.0, 3.0]),
        soils=(SoilType.SAND, SoilType.CLAY),
        coordination_numbers=np.array([8, 10]),
        non_slipping_fractions=np.array([0.25, 0.35]),
        water_table_depth_m=1.5,
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )
    found = rock_physics(model)
    # The same column, each soil of its own properties: its type's.
    expected = rock_physics(model.replace(soils=model.properties))
    for field in RockPhysicsProfile.model_fields:
        np.testing.assert_array_equal(getattr(found, field), getattr(expected, field))


def test_a_rock_physics_profile_saved_loads_as_it_was(tmp_path: Path) -> None:
    profile = _column(LOAM)
    profile.save(tmp_path / "rock_physics.hdf5")
    loaded = RockPhysicsProfile.load(tmp_path / "rock_physics.hdf5")
    for field in RockPhysicsProfile.model_fields:
        np.testing.assert_array_equal(getattr(loaded, field), getattr(profile, field))
        assert getattr(loaded, field).dtype == np.float64
    assert loaded.depths_m.size == loaded.shear_velocities_m_per_s.size == 80
    assert loaded.grain_densities_kg_per_m3.size == 1


def test_an_effective_pressure_other_than_santiludos_three_is_refused() -> None:
    with pytest.raises(ValidationError, match="effective_pressure"):
        RockPhysics(effective_pressure="hydrostatic")  # pyright: ignore[reportArgumentType]


def test_a_rock_physics_profile_saves_by_full_names(tmp_path: Path) -> None:
    column = PetroModel(
        thicknesses_m=np.array([1.0, 2.0]),
        soils=(SoilType.SAND, SoilType.CLAY),
        coordination_numbers=np.array([9.0, 9.0]),
        non_slipping_fractions=np.array([0.3, 0.3]),
        water_table_depth_m=1.5,
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )

    rock_physics(column, depth_step_m=0.1).save(tmp_path / "rock_physics.hdf5")

    with h5py.File(tmp_path / "rock_physics.hdf5") as file:
        assert set(file) == {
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
            "grain_shear_moduli_pa",
            "grain_bulk_moduli_pa",
            "grain_densities_kg_per_m3",
            "grain_poisson_ratios",
        }
