"""The rock physics of a soil column (petro.rock_physics): van Genuchten's saturation, Hill's
average of the grains, the pore fluid's mix, Hertz-Mindlin's frame and Biot-Gassmann's velocities,
each step as santiludo 0.2.0 gave it on its ten soil types, sigpipe's (santiludo_reference.json,
pinned from it: two columns of the ten, 0.5 m each, in its order and reversed, the water table
2.5 m down, its three effective pressures); a soil's own properties, and their refusals; the
profile saved and loaded as it was."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.algorithms.inversion.rayleigh.petro.rock_physics import rock_physics
from sigpipe.objects.petro_model import SOILS, PetroModel, SoilProperties, SoilType
from sigpipe.objects.rock_physics import RockPhysics, RockPhysicsProfile

REFERENCE: dict[str, Any] = json.loads(
    (Path(__file__).parent / "data" / "santiludo_reference.json").read_text(encoding="utf-8")
)
CASES = {f"{case['column']}, kk {case['kk']}": case for case in REFERENCE["cases"]}
# santiludo's effective pressures, by its kk.
PRESSURES = {1: "constant", 2: "overburden", 3: "suction"}
# Each step's outputs, by the profile's field and santiludo's name: by the sample (van
# Genuchten's, the fluid's, the frame's, the velocities), and by the layer (Hill's average of the
# grains). The depth is santiludo's zs, negated.
SAMPLED = {
    "pressure_head": "hs",
    "saturation": "Sws",
    "effective_saturation": "Swes",
    "fluid_bulk_modulus": "kfs",
    "fluid_density": "rhofs",
    "bulk_density": "rhobs",
    "frame_bulk_modulus": "KHMs",
    "frame_shear_modulus": "muHMs",
    "vp": "VPs",
    "vs": "VSs",
}
LAYERED = {
    "grain_shear_modulus": "mus",
    "grain_bulk_modulus": "ks",
    "grain_density": "rhos",
    "grain_poisson_ratio": "nus",
}
LOAM = SOILS[SoilType.LOAM]


@pytest.mark.parametrize("name", CASES)
def test_the_rock_physics_is_santiludos_on_its_ten_soil_types(name: str) -> None:
    case = CASES[name]
    column = PetroModel(
        thickness=[REFERENCE["thickness_m"]] * len(case["soils"]),
        soil=tuple(SoilType(soil) for soil in case["soils"]),
        n=case["N"],
        frac=case["frac"],
        water_table=REFERENCE["water_table_m"],
    )
    found = rock_physics(
        column, dz=REFERENCE["dz"], constants=RockPhysics(effective_pressure=PRESSURES[case["kk"]])
    )
    np.testing.assert_allclose(found.depth, -np.asarray(case["zs"]), rtol=1e-9, atol=1e-9)
    for field, name in (SAMPLED | LAYERED).items():
        np.testing.assert_allclose(getattr(found, field), case[name], rtol=1e-9, atol=1e-9)


def test_each_sample_is_its_layers_where_a_thickness_is_no_whole_number_of_samples() -> None:
    # 1.234 m of sand over 2 m of clay, sampled every 0.01 m: santiludo left the last sample
    # empty (Vs 0); here the sand holds the samples down to 1.23 m, the clay the rest.
    sand, clay = SOILS[SoilType.SAND], SOILS[SoilType.CLAY]
    column = PetroModel(thickness=[1.234, 2.0], soil=(SoilType.SAND, SoilType.CLAY),
                        n=[9.0, 9.0], frac=[0.3, 0.3], water_table=1.0)  # fmt: skip
    found = rock_physics(column, dz=0.01)
    depths = found.depth
    assert (found.vs > 0).all() and depths[-1] >= 3.234 - 1e-9
    wet = 1_000.0  # the water's density, every sample under the table saturated
    rho_sand, rho_clay = found.grain_density
    np.testing.assert_allclose(
        found.bulk_density[depths > 1.235],
        (1 - clay.porosity) * rho_clay + clay.porosity * wet,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        found.bulk_density[(depths > 1.0 + 1e-9) & (depths < 1.235)],
        (1 - sand.porosity) * rho_sand + sand.porosity * wet,
        rtol=1e-12,
    )


def _column(soil: SoilProperties) -> RockPhysicsProfile:
    # A column of one soil of its own properties.
    column = PetroModel(thickness=[4.0], soil=(soil,), n=[9.0], frac=[0.3], water_table=2.0)
    return rock_physics(column, dz=0.05)


def test_a_soils_own_properties_move_its_profile() -> None:
    loam = _column(LOAM)
    depths = loam.depth  # the table 2 m down
    above, under = depths < 1.9, depths > 2.1
    # Its own properties, a type's: the type's profile.
    for field in SAMPLED:
        np.testing.assert_array_equal(
            getattr(_column(LOAM.model_copy()), field), getattr(loam, field)
        )
    porous = _column(LOAM.model_copy(update={"porosity": 0.5}))
    assert (porous.bulk_density < loam.bulk_density).all()
    drained = _column(LOAM.model_copy(update={"vg_alpha": 10.0}))  # drains at a lower suction
    assert (drained.saturation[above] < loam.saturation[above]).all()
    np.testing.assert_array_equal(drained.saturation[under], loam.saturation[under])  # alike
    sandy = _column(LOAM.model_copy(update={"sand": 0.6, "clay": 0.1}))
    assert sandy.grain_shear_modulus[0] > loam.grain_shear_modulus[0]  # the sand's, stiffer
    assert (sandy.vs > loam.vs).all()


@pytest.mark.parametrize(
    "changes",
    [
        {"sand": 0.7, "clay": 0.4},  # the grains' shares over 1
        {"sand": -0.1},
        {"clay": 1.2},
        {"porosity": 0.0},
        {"porosity": 1.0},
        {"residual_water": 0.43},  # all its pores
        {"residual_water": -0.01},
        {"vg_alpha": 0.0},
        {"vg_n": 1.0},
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
        sand=0.149, clay=0.552, porosity=0.38, vg_alpha=0.8, vg_n=1.09, residual_water=0.068
    )
    assert SOILS[SoilType.CLEAN_SAND].silt == 0.0
    assert SOILS[SoilType.SANDY_CLAY].silt == pytest.approx(0.05)


def test_a_soil_columns_rock_physics_is_its_soils_properties() -> None:
    model = PetroModel(
        thickness=[2.0, 3.0],
        soil=(SoilType.SAND, SoilType.CLAY),
        n=[8, 10],
        frac=[0.25, 0.35],
        water_table=1.5,
    )
    found = rock_physics(model)
    # The same column, each soil of its own properties: its type's.
    expected = rock_physics(model.replace(soil=model.properties))
    for field in RockPhysicsProfile.model_fields:
        np.testing.assert_array_equal(getattr(found, field), getattr(expected, field))


def test_a_rock_physics_profile_saved_loads_as_it_was(tmp_path: Path) -> None:
    profile = _column(LOAM)
    profile.save(tmp_path / "rock_physics.hdf5")
    loaded = RockPhysicsProfile.load(tmp_path / "rock_physics.hdf5")
    for field in RockPhysicsProfile.model_fields:
        np.testing.assert_array_equal(getattr(loaded, field), getattr(profile, field))
        assert getattr(loaded, field).dtype == np.float64
    assert loaded.depth.size == loaded.vs.size == 80
    assert loaded.grain_density.size == 1


def test_an_effective_pressure_other_than_santiludos_three_is_refused() -> None:
    with pytest.raises(ValidationError, match="effective_pressure"):
        RockPhysics(effective_pressure="hydrostatic")  # pyright: ignore[reportArgumentType]
