"""The rock physics of a soil column (petro.rock_physics): van Genuchten's saturation, Hill's
average of the grains, the pore fluid's mix, Hertz-Mindlin's frame and Biot-Gassmann's velocities,
each step as santiludo 0.2.0 gave it on its ten soil types, sigpipe's (santiludo_reference.json,
pinned from it: two columns of the ten, 0.5 m each, in its order and reversed, the water table
2.5 m down, kk 1 to 3); a soil's own properties, and their refusals."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.algorithms.inversion.rayleigh.petro.rock_physics import rock_physics, soil_rock_physics
from sigpipe.base.petro_model import (
    SOILS,
    PetroModel,
    RockPhysicsResult,
    SoilProperties,
    SoilType,
)
from sigpipe.objects.coordinate import Coordinate

REFERENCE: dict[str, Any] = json.loads(
    (Path(__file__).parent / "data" / "santiludo_reference.json").read_text(encoding="utf-8")
)
CASES = {f"{case['column']}, kk {case['kk']}": case for case in REFERENCE["cases"]}
# Each step's outputs: by the sample (van Genuchten's, the fluid's, the frame's, the velocities),
# and by the layer (Hill's average of the grains).
SAMPLED = ("zs", "hs", "Sws", "Swes", "kfs", "rhofs", "rhobs", "KHMs", "muHMs", "VPs", "VSs")
LAYERED = ("mus", "ks", "rhos", "nus")
LOAM = SOILS[SoilType.LOAM]


@pytest.mark.parametrize("name", CASES)
def test_the_rock_physics_is_santiludos_on_its_ten_soil_types(name: str) -> None:
    case = CASES[name]
    found = soil_rock_physics(
        [SOILS[SoilType(soil)] for soil in case["soils"]],
        [REFERENCE["thickness_m"]] * len(case["soils"]),
        case["N"],
        case["frac"],
        REFERENCE["water_table_m"],
        dz=REFERENCE["dz"],
        kk=case["kk"],
    )
    for field in SAMPLED + LAYERED:
        np.testing.assert_allclose(getattr(found, field), case[field], rtol=1e-9, atol=1e-9)


def test_each_sample_is_its_layers_where_a_thickness_is_no_whole_number_of_samples() -> None:
    # 1.234 m of sand over 2 m of clay, sampled every 0.01 m: santiludo left the last sample
    # empty (Vs 0); here the sand holds the samples down to 1.23 m, the clay the rest.
    sand, clay = SOILS[SoilType.SAND], SOILS[SoilType.CLAY]
    found = soil_rock_physics([sand, clay], [1.234, 2.0], [9.0, 9.0], [0.3, 0.3], 1.0, dz=0.01)
    depths = -found.zs
    assert (found.VSs > 0).all() and depths[-1] >= 3.234 - 1e-9
    wet = 1_000.0  # the water's density, every sample under the table saturated
    rho_sand, rho_clay = found.rhos
    np.testing.assert_allclose(
        found.rhobs[depths > 1.235],
        (1 - clay.porosity) * rho_clay + clay.porosity * wet,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        found.rhobs[(depths > 1.0 + 1e-9) & (depths < 1.235)],
        (1 - sand.porosity) * rho_sand + sand.porosity * wet,
        rtol=1e-12,
    )


def _column(soil: SoilProperties) -> RockPhysicsResult:
    return soil_rock_physics([soil], [4.0], [9.0], [0.3], 2.0, dz=0.05)


def test_a_soils_own_properties_move_its_profile() -> None:
    loam = _column(LOAM)
    depths = -loam.zs  # the table 2 m down
    above, under = depths < 1.9, depths > 2.1
    # Its own properties, a type's: the type's profile.
    for field in SAMPLED:
        np.testing.assert_array_equal(
            getattr(_column(LOAM.model_copy()), field), getattr(loam, field)
        )
    porous = _column(LOAM.model_copy(update={"porosity": 0.5}))
    assert (porous.rhobs < loam.rhobs).all()
    drained = _column(LOAM.model_copy(update={"vg_alpha": 10.0}))  # drains at a lower suction
    assert (drained.Sws[above] < loam.Sws[above]).all()
    np.testing.assert_array_equal(drained.Sws[under], loam.Sws[under])  # saturated alike
    sandy = _column(LOAM.model_copy(update={"sand": 0.6, "clay": 0.1}))
    assert sandy.mus[0] > loam.mus[0]  # stiffer grains: the sand's
    assert (sandy.VSs > loam.VSs).all()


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


def test_a_petro_models_rock_physics_is_its_soil_types() -> None:
    model = PetroModel(
        soils=(SoilType.SAND, SoilType.CLAY),
        thicknesses=(2.0, 3.0),
        Ns=(8, 10),
        water_table_depth=1.5,
        position=Coordinate(x=0.0, y=0.0, z=0.0),
    )
    found = rock_physics(model, frac=0.25)
    expected = soil_rock_physics(
        [SOILS[SoilType.SAND], SOILS[SoilType.CLAY]], [2.0, 3.0], [8.0, 10.0], [0.25, 0.25], 1.5
    )
    for field in SAMPLED + LAYERED:
        np.testing.assert_array_equal(getattr(found, field), getattr(expected, field))


def test_an_effective_pressure_other_than_santiludos_three_is_refused() -> None:
    with pytest.raises(ValueError, match="kk"):
        soil_rock_physics([LOAM], [1.0], [9.0], [0.3], 0.5, kk=4)
