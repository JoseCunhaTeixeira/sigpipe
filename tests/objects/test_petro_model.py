"""The petrophysical ground: a soil (Soil), a column of soil layers over the elastic column under
it (PetroModel), columns along a line and their grid (PetroSection, PetroGrid), and the rock
physics' constants (RockPhysics, in SI units); each saved as its file and loaded as it was."""

import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.algorithms.inversion.petro.silex_catalog import text_column
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.petro_model import (
    SOILS,
    PetroGrid,
    PetroModel,
    PetroSection,
    Soil,
    SoilProperties,
    SoilType,
    soil_name,
)
from sigpipe.objects.rock_physics import RockPhysics

# A soil of its own properties: a loam more porous than the type's.
OWN = SOILS[SoilType.LOAM].replace(porosity=0.5)


def column_at(x: float, z: float = 10.0) -> PetroModel:
    return PetroModel(
        thicknesses=np.array([1.0, 2.0]),
        soils=(SoilType.CLAY, SoilType.SAND),
        coordination_numbers=np.array([10, 30]),
        non_slipping_fractions=np.array([0.3, 0.3]),
        water_table_depth=1.5,
        position=Coordinate(x=x, y=0.0, z=z),
    )


def _clay(**columns: object) -> PetroModel:
    """A column of 1 m of clay at the line's start, its N 9, 0.3 of its contacts not slipping, its
    water table 1 m down: `columns` in place of any of these."""
    return PetroModel.model_validate(
        {
            "thicknesses": [1],
            "soils": [SoilType.CLAY],
            "coordination_numbers": [9],
            "non_slipping_fractions": [0.3],
            "water_table_depth": 1,
            "position": Coordinate(x=0.0, y=0.0, z=0.0),
        }
        | columns
    )


def test_a_soil_column_saved_loads_as_it_was_with_its_substratum(tmp_path: Path) -> None:
    substratum = text_column("5 2000 1000 2000\n0 4000 2000 2500\n")
    model = PetroModel(
        thicknesses=np.array([2, 3]),
        soils=(SoilType.CLAY, SoilType.SAND),
        coordination_numbers=np.array([9, 7]),
        non_slipping_fractions=np.array([0.3, 0.3]),
        water_table_depth=4.0,
        substratum=substratum,
        position=Coordinate(x=3, y=0, z=10),
    )
    model.save(tmp_path / "column.json")
    loaded = PetroModel.load(tmp_path / "column.json")
    assert loaded.soils == model.soils and loaded.water_table_depth == 4.0
    assert loaded.substratum is not None
    np.testing.assert_array_equal(loaded.substratum.thicknesses, [5, 0])
    np.testing.assert_array_equal(loaded.substratum.shear_velocities, [1_000, 2_000])
    np.testing.assert_array_equal(loaded.coordination_numbers, [9, 7])
    assert loaded.coordination_numbers.dtype == np.float64 and loaded.position == model.position
    model.replace(substratum=None).save(tmp_path / "bare.json")
    assert PetroModel.load(tmp_path / "bare.json").substratum is None


def test_a_soil_column_has_a_soil_type_in_every_layer() -> None:
    with pytest.raises(ValidationError, match="soil"):
        _clay(soils=[SoilType.NONE])


def test_a_soil_column_holds_one_value_a_layer_each_within_its_range() -> None:
    with pytest.raises(ValidationError, match="one value a layer"):
        _clay(thicknesses=[1, 2], coordination_numbers=[9, 9], non_slipping_fractions=[0.3, 0.3])
    with pytest.raises(ValidationError, match="thicknesses must be"):
        _clay(
            thicknesses=[1, 0],
            soils=[SoilType.CLAY] * 2,
            coordination_numbers=[9, 9],
            non_slipping_fractions=[0.3, 0.3],
        )
    with pytest.raises(ValidationError, match="non_slipping_fractions must be"):
        _clay(non_slipping_fractions=[1.5])
    with pytest.raises(ValidationError, match="coordination_numbers must be"):
        _clay(coordination_numbers=[0.5])
    with pytest.raises(ValidationError, match="water_table_depth"):
        _clay(water_table_depth=-1)


def test_a_soil_column_samples_its_soils_as_text_and_its_coordination_numbers_within_itself() -> (
    None
):
    model = column_at(0.0)  # 1 m of clay over 2 m of sand, its ground at 10 m

    elevations = np.array([11.0, 10.0, 9.5, 8.0, 7.0, 6.5])

    assert model.sample_soil_names(elevations).tolist() == ["", "clay", "clay", "sand", "sand", ""]
    assert np.array_equal(
        model.sample_coordination_numbers(elevations),
        [np.nan, 10, 10, 30, 30, np.nan],
        equal_nan=True,
    )
    assert model.sample_coordination_numbers(elevations).dtype == np.float64
    assert model.depths.tolist() == [1.0, 3.0] and model.layer_count == 2
    assert model.properties == (SOILS[SoilType.CLAY], SOILS[SoilType.SAND])


def test_a_soil_sample_on_an_interface_takes_the_layer_below_whatever_the_sums_rounding() -> None:
    # 0.1 + 0.2 sums to 0.30000000000000004: a sample at 0.3 m is on the second layer's bottom.
    model = _clay(
        thicknesses=[0.1, 0.2, 1.0],
        soils=[SoilType.CLAY, SoilType.SILT, SoilType.SAND],
        coordination_numbers=[9, 10, 11],
        non_slipping_fractions=[0.3, 0.3, 0.3],
    )
    assert model.sample_soil_names(np.array([-0.1, -0.3])).tolist() == ["silt", "sand"]
    # On its last soil's bottom too: 0.7 + 0.1 sums to 0.7999999999999999.
    short = _clay(
        thicknesses=[0.7, 0.1],
        soils=[SoilType.CLAY, SoilType.SILT],
        coordination_numbers=[9, 10],
        non_slipping_fractions=[0.3, 0.3],
    )
    assert short.sample_soil_names(np.array([-0.8])).tolist() == ["silt"]


def test_a_soil_is_a_type_or_its_own_properties() -> None:
    own = SOILS[SoilType.LOAM].model_copy(update={"porosity": 0.5})

    assert (
        Soil(soil=SoilType.LOAM, coordination_number=9.0, non_slipping_fraction=0.3).properties
        == SOILS[SoilType.LOAM]
    )
    assert Soil(soil=own, coordination_number=7.5, non_slipping_fraction=0.3).properties == own
    assert (
        Soil.model_validate_json(
            Soil(soil=own, coordination_number=9.0, non_slipping_fraction=0.3).model_dump_json()
        ).soil
        == own
    )
    assert (
        Soil.model_validate_json(
            Soil(
                soil=SoilType.SAND, coordination_number=9.0, non_slipping_fraction=0.3
            ).model_dump_json()
        ).soil
        is SoilType.SAND
    )
    with pytest.raises(ValidationError, match="or of its own properties, got none"):
        Soil(soil=SoilType.NONE, coordination_number=9.0, non_slipping_fraction=0.3)
    with pytest.raises(ValidationError):
        Soil(soil=SoilType.LOAM, coordination_number=0.5, non_slipping_fraction=0.3)
    with pytest.raises(ValidationError, match="finite"):
        Soil(soil=SoilType.LOAM, coordination_number=math.inf, non_slipping_fraction=0.3)
    with pytest.raises(ValidationError):
        SoilProperties.model_validate(own.model_dump() | {"porosity": 1.0})


def test_a_soil_column_holds_soils_of_their_own_properties_in_its_file(tmp_path: Path) -> None:
    model = column_at(0.0).replace(soils=(SoilType.CLAY, OWN))

    model.save(tmp_path / "column.json")
    loaded = PetroModel.load(tmp_path / "column.json")

    assert loaded.soils == (SoilType.CLAY, OWN) and loaded.soils[0] is SoilType.CLAY
    assert loaded.properties == (SOILS[SoilType.CLAY], OWN)
    # A column of types alone reads as it did before soils of their own properties.
    assert PetroModel.model_validate_json(column_at(0.0).model_dump_json()).soils == (
        SoilType.CLAY,
        SoilType.SAND,
    )


def test_a_soil_is_named_by_its_type_or_by_its_own_properties() -> None:
    own = SoilProperties(
        sand_fraction=0.6,
        clay_fraction=0.1,
        porosity=0.4,
        van_genuchten_alpha=2.0,
        van_genuchten_n=1.5,
        residual_water_content=0.05,
    )

    assert soil_name(SoilType.SANDY_LOAM) == "sandyloam"
    assert soil_name(own) == (
        "own soil (sand 0.6, clay 0.1, porosity 0.4, alpha 2, n 1.5, residual 0.05)"
    )
    assert soil_name(own.replace(van_genuchten_n=1.6)) != soil_name(own)


def test_a_soil_grid_names_a_soil_of_its_own_properties(tmp_path: Path) -> None:
    model = column_at(0.0).replace(soils=(SoilType.CLAY, OWN))

    assert model.sample_soil_names(np.array([10.0, 8.0, 6.5])).tolist() == [
        "clay",
        soil_name(OWN),
        "",
    ]
    grid = PetroSection(models=(model, column_at(4.0))).to_grid(depth_step=0.5, position_step=1)
    grid.save(tmp_path / "grid.hdf5")
    assert set(PetroGrid.load(tmp_path / "grid.hdf5").soil_names.ravel().tolist()) == {
        "clay",
        "sand",
        soil_name(OWN),
    }


def test_a_petrophysical_section_on_a_grid_holds_each_columns_nearest_model() -> None:
    models = (column_at(0.0, 100.0), column_at(10.0, 99.0))

    grid = PetroSection(models=models).to_grid(depth_step=0.5, position_step=10.0)

    assert isinstance(grid, PetroGrid)
    assert np.array_equal(grid.positions, [0.0, 10.0])
    for column, model in enumerate(models):
        assert grid.soil_names[column].tolist() == model.sample_soil_names(grid.elevations).tolist()
        assert np.array_equal(
            grid.coordination_numbers[column],
            model.sample_coordination_numbers(grid.elevations),
            equal_nan=True,
        )
    assert np.array_equal(grid.water_table_elevations, [98.5, 97.5])
    with pytest.raises(ValidationError, match="position"):
        PetroSection(models=(models[0], models[0]))


def test_a_soil_grid_keeps_its_types_as_text_in_its_files(tmp_path: Path) -> None:
    grid = PetroSection(models=(column_at(0), column_at(4))).to_grid(
        depth_step=0.5, position_step=1
    )
    grid.save(tmp_path / "grid.hdf5")
    for loaded in (
        PetroGrid.load(tmp_path / "grid.hdf5"),
        PetroGrid.model_validate_json(grid.model_dump_json()),
    ):
        assert set(loaded.soil_names.ravel().tolist()) <= {"", *SoilType}
        assert loaded.soil_names[0, 1] == SoilType.CLAY
        assert loaded.soil_names.tolist() == grid.soil_names.tolist()
        assert np.array_equal(
            loaded.coordination_numbers, grid.coordination_numbers, equal_nan=True
        )


def test_the_rock_physics_constants_are_in_si_units() -> None:
    assert RockPhysics().clay_shear_modulus == 6.8e9
    assert RockPhysics().effective_pressure == "suction"
    with pytest.raises(ValidationError, match="effective_pressure"):
        RockPhysics(effective_pressure="hydrostatic")  # pyright: ignore[reportArgumentType]


def test_a_soil_column_saves_by_full_names(tmp_path: Path) -> None:
    own = SoilProperties(
        sand_fraction=0.6,
        clay_fraction=0.1,
        porosity=0.4,
        van_genuchten_alpha=2.0,
        van_genuchten_n=1.5,
        residual_water_content=0.05,
    )
    model = PetroModel(
        thicknesses=np.array([1.0, 2.0]),
        soils=(SoilType.SAND, own),
        coordination_numbers=np.array([9.0, 9.0]),
        non_slipping_fractions=np.array([0.3, 0.3]),
        water_table_depth=1.5,
        substratum=text_column("5 2000 1000 2000\n0 4000 2000 2500\n"),
        position=Coordinate(x=0.0, y=0.0, z=0.0),
    )

    model.save(tmp_path / "column.json")
    saved = json.loads((tmp_path / "column.json").read_text(encoding="utf-8"))

    assert set(saved) == {
        "thicknesses",
        "soils",
        "coordination_numbers",
        "non_slipping_fractions",
        "water_table_depth",
        "substratum",
        "position",
    }
    assert saved["soils"][0] == "sand"
    assert set(saved["soils"][1]) == {
        "sand_fraction",
        "clay_fraction",
        "porosity",
        "van_genuchten_alpha",
        "van_genuchten_n",
        "residual_water_content",
    }
    assert model.layer_count == 2
    with pytest.raises(ValidationError):
        PetroModel.model_validate(
            {"thickness": [1.0], "soil": ["sand"], "n": [9.0], "frac": [0.3], "water_table": 1.0}
        )


def test_a_soil_names_its_contacts_in_full() -> None:
    soil = Soil(soil=SoilType.LOAM, coordination_number=8.0, non_slipping_fraction=0.2)

    assert soil.properties.silt_fraction == pytest.approx(0.403)
    assert set(json.loads(soil.model_dump_json())) == {
        "kind",
        "soil",
        "coordination_number",
        "non_slipping_fraction",
    }


def test_a_soil_grid_holds_names_numbers_and_water_table_elevations(tmp_path: Path) -> None:
    models = (column_at(0.0, 100.0), column_at(4.0, 99.0))
    section = PetroSection(models=models)

    grid = section.to_grid(depth_step=0.5, position_step=1.0)
    grid.save(tmp_path / "grid.hdf5")

    with h5py.File(tmp_path / "grid.hdf5") as file:
        assert set(file) == {
            "positions",
            "elevations",
            "soil_names",
            "coordination_numbers",
            "water_table_elevations",
        }
    assert grid.soil_names.dtype.kind == "U"
    assert grid.coordination_numbers.shape == grid.soil_names.shape
    # The ground's z less each model's water table depth, each column its nearest model's.
    np.testing.assert_array_equal(grid.water_table_elevations[[0, -1]], [98.5, 97.5])
    assert section.positions.tolist() == [0.0, 4.0]
    assert section.ground_elevations.tolist() == [100.0, 99.0]
