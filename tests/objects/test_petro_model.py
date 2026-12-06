"""The petrophysical ground: a soil (Soil), a column of soil layers over the elastic column under
it (PetroModel), columns along a line and their grid (PetroSection, PetroGrid), and the rock
physics' constants (RockPhysics, in SI units); each saved as its file and loaded as it was."""

import math
from pathlib import Path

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
        thickness=[1.0, 2.0],
        soil=(SoilType.CLAY, SoilType.SAND),
        n=[10, 30],
        frac=[0.3, 0.3],
        water_table=1.5,
        position=Coordinate(x=x, y=0.0, z=z),
    )


def test_a_soil_column_saved_loads_as_it_was_with_its_under_column(tmp_path: Path) -> None:
    under = text_column("5 2000 1000 2000\n0 4000 2000 2500\n")
    model = PetroModel(
        thickness=[2, 3],
        soil=(SoilType.CLAY, SoilType.SAND),
        n=[9, 7],
        frac=[0.3, 0.3],
        water_table=4.0,
        under=under,
        position=Coordinate(x=3, y=0, z=10),
    )
    model.save(tmp_path / "column.json")
    loaded = PetroModel.load(tmp_path / "column.json")
    assert loaded.soil == model.soil and loaded.water_table == 4.0
    assert loaded.under is not None
    np.testing.assert_array_equal(loaded.under.thicknesses, [5, 0])
    np.testing.assert_array_equal(loaded.under.shear_velocities, [1_000, 2_000])
    np.testing.assert_array_equal(loaded.n, [9, 7])
    assert loaded.n.dtype == np.float64 and loaded.position == model.position
    model.replace(under=None).save(tmp_path / "bare.json")
    assert PetroModel.load(tmp_path / "bare.json").under is None


def test_a_soil_column_has_a_soil_type_in_every_layer() -> None:
    with pytest.raises(ValidationError, match="soil"):
        PetroModel(thickness=[1], soil=(SoilType.NONE,), n=[9], frac=[0.3], water_table=1)


def test_a_soil_column_holds_one_value_a_layer_each_within_its_range() -> None:
    with pytest.raises(ValidationError, match="one value a layer"):
        PetroModel(
            thickness=[1, 2], soil=(SoilType.CLAY,), n=[9, 9], frac=[0.3, 0.3], water_table=1
        )
    with pytest.raises(ValidationError, match="thickness"):
        PetroModel(
            thickness=[1, 0], soil=(SoilType.CLAY,) * 2, n=[9, 9], frac=[0.3, 0.3], water_table=1
        )
    with pytest.raises(ValidationError, match="frac must be"):
        PetroModel(thickness=[1], soil=(SoilType.CLAY,), n=[9], frac=[1.5], water_table=1)
    with pytest.raises(ValidationError, match="n must be"):
        PetroModel(thickness=[1], soil=(SoilType.CLAY,), n=[0.5], frac=[0.3], water_table=1)
    with pytest.raises(ValidationError, match="water_table"):
        PetroModel(thickness=[1], soil=(SoilType.CLAY,), n=[9], frac=[0.3], water_table=-1)


def test_a_soil_column_samples_its_soils_as_text_and_its_n_within_itself() -> None:
    model = column_at(0.0)  # 1 m of clay over 2 m of sand, its ground at 10 m

    elevations = np.array([11.0, 10.0, 9.5, 8.0, 7.0, 6.5])

    assert model.sample_soil(elevations).tolist() == ["", "clay", "clay", "sand", "sand", ""]
    assert np.array_equal(
        model.sample_n(elevations), [np.nan, 10, 10, 30, 30, np.nan], equal_nan=True
    )
    assert model.sample_n(elevations).dtype == np.float32
    assert model.depths.tolist() == [1.0, 3.0] and model.n_layers == 2
    assert model.properties == (SOILS[SoilType.CLAY], SOILS[SoilType.SAND])


def test_a_soil_is_a_type_or_its_own_properties() -> None:
    own = SOILS[SoilType.LOAM].model_copy(update={"porosity": 0.5})

    assert Soil(soil=SoilType.LOAM).properties == SOILS[SoilType.LOAM]
    assert Soil(soil=own, n=7.5).properties == own
    assert Soil.model_validate_json(Soil(soil=own).model_dump_json()).soil == own
    assert (
        Soil.model_validate_json(Soil(soil=SoilType.SAND).model_dump_json()).soil is SoilType.SAND
    )
    with pytest.raises(ValidationError, match="or of its own properties, got none"):
        Soil(soil=SoilType.NONE)
    with pytest.raises(ValidationError):
        Soil(soil=SoilType.LOAM, n=0.5)
    with pytest.raises(ValidationError, match="finite"):
        Soil(soil=SoilType.LOAM, n=math.inf)
    with pytest.raises(ValidationError):
        SoilProperties.model_validate(own.model_dump() | {"porosity": 1.0})


def test_a_soil_column_holds_soils_of_their_own_properties_in_its_file(tmp_path: Path) -> None:
    model = column_at(0.0).replace(soil=(SoilType.CLAY, OWN))

    model.save(tmp_path / "column.json")
    loaded = PetroModel.load(tmp_path / "column.json")

    assert loaded.soil == (SoilType.CLAY, OWN) and loaded.soil[0] is SoilType.CLAY
    assert loaded.properties == (SOILS[SoilType.CLAY], OWN)
    # A column of types alone reads as it did before soils of their own properties.
    assert PetroModel.model_validate_json(column_at(0.0).model_dump_json()).soil == (
        SoilType.CLAY,
        SoilType.SAND,
    )


def test_a_soil_is_named_by_its_type_or_by_its_own_properties() -> None:
    own = SoilProperties(
        sand=0.6, clay=0.1, porosity=0.4, vg_alpha=2.0, vg_n=1.5, residual_water=0.05
    )

    assert soil_name(SoilType.SANDY_LOAM) == "sandyloam"
    assert soil_name(own) == (
        "own soil (sand 0.6, clay 0.1, porosity 0.4, alpha 2, n 1.5, residual 0.05)"
    )
    assert soil_name(own.replace(vg_n=1.6)) != soil_name(own)


def test_a_soil_grid_names_a_soil_of_its_own_properties(tmp_path: Path) -> None:
    model = column_at(0.0).replace(soil=(SoilType.CLAY, OWN))

    assert model.sample_soil(np.array([10.0, 8.0, 6.5])).tolist() == ["clay", soil_name(OWN), ""]
    grid = PetroSection(models=(model, column_at(4.0))).to_grid(dz=0.5, dx=1)
    grid.save(tmp_path / "grid.hdf5")
    assert set(PetroGrid.load(tmp_path / "grid.hdf5").soil.ravel().tolist()) == {
        "clay",
        "sand",
        soil_name(OWN),
    }


def test_a_petrophysical_section_on_a_grid_holds_each_columns_nearest_model() -> None:
    models = (column_at(0.0, 100.0), column_at(10.0, 99.0))

    grid = PetroSection(models=models).to_grid(dz=0.5, dx=10.0)

    assert isinstance(grid, PetroGrid)
    assert np.array_equal(grid.positions, [0.0, 10.0])
    for column, model in enumerate(models):
        assert grid.soil[column].tolist() == model.sample_soil(grid.elevations).tolist()
        assert np.array_equal(grid.n[column], model.sample_n(grid.elevations), equal_nan=True)
    assert np.array_equal(grid.water_table, [98.5, 97.5])
    with pytest.raises(ValidationError, match="position"):
        PetroSection(models=(models[0], models[0]))


def test_a_soil_grid_keeps_its_types_as_text_in_its_files(tmp_path: Path) -> None:
    grid = PetroSection(models=(column_at(0), column_at(4))).to_grid(dz=0.5, dx=1)
    grid.save(tmp_path / "grid.hdf5")
    for loaded in (
        PetroGrid.load(tmp_path / "grid.hdf5"),
        PetroGrid.model_validate_json(grid.model_dump_json()),
    ):
        assert set(loaded.soil.ravel().tolist()) <= {"", *SoilType}
        assert loaded.soil[0, 1] == SoilType.CLAY
        assert loaded.soil.tolist() == grid.soil.tolist()
        assert np.array_equal(loaded.n, grid.n, equal_nan=True)


def test_the_rock_physics_constants_are_in_si_units() -> None:
    assert RockPhysics().clay_shear_modulus == 6.8e9
    assert RockPhysics().effective_pressure == "suction"
    with pytest.raises(ValidationError, match="effective_pressure"):
        RockPhysics(effective_pressure="hydrostatic")  # pyright: ignore[reportArgumentType]
