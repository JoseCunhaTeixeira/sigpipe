"""The seismic ground: an elastic material, a column of elastic layers (its last the half-space,
drawn to its thickness or not drawn), columns along a line and their grid; each saved as its file
and loaded as it was."""

import math
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.velocity_model import Elastic, VelocityGrid, VelocityModel, VelocitySection


def _column(x: float, z: float, vs: float) -> VelocityModel:
    return VelocityModel(
        thickness=[2.0, 3.0],
        vs=[vs, 2 * vs],
        vp=[3 * vs, 6 * vs],
        rho=[1_800.0, 2_000.0],
        vs_std=[vs / 10, vs / 5],
        position=Coordinate(x=x, y=0.0, z=z),
    )


def test_a_velocity_model_saved_loads_as_it_was(tmp_path: Path) -> None:
    model = VelocityModel(
        thickness=[2, 5],
        vs=[200, 400],
        vp=[400, 800],
        rho=[1_800, 2_000],
        vs_std=[10, 20],
        position=Coordinate(x=12.5, y=0, z=101),
    )
    model.save(tmp_path / "model.json")
    loaded = VelocityModel.load(tmp_path / "model.json")
    for name in ("thickness", "vs", "vp", "rho", "vs_std"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(model, name))
        assert getattr(loaded, name).dtype == np.float64
    assert loaded.position == model.position
    with pytest.raises(ValueError, match="read-only"):
        loaded.vs[0] = 1.0


def test_a_columns_half_space_may_be_drawn_or_not() -> None:
    model = VelocityModel(
        thickness=[5, 0], vs=[1_000, 2_000], vp=[2_000, 4_000], rho=[2_000, 2_500]
    )
    assert model.depths.tolist() == [5, 5]
    assert model.sample_vs(np.array([-1.0, -4.0, -5.0, -50.0])).tolist() == [
        1_000,
        1_000,
        2_000,
        2_000,
    ]
    with pytest.raises(ValidationError, match="thickness"):
        VelocityModel(thickness=[0, 5], vs=[1, 2], vp=[2, 4], rho=[1, 1])
    with pytest.raises(ValidationError, match="one value a layer"):
        VelocityModel(thickness=[1, 2], vs=[1], vp=[2, 4], rho=[1, 1])


def test_a_column_without_a_spread_has_none_to_sample() -> None:
    model = VelocityModel(thickness=[1], vs=[100], vp=[200], rho=[1_800])
    assert model.vs_std is None and model.position == Coordinate(x=0, y=0, z=0)
    with pytest.raises(ValueError, match="spread"):
        model.sample_vs_std(np.array([-0.5]))


def test_an_elastic_material_has_a_positive_poisson_ratio() -> None:
    with pytest.raises(ValidationError, match="sqrt"):
        Elastic(vs=200, vp=250, rho=1_800)
    with pytest.raises(ValidationError):
        Elastic(vs=0, vp=250, rho=1_800)
    assert Elastic(vs=200, vp=400, rho=1_800).kind == "elastic"


def test_an_elastic_material_holds_finite_values() -> None:
    for values in ({"vp": math.inf}, {"rho": math.inf}, {"vs": math.nan}):
        with pytest.raises(ValidationError, match="finite"):
            Elastic.model_validate({"vs": 200, "vp": 400, "rho": 1_800} | values)


def test_a_section_holds_its_models_by_position_each_position_once() -> None:
    a, b = (
        VelocityModel(thickness=[1], vs=[1], vp=[2], rho=[1], position=Coordinate(x=x, y=0, z=0))
        for x in (5, 1)
    )
    assert VelocitySection(models=(a, b)).xs.tolist() == [1, 5]
    with pytest.raises(ValidationError, match="position"):
        VelocitySection(models=(a, a))
    with pytest.raises(ValidationError, match="one model at least"):
        VelocitySection(models=())


def test_a_velocity_section_on_a_grid_holds_each_columns_nearest_model() -> None:
    models = (_column(0.0, 100.0, 200.0), _column(10.0, 99.0, 300.0))

    grid = VelocitySection(models=models).to_grid(dz=0.5, dx=5.0)

    assert isinstance(grid, VelocityGrid)
    assert np.array_equal(grid.positions, [0.0, 5.0, 10.0])
    assert grid.elevations[0] == 100.0 and grid.elevations[-1] == 94.0
    # The middle column is the first model's (the nearest, the first of a tie).
    for column, model in zip(range(3), (models[0], models[0], models[1]), strict=True):
        z = grid.elevations
        assert grid.vs_std is not None and grid.vp is not None and grid.rho is not None
        assert np.array_equal(grid.vs[column], model.sample_vs(z), equal_nan=True)
        assert np.array_equal(grid.vs_std[column], model.sample_vs_std(z), equal_nan=True)
        assert np.array_equal(grid.vp[column], model.sample_vp(z), equal_nan=True)
        assert np.array_equal(grid.rho[column], model.sample_rho(z), equal_nan=True)
    # Each column from its model's ground down to its floor.
    assert np.array_equal(grid.ground, [100.0, 100.0, 99.0])
    assert np.array_equal(grid.floor, [95.0, 95.0, 94.0])


def test_a_grid_holds_a_spread_only_where_every_column_does(tmp_path: Path) -> None:
    bare = VelocityModel(
        thickness=[2, 0], vs=[200, 400], vp=[400, 800], rho=[1_800, 2_000],
        position=Coordinate(x=10, y=0, z=99),
    )  # fmt: skip
    grid = VelocitySection(models=(_column(0.0, 100.0, 200.0), bare)).to_grid(dz=0.5, dx=5.0)
    assert grid.vs_std is None
    # Its half-space not drawn: the column ends at its last layer's bottom.
    assert grid.floor.tolist() == [95.0, 95.0, 97.0]

    grid.save(tmp_path / "grid.hdf5")
    loaded = VelocityGrid.load(tmp_path / "grid.hdf5")
    assert loaded.vs_std is None and loaded.vp is not None
    for name in ("positions", "elevations", "vs", "ground", "floor", "vp", "rho"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(grid, name))
    np.testing.assert_array_equal(loaded.outside(), grid.outside())


def test_a_smoothed_column_keeps_its_spread_or_its_lack_of_one() -> None:
    spread = _column(0.0, 0.0, 200.0).smoothed(0.1, 8.0)
    bare = _column(0.0, 0.0, 200.0).replace(vs_std=None).smoothed(0.1, 8.0)
    assert spread.vs_std is not None and bare.vs_std is None
    np.testing.assert_array_equal(spread.vs, bare.vs)
    assert np.all(spread.thickness == 0.1)
