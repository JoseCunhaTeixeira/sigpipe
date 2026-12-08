"""The seismic ground: an elastic material, a column of elastic layers (its last the half-space,
drawn to its thickness or not drawn), columns along a line and their grid; each saved as its file
and loaded as it was, its fields named in full."""

import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest
from layered_grounds import layered
from pydantic import ValidationError

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.velocity_model import (
    WATER_COMPRESSIONAL_VELOCITY,
    Elastic,
    VelocityGrid,
    VelocityModel,
    VelocitySection,
)

LAYERS = ("thicknesses", "shear_velocities", "compressional_velocities", "densities")
# Interfaces at 2 and 6 m over the half-space (its thickness 10 m, which the waves ignore).
SOIL = layered((2.0, 4.0, 10.0), (150.0, 250.0, 600.0), (400.0, 600.0, 1_400.0), (1_700.0, 1_800.0, 2_000.0))  # fmt: skip


def _column(x: float, z: float, shear_velocity: float) -> VelocityModel:
    return VelocityModel(
        thicknesses=np.array([2.0, 3.0]),
        shear_velocities=np.array([shear_velocity, 2 * shear_velocity]),
        compressional_velocities=np.array([3 * shear_velocity, 6 * shear_velocity]),
        densities=np.array([1_800.0, 2_000.0]),
        shear_velocity_stds=np.array([shear_velocity / 10, shear_velocity / 5]),
        position=Coordinate(x=x, y=0.0, z=z),
    )


def test_a_velocity_model_saved_loads_as_it_was(tmp_path: Path) -> None:
    model = VelocityModel(
        thicknesses=np.array([2, 5]),
        shear_velocities=np.array([200, 400]),
        compressional_velocities=np.array([400, 800]),
        densities=np.array([1_800, 2_000]),
        shear_velocity_stds=np.array([10, 20]),
        position=Coordinate(x=12.5, y=0, z=101),
    )
    model.save(tmp_path / "model.json")
    loaded = VelocityModel.load(tmp_path / "model.json")
    for name in (*LAYERS, "shear_velocity_stds"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(model, name))
        assert getattr(loaded, name).dtype == np.float64
    assert loaded.position == model.position
    with pytest.raises(ValueError, match="read-only"):
        loaded.shear_velocities[0] = 1.0


def test_a_column_saves_its_layers_by_their_full_names(tmp_path: Path) -> None:
    model = VelocityModel(
        thicknesses=np.array([2.0, 0.0]),
        shear_velocities=np.array([200.0, 400.0]),
        compressional_velocities=np.array([400.0, 800.0]),
        densities=np.array([1_800.0, 2_000.0]),
        shear_velocity_stds=np.array([10.0, 20.0]),
        position=Coordinate(x=0.0, y=0.0, z=0.0),
    )
    model.save(tmp_path / "model.json")
    saved = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))
    assert set(saved) == {*LAYERS, "shear_velocity_stds", "position"}
    assert model.layer_count == 2
    with pytest.raises(ValidationError):
        VelocityModel.model_validate(
            {"thickness": [2.0], "vs": [200.0], "vp": [400.0], "rho": [1_800.0]}
        )


def test_a_columns_half_space_may_be_drawn_or_not() -> None:
    model = VelocityModel(
        thicknesses=np.array([5, 0]),
        shear_velocities=np.array([1_000, 2_000]),
        compressional_velocities=np.array([2_000, 4_000]),
        densities=np.array([2_000, 2_500]),
        position=Coordinate(x=0.0, y=0.0, z=0.0),
    )
    assert model.depths.tolist() == [5, 5]
    assert model.sample_shear_velocities(np.array([-1.0, -4.0, -5.0, -50.0])).tolist() == [
        1_000,
        1_000,
        2_000,
        2_000,
    ]
    with pytest.raises(ValidationError, match="thicknesses"):
        VelocityModel(
            thicknesses=np.array([0, 5]),
            shear_velocities=np.array([1, 2]),
            compressional_velocities=np.array([2, 4]),
            densities=np.array([1, 1]),
            position=Coordinate(x=0.0, y=0.0, z=0.0),
        )
    with pytest.raises(ValidationError, match="one value a layer"):
        VelocityModel(
            thicknesses=np.array([1, 2]),
            shear_velocities=np.array([1]),
            compressional_velocities=np.array([2, 4]),
            densities=np.array([1, 1]),
            position=Coordinate(x=0.0, y=0.0, z=0.0),
        )


def test_a_column_without_a_spread_has_none_to_sample() -> None:
    model = VelocityModel(
        thicknesses=np.array([1]),
        shear_velocities=np.array([100]),
        compressional_velocities=np.array([200]),
        densities=np.array([1_800]),
        position=Coordinate(x=0.0, y=0.0, z=0.0),
    )
    assert model.shear_velocity_stds is None and model.position == Coordinate(x=0, y=0, z=0)
    with pytest.raises(ValueError, match="spread"):
        model.sample_shear_velocity_stds(np.array([-0.5]))


def test_a_sample_on_an_interface_takes_the_layer_below_whatever_the_sums_rounding() -> None:
    # 0.1 + 0.2 sums to 0.30000000000000004: a sample at 0.3 m is on the second layer's bottom.
    model = VelocityModel(
        thicknesses=np.array([0.1, 0.2, 1.0]),
        shear_velocities=np.array([100, 200, 300]),
        compressional_velocities=np.array([200, 400, 600]),
        densities=np.array([1_800, 1_900, 2_000]),
        position=Coordinate(x=0.0, y=0.0, z=0.0),
    )
    assert model.sample_shear_velocities(np.array([-0.1, -0.3])).tolist() == [200, 300]
    # On its ground too: a sample at 0.1 + 0.2 m under a ground at 0.3 m is on it.
    raised = model.model_copy(update={"position": Coordinate(x=0.0, y=0.0, z=0.3)})
    assert raised.sample_shear_velocities(np.array([0.1 + 0.2])).tolist() == [100]


def test_an_elastic_material_has_a_positive_poisson_ratio() -> None:
    with pytest.raises(ValidationError, match="sqrt"):
        Elastic(shear_velocity=200, compressional_velocity=250, density=1_800)
    with pytest.raises(ValidationError):
        Elastic(shear_velocity=0, compressional_velocity=250, density=1_800)
    assert Elastic(shear_velocity=200, compressional_velocity=400, density=1_800).kind == "elastic"


def test_an_elastic_material_names_its_velocities_in_full() -> None:
    with pytest.raises(
        ValidationError, match="compressional_velocity must be above shear_velocity"
    ):
        Elastic(shear_velocity=300.0, compressional_velocity=400.0, density=1_800.0)


def test_an_elastic_material_holds_finite_values() -> None:
    finite = {"shear_velocity": 200, "compressional_velocity": 400, "density": 1_800}
    for values in (
        {"compressional_velocity": math.inf},
        {"density": math.inf},
        {"shear_velocity": math.nan},
    ):
        with pytest.raises(ValidationError, match="finite"):
            Elastic.model_validate(finite | values)


def test_a_section_holds_its_models_by_position_each_position_once() -> None:
    a, b = (
        VelocityModel(
            thicknesses=np.array([1]),
            shear_velocities=np.array([1]),
            compressional_velocities=np.array([2]),
            densities=np.array([1]),
            position=Coordinate(x=x, y=0, z=z),
        )
        for x, z in ((5, 3), (1, 2))
    )
    section = VelocitySection(models=(a, b))
    assert section.positions.tolist() == [1, 5]
    assert section.ground_elevations.tolist() == [2, 3]
    with pytest.raises(ValidationError, match="position"):
        VelocitySection(models=(a, a))
    with pytest.raises(ValidationError, match="one model at least"):
        VelocitySection(models=())


def test_a_velocity_section_on_a_grid_holds_each_columns_nearest_model() -> None:
    models = (_column(0.0, 100.0, 200.0), _column(10.0, 99.0, 300.0))

    grid = VelocitySection(models=models).to_grid(depth_step=0.5, position_step=5.0)

    assert isinstance(grid, VelocityGrid)
    assert np.array_equal(grid.positions, [0.0, 5.0, 10.0])
    assert grid.elevations[0] == 100.0 and grid.elevations[-1] == 94.0
    # The middle column is the first model's (the nearest, the first of a tie).
    for column, model in zip(range(3), (models[0], models[0], models[1]), strict=True):
        elevations = grid.elevations
        assert grid.shear_velocity_stds is not None
        assert grid.compressional_velocities is not None and grid.densities is not None
        for name, values in (
            ("shear_velocities", grid.shear_velocities),
            ("shear_velocity_stds", grid.shear_velocity_stds),
            ("compressional_velocities", grid.compressional_velocities),
            ("densities", grid.densities),
        ):
            sampled = getattr(model, f"sample_{name}")(elevations)
            assert np.array_equal(values[column], sampled, equal_nan=True)
    # Each column from its model's ground down to its floor.
    assert np.array_equal(grid.ground_elevations, [100.0, 100.0, 99.0])
    assert np.array_equal(grid.floor_elevations, [95.0, 95.0, 94.0])


def test_a_grid_saves_its_cells_by_their_full_names(tmp_path: Path) -> None:
    models = (_column(0.0, 100.0, 200.0), _column(10.0, 99.0, 300.0))
    grid = VelocitySection(models=models).to_grid(depth_step=0.5, position_step=1.0)
    grid.save(tmp_path / "grid.hdf5")
    with h5py.File(tmp_path / "grid.hdf5") as file:
        assert set(file) == {
            "positions",
            "elevations",
            "shear_velocities",
            "ground_elevations",
            "floor_elevations",
            "shear_velocity_stds",
            "compressional_velocities",
            "densities",
        }
    assert grid.positions.size == 11 and grid.ground_elevations[-1] == 99.0


def test_a_grid_holds_a_spread_only_where_every_column_does(tmp_path: Path) -> None:
    bare = VelocityModel(
        thicknesses=np.array([2, 0]), shear_velocities=np.array([200, 400]), compressional_velocities=np.array([400, 800]),
        densities=np.array([1_800, 2_000]), position=Coordinate(x=10, y=0, z=99),
    )  # fmt: skip
    section = VelocitySection(models=(_column(0.0, 100.0, 200.0), bare))
    grid = section.to_grid(depth_step=0.5, position_step=5.0)
    assert grid.shear_velocity_stds is None
    # Its half-space not drawn: the column ends at its last layer's bottom.
    assert grid.floor_elevations.tolist() == [95.0, 95.0, 97.0]

    grid.save(tmp_path / "grid.hdf5")
    loaded = VelocityGrid.load(tmp_path / "grid.hdf5")
    assert loaded.shear_velocity_stds is None and loaded.compressional_velocities is not None
    for name in (
        "positions",
        "elevations",
        "shear_velocities",
        "ground_elevations",
        "floor_elevations",
        "compressional_velocities",
        "densities",
    ):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(grid, name))
    np.testing.assert_array_equal(loaded.outside(), grid.outside())


def test_a_smoothed_column_keeps_its_spread_or_its_lack_of_one() -> None:
    spread = _column(0.0, 0.0, 200.0).smoothed(depth_step=0.1, max_depth=8.0)
    bare = _column(0.0, 0.0, 200.0).replace(shear_velocity_stds=None).smoothed(0.1, 8.0)
    assert spread.shear_velocity_stds is not None and bare.shear_velocity_stds is None
    np.testing.assert_array_equal(spread.shear_velocities, bare.shear_velocities)
    assert np.all(spread.thicknesses == 0.1)


def test_a_smoothed_column_keeps_its_values() -> None:
    # Pinned at plan 1b+'s start, before the ground's fields were named in full.
    model = VelocityModel(
        thicknesses=np.array([2.0, 3.0, 4.0]),
        shear_velocities=np.array([200.0, 300.0, 500.0]),
        compressional_velocities=np.array([400.0, 600.0, 1_000.0]),
        densities=np.array([1_800.0, 1_900.0, 2_000.0]),
        shear_velocity_stds=np.array([10.0, 20.0, 30.0]),
        position=Coordinate(x=0.0, y=0.0, z=0.0),
    )
    smoothed = model.smoothed(depth_step=0.1, max_depth=20.0)
    assert smoothed.layer_count == 200 and smoothed.thicknesses[0] == 0.1
    at = [0, 10, 25, 50, 100, -1]
    pinned = {
        "shear_velocities": [200.0, 200.0, 267.0337, 400.0, 500.0, 500.0],
        "compressional_velocities": [400.0, 400.0, 534.067401, 800.0, 1_000.0, 1_000.0],
        "densities": [1_800.0, 1_800.0, 1_868.268268, 1_950.0, 2_000.0, 2_000.0],
        "shear_velocity_stds": [10.0, 10.0, 16.826827, 25.0, 30.0, 30.0],
    }
    for name, values in pinned.items():
        np.testing.assert_allclose(getattr(smoothed, name)[at], values, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        pytest.param(
            {"shear_velocities": np.array([150.0, 250.0])}, "one value a layer", id="a layer short"
        ),
        pytest.param(
            {"thicknesses": np.array([2.0, 0.0, 10.0])},
            "thicknesses must be above 0",
            id="no thickness",
        ),
        pytest.param(
            {"shear_velocities": np.array([150.0, -250.0, 600.0])},
            "shear_velocities must be above 0",
            id="negative Vs",
        ),
        pytest.param(
            {"densities": np.array([1_700.0, 1_800.0, math.nan])},
            "densities must be above 0",
            id="NaN density",
        ),
    ],
)
def test_a_column_refuses_what_is_not_a_layered_ground(
    changes: dict[str, np.ndarray], said: str
) -> None:
    with pytest.raises(ValidationError, match=said):
        SOIL.replace(**changes)


def test_a_water_table_raises_the_compressional_velocities_under_it_only() -> None:
    wet = SOIL.with_water_table(2.0)  # on the first interface

    assert wet.compressional_velocities.tolist() == [400.0, 1_500.0, 1_500.0]
    assert WATER_COMPRESSIONAL_VELOCITY == 1_500.0
    for name in ("thicknesses", "shear_velocities", "densities"):
        assert getattr(wet, name).tolist() == getattr(SOIL, name).tolist()


def test_a_water_table_splits_the_layer_it_crosses() -> None:
    wet = SOIL.with_water_table(3.0)  # in the layer from 2 to 6 m

    assert wet.thicknesses.tolist() == [2.0, 1.0, 3.0, 10.0]
    assert wet.shear_velocities.tolist() == [150.0, 250.0, 250.0, 600.0]
    assert wet.densities.tolist() == [1_700.0, 1_800.0, 1_800.0, 2_000.0]
    assert wet.compressional_velocities.tolist() == [400.0, 600.0, 1_500.0, 1_500.0]


def test_a_water_table_splits_the_half_space_too() -> None:
    wet = SOIL.with_water_table(9.0)  # 3 m into the half-space

    assert wet.thicknesses.tolist() == [2.0, 4.0, 3.0, 10.0]
    assert wet.shear_velocities.tolist() == [150.0, 250.0, 600.0, 600.0]
    assert wet.compressional_velocities.tolist() == [400.0, 600.0, 1_400.0, 1_500.0]


def test_a_water_table_on_an_interface_splits_nothing_and_never_lowers_a_velocity() -> None:
    at_interface = SOIL.with_water_table(6.0)
    assert at_interface.thicknesses.tolist() == SOIL.thicknesses.tolist()
    assert at_interface.compressional_velocities.tolist() == [400.0, 600.0, 1_500.0]

    stiff = SOIL.replace(compressional_velocities=np.array([400.0, 600.0, 1_800.0]))
    at_surface = stiff.with_water_table(0.0)
    assert at_surface.thicknesses.tolist() == stiff.thicknesses.tolist()
    assert at_surface.compressional_velocities.tolist() == [1_500.0, 1_500.0, 1_800.0]


def test_a_water_table_below_every_layer_leaves_the_column_dry() -> None:
    assert SOIL.with_water_table(math.inf).model_dump_json() == SOIL.model_dump_json()


def test_a_water_table_keeps_the_columns_position_and_its_spread_or_its_lack_of_one() -> None:
    placed = SOIL.replace(
        shear_velocity_stds=np.array([10.0, 20.0, 30.0]),
        position=Coordinate(x=4.0, y=1.0, z=-2.0),
    )

    wet = placed.with_water_table(3.0)

    assert wet.position == placed.position
    assert wet.shear_velocity_stds is not None
    assert wet.shear_velocity_stds.tolist() == [10.0, 20.0, 20.0, 30.0]
    assert (
        placed.replace(shear_velocity_stds=None).with_water_table(3.0).shear_velocity_stds is None
    )


@pytest.mark.parametrize("depth", [-1.0, math.nan])
def test_a_water_table_above_the_ground_is_refused(depth: float) -> None:
    with pytest.raises(ValueError, match="depth must be >= 0"):
        SOIL.with_water_table(depth)
