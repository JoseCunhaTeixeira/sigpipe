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

from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.velocity_model import (
    Elastic,
    VelocityModel,
    VelocitySection,
    cell_count,
    steps_at,
)

LAYERS = (
    "thicknesses_m",
    "shear_velocities_m_per_s",
    "compressional_velocities_m_per_s",
    "densities_kg_per_m3",
)
# Interfaces at 2 and 6 m over the half-space (its thickness 10 m, which the waves ignore).
SOIL = layered((2.0, 4.0, 10.0), (150.0, 250.0, 600.0), (400.0, 600.0, 1_400.0), (1_700.0, 1_800.0, 2_000.0))  # fmt: skip


def _column(x: float, z: float, shear_velocity_m_per_s: float) -> VelocityModel:
    return VelocityModel(
        thicknesses_m=np.array([2.0, 3.0]),
        shear_velocities_m_per_s=np.array([shear_velocity_m_per_s, 2 * shear_velocity_m_per_s]),
        compressional_velocities_m_per_s=np.array(
            [3 * shear_velocity_m_per_s, 6 * shear_velocity_m_per_s]
        ),
        densities_kg_per_m3=np.array([1_800.0, 2_000.0]),
        shear_velocity_stds_m_per_s=np.array(
            [shear_velocity_m_per_s / 10, shear_velocity_m_per_s / 5]
        ),
        position=Coordinate(x_m=x, y_m=0.0, z_m=z),
    )


def test_a_columns_top_depths_start_at_the_ground_where_its_depths_are_its_bottoms() -> None:
    column = _column(0.0, 0.0, 100.0)  # layers 2 and 3 m thick

    np.testing.assert_array_equal(column.top_depths_m, [0.0, 2.0])
    np.testing.assert_array_equal(column.depths_m, [2.0, 5.0])
    # A half-space drawn or not, its top is where the layer above ends.
    np.testing.assert_array_equal(SOIL.top_depths_m, [0.0, 2.0, 6.0])


def test_a_velocity_model_saved_loads_as_it_was(tmp_path: Path) -> None:
    model = VelocityModel(
        thicknesses_m=np.array([2, 5]),
        shear_velocities_m_per_s=np.array([200, 400]),
        compressional_velocities_m_per_s=np.array([400, 800]),
        densities_kg_per_m3=np.array([1_800, 2_000]),
        shear_velocity_stds_m_per_s=np.array([10, 20]),
        position=Coordinate(x_m=12.5, y_m=0, z_m=101),
    )
    model.save(tmp_path / "model.json")
    loaded = VelocityModel.load(tmp_path / "model.json")
    for name in (*LAYERS, "shear_velocity_stds_m_per_s"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(model, name))
        assert getattr(loaded, name).dtype == np.float64
    assert loaded.position == model.position
    with pytest.raises(ValueError, match="read-only"):
        loaded.shear_velocities_m_per_s[0] = 1.0


def test_a_column_saves_its_layers_by_their_full_names(tmp_path: Path) -> None:
    model = VelocityModel(
        thicknesses_m=np.array([2.0, 0.0]),
        shear_velocities_m_per_s=np.array([200.0, 400.0]),
        compressional_velocities_m_per_s=np.array([400.0, 800.0]),
        densities_kg_per_m3=np.array([1_800.0, 2_000.0]),
        shear_velocity_stds_m_per_s=np.array([10.0, 20.0]),
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )
    model.save(tmp_path / "model.json")
    saved = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))
    assert set(saved) == {"kind", *LAYERS, "shear_velocity_stds_m_per_s", "position"}
    assert model.layer_count == 2
    with pytest.raises(ValidationError):
        VelocityModel.model_validate(
            {"thickness": [2.0], "vs": [200.0], "vp": [400.0], "rho": [1_800.0]}
        )


def test_a_columns_half_space_may_be_drawn_or_not() -> None:
    model = VelocityModel(
        thicknesses_m=np.array([5, 0]),
        shear_velocities_m_per_s=np.array([1_000, 2_000]),
        compressional_velocities_m_per_s=np.array([2_000, 4_000]),
        densities_kg_per_m3=np.array([2_000, 2_500]),
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )
    assert model.depths_m.tolist() == [5, 5]
    assert model.sample_shear_velocities(np.array([-1.0, -4.0, -5.0, -50.0])).tolist() == [
        1_000,
        1_000,
        2_000,
        2_000,
    ]
    with pytest.raises(ValidationError, match="thicknesses_m"):
        VelocityModel(
            thicknesses_m=np.array([0, 5]),
            shear_velocities_m_per_s=np.array([1, 2]),
            compressional_velocities_m_per_s=np.array([2, 4]),
            densities_kg_per_m3=np.array([1, 1]),
            position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        )
    with pytest.raises(ValidationError, match="one value a layer"):
        VelocityModel(
            thicknesses_m=np.array([1, 2]),
            shear_velocities_m_per_s=np.array([1]),
            compressional_velocities_m_per_s=np.array([2, 4]),
            densities_kg_per_m3=np.array([1, 1]),
            position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        )


def test_a_column_without_a_spread_has_none_to_sample() -> None:
    model = VelocityModel(
        thicknesses_m=np.array([1]),
        shear_velocities_m_per_s=np.array([100]),
        compressional_velocities_m_per_s=np.array([200]),
        densities_kg_per_m3=np.array([1_800]),
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )
    assert model.shear_velocity_stds_m_per_s is None and model.position == Coordinate(
        x_m=0, y_m=0, z_m=0
    )
    with pytest.raises(ValueError, match="spread"):
        model.sample_shear_velocity_stds(np.array([-0.5]))


def test_a_column_whose_densities_are_not_known_holds_none(tmp_path: Path) -> None:
    # Not known is empty, never made up: its file keeps it so, a sample of it refused.
    unknown = SOIL.replace(densities_kg_per_m3=None)

    unknown.save(tmp_path / "model.json")

    assert unknown.densities_kg_per_m3 is None
    assert VelocityModel.load(tmp_path / "model.json").densities_kg_per_m3 is None
    with pytest.raises(ValueError, match="no densities"):
        unknown.sample_densities(np.array([-0.5]))


def test_a_grid_without_densities_gives_its_columns_without_them() -> None:
    known, unknown = (
        ground_grid(ground, np.arange(3.0), depth_step_m=0.5, max_depth_m=10.0).column(1.0)
        for ground in (SOIL, SOIL.replace(densities_kg_per_m3=None))
    )

    assert unknown.densities_kg_per_m3 is None
    np.testing.assert_array_equal(unknown.shear_velocities_m_per_s, known.shear_velocities_m_per_s)
    np.testing.assert_array_equal(unknown.thicknesses_m, known.thicknesses_m)


def test_a_sample_on_an_interface_takes_the_layer_below_whatever_the_sums_rounding() -> None:
    # 0.1 + 0.2 sums to 0.30000000000000004: a sample at 0.3 m is on the second layer's bottom.
    model = VelocityModel(
        thicknesses_m=np.array([0.1, 0.2, 1.0]),
        shear_velocities_m_per_s=np.array([100, 200, 300]),
        compressional_velocities_m_per_s=np.array([200, 400, 600]),
        densities_kg_per_m3=np.array([1_800, 1_900, 2_000]),
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )
    assert model.sample_shear_velocities(np.array([-0.1, -0.3])).tolist() == [200, 300]
    # On its ground too: a sample at 0.1 + 0.2 m under a ground at 0.3 m is on it.
    raised = model.model_copy(update={"position": Coordinate(x_m=0.0, y_m=0.0, z_m=0.3)})
    assert raised.sample_shear_velocities(np.array([0.1 + 0.2])).tolist() == [100]


def test_steps_and_cells_down_to_a_depth_whatever_the_sums_rounding() -> None:
    # 0.7 - 0.4 is 0.29999999999999993 m: three whole steps of 0.1 m, the fourth step's top.
    assert steps_at(np.array([0.7 - 0.4, 0.25, 0.0]), 0.1).tolist() == [3, 2, 0]
    assert int(steps_at(0.7 - 0.4, 0.1)) == 3
    # 0.1 + 0.2 is 0.30000000000000004 m: three cells of 0.1 m reach it.
    assert cell_count(0.1 + 0.2, 0.1) == 3
    assert cell_count(0.31, 0.1) == 4


def test_an_elastic_material_has_a_positive_poisson_ratio() -> None:
    with pytest.raises(ValidationError, match="sqrt"):
        Elastic(
            shear_velocity_m_per_s=200, compressional_velocity_m_per_s=250, density_kg_per_m3=1_800
        )
    with pytest.raises(ValidationError):
        Elastic(
            shear_velocity_m_per_s=0, compressional_velocity_m_per_s=250, density_kg_per_m3=1_800
        )
    assert (
        Elastic(
            shear_velocity_m_per_s=200, compressional_velocity_m_per_s=400, density_kg_per_m3=1_800
        ).kind
        == "elastic"
    )


def test_an_elastic_material_names_its_velocities_in_full() -> None:
    with pytest.raises(
        ValidationError, match="compressional_velocity_m_per_s must be above shear_velocity_m_per_s"
    ):
        Elastic(
            shear_velocity_m_per_s=300.0,
            compressional_velocity_m_per_s=400.0,
            density_kg_per_m3=1_800.0,
        )


def test_an_elastic_material_holds_finite_values() -> None:
    finite = {
        "shear_velocity_m_per_s": 200,
        "compressional_velocity_m_per_s": 400,
        "density_kg_per_m3": 1_800,
    }
    for values in (
        {"compressional_velocity_m_per_s": math.inf},
        {"density_kg_per_m3": math.inf},
        {"shear_velocity_m_per_s": math.nan},
    ):
        with pytest.raises(ValidationError, match="finite"):
            Elastic.model_validate(finite | values)


def test_a_section_holds_its_models_by_position_each_position_once() -> None:
    a, b = (
        VelocityModel(
            thicknesses_m=np.array([1]),
            shear_velocities_m_per_s=np.array([1]),
            compressional_velocities_m_per_s=np.array([2]),
            densities_kg_per_m3=np.array([1]),
            position=Coordinate(x_m=x, y_m=0, z_m=z),
        )
        for x, z in ((5, 3), (1, 2))
    )
    section = VelocitySection(models=(a, b))
    assert section.positions_m.tolist() == [1, 5]
    assert section.ground_elevations_m.tolist() == [2, 3]
    with pytest.raises(ValidationError, match="position"):
        VelocitySection(models=(a, a))
    with pytest.raises(ValidationError, match="one model at least"):
        VelocitySection(models=())


def test_a_grid_saves_its_cells_by_their_full_names(tmp_path: Path) -> None:
    models = (_column(0.0, 100.0, 200.0), _column(10.0, 99.0, 300.0))
    grid = ground_grid(VelocitySection(models=models), np.arange(11.0), 0.5, 10.0)
    grid.save(tmp_path / "grid.hdf5")
    with h5py.File(tmp_path / "grid.hdf5") as file:
        assert set(file) == {
            "positions_m",
            "elevations_m",
            "shear_velocities_m_per_s",
            "ground_elevations_m",
            "floor_elevations_m",
            "shear_velocity_stds_m_per_s",
            "compressional_velocities_m_per_s",
            "densities_kg_per_m3",
        }
    assert grid.positions_m.size == 11 and grid.ground_elevations_m[-1] == 99.0


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        pytest.param(
            {"shear_velocities_m_per_s": np.array([150.0, 250.0])},
            "one value a layer",
            id="a layer short",
        ),
        pytest.param(
            {"thicknesses_m": np.array([2.0, 0.0, 10.0])},
            "thicknesses_m must be above 0",
            id="no thickness",
        ),
        pytest.param(
            {"shear_velocities_m_per_s": np.array([150.0, -250.0, 600.0])},
            "shear_velocities_m_per_s must be above 0",
            id="negative Vs",
        ),
        pytest.param(
            {"densities_kg_per_m3": np.array([1_700.0, 1_800.0, math.nan])},
            "densities_kg_per_m3 must be above 0",
            id="NaN density",
        ),
    ],
)
def test_a_column_refuses_what_is_not_a_layered_ground(
    changes: dict[str, np.ndarray], said: str
) -> None:
    with pytest.raises(ValidationError, match=said):
        SOIL.replace(**changes)
