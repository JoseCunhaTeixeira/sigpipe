"""An object's file: its JSON, or for an object of large arrays its HDF5 (the arrays as datasets,
the rest as their JSON), each written whole or not at all; a model's numbers read-only."""

import json
from pathlib import Path
from typing import ClassVar

import h5py
import numpy as np
import pytest

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.model import Array, Float64Array, Model


class Point(Model):
    name: str
    at: Coordinate
    values: Float64Array


class Grid(Model):
    HDF5: ClassVar[bool] = True

    values: Array
    labels: Array
    at: Coordinate
    step: float
    spread: Array | None = None


def test_an_object_is_saved_as_its_json_and_loads_as_it_was(tmp_path: Path) -> None:
    point = Point(name="a", at=Coordinate(x=1, y=2, z=3), values=[1.5, np.nan])
    point.save(tmp_path / "point.json")
    assert json.loads((tmp_path / "point.json").read_text(encoding="utf-8"))["name"] == "a"
    loaded = Point.load(tmp_path / "point.json")
    assert loaded.name == "a"
    assert loaded.at == point.at
    np.testing.assert_array_equal(loaded.values, point.values)  # NaN read back


def test_an_object_of_arrays_keeps_them_as_datasets_and_the_rest_as_json(tmp_path: Path) -> None:
    grid = Grid(
        values=np.arange(6, dtype=np.float32).reshape(2, 3),
        labels=np.array(["clay", ""]),
        at=Coordinate(x=0, y=0, z=1),
        step=0.5,
    )
    grid.save(tmp_path / "grid.hdf5")
    with h5py.File(tmp_path / "grid.hdf5") as file:
        assert set(file) == {"values", "labels"}
        assert json.loads(file.attrs["step"]) == 0.5
    loaded = Grid.load(tmp_path / "grid.hdf5")
    assert loaded.values.dtype == np.float32
    np.testing.assert_array_equal(loaded.values, grid.values)
    assert loaded.labels.tolist() == ["clay", ""]
    assert loaded.at == grid.at
    assert loaded.step == 0.5
    assert loaded.spread is None


def test_a_save_leaves_no_partial_file_beside_its_own(tmp_path: Path) -> None:
    Grid(values=np.zeros(2), labels=np.array(["a"]), at=Coordinate(x=0, y=0, z=0), step=1).save(
        tmp_path / "grid.hdf5"
    )
    Point(name="a", at=Coordinate(x=0, y=0, z=0), values=[1]).save(tmp_path / "point.json")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["grid.hdf5", "point.json"]


def test_a_models_numbers_are_read_only_float64() -> None:
    point = Point(name="a", at=Coordinate(x=0, y=0, z=0), values=[1, 2])
    assert point.values.dtype == np.float64
    with pytest.raises(ValueError, match="read-only"):
        point.values[0] = 3.0
