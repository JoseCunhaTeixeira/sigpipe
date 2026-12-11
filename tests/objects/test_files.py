"""An object's file: its JSON, or for an object of large arrays its HDF5 (the arrays as datasets,
at any depth, the rest as their JSON), each written whole or not at all; a model's numbers
read-only."""

import json
from enum import StrEnum
from pathlib import Path
from typing import ClassVar

import h5py
import numpy as np
import pytest
from pydantic import Field

from sigpipe.io.seismic_files import dataset
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.model import Array, Float32Array, Float64Array, Model


class Point(Model):
    name: str
    at: Coordinate
    values: Float64Array


class Grid(Model):
    HDF5: ClassVar[bool] = True

    values: Float32Array  # a grid's values, as the objects' grids
    labels: Array
    at: Coordinate
    step_m: float
    spread: Array | None = None


class Kind(StrEnum):
    A = "a"
    B = "b"


class Inner(Model):
    values: Float32Array
    names: Array | None = None
    label: str = ""


class Outer(Model):
    HDF5: ClassVar[bool] = True

    top: Float64Array
    one: Inner | None = None
    by_kind: dict[Kind, Inner] = Field(default_factory=dict[Kind, Inner])
    many: tuple[Inner, ...] = ()
    at: Coordinate | None = None


class Keyed(Model):
    HDF5: ClassVar[bool] = True

    by_name: dict[str, Inner]


def test_an_object_is_saved_as_its_json_and_loads_as_it_was(tmp_path: Path) -> None:
    point = Point(name="a", at=Coordinate(x_m=1, y_m=2, z_m=3), values=np.array([1.5, np.nan]))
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
        at=Coordinate(x_m=0, y_m=0, z_m=1),
        step_m=0.5,
    )
    grid.save(tmp_path / "grid.hdf5")
    with h5py.File(tmp_path / "grid.hdf5") as file:
        assert set(file) == {"values", "labels"}
        attributes = {name: json.loads(text) for name, text in file.attrs.items()}
        assert attributes["step_m"] == 0.5
    loaded = Grid.load(tmp_path / "grid.hdf5")
    assert loaded.values.dtype == np.float32
    np.testing.assert_array_equal(loaded.values, grid.values)
    assert loaded.labels.tolist() == ["clay", ""]
    assert loaded.at == grid.at
    assert loaded.step_m == 0.5
    assert loaded.spread is None


def test_a_save_leaves_no_partial_file_beside_its_own(tmp_path: Path) -> None:
    Grid(
        values=np.zeros(2), labels=np.array(["a"]), at=Coordinate(x_m=0, y_m=0, z_m=0), step_m=1
    ).save(tmp_path / "grid.hdf5")
    Point(name="a", at=Coordinate(x_m=0, y_m=0, z_m=0), values=np.array([1])).save(
        tmp_path / "point.json"
    )
    assert sorted(path.name for path in tmp_path.iterdir()) == ["grid.hdf5", "point.json"]


def test_a_models_numbers_are_read_only_float64() -> None:
    point = Point(name="a", at=Coordinate(x_m=0, y_m=0, z_m=0), values=np.array([1, 2]))
    assert point.values.dtype == np.float64
    with pytest.raises(ValueError, match="read-only"):
        point.values[0] = 3.0


def test_an_hdf5_object_keeps_the_arrays_of_the_objects_it_holds(tmp_path: Path) -> None:
    outer = Outer(
        top=np.array([1.0, np.nan]),
        one=Inner(values=np.array([1, 2]), names=np.array(["clay", ""])),
        by_kind={Kind.A: Inner(values=np.array([3]))},
        many=(Inner(values=np.array([np.nan, 5]), label="x"), Inner(values=np.array([]))),
        at=Coordinate(x_m=1, y_m=0, z_m=2),
    )

    outer.save(tmp_path / "outer.hdf5")

    loaded = Outer.load(tmp_path / "outer.hdf5")
    assert loaded.model_dump_json() == outer.model_dump_json()  # NaN, text, empty, keys kept
    assert loaded.one is not None and loaded.one.values.dtype == np.float32
    assert list(loaded.by_kind) == [Kind.A]
    with h5py.File(tmp_path / "outer.hdf5") as file:
        assert dataset(file, "one/values").dtype == np.float32
        assert dataset(file, "many/1/values").shape == (0,)
        assert h5py.check_string_dtype(dataset(file, "one/names").dtype) is not None
        attributes = {name: json.loads(text) for name, text in file.attrs.items()}
        assert attributes["many"][0] == {"values": None, "names": None, "label": "x"}
        assert attributes["at"] == {"x_m": 1.0, "y_m": 0.0, "z_m": 2.0}


def test_an_hdf5_object_holding_none_of_its_objects_reads_back_without_them(
    tmp_path: Path,
) -> None:
    outer = Outer(top=np.array([1.0]))

    outer.save(tmp_path / "outer.hdf5")

    assert Outer.load(tmp_path / "outer.hdf5").model_dump_json() == outer.model_dump_json()


@pytest.mark.parametrize("key", ["a/b", "", "."])
def test_a_key_holding_arrays_must_be_one_step_of_their_path(tmp_path: Path, key: str) -> None:
    keyed = Keyed(by_name={key: Inner(values=np.array([1]))})

    with pytest.raises(ValueError, match=repr(key)):
        keyed.save(tmp_path / "keyed.hdf5")

    assert not (tmp_path / "keyed.hdf5").exists()


def test_a_file_that_holds_no_such_object_raises_value_error(tmp_path: Path) -> None:
    """Read as a file that does not read is (OSError, ValueError), whatever it holds."""
    (tmp_path / "text.hdf5").write_bytes(b"not an HDF5 file")
    with h5py.File(tmp_path / "stray.hdf5", "w") as file:
        file.create_dataset("one/values", data=np.zeros(2))  # an array of no object it holds
        file.attrs["top"] = json.dumps([1.0])
    with h5py.File(tmp_path / "number.hdf5", "w") as file:
        file.create_dataset("top", data=np.zeros(2))
        file.attrs["many"] = 3  # not JSON text

    with pytest.raises(OSError):
        Outer.load(tmp_path / "text.hdf5")
    for name in ("stray.hdf5", "number.hdf5"):
        with pytest.raises(ValueError, match=name):
            Outer.load(tmp_path / name)


def test_an_hdf5_file_of_the_first_layout_reads_as_it_was(tmp_path: Path) -> None:
    """As sigpipe's first files held an object of arrays: a dataset each array, every other field its
    JSON in an attribute of its name (None as null)."""
    with h5py.File(tmp_path / "grid.hdf5", "w") as file:
        file.create_dataset("values", data=np.arange(4, dtype=np.float32).reshape(2, 2))
        file.create_dataset("labels", data=["clay", ""], dtype=h5py.string_dtype())
        file.attrs["at"] = json.dumps({"x_m": 0.0, "y_m": 0.0, "z_m": 1.0})
        file.attrs["step_m"] = json.dumps(0.5)
        file.attrs["spread"] = json.dumps(None)

    loaded = Grid.load(tmp_path / "grid.hdf5")

    assert loaded.values.dtype == np.float32 and loaded.values.tolist() == [[0, 1], [2, 3]]
    assert loaded.labels.tolist() == ["clay", ""]
    assert loaded.at == Coordinate(x_m=0, y_m=0, z_m=1) and loaded.step_m == 0.5
    assert loaded.spread is None
