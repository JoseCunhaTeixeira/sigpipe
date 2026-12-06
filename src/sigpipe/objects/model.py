"""Model, the one base of sigpipe's objects, and Array, the field type of numpy arrays
(Float32Array and Float64Array, read-only ones); an object's file, its own (`save`, `load`), and
a file written whole or not at all (`write_atomic`)."""

import json
import os
import threading
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, ClassVar, Self

import h5py
import numpy as np
from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, PlainSerializer


def _as_array(value: object) -> object:
    """A numpy array as it is (its dtype kept); anything else read as one (a list, a tuple)."""
    return value if isinstance(value, np.ndarray) else np.asarray(value)


def _as_list(array: np.ndarray) -> object:
    return array.tolist()


def _read_only_float32(array: np.ndarray) -> np.ndarray:
    """`array` as float32 (itself when it is float32), made read-only."""
    converted = np.asarray(array, dtype=np.float32)
    converted.setflags(write=False)
    return converted


def _read_only_float64(array: np.ndarray) -> np.ndarray:
    """`array` as float64 (itself when it is float64), made read-only."""
    converted = np.asarray(array, dtype=np.float64)
    converted.setflags(write=False)
    return converted


# A numpy array field: given a list, an array; written to JSON as a list.
Array = Annotated[
    np.ndarray, BeforeValidator(_as_array), PlainSerializer(_as_list, when_used="json")
]
# An Array made float32 and read-only, as the signals, images and curves hold theirs.
Float32Array = Annotated[Array, AfterValidator(_read_only_float32)]
# An Array made float64 and read-only, as the models hold theirs.
Float64Array = Annotated[Array, AfterValidator(_read_only_float64)]


@contextmanager
def replacing(path: Path) -> Generator[Path]:
    """A temporary path beside `path`, to write, renamed over it once written: a crash leaves the
    old file or the new one, never half of one."""
    partial = path.with_name(f".{path.name}.{os.getpid()}-{threading.get_ident()}.partial")
    try:
        yield partial
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def write_atomic(path: Path, text: str) -> None:
    """`text` written to `path` whole or not at all (`replacing`)."""
    with replacing(path) as partial:
        partial.write_text(text, encoding="utf-8")


class Model(BaseModel):
    """The base of sigpipe's objects: frozen, an unknown field refused, numpy arrays allowed
    (`Array`). Its file is its JSON (`save`, `load`); an object of large arrays (`HDF5`) is
    written as HDF5 instead, each array a dataset of its name (text as UTF-8) and every other
    field its JSON in an attribute of its name."""

    # NaN and the infinities written as JSON's constants (NaN, Infinity), which pydantic reads
    # back, not as null, which it cannot: a model's file read back as it was saved.
    model_config = ConfigDict(
        frozen=True, extra="forbid", arbitrary_types_allowed=True, ser_json_inf_nan="constants"
    )

    # Whether its file is HDF5 (an object of large arrays) rather than its JSON.
    HDF5: ClassVar[bool] = False

    def replace(self, **changes: object) -> Self:
        """A copy with `changes`, checked as a new model is (pydantic's `model_copy` is not);
        its other fields as they are. A name that is not a field is refused, as by
        `dataclasses.replace`, on every model (one that reads older files included)."""
        fields = type(self).model_fields
        if unknown := changes.keys() - fields.keys():
            raise TypeError(f"{type(self).__name__} has no field {', '.join(sorted(unknown))}")
        values = {name: getattr(self, name) for name in fields}
        return self.model_validate(values | changes, by_name=True)

    def save(self, path: Path) -> None:
        """This object written to `path`, whole or not at all: its JSON, or its HDF5."""
        if not self.HDF5:
            write_atomic(path, self.model_dump_json())
            return
        arrays = {
            name for name in type(self).model_fields if isinstance(getattr(self, name), np.ndarray)
        }
        rest = self.model_dump(mode="json", exclude=arrays)
        with replacing(path) as partial, h5py.File(partial, "w") as file:
            for name in arrays:
                values: np.ndarray = getattr(self, name)
                if values.dtype.kind == "U":
                    file.create_dataset(name, data=values.astype(object), dtype=h5py.string_dtype())
                else:
                    file.create_dataset(name, data=values)
            for name, value in rest.items():
                file.attrs[name] = json.dumps(value)

    @classmethod
    def load(cls, path: Path) -> Self:
        """The object `save` wrote to `path`."""
        if not cls.HDF5:
            return cls.model_validate_json(path.read_bytes())
        with h5py.File(path, "r") as file:
            values: dict[str, object] = {
                name: json.loads(text) for name, text in file.attrs.items()
            }
            for name, dataset in file.items():
                if not isinstance(dataset, h5py.Dataset):
                    raise TypeError(f"{path}: {name} is not a dataset")
                text = h5py.check_string_dtype(dataset.dtype) is not None
                values[name] = np.asarray(dataset.asstr()[()], dtype=str) if text else dataset[()]
        return cls.model_validate(values)
