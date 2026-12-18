"""Model, the one base of sigpipe's objects, and Array, the field type of numpy arrays
(Float32Array and Float64Array, read-only ones), and the field types of floats that are finite
(Finite, Positive, NonNegative); an object's file, its own (`save`, `load`), a
file written whole or not at all (`write_atomic`), and an object's YAML, a file a person writes
(`save_yaml`, `load_yaml`, each problem explained, over defaults where given).

The floats' rule: an object's field says its type, the one place a type
is written. Float32Array for the values sampled in time or on a grid (a record's amplitudes, an
image's energies, a beam's powers); every other float field float64, whatever it is given or its
file holds (Float64Array, or Array, whose floats are float64)."""

import functools
import json
import math
import os
import shutil
import threading
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self

import h5py
import numpy as np
import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    ValidationError,
    WithJsonSchema,
)
from pydantic_core import to_jsonable_python

from sigpipe.objects.explaining import explain_errors


def _as_array(value: object) -> object:
    """A numpy array as it is (its dtype kept); anything else read as one (a list, a tuple), a
    null among numbers NaN (as an API's JSON writes NaN: array_schema's nullable)."""
    if isinstance(value, np.ndarray):
        return value
    array = np.asarray(value)
    if array.dtype == object and all(
        item is None or isinstance(item, int | float) for item in array.flat
    ):
        return array.astype(np.float64)
    return array


def _as_list(array: np.ndarray) -> object:
    return array.tolist()


def _floats_as_float64(array: np.ndarray) -> np.ndarray:
    """`array`, its floats float64 (itself when they are, or when it holds none: integers,
    booleans, strings)."""
    floats = array.dtype.kind == "f" and array.dtype != np.float64
    return array.astype(np.float64) if floats else array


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


def array_schema(
    dimension_count: int = 1,
    item_type: Literal["number", "boolean", "string"] = "number",
    nullable: bool = False,
) -> WithJsonSchema:
    """The JSON schema of an array field holding `item_type`s by `dimension_count` dimensions: a
    list of them, nested once a dimension (a grid's a list of lists), so that a client generated
    from the schema types it; each item `item_type` or null where the array is `nullable` (one
    that may hold NaN, which an API's JSON writes as null). An array field's own (Array,
    Float32Array, Float64Array) is numbers by one dimension; another said beside it
    (`Annotated[Float32Array, array_schema(2)]`)."""
    schema: dict[str, Any] = {"type": [item_type, "null"] if nullable else item_type}
    for _ in range(dimension_count):
        schema = {"type": "array", "items": schema}
    return WithJsonSchema(schema)


# A numpy array as a field holds it: given a list, an array; written to JSON as a list (a list of
# lists for an array of more than one dimension), as its schema says (array_schema).
_NumpyArray = Annotated[
    np.ndarray,
    BeforeValidator(_as_array),
    PlainSerializer(_as_list, when_used="json"),
    array_schema(),
]
# A numpy array field, its floats float64, anything else as given.
Array = Annotated[_NumpyArray, AfterValidator(_floats_as_float64)]
# A numpy array made float32 and read-only: a record's amplitudes, an image's energies, a beam's
# powers.
Float32Array = Annotated[_NumpyArray, AfterValidator(_read_only_float32)]
# A numpy array made float64 and read-only: the models' columns, the curves, the axes.
Float64Array = Annotated[_NumpyArray, AfterValidator(_read_only_float64)]
# A float field that is finite; finite and above 0; finite and 0 or above: a drawn point's, a
# distance's, a period's (the infinities and NaN refused).
Finite = Annotated[float, Field(allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
NonNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]


@contextmanager
def replacing(path: Path) -> Generator[Path]:
    """A temporary path beside `path`, to write a file or a folder to, renamed over it once
    written: a crash leaves the old one or the new one, never half of one (a folder replaces a
    missing or empty one)."""
    partial = path.with_name(f".{path.name}.{os.getpid()}-{threading.get_ident()}.partial")
    try:
        yield partial
        partial.replace(path)
    finally:
        if partial.is_dir():
            shutil.rmtree(partial)
        else:
            partial.unlink(missing_ok=True)


def write_atomic(path: Path, text: str) -> None:
    """`text` written to `path` whole or not at all (`replacing`)."""
    with replacing(path) as partial:
        partial.write_text(text, encoding="utf-8")


class Model(BaseModel):
    """The base of sigpipe's objects: frozen, an unknown field refused, numpy arrays allowed
    (`Array`). Its file is its JSON (`save`, `load`); an object of large arrays (`HDF5`) is
    written as HDF5 instead: each array field a dataset of its name (text as UTF-8), every other
    field its JSON in an attribute of its name, and the arrays of the objects it holds (a model,
    a dict or a sequence of them) datasets at their path from the field
    (`plain/grid/shear_velocities_m_per_s`, a dict's key or a sequence's index a step each), null in
    its JSON where each one is."""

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
        `dataclasses.replace`, on every model."""
        fields = type(self).model_fields
        if unknown := changes.keys() - fields.keys():
            raise TypeError(f"{type(self).__name__} has no field {', '.join(sorted(unknown))}")
        values = {name: getattr(self, name) for name in fields}
        return self.model_validate(values | changes, by_name=True)

    def __eq__(self, other: object) -> bool:
        """By value: an object of the same kind whose every field holds the same values, an
        array's included (NaN where the other has NaN), in the objects, sequences and dicts it
        holds too."""
        if type(other) is not type(self):
            return NotImplemented
        return all(
            _equal(getattr(self, name), getattr(other, name)) for name in type(self).model_fields
        )

    def save(self, path: Path) -> None:
        """This object written to `path`, whole or not at all: its JSON, or its HDF5."""
        if not self.HDF5:
            write_atomic(path, self.model_dump_json())
            return
        arrays: dict[str, np.ndarray] = {}
        texts: dict[str, str] = {}
        for name, value in self.model_dump().items():
            if isinstance(value, np.ndarray):
                arrays[name] = value
            else:
                texts[name] = json.dumps(_split(value, name, arrays), default=to_jsonable_python)
        with replacing(path) as partial, h5py.File(partial, "w") as file:
            for name, values in arrays.items():
                if values.dtype.kind == "U":
                    file.create_dataset(name, data=values.astype(object), dtype=h5py.string_dtype())
                else:
                    file.create_dataset(name, data=values)
            for name, text in texts.items():
                file.attrs[name] = text

    @classmethod
    def load(cls, path: Path) -> Self:
        """The object `save` wrote to `path`. Raises OSError when the file cannot be read and
        ValueError (pydantic's ValidationError among them) when it holds no such object."""
        if not cls.HDF5:
            return cls.model_validate_json(path.read_bytes())
        with h5py.File(path, "r") as file:
            try:
                values = {name: json.loads(text) for name, text in file.attrs.items()}
                file.visititems(functools.partial(_put, values))
            except (LookupError, TypeError) as error:
                raise ValueError(f"{path} holds no {cls.__name__}: {error!r}") from error
        return cls.model_validate(values)


def check_shapes(model: Model, shape: tuple[int, ...], names: tuple[str, ...], axes: str) -> None:
    """ValueError naming each of `model`'s array fields among `names` (one None skipped) not of
    `shape`, its `axes`' (said: "positions and elevations")."""
    wrong = [
        f"{name} of shape {values.shape}"
        for name in names
        if (values := getattr(model, name)) is not None and values.shape != shape
    ]
    if wrong:
        raise ValueError(f"{type(model).__name__}: {', '.join(wrong)}. Its {axes} make {shape}.")


def save_yaml(item: Model, path: Path) -> None:
    """`item` written to `path` as YAML, whole or not at all: each of its fields, in order."""
    write_atomic(path, yaml.safe_dump(item.model_dump(mode="json"), sort_keys=False))


def load_yaml[M: Model](path: Path, kind: type[M], what: str, *, defaults: M | None = None) -> M:
    """The `kind` written in `path` as YAML, `what` it is naming it; each key the file leaves out
    (commented out, say), a nested object's too, `defaults`' where given, a file of no key
    `defaults` itself. ValueError
    where it is not YAML, or where it is not one: a line a problem, at the key it is, saying what
    to write instead."""
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid {what} {path}. It is not YAML ({error}).") from None
    if defaults is not None and isinstance(values, dict | None):
        values = _over(defaults.model_dump(), values or {})
    try:
        return kind.model_validate(values)
    except ValidationError as error:
        problems = "\n".join(f"- {line}" for line in explain_errors(error, kind))
        raise ValueError(f"Invalid {what} {path}:\n{problems}") from None


def _over(defaults: object, values: object) -> object:
    """`values` over `defaults` (a model's dump): two dicts key by key, down to their leaves; any
    other value `values`' own."""
    if isinstance(defaults, dict) and isinstance(values, dict):
        return defaults | {key: _over(defaults.get(key), value) for key, value in values.items()}
    return values


def _equal(one: object, other: object) -> bool:
    """Whether `one` and `other` hold the same values: arrays by their values (NaN where the
    other has NaN), sequences and dicts item by item, NaN equal to NaN, anything else by its own
    `==` (an object by its fields)."""
    if isinstance(one, np.ndarray) or isinstance(other, np.ndarray):
        if not (isinstance(one, np.ndarray) and isinstance(other, np.ndarray)):
            return False
        numbers = one.dtype.kind in "fc" and other.dtype.kind in "fc"
        return bool(np.array_equal(one, other, equal_nan=numbers))
    if isinstance(one, (tuple, list)) and isinstance(other, (tuple, list)):
        return len(one) == len(other) and all(map(_equal, one, other, strict=True))
    if isinstance(one, dict) and isinstance(other, dict):
        return one.keys() == other.keys() and all(_equal(one[key], other[key]) for key in one)
    if (
        isinstance(one, float)
        and isinstance(other, float)
        and math.isnan(one)
        and math.isnan(other)
    ):
        return True
    return bool(one == other)


def _split(value: object, path: str, arrays: dict[str, np.ndarray]) -> object:
    """`value`, a field's Python dump, with each array in it (in a model, a dict or a sequence)
    taken out into `arrays` by its path in the file (a dict's key, a sequence's index a step
    each), None in its place. Raises ValueError for a key holding arrays that would not be one
    step of their path ("", "." or one holding "/")."""
    if isinstance(value, np.ndarray):
        arrays[path] = value
        return None
    if isinstance(value, dict):
        split: dict[object, object] = {}
        for key, item in value.items():
            held = len(arrays)
            split[key] = _split(item, f"{path}/{key}", arrays)
            if len(arrays) > held and (str(key) in ("", ".") or "/" in str(key)):
                raise ValueError(
                    f"The key {key!r} of {path} holds arrays, so it cannot be empty, '.' or "
                    "contain '/'."
                )
        return split
    if isinstance(value, list | tuple):
        items: list[object] = list(value)
        return [_split(item, f"{path}/{index}", arrays) for index, item in enumerate(items)]
    return value


def _put(values: dict[str, Any], name: str, item: h5py.Group | h5py.Dataset) -> None:
    """Dataset `item` of a file put back in `values`, its attributes' JSON, at its path `name`
    (a list's index where the node is a list), text as str; a group, nothing."""
    if not isinstance(item, h5py.Dataset):
        return
    *steps, last = name.split("/")
    node: Any = values
    for step in steps:
        node = node[int(step)] if isinstance(node, list) else node[step]
    text = h5py.check_string_dtype(item.dtype) is not None
    array = np.asarray(item.asstr()[()], dtype=str) if text else item[()]
    node[int(last) if isinstance(node, list) else last] = array
