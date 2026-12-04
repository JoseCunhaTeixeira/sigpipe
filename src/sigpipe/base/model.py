"""Model, the one base of sigpipe's data classes, and Array, the field type of numpy arrays
(Float32Array, a read-only float32 one)."""

from typing import Annotated, Self

import numpy as np
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    PlainSerializer,
    ValidationError,
)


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


# A numpy array field: given a list, an array; written to JSON as a list.
Array = Annotated[
    np.ndarray, BeforeValidator(_as_array), PlainSerializer(_as_list, when_used="json")
]
# An Array made float32 and read-only, as the signals, images and curves hold theirs.
Float32Array = Annotated[Array, AfterValidator(_read_only_float32)]


def _unwrapped(error: ValidationError) -> Exception:
    """A check's own error as it raised it, when it is the only error; else pydantic's."""
    errors = error.errors()
    if len(errors) == 1 and errors[0]["type"] in ("value_error", "assertion_error"):
        original = errors[0].get("ctx", {}).get("error")
        if isinstance(original, Exception):
            return original
    return error


class Model(BaseModel):
    """The base of sigpipe's data classes: frozen, an unknown field refused, numpy arrays allowed
    (`Array`). Built by keyword, a model raises its checks' own errors as they are (a ValueError
    or an AssertionError, not wrapped); read from data with `model_validate`, pydantic's."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    def __init__(self, /, **data: object) -> None:
        try:
            super().__init__(**data)
        except ValidationError as error:
            raise _unwrapped(error) from None

    def replace(self, **changes: object) -> Self:
        """A copy with `changes`, checked as a new model is; its other fields as they are."""
        values = {name: getattr(self, name) for name in type(self).model_fields}
        try:
            return self.model_validate(values | changes, by_name=True)
        except ValidationError as error:
            raise _unwrapped(error) from None
