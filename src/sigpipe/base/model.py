"""Model, the one base of sigpipe's data classes, and Array, the field type of numpy arrays
(Float32Array, a read-only float32 one)."""

from typing import Annotated, Self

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


# A numpy array field: given a list, an array; written to JSON as a list.
Array = Annotated[
    np.ndarray, BeforeValidator(_as_array), PlainSerializer(_as_list, when_used="json")
]
# An Array made float32 and read-only, as the signals, images and curves hold theirs.
Float32Array = Annotated[Array, AfterValidator(_read_only_float32)]


class Model(BaseModel):
    """The base of sigpipe's data classes: frozen, an unknown field refused, numpy arrays allowed
    (`Array`)."""

    # NaN and the infinities written as JSON's constants (NaN, Infinity), which pydantic reads
    # back, not as null, which it cannot: a model's file read back as it was saved.
    model_config = ConfigDict(
        frozen=True, extra="forbid", arbitrary_types_allowed=True, ser_json_inf_nan="constants"
    )

    def replace(self, **changes: object) -> Self:
        """A copy with `changes`, checked as a new model is (pydantic's `model_copy` is not);
        its other fields as they are. A name that is not a field is refused, as by
        `dataclasses.replace`, on every model (one that reads older files included)."""
        fields = type(self).model_fields
        if unknown := changes.keys() - fields.keys():
            raise TypeError(f"{type(self).__name__} has no field {', '.join(sorted(unknown))}")
        values = {name: getattr(self, name) for name in fields}
        return self.model_validate(values | changes, by_name=True)
