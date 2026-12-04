"""Model, the one base of sigpipe's data classes: frozen, unknown fields refused, numpy arrays
allowed; replace, a validated copy; a check's own error raised as it is."""

import pickle
from functools import cached_property
from typing import Self

import numpy as np
import pytest
from pydantic import Field, ValidationError, model_validator

from sigpipe.base import Array, Model


class Sample(Model):
    x: float
    a: Array = Field(default_factory=lambda: np.zeros(2))
    _twice: float = 0.0

    def model_post_init(self, _context: object, /) -> None:
        self._twice = 2 * self.x

    @cached_property
    def size(self) -> int:
        return len(self.a)

    @model_validator(mode="after")
    def _positive(self) -> Self:
        if self.x < 0:
            raise ValueError("x must be positive")
        return self


def test_models_are_frozen() -> None:
    with pytest.raises(ValidationError):
        Sample(x=1.0).x = 2.0  # pyright: ignore[reportAttributeAccessIssue]


def test_models_refuse_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Sample(x=1.0, y=2.0)  # pyright: ignore[reportCallIssue]


def test_arrays_keep_their_dtype_and_lists_become_arrays() -> None:
    a = np.array([1, 2], dtype=np.float32)
    assert Sample(x=1.0, a=a).a is a
    assert Sample.model_validate({"x": 1.0, "a": [1.0, 2.0]}).a.dtype == np.float64


def test_replace_validates_and_keeps_the_other_fields() -> None:
    one = Sample(x=1.0, a=np.ones(3))
    assert one.size == 3
    two = one.replace(x=2.0)
    assert (two.x, two.size, two._twice) == (2.0, 3, 4.0)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ValueError, match="x must be positive"):
        one.replace(x=-1.0)


def test_check_errors_keep_their_type_and_message() -> None:
    with pytest.raises(ValueError) as error:
        Sample(x=-1.0)
    assert type(error.value) is ValueError
    assert str(error.value) == "x must be positive"


def test_validating_data_keeps_pydantic_errors() -> None:
    with pytest.raises(ValidationError):
        Sample.model_validate({"x": -1.0})


def test_arrays_are_written_as_lists() -> None:
    assert Sample(x=1.0, a=np.array([1.0, 2.0])).model_dump_json() == '{"x":1.0,"a":[1.0,2.0]}'


def test_models_without_arrays_hash_by_value() -> None:
    class Key(Model):
        wave: str
        number: int

    # pyright takes a model without a __hash__ of its own for unhashable (frozen is its config's)
    key = Key(wave="M", number=0)
    assert {key: 1}[Key(wave="M", number=0)] == 1  # pyright: ignore[reportUnhashable]


def test_models_pickle_with_their_private_attributes() -> None:
    copy = pickle.loads(pickle.dumps(Sample(x=3.0)))
    assert (copy.x, copy._twice) == (3.0, 6.0)  # pyright: ignore[reportPrivateUsage]
