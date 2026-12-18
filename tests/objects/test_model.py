"""Model, the one base of sigpipe's data classes: frozen, unknown fields refused, numpy arrays
allowed; replace, a validated copy; a check's error pydantic's ValidationError; a file written
whole or not at all (write_atomic)."""

import pickle
import re
from functools import cached_property
from pathlib import Path
from typing import Self

import numpy as np
import pytest
from pydantic import ConfigDict, Field, ValidationError, model_validator

from sigpipe.objects.model import (
    Array,
    Float32Array,
    Float64Array,
    Model,
    load_yaml,
    write_atomic,
)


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


def test_a_models_nan_and_infinities_are_read_back_from_its_json() -> None:
    # Written as JSON's constants, not as null: a float's and an array's read back as they were
    # (a noise-free trace's SNR is infinite).
    sample = Sample(x=float("inf"), a=np.array([np.nan, -np.inf, 1.0]))

    back = Sample.model_validate_json(sample.model_dump_json())

    assert back.x == float("inf")
    np.testing.assert_array_equal(back.a, sample.a)


def test_a_null_in_an_arrays_numbers_is_read_as_nan() -> None:
    # As an API's JSON writes NaN (sigpipe's own files write NaN): posted back, an array of floats.
    back = Sample.model_validate_json('{"x": 1.0, "a": [[1.0, null], [null, 2]]}')

    assert back.a.dtype == np.float64
    np.testing.assert_array_equal(back.a, [[1.0, np.nan], [np.nan, 2.0]])
    # Text keeps its nulls: only numbers are read as floats.
    assert Sample.model_validate({"x": 1.0, "a": ["a", None]}).a.dtype == object


def test_models_are_frozen() -> None:
    with pytest.raises(ValidationError):
        Sample(x=1.0).x = 2.0  # pyright: ignore[reportAttributeAccessIssue]


def test_models_refuse_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Sample(x=1.0, y=2.0)  # pyright: ignore[reportCallIssue]


def test_arrays_are_kept_and_lists_become_arrays() -> None:
    a = np.array([1.0, 2.0])
    assert Sample(x=1.0, a=a).a is a
    assert Sample.model_validate({"x": 1.0, "a": [1.0, 2.0]}).a.dtype == np.float64


def test_replace_validates_and_keeps_the_other_fields() -> None:
    one = Sample(x=1.0, a=np.ones(3))
    assert one.size == 3
    two = one.replace(x=2.0)
    assert (two.x, two.size, two._twice) == (2.0, 3, 4.0)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ValidationError, match="x must be positive"):
        one.replace(x=-1.0)


def test_replace_refuses_a_name_that_is_not_a_field() -> None:
    # Even on a model that reads older files, which ignores keys it does not know.
    class Saved(Model):
        model_config = ConfigDict(extra="ignore")

        x: float

    with pytest.raises(TypeError, match="Saved has no field y"):
        Saved(x=1.0).replace(y=2.0)


def test_check_errors_are_pydantics() -> None:
    with pytest.raises(ValidationError, match="x must be positive"):
        Sample(x=-1.0)
    with pytest.raises(ValidationError, match="x must be positive"):
        Sample.model_validate({"x": -1.0})


def test_arrays_are_written_as_lists() -> None:
    assert Sample(x=1.0, a=np.array([1.0, 2.0])).model_dump_json() == '{"x":1.0,"a":[1.0,2.0]}'


class Holder(Model):
    samples: tuple[Sample, ...]
    arrays: dict[str, Array]


def test_models_are_equal_by_value_their_arrays_too() -> None:
    assert Sample(x=1.0, a=np.array([1.0, np.nan])) == Sample(x=1.0, a=np.array([1.0, np.nan]))
    assert Sample(x=float("nan")) == Sample(x=float("nan"))
    assert Sample(x=1.0, a=np.array([1.0, 2.0])) != Sample(x=1.0, a=np.array([1.0, 3.0]))
    assert Sample(x=1.0, a=np.array([1.0, 2.0])) != Sample(x=1.0, a=np.array([1.0, 2.0, 3.0]))
    held = Holder(samples=(Sample(x=1.0),), arrays={"one": np.ones(2)})
    assert held == Holder(samples=(Sample(x=1.0),), arrays={"one": np.ones(2)})
    assert held != Holder(samples=(Sample(x=1.0),), arrays={"one": np.zeros(2)})
    assert held != Holder(samples=(Sample(x=2.0),), arrays={"one": np.ones(2)})


def test_models_of_another_kind_are_not_equal() -> None:
    class Twin(Sample):
        pass

    assert Twin(x=1.0) != Sample(x=1.0)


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


def test_a_model_of_arrays_has_a_json_schema() -> None:
    class Arrays(Model):
        values: Array
        amplitudes: Float32Array
        axis: Float64Array

    schema = Arrays.model_json_schema()
    assert {name: field["type"] for name, field in schema["properties"].items()} == {
        "values": "array",
        "amplitudes": "array",
        "axis": "array",
    }


def test_a_file_is_replaced_whole_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "run.json"
    write_atomic(path, "old")
    write_atomic(path, "new")
    assert path.read_text(encoding="utf-8") == "new"

    def full_disk(*_: object) -> Path:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "replace", full_disk)
    with pytest.raises(OSError, match="No space left"):
        write_atomic(path, "newer")
    # The old file whole, nothing half-written beside it.
    assert path.read_text(encoding="utf-8") == "new" and sorted(tmp_path.iterdir()) == [path]


def test_a_file_is_written_in_utf8_whatever_the_systems_code_page(tmp_path: Path) -> None:
    # Characters a Windows code page lacks (cp1252 has no λ, no ≈).
    path = tmp_path / "transcript.json"
    text = '{"answer": "λ = 12 m at 25 °C · Vs ≈ 180 m/s"}'

    write_atomic(path, text)

    assert path.read_bytes() == text.encode("utf-8")


class Choices(Model):
    counts: tuple[int, ...]
    widening: float = Field(gt=1)


def test_a_yaml_file_over_defaults_holds_only_the_keys_it_changes(tmp_path: Path) -> None:
    # A file a person writes over a program's own: a key it gives takes the default's place; a
    # key left out, commented out included, the default's.
    defaults = Choices(counts=(5, 7), widening=1.5)
    path = tmp_path / "choices.yaml"
    path.write_text("# A person's own.\n#counts: [3]\nwidening: 2\n", encoding="utf-8")
    assert load_yaml(path, Choices, "choices", defaults=defaults) == defaults.replace(widening=2.0)
    path.write_text("# Every line commented out.\n#widening: 2\n", encoding="utf-8")
    assert load_yaml(path, Choices, "choices", defaults=defaults) == defaults
    path.write_text("widenning: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"Invalid choices {re.escape(str(path))}:\n- widenning"):
        load_yaml(path, Choices, "choices", defaults=defaults)


class Nested(Model):
    choices: Choices
    label: str


def test_a_yaml_file_over_defaults_keeps_the_keys_a_nested_object_leaves_out(
    tmp_path: Path,
) -> None:
    # A nested object given in part: its other keys the defaults', as at the top.
    defaults = Nested(choices=Choices(counts=(5, 7), widening=1.5), label="usual")
    path = tmp_path / "nested.yaml"
    path.write_text("choices:\n  widening: 2\n", encoding="utf-8")

    loaded = load_yaml(path, Nested, "nested", defaults=defaults)

    assert loaded == defaults.replace(choices=defaults.choices.replace(widening=2.0))
