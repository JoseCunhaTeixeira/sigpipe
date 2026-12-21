"""Validation errors explained to whoever wrote the values (sigpipe.objects.explaining): a field with
a choice of kinds, a union tagged by one of its keys, is explained alike whatever its tag's key
(a method, a mode, a kind), its tag left out of the path its writer reads."""

from typing import Annotated, Literal

import pytest
from pydantic import Field, ValidationError

from sigpipe.objects.dispersion.dispersion import WaveType
from sigpipe.objects.explaining import explain_errors
from sigpipe.objects.model import Model
from sigpipe.objects.records.stream import FlipAxis


class _Layers(Model):
    kind: Literal["layers"] = "layers"
    shear_velocities_m_per_s: tuple[float, ...]


class _Drawn(Model):
    kind: Literal["drawn"] = "drawn"
    family: Literal["gradient", "steps"]
    seed: int = Field(0, ge=0)


class _Plain(Model):
    kind: Literal["plain"] = "plain"


class _Profile(Model):
    ground: Annotated[_Layers | _Drawn | _Plain, Field(discriminator="kind")]


def _explained(values: object) -> list[str]:
    with pytest.raises(ValidationError) as refused:
        _Profile.model_validate(values)
    return explain_errors(refused.value, _Profile)


def test_a_kinds_error_is_explained_at_the_key_its_writer_wrote() -> None:
    assert _explained({"ground": {"kind": "drawn", "family": "gradient", "seed": -1}}) == [
        "ground.seed: must be >= 0 (got -1)."
    ]
    assert _explained({"ground": {"kind": "drawn", "family": "gradient", "sed": 1}}) == [
        "ground.sed: unknown parameter. Allowed: family, seed. Did you mean seed?"
    ]


def test_a_kind_missing_or_unknown_is_explained_with_the_kinds() -> None:
    assert _explained({"ground": {"shear_velocities_m_per_s": [100.0]}}) == [
        'ground: missing "kind". Kinds: layers, drawn, plain.'
    ]
    assert _explained({"ground": {"kind": "drown"}}) == [
        "ground.kind: unknown kind 'drown'. Allowed: layers, drawn, plain. Did you mean drawn?"
    ]
    assert _explained({"ground": "drawn"}) == [
        "ground: must be an object (got 'drawn'). Kinds: layers, drawn, plain."
    ]
    assert _explained({"ground": {"kind": "plain", "shear_velocities_m_per_s": [1.0]}}) == [
        "ground.shear_velocities_m_per_s: unknown parameter; kind 'plain' takes no parameters."
    ]


def test_a_refused_value_holding_any_object_is_shown() -> None:
    class _Seed(Model):
        seed: int

    with pytest.raises(ValidationError) as refused:
        _Seed.model_validate({"seed": [_Plain()]})
    assert explain_errors(refused.value, _Seed) == [
        "seed: must be an integer (got [\"_Plain(kind='plain')\"])."
    ]


def test_a_value_off_a_fields_choices_is_explained_with_them() -> None:
    class _Curves(Model):
        wave_type: WaveType = "rayleigh"  # a literal's alias
        wave_types: tuple[WaveType, ...] = ()
        axis: FlipAxis | None = None  # an enum

    def explained(values: object) -> list[str]:
        with pytest.raises(ValidationError) as refused:
            _Curves.model_validate(values)
        return explain_errors(refused.value, _Curves)

    assert explained({"wave_type": "raleigh"}) == [
        "wave_type: must be one of rayleigh, love (got 'raleigh'). Did you mean rayleigh?"
    ]
    assert explained({"wave_types": ["love", "lov"]}) == [
        "wave_types[1]: must be one of rayleigh, love (got 'lov'). Did you mean love?"
    ]
    assert explained({"axis": "spaze"}) == [
        "axis: must be one of space, time (got 'spaze'). Did you mean space?"
    ]


def test_an_unknown_key_of_a_model_that_may_be_none_is_explained_with_its_keys() -> None:
    class _Placed(Model):
        layers: _Layers | None

    with pytest.raises(ValidationError) as refused:
        _Placed.model_validate({"layers": {"shear_velocities_m_per_s": [1.0], "shear": 2}})
    assert explain_errors(refused.value, _Placed) == [
        "layers.shear: unknown parameter. Allowed: shear_velocities_m_per_s."
    ]
