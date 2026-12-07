import inspect
import json
import pickle
from collections.abc import Iterator
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from sigpipe.algorithms.presets import (
    Preset,
    PresetError,
    generation,
    make_preset,
    override_schema,
)
from sigpipe.algorithms.presets.generation import stage_type
from sigpipe.algorithms.presets.stages import ALL_STAGES, REGISTRIES, Parameter, Stage
from sigpipe.algorithms.registries import (
    DISPERSION_METHODS,
    FILTERING_METHODS,
    STREAM_SELECTION_METHODS,
    WHITENING_METHODS,
)


@pytest.fixture(autouse=True)
def forget_generated_models() -> Iterator[None]:
    """Models a test generates are registered in sigpipe.algorithms.presets.generation: remove them after."""
    before = set(vars(generation))
    yield
    for name in set(vars(generation)) - before:
        delattr(generation, name)


# Stand-ins for sigpipe functions: the data first, then keyword parameters.


def _fake(stream: object, *, alpha: float, beta: int = 3, **params: object) -> None:
    """A method with a required parameter, a defaulted one and **params."""


def _fake_band(
    stream: object,
    *,
    min_frequency: float,
    max_frequency: float,
    taper: float = 1_000.0,
    flip: bool = False,
) -> None:
    """A method with a frequency band, like sigpipe's filters and whitenings."""


@pytest.fixture(autouse=True)
def fake_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stand-ins, a registry a stage can name."""
    monkeypatch.setitem(REGISTRIES, "FAKE_METHODS", {"fake": _fake, "band": _fake_band})


def _band() -> Stage:
    return Stage(
        registry="FAKE_METHODS",
        methods=("band",),
        parameters={
            "band": {
                "min_frequency": Parameter(unit="Hz", default=0.0, ge=0),
                "max_frequency": Parameter(unit="Hz", derived=True, gt=0),
                "taper": Parameter(unit="Hz", default=5.0, gt=0, le=50),
            }
        },
        fixed=frozenset({"flip"}),
    )


def _validator(name: str, stage: Stage) -> TypeAdapter[Any]:
    field_type, _ = stage_type(name, stage)
    return TypeAdapter(field_type)


# ---------------------------------------------------------------- generation mechanics


def test_fields_come_from_the_signature() -> None:
    fake = _validator("fake", Stage(registry="FAKE_METHODS", methods=("fake",)))

    model = fake.validate_python({"method": "fake", "alpha": 1.5})

    # The data parameter and **params are skipped; beta keeps the function's own default.
    assert model.model_dump() == {"method": "fake", "alpha": 1.5, "beta": 3}
    with pytest.raises(ValidationError, match=r"alpha\n  Field required"):
        fake.validate_python({"method": "fake"})
    with pytest.raises(ValidationError, match=r"beta\n  Input should be a valid integer"):
        fake.validate_python({"method": "fake", "alpha": 1.5, "beta": "three"})


def test_stage_definitions_complete_the_signature() -> None:
    band = _validator("band", _band()).validate_python({"method": "band"})
    properties = type(band).model_json_schema()["properties"]

    # Stage defaults replace the function's, a derived value starts at None, a fixed one is hidden.
    assert band.model_dump() == {
        "method": "band",
        "min_frequency": 0.0,
        "max_frequency": None,
        "taper": 5.0,
    }
    assert "flip" not in properties
    expected = {"description": "Hz", "exclusiveMinimum": 0, "maximum": 50}
    assert properties["taper"].items() >= expected.items()


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"taper": 60}, r"taper\n  Input should be less than or equal to 50"),
        ({"min_frequency": -1}, r"min_frequency\n  Input should be greater than or equal to 0"),
        (
            {"min_frequency": 10, "max_frequency": 5},
            r"max_frequency \(5\) must be greater than min_frequency \(10\)",
        ),
    ],
)
def test_bounds_and_min_max_order_are_checked(values: dict[str, Any], message: str) -> None:
    band = _validator("band", _band())

    with pytest.raises(ValidationError, match=message):
        band.validate_python({"method": "band", **values})


def test_min_max_order_waits_for_derived_values() -> None:
    # max_frequency is still None: resolve_preset derives it later, and checks it then.
    band = _validator("band", _band()).validate_python({"method": "band", "min_frequency": 10})

    assert band.model_dump()["max_frequency"] is None


def test_a_stage_with_a_choice_of_methods_is_a_union_starting_at_none() -> None:
    field_type, default = stage_type("band", _band())
    band = TypeAdapter(field_type)

    assert default.model_dump() == {"method": "none"}
    with pytest.raises(ValidationError, match="expected tags: 'none', 'band'"):
        band.validate_python({"method": "bnad"})
    with pytest.raises(
        ValidationError, match=r"none\.min_frequency\n  Extra inputs are not permitted"
    ):
        band.validate_python({"method": "none", "min_frequency": 5})


def test_a_stage_with_a_fixed_method_has_no_method_field() -> None:
    stage = Stage(
        registry="FAKE_METHODS", methods=("fake",), default="fake", none=False, selectable=False
    )
    fixed = stage.replace(parameters={"fake": {"alpha": Parameter(unit="", default=2.0)}})

    field_type, default = stage_type("fixed", fixed)

    assert default.model_dump() == {"alpha": 2.0, "beta": 3}
    assert "method" not in field_type.model_fields


def test_a_parameter_keeps_its_numbers_as_given() -> None:
    # An int stays an int: the presets' schema says "minimum": 0, not 0.0.
    parameter = Parameter(unit="", default=3, ge=0, gt=1, le=2.5)
    numbers = (parameter.default, parameter.ge, parameter.gt, parameter.le)
    assert [type(number) for number in numbers] == [int, int, int, float]


# ---------------------------------------------------------------- drift from sigpipe


def test_a_parameter_sigpipe_renamed_fails_generation() -> None:
    renamed = ALL_STAGES["whitening"].replace(
        parameters={"onebit_apod": {"taper_width": Parameter(unit="Hz", default=5.0)}}
    )

    with pytest.raises(
        TypeError,
        match=r"'onebit_apod' has no parameter taper_width: update sigpipe/algorithms/presets/presets\.yaml",
    ):
        # Its own name: the real whitening models are already registered.
        stage_type("drifted_whitening", renamed)


def test_a_preset_named_as_before_is_refused_by_name() -> None:
    # A run's preset from before plan 3, its filter's band under its old names: refused, the
    # message naming the key, never read with a default (the script for people converts it).
    with pytest.raises(PresetError, match="fmin"):
        make_preset("active", {"filtering": {"method": "iir", "fmin": 1.0}})
    old = {"mode": "active", "filtering": {"method": "iir", "fmin": 1.0}}
    with pytest.raises(ValidationError, match="fmin"):
        TypeAdapter(Preset).validate_python(old)


def test_a_method_sigpipe_dropped_fails_generation() -> None:
    with pytest.raises(
        ValidationError,
        match=r"no method onebit_apd \(it has .*onebit_apod.*\): update sigpipe/algorithms/presets/presets\.yaml",
    ):
        Stage(registry="WHITENING_METHODS", methods=("onebit", "onebit_apd"))


def test_two_generated_models_cannot_share_a_name() -> None:
    stage_type("band", _band())

    with pytest.raises(TypeError, match="two generated models are named BandBand"):
        stage_type("band", _band())


# ---------------------------------------------------------------- the presets in use

PACS_METHODS = {
    "muting": {"none", "mute"},
    "filtering": {"none", "iir"},
    "selection": {"none", "fk"},
    "whitening": {"none", "onebit", "onebit_apod"},
    "normalization": {"none", "onebit"},
    "stacking": {"linear", "phase_weighted", "root"},
}


@pytest.mark.parametrize(
    ("name", "stages"),
    [
        ("active", ["muting", "filtering"]),
        # No muting on a passive line: no shot for a velocity to count from.
        ("passive", ["filtering", "selection", "whitening", "normalization", "stacking"]),
    ],
)
def test_the_agent_sees_only_pacs_methods(name: str, stages: list[str]) -> None:
    # What a caller reads: each stage's choices are the keys of its discriminator mapping.
    schema = override_schema(name)
    offered = {
        stage: set(schema["properties"][stage]["discriminator"]["mapping"]) for stage in stages
    }

    assert offered == {stage: PACS_METHODS[stage] for stage in stages}
    text = json.dumps(schema).lower()
    for hidden in ("group", "ftan", "beamform", "savgol", "stft", "entropy"):
        assert hidden not in text


def test_pacs_defaults_replace_sigpipes_where_they_differ() -> None:
    def sigpipe_default(function: Any, parameter: str) -> object:  # noqa: ANN401
        return inspect.signature(function).parameters[parameter].default

    passive = make_preset(
        "passive", {"filtering": {"method": "iir"}, "whitening": {"method": "onebit_apod"}}
    ).model_dump()

    # sigpipe's taper comes from its ultrasonic use; the preset uses 5 Hz.
    assert sigpipe_default(WHITENING_METHODS["onebit_apod"], "taper_bandwidth") == 1_000
    assert passive["whitening"]["taper_bandwidth"] == 5.0
    # Where the stage gives no value, sigpipe's own default stays.
    assert passive["filtering"]["order"] == sigpipe_default(FILTERING_METHODS["iir"], "order")
    assert passive["dispersion"]["velocity_count"] == sigpipe_default(
        DISPERSION_METHODS["phase"], "velocity_count"
    )


def test_parameters_the_pipeline_sets_are_hidden() -> None:
    fk = STREAM_SELECTION_METHODS["fk"]
    selection = make_preset("passive", {"selection": {"method": "fk"}}).model_dump()["selection"]

    assert "flip_negatives" in inspect.signature(fk).parameters
    assert "flip_negatives" not in selection
    unknown = r"selection\.flip_negatives: unknown parameter\. "
    with pytest.raises(
        PresetError, match=unknown + r"Allowed: threshold, min_velocity, max_velocity\."
    ):
        make_preset("passive", {"selection": {"method": "fk", "flip_negatives": False}})


def test_generated_presets_survive_pickle() -> None:
    # Run workers receive their preset pickled.
    preset = make_preset(
        "passive", {"whitening": {"method": "onebit_apod"}, "stacking": {"method": "root"}}
    )

    assert pickle.loads(pickle.dumps(preset)) == preset


def test_a_preset_holds_its_windowing() -> None:
    preset = make_preset("active", {"windowing": {"min_distance": 2.0}})
    assert preset.windowing.min_distance == 2.0 and preset.windowing.length == 5
    with pytest.raises(PresetError, match=r"masw: unknown stage\. Allowed: .*windowing"):
        make_preset("active", {"masw": {"length": 6}})
