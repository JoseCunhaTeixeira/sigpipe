"""Transformers are models: built from a method and its parameters, checked when they are built,
the parameters passed on as given."""

import pickle
from pathlib import Path

import pytest
from pydantic import ValidationError

from sigpipe.algorithms import FlipAxis
from sigpipe.transformers import Filter, Flip, Load, Plot, Stack


def _problems(
    error: pytest.ExceptionInfo[ValidationError],
) -> list[tuple[tuple[int | str, ...], str]]:
    return [(problem["loc"], problem["type"]) for problem in error.value.errors()]


def test_a_method_and_its_parameters_are_checked_when_built() -> None:
    built = Filter(method="iir", params={"fmin": 5.0, "fmax": 50.0})
    assert built.params == {"fmin": 5.0, "fmax": 50.0}
    with pytest.raises(ValidationError) as low:
        Filter(method="iir", params={"fmin": "low", "fmax": 50.0})
    assert _problems(low) == [(("params", "fmin"), "float_parsing")]
    with pytest.raises(ValidationError) as missing:
        Filter(method="iir")
    assert _problems(missing) == [(("params", "fmin"), "missing"), (("params", "fmax"), "missing")]
    with pytest.raises(ValidationError) as unknown:
        Filter(method="iir", params={"fmin": 5.0, "fmax": 50.0, "nope": 1})
    assert _problems(unknown) == [(("params", "nope"), "extra_forbidden")]
    with pytest.raises(ValidationError, match=r"unknown method 'fir' \(methods: none, iir\)"):
        Filter(method="fir")


def test_the_parameters_reach_the_method_as_given() -> None:
    # Checked, not converted: an int stays an int, or a file's numbers could change.
    assert type(Filter(method="iir", params={"fmin": 5, "fmax": 50}).params["fmin"]) is int


def test_none_passes_the_data_on() -> None:
    assert Filter(method="none").params == {}


def test_a_transformer_on_two_kinds_of_data_takes_the_method_of_either() -> None:
    assert Stack(method="phase_weighted", params={"nu": 2.0}).method == "phase_weighted"  # streams
    assert Stack(method="entropy", params={"alpha": 0.5}).method == "entropy"  # images only
    with pytest.raises(ValidationError) as refused:
        Stack(method="root", params={"nu": 2.0})
    assert _problems(refused) == [(("params", "nu"), "extra_forbidden")]


def test_a_transformer_is_a_model_copied_and_pickled() -> None:
    flip = Flip(params={"axis": FlipAxis.SPACE, "flip_acquisition": False})
    assert flip.method == "flip"  # its default, whose parameters are checked as well
    with pytest.raises(ValidationError):
        Flip(params={"nope": 1})
    assert flip == Flip(params={"axis": FlipAxis.SPACE, "flip_acquisition": False})
    assert pickle.loads(pickle.dumps(flip)) == flip
    assert flip.replace(method="none").params == flip.params


def test_loading_checks_its_data_type_and_files() -> None:
    with pytest.raises(ValidationError, match="no reader for 'nope'"):
        Load(file_paths=[Path("a.hdf5")], data_type="nope")
    with pytest.raises(ValidationError) as empty:
        Load(file_paths=[], data_type="stream")
    assert _problems(empty) == [(("file_paths",), "too_short")]
    with pytest.raises(ValidationError) as unknown:
        Load(file_paths=[Path("a.hdf5")], data_type="stream", params={"nope": 1})
    assert _problems(unknown) == [(("params", "nope"), "extra_forbidden")]


def test_a_drawing_takes_its_settings_and_the_drawing_s_keywords() -> None:
    plot = Plot(folder_path=Path("out"), params={"normalize": True})
    assert (plot.folder_path, plot.file_name, plot.params) == (Path("out"), "", {"normalize": True})
