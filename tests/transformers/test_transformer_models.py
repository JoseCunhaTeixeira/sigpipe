"""Transformers are models: built from a method and its parameters, checked when they are built,
the parameters passed on as given."""

import pickle
from pathlib import Path

import pytest
from pydantic import ValidationError

from sigpipe.algorithms.processing.flipping import FlipAxis
from sigpipe.transformers import Filter, Flip, Load, Plot, Stack


def test_a_method_and_its_parameters_are_checked_when_built() -> None:
    built = Filter(method="iir", params={"min_frequency": 5.0, "max_frequency": 50.0})
    assert built.params == {"min_frequency": 5.0, "max_frequency": 50.0}
    # Each problem said as its writer reads it (objects/explaining.py), under `params`.
    with pytest.raises(
        ValidationError, match=r"params\n.*min_frequency: must be a number \(got 'low'\)"
    ):
        Filter(method="iir", params={"min_frequency": "low", "max_frequency": 50.0})
    with pytest.raises(
        ValidationError, match=r"min_frequency: required\. max_frequency: required\."
    ):
        Filter(method="iir")
    with pytest.raises(
        ValidationError,
        match=r"nope: unknown parameter\. Allowed: min_frequency, max_frequency, order",
    ):
        Filter(method="iir", params={"min_frequency": 5.0, "max_frequency": 50.0, "nope": 1})
    with pytest.raises(ValidationError, match=r"unknown method 'fir' \(methods: none, iir\)"):
        Filter(method="fir")


def test_the_parameters_reach_the_method_as_given() -> None:
    # Checked, not converted: an int stays an int, or a file's numbers could change.
    assert (
        type(
            Filter(method="iir", params={"min_frequency": 5, "max_frequency": 50}).params[
                "min_frequency"
            ]
        )
        is int
    )


def test_none_passes_the_data_on() -> None:
    assert Filter(method="none").params == {}


def test_a_transformer_on_two_kinds_of_data_takes_the_method_of_either() -> None:
    assert (
        Stack(method="phase_weighted", params={"coherence_power": 2.0}).method == "phase_weighted"
    )  # streams
    assert (
        Stack(method="entropy", params={"weight_sharpness": 0.5}).method == "entropy"
    )  # images only
    with pytest.raises(ValidationError, match="coherence_power: unknown parameter"):
        Stack(method="root", params={"coherence_power": 2.0})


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
    with pytest.raises(ValidationError, match="file_paths"):
        Load(file_paths=[], data_type="stream")
    with pytest.raises(ValidationError, match="nope: unknown parameter"):
        Load(file_paths=[Path("a.hdf5")], data_type="stream", params={"nope": 1})


def test_a_drawing_takes_its_settings_and_the_drawing_s_keywords() -> None:
    plot = Plot(folder_path=Path("out"), params={"normalize": True})
    assert (plot.folder_path, plot.file_name, plot.params) == (Path("out"), "", {"normalize": True})
