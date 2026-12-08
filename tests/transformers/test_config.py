"""A pipeline is a model, and a config file is a pipeline: YAML, its transformers by name, its
mistakes said one per line."""

import pickle
from pathlib import Path

import pytest

from sigpipe.base.transformer import Pipeline
from sigpipe.transformers import Detrend, Filter, GetArrivals, Plot, Stack, config
from sigpipe.transformers.config import ConfigError, read_config, write_config

PIPELINE = (
    Detrend(method="linear")
    >> Filter(method="iir", params={"min_frequency": 5.0, "max_frequency": 50.0})
    >> Stack(method="linear")
    >> Plot(folder_path=Path("figures"), params={"normalize": True})
    >> GetArrivals()
)


def test_a_pipeline_is_composed_and_compared_as_a_model() -> None:
    assert Pipeline(steps=list(PIPELINE.steps)) == PIPELINE
    assert Pipeline(steps=PIPELINE.steps[:-1]) != PIPELINE
    assert pickle.loads(pickle.dumps(PIPELINE)) == PIPELINE
    assert repr(PIPELINE) == "Detrend >> Filter >> Stack >> Plot >> GetArrivals"


def test_a_pipeline_written_and_read_back_is_the_same(tmp_path: Path) -> None:
    path = tmp_path / "pipeline.yaml"
    write_config(PIPELINE, path)
    assert read_config(path) == PIPELINE
    assert path.read_text(encoding="utf-8").splitlines()[:5] == [
        "- Detrend:",
        "    method: linear",
        "    params: {}",
        "- Filter:",
        "    method: iir",
    ]


def test_the_modules_example_is_read_as_it_is_written(tmp_path: Path) -> None:
    # The steps the module's docstring shows, copied into a file as a person would.
    steps = [
        line.strip()
        for line in (config.__doc__ or "").splitlines()
        if line.strip().startswith("- ")
    ]
    path = tmp_path / "pipeline.yaml"
    path.write_text("\n".join(steps) + "\n", encoding="utf-8")
    assert repr(read_config(path)) == "Filter >> Plot"


def test_a_config_s_mistakes_are_said_one_per_line(tmp_path: Path) -> None:
    path = tmp_path / "pipeline.yaml"
    path.write_text(
        "- Filtr: {method: iir}\n"
        "- Filter: {method: iir, params: {min_frequency: low, max_frequency: 50.0}}\n"
        "- Plot: {folder: figures}\n"
        "- Stack: {method: lin}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as error:
        read_config(path)
    assert str(error.value).splitlines()[1:] == [
        "- steps[0]: unknown transformer 'Filtr'. Did you mean Filter?",
        "- steps[1].Filter.params: min_frequency: must be a number (got 'low').",
        "- steps[2].Plot.folder_path: required.",
        "- steps[2].Plot.folder: unknown parameter. Allowed: folder_path, file_name, params. "
        "Did you mean folder_path?",
        "- steps[3].Stack.method: unknown method 'lin' (methods: none, entropy, linear, "
        "phase_weighted, root).",
    ]


def test_a_file_that_is_no_list_of_steps_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "pipeline.yaml"
    path.write_text("Filter: {method: iir}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="a list of steps"):
        read_config(path)
