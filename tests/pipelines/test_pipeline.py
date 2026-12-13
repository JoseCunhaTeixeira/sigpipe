"""A pipeline: its steps run in order, written and read as YAML through each step's name."""

import importlib
import pkgutil
from inspect import isabstract
from pathlib import Path
from typing import ClassVar, Literal, get_args, override

import numpy as np
import pytest
from matplotlib.figure import Figure

from sigpipe.algorithms.records.processing.detrending.linear import detrend_linear
from sigpipe.algorithms.records.processing.filtering import filter_iir
from sigpipe.objects.model import Float64Array, Model
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines import steps
from sigpipe.pipelines.pipeline import Pipeline, SigpipeStep
from sigpipe.pipelines.step import EachStep, Step
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.files import Plot, Save, figure
from sigpipe.pipelines.steps.records import DetrendLinear, FilterIIR, SelectionFK, StackLinear


def test_a_pipeline_runs_its_steps_in_order(stream: Stream) -> None:
    pipeline = Pipeline(
        steps=(DetrendLinear(), FilterIIR(min_frequency_hz=5.0, max_frequency_hz=40.0))
    )
    (out,) = pipeline.run([stream])
    expected = filter_iir(detrend_linear(stream), min_frequency_hz=5.0, max_frequency_hz=40.0)
    np.testing.assert_array_equal(out.amplitudes, expected.amplitudes)


def test_a_step_given_what_it_does_not_take_is_refused_naming_it(stream: Stream) -> None:
    # Said before the step runs, with where the object came from: not from inside its algorithm.
    imaging = DispersionPhaseShift(
        wave_type="rayleigh",
        min_frequency_hz=1.0,
        max_frequency_hz=40.0,
        min_velocity_m_per_s=50.0,
        max_velocity_m_per_s=600.0,
        velocity_count=100,
    )
    filtering = FilterIIR(min_frequency_hz=5.0, max_frequency_hz=40.0)
    with pytest.raises(
        ValueError,
        match=r"step 2, FilterIIR takes Stream, but got DispersionImage from step 1, "
        r"DispersionPhaseShift",
    ):
        Pipeline(steps=(imaging, filtering)).run([stream])
    with pytest.raises(
        ValueError, match=r"step 1, StackLinear takes Stream, but got DispersionImage given to it"
    ):
        Pipeline(steps=(StackLinear(),)).run([imaging(stream)])


def test_every_one_of_sigpipes_steps_says_what_it_takes() -> None:
    # What a pipeline checks each object reaching a step against: an object of sigpipe's, or a
    # union of them (Save and Plot write any).
    assert [step.__name__ for step in get_args(SigpipeStep) if step.TAKES is object] == []


def test_a_step_over_every_object_gives_one(stream: Stream) -> None:
    assert len(Pipeline(steps=(StackLinear(),)).run([stream, stream])) == 1


def test_a_pipeline_is_read_as_it_was_written(tmp_path: Path) -> None:
    pipeline = Pipeline(
        steps=(DetrendLinear(), FilterIIR(min_frequency_hz=5.0, max_frequency_hz=40.0))
    )
    pipeline.save(tmp_path / "pipeline.yaml")
    assert "step: FilterIIR" in (tmp_path / "pipeline.yaml").read_text(encoding="utf-8")
    assert Pipeline.load(tmp_path / "pipeline.yaml") == pipeline


def test_a_misspelled_step_is_refused_by_name(tmp_path: Path) -> None:
    (tmp_path / "pipeline.yaml").write_text("steps:\n- step: FilterIRR\n", encoding="utf-8")
    with pytest.raises(
        ValueError, match=r"steps\[0\]\.step: unknown step 'FilterIRR'.*Did you mean FilterIIR\?"
    ):
        Pipeline.load(tmp_path / "pipeline.yaml")


def test_a_misspelled_field_is_refused_with_its_step(tmp_path: Path) -> None:
    text = "steps:\n- step: FilterIIR\n  min_frequncy: 5.0\n"
    (tmp_path / "pipeline.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=r"steps\[0\]\.min_frequncy: unknown parameter.*Did you mean min_frequency_hz\?",
    ):
        Pipeline.load(tmp_path / "pipeline.yaml")


def test_a_misspelled_choice_is_refused_with_the_choices(tmp_path: Path) -> None:
    text = (
        "steps:\n- step: DispersionPhaseShift\n  wave_type: raleigh\n  min_frequency_hz: 5.0\n"
        "  max_frequency_hz: 50.0\n  min_velocity_m_per_s: 50.0\n  max_velocity_m_per_s: 900.0\n"
    )
    (tmp_path / "pipeline.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=r"steps\[0\]\.wave_type: must be one of rayleigh, love \(got 'raleigh'\)\. "
        r"Did you mean rayleigh\?",
    ):
        Pipeline.load(tmp_path / "pipeline.yaml")


def test_a_step_that_writes_needs_the_folder(stream: Stream) -> None:
    with pytest.raises(ValueError, match="Save"):
        Pipeline(steps=(Save(),)).run([stream])


def test_save_writes_each_object_as_its_kind(stream: Stream, tmp_path: Path) -> None:
    Pipeline(steps=(Save(),)).run([stream, stream], tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "Stream_0000.hdf5",
        "Stream_0001.hdf5",
    ]


def test_a_file_written_twice_in_one_run_is_refused_naming_its_first_writer(
    stream: Stream, tmp_path: Path
) -> None:
    # Refused before the second writer runs: the first's file stays as it wrote it.
    filtering = FilterIIR(min_frequency_hz=5.0, max_frequency_hz=40.0)
    with pytest.raises(
        ValueError,
        match=r"step 3, Save would write Stream_0000\.hdf5 again\. step 1, Save already wrote it\.",
    ):
        Pipeline(steps=(Save(), filtering, Save())).run([stream], tmp_path)
    saved = Stream.load(tmp_path / "Stream_0000.hdf5")
    np.testing.assert_array_equal(saved.amplitudes, stream.amplitudes)
    with pytest.raises(ValueError, match=r"step 2, SelectionFK would write Selection_0000\.json"):
        Pipeline(steps=(SelectionFK(threshold=0.0),) * 2).run([stream], tmp_path / "selected")
    # One writer's several objects keep their indexes; another kind's files are its own.
    Pipeline(steps=(Save(), Plot())).run([stream, stream], tmp_path / "both")
    assert sorted(path.name for path in (tmp_path / "both").iterdir()) == [
        "Stream_0000.hdf5",
        "Stream_0000.png",
        "Stream_0001.hdf5",
        "Stream_0001.png",
    ]


def test_a_step_without_its_name_is_refused_with_the_steps(tmp_path: Path) -> None:
    (tmp_path / "pipeline.yaml").write_text("steps:\n- min_frequency_hz: 5.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r'steps\[0\]: missing "step"\. Steps: ApodizeHanning'):
        Pipeline.load(tmp_path / "pipeline.yaml")


def test_a_file_that_is_not_yaml_is_refused(tmp_path: Path) -> None:
    (tmp_path / "pipeline.yaml").write_text("steps: [\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid pipeline"):
        Pipeline.load(tmp_path / "pipeline.yaml")


def test_plot_draws_each_object_into_the_folder(stream: Stream, tmp_path: Path) -> None:
    Pipeline(steps=(Plot(),)).run([stream], tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["Stream_0000.png"]


def test_every_pipeline_has_a_json_schema() -> None:
    # Every step's settings, as a form or an API describes them: each step's schema by its name.
    schema = Pipeline.model_json_schema()
    assert schema["properties"]["steps"]["type"] == "array"
    assert {"Mute", "ModeCurve", "PickLasso"} <= schema["$defs"].keys()


class Gain(EachStep[Stream, Stream]):
    """A program's own step: the amplitudes times `factor`."""

    step: Literal["Gain"] = "Gain"
    factor: float = 2.0

    @override
    def __call__(self, item: Stream) -> Stream:
        return item.replace(amplitudes=item.amplitudes * self.factor)


def test_a_programs_own_step_runs_in_its_pipelines_read_and_written(
    stream: Stream, tmp_path: Path
) -> None:
    pipeline = Pipeline[SigpipeStep | Gain](steps=(Gain(factor=3.0), DetrendLinear()))
    (out,) = pipeline.run([stream])
    tripled = stream.replace(amplitudes=stream.amplitudes * 3.0)
    np.testing.assert_array_equal(out.amplitudes, detrend_linear(tripled).amplitudes)
    pipeline.save(tmp_path / "pipeline.yaml")
    assert Pipeline[SigpipeStep | Gain].load(tmp_path / "pipeline.yaml") == pipeline
    with pytest.raises(ValueError, match="unknown step 'Gain'"):
        Pipeline.load(tmp_path / "pipeline.yaml")


class Spectrum(Model):
    """A program's own object of large arrays: written as HDF5."""

    HDF5: ClassVar[bool] = True

    frequencies_hz: Float64Array
    amplitudes: Float64Array


def _plot_spectrum(spectrum: Spectrum) -> Figure:
    drawn = Figure()
    drawn.add_subplot().plot(spectrum.frequencies_hz, spectrum.amplitudes)
    return drawn


def test_a_programs_own_object_is_saved_and_drawn_by_a_pipeline(tmp_path: Path) -> None:
    figure.register(Spectrum, _plot_spectrum)
    spectrum = Spectrum(frequencies_hz=np.arange(3.0), amplitudes=np.ones(3))

    Pipeline(steps=(Save(), Plot())).run([spectrum], tmp_path)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "Spectrum_0000.hdf5",
        "Spectrum_0000.png",
    ]
    assert Spectrum.load(tmp_path / "Spectrum_0000.hdf5") == spectrum


def test_a_pipeline_of_some_of_sigpipes_steps_is_one_of_sigpipes() -> None:
    # Its steps are covariant (a pipeline is frozen): the type checker accepts it where sigpipe's
    # pipelines are taken, as it refuses one of a program's own steps there.
    detrended = Pipeline(steps=(DetrendLinear(),))
    pipelines: tuple[Pipeline, ...] = (detrended,)
    assert pipelines[0].steps == (DetrendLinear(),)


def test_every_step_of_sigpipes_steps_is_in_its_union_by_its_class_name() -> None:
    # A step defined in pipelines/steps is one of SigpipeStep, its `step` its class's name: one
    # left out of the union would silently not be sigpipe's.
    defined: set[type[Step]] = set()
    for found in pkgutil.iter_modules(steps.__path__, f"{steps.__name__}."):
        module = importlib.import_module(found.name)
        defined |= {
            one
            for one in vars(module).values()
            if isinstance(one, type)
            and issubclass(one, Step)
            and one.__module__ == module.__name__
            and not isabstract(one)
            and "step" in one.model_fields
        }
    in_union = set(get_args(SigpipeStep))

    assert sorted(one.__name__ for one in defined - in_union) == []
    assert [
        one.__name__ for one in in_union if one.model_fields["step"].default != one.__name__
    ] == []
