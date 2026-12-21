"""The steps: a function's settings each, calling one its function; a value the data give left
to None, and computed when the step runs; a step that keeps each trace on its times keeps its
arrivals and its record's trigger."""

import importlib
import inspect
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
from pydantic import ValidationError
from pydantic_core import PydanticUndefined

from sigpipe.algorithms.records.processing.filtering import filter_iir
from sigpipe.algorithms.records.processing.muting import mute
from sigpipe.algorithms.records.processing.selection import selection_fk
from sigpipe.algorithms.records.processing.shifting import shift
from sigpipe.algorithms.records.processing.stacking.linear import stack_linear
from sigpipe.algorithms.records.processing.whitening.onebit_apodized import whiten_onebit_apodized
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, known_acquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.selection import Selection
from sigpipe.objects.records.stream import Arrival, Stream
from sigpipe.pipelines.pipeline import Pipeline, SigpipeStep
from sigpipe.pipelines.step import EachStep, Step
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.records import (
    ApodizeHanning,
    CorrelateActiveShot,
    DetrendConstant,
    DetrendLinear,
    FilterIIR,
    Mute,
    NormalizeOnebit,
    NoSegmentSelected,
    Pad,
    PickArrivals,
    SelectionFK,
    Shift,
    StackLinear,
    StackPhaseWeighted,
    StackRoot,
    WhitenOnebit,
    WhitenOnebitApodized,
    WhitenSavgol,
    WhitenSTFTOnebit,
    WhitenSTFTSavgol,
)

# The acronyms a step's name writes in capitals.
ACRONYMS = {"iir": "IIR", "fk": "FK", "stft": "STFT", "ftan": "FTAN", "mcmc": "MCMC"}
# What a step gives its function itself: an inversion, the curves' position; a step that runs
# long, the workers, progress and stop its caller set (sigpipe.running.tasks.running).
GIVEN = {"position", "workers", "on_progress", "stop"}
# What a function hands over beside what it returns, which a step, returning its items alone,
# never asks: a full-wave profile's waves (their frame count, and where they go).
HANDED = {"frame_count", "on_waves"}
# The fields a step leaves to None for the data to give, where its function has a default or none.
FROM_THE_DATA = {
    "FilterIIR": {"max_frequency_hz"},
    "Mute": {"pulse_duration_s"},
    "WhitenOnebitApodized": {"max_frequency_hz"},
    "Shift": {"trigger_time_s"},
}


# The steps that are no one function's settings: the files'.
NOT_A_FUNCTION = {"Save", "Plot"}
# The functions a step imports as it runs, from an optional dependency's module.
DEFERRED = {
    "BeamformCross": ("sigpipe.algorithms.beams.beamforming", "beamform_cross"),
    "InversionSilex": ("sigpipe.algorithms.inversion.dispersion.petro.silex", "inversion_silex"),
}


def _camel_case(name: str) -> str:
    return "".join(ACRONYMS.get(part, part.capitalize()) for part in name.split("_"))


def _steps() -> dict[str, type]:
    return {step.__name__: step for step in get_args(SigpipeStep)}


def _function(step: type) -> Callable[..., Any]:
    """The function `step` holds the settings of: its name in snake case, which its module
    imports (or, deferred, its optional dependency's)."""
    if step.__name__ in DEFERRED:
        module, name = DEFERRED[step.__name__]
        return getattr(importlib.import_module(module), name)
    functions = {
        _camel_case(name): value
        for name, value in vars(sys.modules[step.__module__]).items()
        if inspect.isfunction(value)
    }
    assert step.__name__ in functions, f"{step.__name__} has no function of its name"
    return functions[step.__name__]


def _same(one: Stream, other: Stream) -> None:
    np.testing.assert_array_equal(one.amplitudes, other.amplitudes)
    np.testing.assert_array_equal(one.times_s, other.times_s)
    assert one.sampling_frequency_hz == other.sampling_frequency_hz
    assert one.acquisition == other.acquisition


def test_every_step_holds_its_functions_settings() -> None:
    steps = _steps()
    for name in steps.keys() - NOT_A_FUNCTION:
        function = _function(steps[name])
        parameters = list(inspect.signature(function).parameters.values())[1:]
        expected = {
            parameter.name: parameter.default
            for parameter in parameters
            if parameter.name not in GIVEN | HANDED
        }
        fields = {
            field: info.get_default(call_default_factory=True)
            for field, info in steps[name].model_fields.items()
            if field != "step"
        }
        assert fields.keys() == expected.keys(), name
        for field in fields.keys() - FROM_THE_DATA.get(name, set()):
            # A parameter without a default is a field without one.
            wanted = expected[field]
            wanted = PydanticUndefined if wanted is inspect.Parameter.empty else wanted
            assert fields[field] == wanted, f"{name}.{field}: {fields[field]!r}, not {wanted!r}"
        for field in FROM_THE_DATA.get(name, set()):
            assert fields[field] is None, f"{name}.{field} is left to the data"


def test_a_step_applies_its_function(stream: Stream) -> None:
    _same(
        FilterIIR(min_frequency_hz=5.0, max_frequency_hz=40.0)(stream),
        filter_iir(stream, min_frequency_hz=5.0, max_frequency_hz=40.0),
    )


def test_a_value_left_to_none_is_computed_when_the_step_runs(stream: Stream) -> None:
    # The stream samples at 100 Hz: its Nyquist frequency 50 Hz, a sample 0.01 s.
    _same(
        FilterIIR(min_frequency_hz=1.0)(stream),
        filter_iir(stream, min_frequency_hz=1.0, max_frequency_hz=0.95 * 50.0),
    )
    _same(
        Mute(min_velocity_m_per_s=100.0)(stream),
        mute(stream, min_velocity_m_per_s=100.0, pulse_duration_s=0.01),
    )
    _same(
        WhitenOnebitApodized(min_frequency_hz=0.0, taper_bandwidth_hz=5.0)(stream),
        whiten_onebit_apodized(
            stream, min_frequency_hz=0.0, max_frequency_hz=50.0, taper_bandwidth_hz=5.0
        ),
    )


def test_a_shift_left_to_none_takes_the_streams_own_trigger(stream: Stream) -> None:
    # The stream samples at 100 Hz: its shot 2 samples after its first.
    triggered = stream.replace(trigger_time_s=0.02)
    _same(Shift()(triggered), shift(triggered, trigger_time_s=0.02))
    # A trigger time given wins; a stream whose trigger is not known is left as recorded.
    _same(Shift(trigger_time_s=0.03)(triggered), shift(triggered, trigger_time_s=0.03))
    assert Shift()(stream) is stream


# The steps that keep each trace on its times, whatever they do to its samples.
ON_THEIR_TIMES: list[EachStep[Stream, Stream]] = [
    ApodizeHanning(),
    DetrendConstant(),
    DetrendLinear(),
    FilterIIR(min_frequency_hz=5.0, max_frequency_hz=40.0),
    Mute(min_velocity_m_per_s=100.0),
    NormalizeOnebit(),
    Pad(sample_count=10),
    WhitenOnebit(),
    WhitenOnebitApodized(max_frequency_hz=40.0),
    WhitenSavgol(),
    WhitenSTFTOnebit(frame_duration_s=0.2),
    WhitenSTFTSavgol(frame_duration_s=0.2),
]


@pytest.mark.parametrize("step", ON_THEIR_TIMES, ids=lambda step: step.step)
def test_a_step_that_keeps_the_traces_on_their_times_keeps_their_arrivals(
    stream: Stream, step: EachStep[Stream, Stream]
) -> None:
    arrivals = tuple(
        (Arrival(label="P", time_s=0.1 + 0.01 * trace, amplitude=1.0, residual_phase_rad=0.5),)
        for trace in range(stream.trace_count)
    )
    picked = stream.replace(arrivals=arrivals, trigger_time_s=0.02)

    out = step(picked)

    assert out.arrivals == arrivals and out.trigger_time_s == 0.02
    np.testing.assert_array_equal(out.times_s[: stream.sample_count], stream.times_s)


def test_picking_adds_an_arrival_to_those_a_trace_has(stream: Stream) -> None:
    first = Arrival(label="P", time_s=0.1, amplitude=1.0)
    picked = stream.replace(arrivals=((first,),) * stream.trace_count, trigger_time_s=0.02)

    out = PickArrivals(label="S")(picked)

    assert out.arrivals is not None and out.trigger_time_s == 0.02
    for trace, (kept, new) in enumerate(out.arrivals):
        assert kept == first and new.label == "S"
        assert new.time_s == stream.times_s[np.argmax(stream.envelopes[trace])]


RAYLEIGH = {"wave_type": "rayleigh", "min_velocity_m_per_s": 50.0, "max_velocity_m_per_s": 600.0}


@pytest.mark.parametrize(
    ("step", "settings", "said"),
    [
        (
            FilterIIR,
            {"min_frequency_hz": 50.0, "max_frequency_hz": 40.0},
            r"max_frequency_hz \(40\) .* \(50\)",
        ),
        (Mute, {"min_time_s": 0.5, "max_time_s": 0.1}, r"max_time_s \(0.1\) .* min_time_s \(0.5\)"),
        (
            Mute,
            {"min_velocity_m_per_s": 800.0, "max_velocity_m_per_s": 100.0},
            r"max_velocity_m_per_s \(100\) .* \(800\)",
        ),
        (
            DispersionPhaseShift,
            {**RAYLEIGH, "min_frequency_hz": 60.0, "max_frequency_hz": 5.0},
            r"max_frequency_hz \(5\) must be greater than min_frequency_hz \(60\)",
        ),
        (
            SelectionFK,
            {"threshold": 0.2, "min_velocity_m_per_s": 900.0, "max_velocity_m_per_s": 50.0},
            r"max_velocity_m_per_s \(50\) must be greater than min_velocity_m_per_s \(900\)",
        ),
        (
            WhitenOnebitApodized,
            {"min_frequency_hz": 30.0, "max_frequency_hz": 10.0},
            r"max_frequency_hz \(10\) must be greater than min_frequency_hz \(30\)",
        ),
        (Shift, {"trigger_time_s": -0.1}, "greater than or equal to 0"),
        (Mute, {"max_velocity_m_per_s": 0.0}, "greater than 0"),
        (SelectionFK, {"threshold": 1.5}, "less than or equal to 1"),
    ],
    ids=[
        "a filter's band upside down",
        "a mute's times upside down",
        "a mute's velocities upside down",
        "an image's band upside down",
        "a selection's velocities upside down",
        "a whitening's band upside down",
        "a trigger before the record",
        "a mute up to no velocity",
        "a selection's threshold above 1",
    ],
)
def test_a_step_refuses_settings_upside_down_or_out_of_bounds(
    step: type[Step], settings: dict[str, Any], said: str
) -> None:
    with pytest.raises(ValidationError, match=said):
        step(**settings)


def _shot(stream: Stream, source_x: float) -> Stream:
    source = Coordinate(x_m=source_x, y_m=0.0, z_m=0.0)
    acquisition = LinearAcquisition(
        source=source, receivers=known_acquisition(stream.acquisition).receivers
    )
    return stream.replace(acquisition=acquisition)


@pytest.mark.parametrize(("source_x", "virtual_source"), [(0.0, 0), (5.0, -1)])
def test_an_active_shot_is_correlated_on_the_receiver_nearest_it(
    stream: Stream, source_x: float, virtual_source: int
) -> None:
    (out,) = CorrelateActiveShot().run([_shot(stream, source_x)])
    receivers = known_acquisition(stream.acquisition).receivers
    assert known_acquisition(out.acquisition).source == receivers[virtual_source]
    assert known_acquisition(out.acquisition).receivers == (
        receivers if virtual_source == 0 else receivers[::-1]
    )
    np.testing.assert_allclose(known_acquisition(out.acquisition).offsets_m, [0.0, 1.0, 2.0, 3.0])
    # The virtual source's own trace, first: its autocorrelation at zero lag.
    energy = float(np.sum(stream.amplitudes[virtual_source].astype(np.float64) ** 2))
    np.testing.assert_allclose(out.amplitudes[0, 0], energy, rtol=1e-4)


def test_a_shot_past_the_far_end_of_even_receivers_is_imaged_as_from_the_first(
    stream: Stream,
) -> None:
    # Receivers 1 m apart: its traces' distances from the last receiver those from the first, so
    # its image is the one of its correlation flipped and seen from the first receiver.
    (out,) = CorrelateActiveShot().run([_shot(stream, 5.0)])
    receivers = known_acquisition(stream.acquisition).receivers
    from_first = out.replace(
        acquisition=LinearAcquisition(source=receivers[0], receivers=receivers)
    )
    imaging = DispersionPhaseShift(
        wave_type="rayleigh",
        min_frequency_hz=1.0,
        max_frequency_hz=40.0,
        min_velocity_m_per_s=50.0,
        max_velocity_m_per_s=600.0,
        velocity_count=100,
    )

    np.testing.assert_array_equal(imaging(out).energies, imaging(from_first).energies)


# The steps stacking records, each a geometry at a time.
RECORD_STACKINGS = [StackLinear(), StackRoot(), StackPhaseWeighted()]


@pytest.mark.parametrize("stacking", RECORD_STACKINGS, ids=lambda step: step.step)
def test_a_window_of_even_receivers_is_one_stack_imaged_as_from_its_first_receiver(
    stream: Stream, stacking: Step
) -> None:
    # Receivers 1 m apart: the far shots' traces as far from the last receiver as the near
    # ones' from the first, so one stack, imaged as their correlations all seen from the first.
    shots = [_shot(stream, 0.0), _shot(stream, 5.0), _shot(stream, -1.0), _shot(stream, 6.0)]
    imaging = DispersionPhaseShift(
        wave_type="rayleigh",
        min_frequency_hz=1.0,
        max_frequency_hz=40.0,
        min_velocity_m_per_s=50.0,
        max_velocity_m_per_s=600.0,
        velocity_count=100,
    )
    receivers = known_acquisition(stream.acquisition).receivers
    from_first = LinearAcquisition(source=receivers[0], receivers=receivers)
    correlations = CorrelateActiveShot().run(shots)

    (image,) = Pipeline(steps=(CorrelateActiveShot(), stacking, imaging)).run(shots)

    (seen_from_first,) = stacking.run([one.replace(acquisition=from_first) for one in correlations])
    np.testing.assert_array_equal(image.energies, imaging(seen_from_first).energies)


@pytest.mark.parametrize("stacking", RECORD_STACKINGS, ids=lambda step: step.step)
def test_a_window_of_uneven_receivers_is_stacked_a_geometry_at_a_time(
    stream: Stream, stacking: Step
) -> None:
    # Receivers at 1, 2, 3 and 5 m: the far shots' traces 0, 2, 3 and 4 m from the last, the
    # near ones' 0, 1, 2 and 4 m from the first.
    *receivers, last = known_acquisition(stream.acquisition).receivers
    uneven = stream.replace(
        acquisition=known_acquisition(stream.acquisition).replace(
            receivers=(*receivers, last.replace(x_m=5.0))
        )
    )
    shots = [_shot(uneven, 0.0), _shot(uneven, 6.0), _shot(uneven, -1.0), _shot(uneven, 7.0)]
    near_0, far_0, near_1, far_1 = CorrelateActiveShot().run(shots)

    near, far = stacking.run([near_0, far_0, near_1, far_1])

    # A stack a geometry, in the order they first appear; together they are refused.
    assert near == stacking.run([near_0, near_1])[0] and far == stacking.run([far_0, far_1])[0]
    assert (near.acquisition.source.x_m, far.acquisition.source.x_m) == (1.0, 5.0)
    with pytest.raises(
        ValueError,
        match=r"streams\[1\]'s offsets, from its source at x = 5 m, are up to 1 m off "
        r"streams\[0\]'s, from its source at x = 1 m",
    ):
        stack_linear([near_0, far_0])


def test_a_shot_inside_the_profile_gives_no_correlation(stream: Stream) -> None:
    assert CorrelateActiveShot().run([_shot(stream, 2.5)]) == []


def test_the_fk_selection_gives_and_saves_what_its_function_makes_of_every_segment(
    stream: Stream, tmp_path: Path
) -> None:
    kept, selection = selection_fk([stream, stream], threshold=0.0)
    assert SelectionFK(threshold=0.0).run([stream, stream], tmp_path) == kept
    assert Selection.load(tmp_path / "Selection_0000.json") == selection


def test_the_fk_selection_writes_its_scores_in_the_folder(stream: Stream, tmp_path: Path) -> None:
    kept = SelectionFK(threshold=0.0).run([stream, stream], tmp_path)
    selection = Selection.load(tmp_path / "Selection_0000.json")
    assert (selection.segment_count, selection.kept_count) == (2, len(kept))
    assert (tmp_path / "Selection_0000.png").exists()


def test_a_selection_derives_its_counts_from_its_segments() -> None:
    # Each segment's ratio and whether it was kept: its counts and fraction derive, never held
    # beside them (a count of 99 over three segments is refused).
    selection = Selection(
        threshold=0.2, flip_negatives=True, ratios=(-0.6, 0.1, 0.5), kept=(True, False, True)
    )

    assert (selection.segment_count, selection.kept_count, selection.flipped_count) == (3, 2, 1)
    assert selection.kept_fraction == pytest.approx(2 / 3)
    with pytest.raises(ValidationError, match="kept_count"):
        Selection.model_validate(selection.model_dump() | {"kept_count": 99})
    with pytest.raises(ValidationError, match="one value a segment"):
        selection.replace(kept=(True,))


def test_the_fk_selection_keeping_no_segment_raises_no_segment_selected(stream: Stream) -> None:
    # Its own type, which a caller tells from the other failures, and a ValueError still.
    assert issubclass(NoSegmentSelected, ValueError)
    with pytest.raises(
        NoSegmentSelected, match=r"kept none of the 1 segments.*Lower its threshold"
    ):
        SelectionFK(threshold=1.0).run([stream])
