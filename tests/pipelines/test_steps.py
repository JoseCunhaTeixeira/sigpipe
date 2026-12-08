"""The steps: a function's settings each, calling one its function; a value the data give left
to None, and computed when the step runs."""

import importlib
import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
from pydantic import ValidationError
from pydantic_core import PydanticUndefined

from sigpipe.algorithms import registries
from sigpipe.algorithms.processing.filtering import filter_iir
from sigpipe.algorithms.processing.muting import mute
from sigpipe.algorithms.processing.whitening.onebit_apodized import whiten_onebit_apodized
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.selection import Selection
from sigpipe.objects.stream import Stream
from sigpipe.pipelines.pipeline import AnyStep
from sigpipe.pipelines.steps.processing import (
    CorrelateActiveShot,
    FilterIIR,
    Mute,
    SelectionFK,
    Shift,
    WhitenOnebitApodized,
)

# The acronyms a step's name writes in capitals.
ACRONYMS = {"iir": "IIR", "fk": "FK", "stft": "STFT", "ftan": "FTAN", "mcmc": "MCMC"}
# What a step gives its function itself: an inversion, the curves' position.
GIVEN = {"position"}
# The fields a step leaves to None for the data to give, where its function has a default or none.
FROM_THE_DATA = {
    "FilterIIR": {"max_frequency"},
    "Mute": {"pulse_duration"},
    "WhitenOnebitApodized": {"max_frequency"},
    "Shift": {"trigger_time"},
}


# The registries' adapters, by the function each runs: the deferred imports, and the tracker's
# settings as keyword arguments.
ADAPTED = {
    "_beamform_cross": ("sigpipe.algorithms.imaging.beamforming", "beamform_cross"),
    "_inversion_silex": ("sigpipe.algorithms.inversion.petro.silex", "inversion_silex"),
    "pick_tracking": ("sigpipe.algorithms.picking.tracking.modes", "pick_modes"),
}


def _camel_case(name: str) -> str:
    return "".join(ACRONYMS.get(part, part.capitalize()) for part in name.split("_"))


def _steps() -> dict[str, type]:
    (union, _) = get_args(AnyStep)
    return {step.__name__: step for step in get_args(union)}


def _function(function: Callable[..., Any]) -> Callable[..., Any]:
    """The function a registry's method runs: its deferred imports' and the tracker's adapter's."""
    if function.__name__ not in ADAPTED:
        return function
    module, name = ADAPTED[function.__name__]
    return getattr(importlib.import_module(module), name)


def _same(one: Stream, other: Stream) -> None:
    np.testing.assert_array_equal(one.amplitudes, other.amplitudes)
    np.testing.assert_array_equal(one.times, other.times)
    assert one.sampling_frequency == other.sampling_frequency
    assert one.acquisition == other.acquisition


def test_every_registry_method_has_its_step() -> None:
    steps = _steps()
    functions = [
        _function(function)
        for name in dir(registries)
        if name.endswith("_METHODS")
        for function in getattr(registries, name).values()
    ]
    for function in functions:
        name = _camel_case(function.__name__)
        assert name in steps, f"{function.__name__} has no step {name}"
        parameters = list(inspect.signature(function).parameters.values())[1:]
        expected = {
            parameter.name: parameter.default
            for parameter in parameters
            if parameter.name not in GIVEN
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
        FilterIIR(min_frequency=5.0, max_frequency=40.0)(stream),
        filter_iir(stream, min_frequency=5.0, max_frequency=40.0),
    )


def test_a_value_left_to_none_is_computed_when_the_step_runs(stream: Stream) -> None:
    # The stream samples at 100 Hz: its Nyquist frequency 50 Hz, a sample 0.01 s.
    _same(
        FilterIIR(min_frequency=1.0)(stream),
        filter_iir(stream, min_frequency=1.0, max_frequency=0.95 * 50.0),
    )
    _same(
        Mute(min_velocity=100.0)(stream),
        mute(stream, min_velocity=100.0, pulse_duration=0.01),
    )
    _same(
        WhitenOnebitApodized(min_frequency=0.0, taper_bandwidth=5.0)(stream),
        whiten_onebit_apodized(stream, min_frequency=0.0, max_frequency=50.0, taper_bandwidth=5.0),
    )


def test_a_shift_left_to_the_records_own_trigger_needs_it(stream: Stream) -> None:
    with pytest.raises(ValueError, match="trigger_time"):
        Shift()(stream)


def test_a_band_upside_down_is_refused() -> None:
    with pytest.raises(
        ValidationError, match=r"max_frequency \(40\) must be greater than min_frequency \(50\)"
    ):
        FilterIIR(min_frequency=50.0, max_frequency=40.0)


def _shot(stream: Stream, source_x: float) -> Stream:
    source = Coordinate(x=source_x, y=0.0, z=0.0)
    acquisition = LinearAcquisition(source=source, receivers=stream.acquisition.receivers)
    return stream.replace(acquisition=acquisition)


@pytest.mark.parametrize(("source_x", "zero_lag_trace"), [(0.0, 0), (5.0, -1)])
def test_an_active_shot_is_seen_from_its_first_receiver(
    stream: Stream, source_x: float, zero_lag_trace: int
) -> None:
    (out,) = CorrelateActiveShot().run([_shot(stream, source_x)])
    assert out.acquisition.source == stream.acquisition.receivers[0]
    np.testing.assert_allclose(out.acquisition.offsets, [0.0, 1.0, 2.0, 3.0])
    # The virtual source's own trace, first: its autocorrelation at zero lag.
    energy = float(np.sum(stream.amplitudes[zero_lag_trace].astype(np.float64) ** 2))
    np.testing.assert_allclose(out.amplitudes[0, 0], energy, rtol=1e-4)


def test_a_shot_inside_the_line_gives_no_correlation(stream: Stream) -> None:
    assert CorrelateActiveShot().run([_shot(stream, 2.5)]) == []


def test_the_fk_selection_writes_its_scores_in_the_folder(stream: Stream, tmp_path: Path) -> None:
    kept = SelectionFK(threshold=0.0).run([stream, stream], tmp_path)
    selection = Selection.load(tmp_path / "Selection_0000.json")
    assert (selection.segment_count, selection.kept_count) == (2, len(kept))
    assert (tmp_path / "Selection_0000.png").exists()


def test_a_selection_keeping_nothing_says_to_lower_its_threshold(stream: Stream) -> None:
    with pytest.raises(ValueError, match=r"kept none of the 1 segments.*lower its threshold"):
        SelectionFK(threshold=1.0).run([stream])
