"""A record flipped: in space, its traces reversed with their arrivals, its receivers with them
or left in place, as asked (no default); in time, each trace's samples reversed on it, its
arrivals' times and its trigger mirrored."""

import numpy as np
import pytest

from sigpipe.algorithms.records.processing.flipping import flip
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, known_acquisition
from sigpipe.objects.records.stream import Arrival, FlipAxis, Stream


def test_flip_space_reverses_receiver_order(stream: Stream) -> None:
    out = flip(stream, axis=FlipAxis.SPACE, flip_acquisition=False)
    np.testing.assert_array_equal(out.amplitudes, stream.amplitudes[::-1, :])


def test_flip_space_keeps_acquisition_when_asked(stream: Stream) -> None:
    out = flip(stream, axis=FlipAxis.SPACE, flip_acquisition=False)
    assert out.acquisition == stream.acquisition


def test_flip_space_reverses_acquisition_when_requested(stream: Stream) -> None:
    out = flip(stream, axis=FlipAxis.SPACE, flip_acquisition=True)
    assert known_acquisition(out.acquisition).receivers == tuple(
        reversed(known_acquisition(stream.acquisition).receivers)
    )
    assert known_acquisition(out.acquisition).source == known_acquisition(stream.acquisition).source


def test_whether_the_receivers_follow_their_traces_is_always_said(stream: Stream) -> None:
    with pytest.raises(TypeError, match="flip_acquisition"):
        flip(stream, axis=FlipAxis.SPACE)  # pyright: ignore[reportCallIssue]
    # In time no receiver moves: reversing them is refused.
    with pytest.raises(ValueError, match="flip_acquisition"):
        flip(stream, axis=FlipAxis.TIME, flip_acquisition=True)


def test_flip_time_reverses_samples_not_receivers(stream: Stream) -> None:
    out = flip(stream, axis=FlipAxis.TIME, flip_acquisition=False)
    np.testing.assert_array_equal(out.amplitudes, stream.amplitudes[:, ::-1])
    np.testing.assert_array_equal(out.times_s, stream.times_s)
    assert out.acquisition == stream.acquisition


def test_flip_accepts_string_axis(stream: Stream) -> None:
    out = flip(stream, axis="space", flip_acquisition=False)  # pyright: ignore[reportArgumentType]
    np.testing.assert_array_equal(out.amplitudes, stream.amplitudes[::-1, :])


def _picked(linear_acquisition: LinearAcquisition) -> Stream:
    """Ten samples at 1 Hz, trace i's arrival at i + 1 s, measured, its shot 2 s in."""
    receiver_count = len(linear_acquisition.receivers)
    arrivals = tuple(
        (Arrival(label="P", time_s=float(i + 1), amplitude=1.0, residual_phase_rad=0.5),)
        for i in range(receiver_count)
    )
    return Stream(
        amplitudes=np.arange(receiver_count * 10, dtype=float).reshape(receiver_count, 10),
        times_s=np.arange(10, dtype=float),
        sampling_frequency_hz=1.0,
        acquisition=linear_acquisition,
        arrivals=arrivals,
        trigger_time_s=2.0,
    )


def test_flip_space_reverses_arrivals_with_their_traces(
    linear_acquisition: LinearAcquisition,
) -> None:
    picked = _picked(linear_acquisition)
    out = flip(picked, axis=FlipAxis.SPACE, flip_acquisition=False)
    assert picked.arrivals is not None
    assert out.arrivals == tuple(reversed(picked.arrivals))
    assert out.trigger_time_s == picked.trigger_time_s  # the same shot


def test_flip_time_mirrors_the_arrivals_on_their_traces(
    linear_acquisition: LinearAcquisition,
) -> None:
    picked = _picked(linear_acquisition)

    out = flip(picked, axis=FlipAxis.TIME, flip_acquisition=False)

    # The records' 9 s: an arrival at t now at 9 - t, on its own trace, as its sample is.
    assert out.arrivals is not None
    times_s = [trace[0].time_s for trace in out.arrivals]
    np.testing.assert_allclose(times_s, [8.0, 7.0, 6.0, 5.0])
    for trace, (arrival,) in enumerate(out.arrivals):
        assert out.amplitudes[trace, round(arrival.time_s)] == trace * 10 + trace + 1
        # Its residual phase, measured on the record as it was, not known on its mirror.
        assert arrival.amplitude == 1.0 and arrival.residual_phase_rad is None
    assert out.trigger_time_s == pytest.approx(7.0)


def test_flip_preserves_none_arrivals(stream: Stream) -> None:
    assert stream.arrivals is None
    for axis in FlipAxis:
        out = flip(stream, axis=axis, flip_acquisition=False)
        assert out.arrivals is None and out.trigger_time_s is None
