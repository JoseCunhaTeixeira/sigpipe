import numpy as np
import pytest

from sigpipe.algorithms.records.processing.shifting import shift
from sigpipe.objects.records.stream import Arrival, Stream


def test_a_late_trigger_drops_the_first_samples(stream: Stream) -> None:
    out = shift(stream, trigger_time_s=0.03)  # 3 samples at 100 Hz
    np.testing.assert_array_equal(out.amplitudes[:, :-3], stream.amplitudes[:, 3:])
    np.testing.assert_array_equal(out.amplitudes[:, -3:], 0.0)
    np.testing.assert_array_equal(out.times_s, stream.times_s)


def test_an_early_trigger_pads_the_start(stream: Stream) -> None:
    out = shift(stream, trigger_time_s=-0.02)
    np.testing.assert_array_equal(out.amplitudes[:, :2], 0.0)
    np.testing.assert_array_equal(out.amplitudes[:, 2:], stream.amplitudes[:, :-2])


def test_arrival_times_follow_the_origin(stream: Stream) -> None:
    arrivals = tuple(
        (Arrival(label="P", time_s=0.1 * (i + 1), amplitude=1.0),)
        for i in range(stream.trace_count)
    )
    picked = Stream(
        amplitudes=stream.amplitudes,
        times_s=stream.times_s,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        acquisition=stream.acquisition,
        arrivals=arrivals,
    )
    out = shift(picked, trigger_time_s=0.05)
    assert out.arrivals is not None
    times_s = [trace[0].time_s for trace in out.arrivals]
    np.testing.assert_allclose(times_s, [0.05, 0.15, 0.25, 0.35])


def test_the_trigger_follows_the_origin(stream: Stream) -> None:
    triggered = stream.replace(trigger_time_s=0.05)
    # Shifted by its own trigger, its shot at its first sample; by another, where it falls.
    assert shift(triggered, trigger_time_s=0.05).trigger_time_s == pytest.approx(0.0)
    assert shift(triggered, trigger_time_s=0.03).trigger_time_s == pytest.approx(0.02)
    assert shift(stream, trigger_time_s=0.03).trigger_time_s is None  # not known: not made up


def test_a_shift_as_long_as_the_record_raises(stream: Stream) -> None:
    with pytest.raises(ValueError, match="shorter than the record"):
        shift(stream, trigger_time_s=0.5)


def test_no_shift_passes_through(stream: Stream) -> None:
    assert shift(stream, trigger_time_s=0.0) is stream
