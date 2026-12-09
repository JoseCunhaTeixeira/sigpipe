import numpy as np
import pytest

from sigpipe.algorithms.records.processing.padding import pad
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.records.stream import Stream


def test_pad_appends_zeros(stream: Stream) -> None:
    out = pad(stream, sample_count=10)
    assert out.sample_count == stream.sample_count + 10
    np.testing.assert_array_equal(out.amplitudes[:, : stream.sample_count], stream.amplitudes)
    np.testing.assert_allclose(out.amplitudes[:, stream.sample_count :], 0.0)


def test_pad_extends_ts_at_same_sampling_rate(stream: Stream) -> None:
    out = pad(stream, sample_count=10)
    time_step_s = 1.0 / stream.sampling_frequency_hz
    np.testing.assert_allclose(np.diff(out.times_s), time_step_s, atol=1e-5)
    assert out.times_s[0] == stream.times_s[0]


def test_pad_zero_n_is_a_noop_on_length(stream: Stream) -> None:
    out = pad(stream, sample_count=0)
    assert out.sample_count == stream.sample_count
    np.testing.assert_array_equal(out.amplitudes, stream.amplitudes)


def test_pad_negative_n_raises(stream: Stream) -> None:
    with pytest.raises(ValueError, match="must be non-negative"):
        pad(stream, sample_count=-1)


def test_pad_taper_exceeding_nt_raises(stream: Stream) -> None:
    with pytest.raises(ValueError, match="cannot exceed the record"):
        pad(stream, sample_count=5, taper_sample_count=stream.sample_count + 1)


def test_pad_taper_tapers_trailing_samples(linear_acquisition: LinearAcquisition) -> None:
    nt = 20
    xt = np.ones((len(linear_acquisition.receivers), nt))
    times_s = np.arange(nt, dtype=np.float32)
    s = Stream(
        amplitudes=xt, times_s=times_s, sampling_frequency_hz=1.0, acquisition=linear_acquisition
    )

    out = pad(s, sample_count=0, taper_sample_count=10)

    # First sample of the taper window is ~unattenuated, last is ~fully attenuated.
    assert out.amplitudes[0, -10] == pytest.approx(1.0, abs=1e-3)
    assert out.amplitudes[0, -1] == pytest.approx(0.0, abs=1e-3)


def test_pad_keeps_its_times_exact_an_hour_in(stream: Stream) -> None:
    # Times an hour in at 100 Hz: in float32 their steps would be 9.8 or 10 ms, not 10.
    late = stream.replace(times_s=stream.times_s + 3_600.0)

    out = pad(late, sample_count=10)

    assert out.times_s.dtype == np.float64
    np.testing.assert_allclose(np.diff(out.times_s), 0.01, rtol=1e-9)
    np.testing.assert_array_equal(out.times_s[: stream.sample_count], late.times_s)
