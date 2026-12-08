import numpy as np

from sigpipe.algorithms.records.processing.detrending.constant import detrend_constant
from sigpipe.algorithms.records.processing.detrending.linear import detrend_linear
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.records.stream import Stream


def _stream_with_trend(acquisition: LinearAcquisition, offset_m: float, slope: float) -> Stream:
    nt = 50
    times_s = np.arange(nt, dtype=np.float32)
    trace = offset_m + slope * times_s
    xt = np.tile(trace, (len(acquisition.receivers), 1))
    return Stream(
        amplitudes=xt, times_s=times_s, sampling_frequency_hz=1.0, acquisition=acquisition
    )


def test_detrend_constant_removes_mean(linear_acquisition: LinearAcquisition) -> None:
    s = _stream_with_trend(linear_acquisition, offset_m=10.0, slope=0.0)
    out = detrend_constant(s)
    np.testing.assert_allclose(out.amplitudes.mean(axis=1), 0.0, atol=1e-4)


def test_detrend_constant_preserves_metadata(linear_acquisition: LinearAcquisition) -> None:
    s = _stream_with_trend(linear_acquisition, offset_m=10.0, slope=0.0)
    out = detrend_constant(s)
    np.testing.assert_array_equal(out.times_s, s.times_s)
    assert out.sampling_frequency_hz == s.sampling_frequency_hz
    assert out.acquisition == s.acquisition


def test_detrend_linear_removes_linear_trend(linear_acquisition: LinearAcquisition) -> None:
    s = _stream_with_trend(linear_acquisition, offset_m=5.0, slope=0.3)
    out = detrend_linear(s)
    # A pure linear trend is fully removed, leaving ~0 everywhere.
    np.testing.assert_allclose(out.amplitudes, 0.0, atol=1e-3)
