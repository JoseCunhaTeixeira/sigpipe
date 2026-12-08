"""The cross-correlation: every trace against the virtual source's, as scipy's correlate gives
them, at the causal and the acausal lags."""

import numpy as np
import pytest
from scipy.signal import correlate

from sigpipe.algorithms.records.processing.correlation import correlate_cross
from sigpipe.objects.records.stream import Stream


@pytest.mark.parametrize("virtual_source_index", [0, 2, -1])
def test_each_trace_against_the_source_as_scipy_correlates_them(
    stream: Stream, virtual_source_index: int
) -> None:
    made = correlate_cross(stream, virtual_source_index, part="both")
    assert len(made) == 2
    causal, acausal = made[0], made[-1]

    source = stream.amplitudes[virtual_source_index]
    for i, trace in enumerate(stream.amplitudes):
        full = correlate(trace.astype(np.float64), source.astype(np.float64), mode="full")
        mid = full.size // 2
        np.testing.assert_allclose(causal.amplitudes[i], full[mid:], rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(
            acausal.amplitudes[i], full[: mid + 1][::-1], rtol=1e-5, atol=1e-4
        )
    assert causal.amplitudes.shape == acausal.amplitudes.shape == stream.amplitudes.shape
    np.testing.assert_allclose(
        causal.times_s, np.arange(stream.sample_count) / stream.sampling_frequency_hz
    )
