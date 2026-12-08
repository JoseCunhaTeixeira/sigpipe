import numpy as np

from sigpipe.algorithms.records.processing.normalization import normalize_onebit
from sigpipe.objects.records.stream import Stream


def test_onebit_produces_only_sign_values(stream: Stream) -> None:
    out = normalize_onebit(stream)
    assert set(np.unique(out.amplitudes)).issubset({-1.0, 0.0, 1.0})


def test_onebit_preserves_sign(stream: Stream) -> None:
    out = normalize_onebit(stream)
    np.testing.assert_array_equal(np.sign(stream.amplitudes), out.amplitudes)


def test_onebit_preserves_metadata(stream: Stream) -> None:
    out = normalize_onebit(stream)
    np.testing.assert_array_equal(out.times_s, stream.times_s)
    assert out.acquisition == stream.acquisition
    assert out.sampling_frequency_hz == stream.sampling_frequency_hz
