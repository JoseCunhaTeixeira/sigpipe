"""The spectral whitenings: each trace's spectrum over its smoothed magnitude, the floor under it
a fraction of the trace's largest, so the records' unit leaves them as they are."""

import numpy as np
import pytest

from sigpipe.algorithms.whitening.registry import WHITENING_METHODS
from sigpipe.objects.stream import Stream

SETTINGS: dict[str, dict[str, float]] = {
    "savgol": {},
    "stft_savgol": {"sfft_window_duration_sec": 0.2},
}


@pytest.mark.parametrize("method", list(SETTINGS))
@pytest.mark.parametrize("unit", [1e-10, 1e10])
def test_the_whitened_records_are_the_same_whatever_their_unit(
    stream: Stream, method: str, unit: float
) -> None:
    # A shot in metres per newton peaks near 1e-10; a dead trace stays dead.
    amplitudes = stream.amplitudes.copy()
    amplitudes[1] = 0.0
    whitened = [
        WHITENING_METHODS[method](
            Stream(
                amplitudes=one,
                times=stream.times,
                sampling_frequency=stream.sampling_frequency,
                acquisition=stream.acquisition,
            ),
            **SETTINGS[method],
        ).amplitudes
        for one in (amplitudes, amplitudes * unit)
    ]
    assert np.isfinite(whitened[1]).all() and not whitened[1][1].any()
    np.testing.assert_allclose(
        whitened[1], whitened[0], rtol=1e-4, atol=1e-5 * np.abs(whitened[0]).max()
    )
