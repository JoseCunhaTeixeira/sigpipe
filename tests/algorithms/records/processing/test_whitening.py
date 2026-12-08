"""The spectral whitenings: each trace's spectrum over its smoothed magnitude, the floor under it
a fraction of the trace's largest, so the records' unit leaves them as they are."""

from collections.abc import Callable

import numpy as np
import pytest

from sigpipe.algorithms.records.processing.whitening.savgol import whiten_savgol
from sigpipe.algorithms.records.processing.whitening.stft_savgol import whiten_stft_savgol
from sigpipe.objects.records.stream import Stream

WHITENINGS: dict[str, Callable[..., Stream]] = {
    "savgol": whiten_savgol,
    "stft_savgol": whiten_stft_savgol,
}
SETTINGS: dict[str, dict[str, float]] = {
    "savgol": {},
    "stft_savgol": {"frame_duration_s": 0.2},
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
        WHITENINGS[method](
            Stream(
                amplitudes=one,
                times_s=stream.times_s,
                sampling_frequency_hz=stream.sampling_frequency_hz,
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
