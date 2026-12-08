"""Each trace's spectrum whitened: each short-time frame's bins to their phases; call
whiten_stft_onebit."""

import numpy as np
from scipy.signal import istft, stft

from sigpipe.objects.records.stream import Stream


def whiten_stft_onebit(
    stream: Stream,
    *,
    frame_duration_s: float,
) -> Stream:
    """Short-time Fourier transform-based one-bit spectral whitening, over frames of
    `frame_duration_s` seconds."""
    if frame_duration_s <= 0:
        raise ValueError("frame_duration_s must be > 0")
    frame_sample_count = int(frame_duration_s * stream.sampling_frequency_hz)
    if frame_sample_count < 2:
        raise ValueError(
            f"a frame's {frame_sample_count} samples are too few. Increase frame_duration_s or "
            "the sampling frequency"
        )
    if frame_sample_count > stream.sample_count:
        raise ValueError(
            f"a frame's {frame_sample_count} samples are more than the record's "
            f"{stream.sample_count}"
        )
    _, _, spectra = stft(stream.amplitudes, nperseg=frame_sample_count)
    if spectra.size == 0:
        raise ValueError("STFT returned empty result. Check input signal and parameters")
    _, amplitudes = istft(np.exp(1j * np.angle(spectra)), nperseg=frame_sample_count)
    amplitudes = np.array(amplitudes, dtype=np.complex64).real
    if amplitudes.size == 0:
        raise ValueError("ISTFT failed or returned empty output")
    return Stream(
        amplitudes=amplitudes,
        times_s=stream.times_s,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        acquisition=stream.acquisition,
    )
