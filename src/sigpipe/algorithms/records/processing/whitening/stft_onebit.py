"""Each trace's spectrum whitened: each short-time frame's bins to their phases; call
whiten_stft_onebit."""

import numpy as np
from scipy.signal import istft, stft

from sigpipe.algorithms.records.processing.whitening.onebit import onebit_bins
from sigpipe.objects.records.stream import Stream, whole_sample_count


def whiten_stft_onebit(
    stream: Stream,
    *,
    frame_duration_s: float,
) -> Stream:
    """Short-time Fourier transform-based one-bit spectral whitening, over frames of
    `frame_duration_s` seconds: each frame's bins to their phases (onebit_bins), the record's
    length kept."""
    if frame_duration_s <= 0:
        raise ValueError("frame_duration_s must be > 0")
    frame_sample_count = whole_sample_count(frame_duration_s * stream.sampling_frequency_hz)
    if frame_sample_count < 2:
        raise ValueError(
            f"A frame has too few samples ({frame_sample_count}). Increase frame_duration_s or the "
            "sampling frequency."
        )
    if frame_sample_count > stream.sample_count:
        raise ValueError(
            f"A frame has more samples ({frame_sample_count}) than the record "
            f"({stream.sample_count}). Reduce frame_duration_s."
        )
    _, _, spectra = stft(stream.amplitudes, nperseg=frame_sample_count)
    if spectra.size == 0:
        raise ValueError("STFT returned empty result. Check input signal and parameters")
    # The frames padded to fit the record: their inverse cut back to its samples.
    _, amplitudes = istft(onebit_bins(spectra), nperseg=frame_sample_count)
    amplitudes = np.array(amplitudes, dtype=np.complex64).real[:, : stream.sample_count]
    if amplitudes.size == 0:
        raise ValueError("ISTFT failed or returned empty output")
    return stream.replace(amplitudes=amplitudes)
