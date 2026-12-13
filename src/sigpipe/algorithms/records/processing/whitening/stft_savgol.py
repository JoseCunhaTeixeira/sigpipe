"""Each trace's spectrum whitened: each short-time frame's bins over their smoothed magnitudes;
call whiten_stft_savgol."""

import numpy as np
from scipy.signal import istft, stft

from sigpipe.algorithms.records.processing.whitening.savgol import whitened_spectra
from sigpipe.objects.records.stream import Stream, whole_sample_count


def whiten_stft_savgol(
    stream: Stream,
    *,
    frame_duration_s: float,
    smoothing_bin_count: int = 11,
    smoothing_order: int = 1,
    water_level: float = 1e-10,
) -> Stream:
    """Short-time Fourier transform-based spectral whitening using Savitzky-Golay smoothing: each
    frame (`frame_duration_s` s) of each trace, its whole spectrum, whitened as `whitened_spectra`
    whitens one, over its magnitude smoothed over `smoothing_bin_count` bins by a polynomial of
    `smoothing_order`, `water_level` of its largest added under it (the records' unit leaves the
    whitened records as they are; a silent frame stays silent), the record's length kept."""
    if frame_duration_s <= 0:
        raise ValueError("frame_duration_s must be > 0")
    frame_sample_count = whole_sample_count(frame_duration_s * stream.sampling_frequency_hz)
    if frame_sample_count < 2:
        raise ValueError(
            "The FFT size is too small. Increase frame_duration_s or sampling_frequency_hz."
        )
    _, _, spectra = stft(stream.amplitudes, nperseg=frame_sample_count, return_onesided=False)
    whitened = np.empty_like(spectra)
    # A frame at a time: the smoothing's arrays as small as one frame's spectra.
    for frame in range(spectra.shape[2]):
        whitened[:, :, frame] = whitened_spectra(
            spectra[:, :, frame],
            smoothing_bin_count=smoothing_bin_count,
            smoothing_order=smoothing_order,
            water_level=water_level,
        )
    # The frames padded to fit the record: their inverse cut back to its samples.
    _, amplitudes = istft(whitened, nperseg=frame_sample_count, input_onesided=False)
    return stream.replace(
        amplitudes=np.array(amplitudes, dtype=np.complex64).real[:, : stream.sample_count]
    )
