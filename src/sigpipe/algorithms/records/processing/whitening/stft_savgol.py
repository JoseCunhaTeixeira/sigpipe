"""Each trace's spectrum whitened: each short-time frame's bins over their smoothed magnitudes;
call whiten_stft_savgol."""

import numpy as np
from scipy.signal import istft, savgol_filter, stft

from sigpipe.objects.records.stream import Stream


def whiten_stft_savgol(
    stream: Stream,
    *,
    frame_duration: float,
    smoothing_bin_count: int = 11,
    smoothing_order: int = 1,
    water_level: float = 1e-10,
) -> Stream:
    """Short-time Fourier transform-based spectral whitening using Savitzky-Golay smoothing: each
    frame (`frame_duration` s) of each trace over its magnitude smoothed over
    `smoothing_bin_count` bins by a polynomial of `smoothing_order`, `water_level` of its largest
    added under it (the records' unit leaves the whitened records as they are; a silent frame
    stays silent)."""
    if frame_duration <= 0:
        raise ValueError("frame_duration must be > 0")
    frame_sample_count = int(frame_duration * stream.sampling_frequency)
    if frame_sample_count < 2:
        raise ValueError("FFT size too small; increase frame_duration or sampling_frequency")
    _, _, spectra = stft(stream.amplitudes, nperseg=frame_sample_count)
    _, frequency_count, _ = spectra.shape
    if smoothing_bin_count < 3:
        raise ValueError("smoothing_bin_count must be >= 3")
    if smoothing_bin_count % 2 == 0:
        raise ValueError("smoothing_bin_count must be odd")
    if smoothing_bin_count > frequency_count:
        raise ValueError(
            f"smoothing_bin_count ({smoothing_bin_count}) "
            f"cannot exceed number of frequency bins ({frequency_count})"
        )
    if smoothing_order < 0:
        raise ValueError("smoothing_order must be >= 0")
    if smoothing_order >= smoothing_bin_count:
        raise ValueError("smoothing_order must be strictly less than smoothing_bin_count")
    if water_level <= 0:
        raise ValueError("water_level must be > 0")
    whitened = np.zeros_like(spectra, dtype=np.complex128)
    for frame in range(spectra.shape[2]):
        magnitudes = np.abs(spectra[:, :, frame])
        smoothed = np.asarray(
            savgol_filter(magnitudes, window_length=smoothing_bin_count, polyorder=smoothing_order)
        )
        floor = water_level * smoothed.max(axis=-1, keepdims=True)
        np.divide(
            spectra[:, :, frame], smoothed + floor, out=whitened[:, :, frame], where=floor > 0
        )
    _, amplitudes = istft(whitened, nperseg=frame_sample_count)
    return Stream(
        amplitudes=np.array(amplitudes, dtype=np.complex64).real,
        times=stream.times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=stream.acquisition,
    )
