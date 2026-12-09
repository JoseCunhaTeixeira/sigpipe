"""Each trace's spectrum whitened: each bin over its Savitzky-Golay smoothed magnitude; call
whiten_savgol."""

import numpy as np
from scipy.fft import fft, ifft
from scipy.signal import savgol_filter

from sigpipe.objects.records.stream import Stream


def whiten_savgol(
    stream: Stream,
    *,
    smoothing_bin_count: int = 11,
    smoothing_order: int = 1,
    water_level: float = 1e-10,
) -> Stream:
    """Spectral whitening using Savitzky-Golay smoothing: each trace's spectrum over its magnitude
    smoothed over `smoothing_bin_count` bins by a polynomial of `smoothing_order`, `water_level`
    of the trace's largest added under it (the records' unit leaves the whitened records as they
    are; a dead trace stays dead)."""
    if stream.sample_count < 3:
        raise ValueError("the record is too short for FFT processing")
    if smoothing_bin_count < 3:
        raise ValueError("smoothing_bin_count must be >= 3")
    if smoothing_bin_count % 2 == 0:
        raise ValueError("smoothing_bin_count must be odd")
    if smoothing_bin_count > stream.sample_count:
        raise ValueError(
            f"smoothing_bin_count ({smoothing_bin_count}) "
            f"cannot exceed signal length ({stream.sample_count})"
        )
    if smoothing_order < 0:
        raise ValueError("smoothing_order must be >= 0")
    if smoothing_order >= smoothing_bin_count:
        raise ValueError("smoothing_order must be strictly less than smoothing_bin_count")
    if water_level <= 0:
        raise ValueError("water_level must be > 0")
    spectra = np.array(fft(stream.amplitudes, axis=-1), dtype=np.complex64)
    if spectra.size == 0:
        raise ValueError("FFT failed: empty result")
    magnitudes = np.abs(spectra)
    # A record without a sample off 0 (dead); any other, however small, is one of its unit (a
    # correlation in m/N is near 1e-20), so no margin.
    if not magnitudes.any():
        raise ValueError("Input signal has zero energy (FFT magnitude is all zeros)")
    smoothed = np.array(
        savgol_filter(
            magnitudes, window_length=smoothing_bin_count, polyorder=smoothing_order, axis=-1
        ),
        dtype=np.float32,
    )
    floor = water_level * smoothed.max(axis=-1, keepdims=True)
    whitened = np.divide(spectra, smoothed + floor, out=np.zeros_like(spectra), where=floor > 0)
    amplitudes = np.array(ifft(whitened, axis=-1), dtype=np.complex64).real
    if amplitudes.size == 0:
        raise ValueError("IFFT failed: empty result")
    return stream.replace(amplitudes=amplitudes)
