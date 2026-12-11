"""Each trace's spectrum whitened: each bin over its Savitzky-Golay smoothed magnitude; call
whiten_savgol."""

import numpy as np
from scipy.fft import fft, ifft
from scipy.signal import savgol_filter

from sigpipe.objects.records.stream import Stream


def whitened_spectra(
    spectra: np.ndarray, *, smoothing_bin_count: int, smoothing_order: int, water_level: float
) -> np.ndarray:
    """`spectra` (each a whole FFT, its frequencies on the last axis) each over its magnitudes
    smoothed over `smoothing_bin_count` bins by a polynomial of `smoothing_order`, `water_level` of
    their largest added under them (the unit leaves them as they are; a silent spectrum stays
    silent). The magnitudes are smoothed around the FFT's circle, as a real record's are even in
    frequency, no polynomial carried past an edge; and held at least at each bin's own share of its
    window, the least a mean over it can be, where a polynomial of order 2 or more undershoots
    beside a sharp line. No bin's phase turns, none rises past `smoothing_bin_count`."""
    bin_count = spectra.shape[-1]
    if smoothing_bin_count < 3:
        raise ValueError("smoothing_bin_count must be >= 3")
    if smoothing_bin_count % 2 == 0:
        raise ValueError("smoothing_bin_count must be odd")
    if smoothing_bin_count > bin_count:
        raise ValueError(
            f"smoothing_bin_count ({smoothing_bin_count}) cannot exceed the spectrum's {bin_count} "
            "bins"
        )
    if smoothing_order < 0:
        raise ValueError("smoothing_order must be >= 0")
    if smoothing_order >= smoothing_bin_count:
        raise ValueError("smoothing_order must be strictly less than smoothing_bin_count")
    if water_level <= 0:
        raise ValueError("water_level must be > 0")
    magnitudes = np.abs(spectra)
    smoothed = np.maximum(
        np.asarray(
            savgol_filter(magnitudes, smoothing_bin_count, smoothing_order, mode="wrap", axis=-1)
        ),
        magnitudes / smoothing_bin_count,
    )
    floor = water_level * smoothed.max(axis=-1, keepdims=True)
    return np.divide(spectra, smoothed + floor, out=np.zeros_like(spectra), where=floor > 0)


def whiten_savgol(
    stream: Stream,
    *,
    smoothing_bin_count: int = 11,
    smoothing_order: int = 1,
    water_level: float = 1e-10,
) -> Stream:
    """Spectral whitening using Savitzky-Golay smoothing: each trace's spectrum whitened as
    `whitened_spectra` whitens one, over its magnitude smoothed over `smoothing_bin_count` bins by
    a polynomial of `smoothing_order`, `water_level` of the trace's largest added under it (the
    records' unit leaves the whitened records as they are; a dead trace stays dead)."""
    if stream.sample_count < 3:
        raise ValueError("the record is too short for FFT processing")
    spectra = np.array(fft(stream.amplitudes, axis=-1), dtype=np.complex64)
    if spectra.size == 0:
        raise ValueError("FFT failed: empty result")
    # A record without a sample off 0 (dead); any other, however small, is one of its unit (a
    # correlation in m/N is near 1e-20), so no margin.
    if not spectra.any():
        raise ValueError("Input signal has zero energy (FFT magnitude is all zeros)")
    whitened = whitened_spectra(
        spectra,
        smoothing_bin_count=smoothing_bin_count,
        smoothing_order=smoothing_order,
        water_level=water_level,
    )
    amplitudes = np.array(ifft(whitened, axis=-1), dtype=np.complex64).real
    if amplitudes.size == 0:
        raise ValueError("IFFT failed: empty result")
    return stream.replace(amplitudes=amplitudes)
