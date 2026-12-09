"""Each trace's spectrum whitened: each bin to its phase; call whiten_onebit."""

import numpy as np
from scipy.fft import fft, ifft

from sigpipe.objects.records.stream import Stream


def whiten_onebit(
    stream: Stream,
) -> Stream:
    """One-bit spectral whitening: each bin of each trace's spectrum to its phase (onebit_bins),
    a dead trace left dead."""
    if stream.sample_count < 2:
        raise ValueError("the record is too short for FFT processing")
    spectra = np.array(fft(stream.amplitudes, axis=-1), dtype=np.complex64)
    if spectra.size == 0:
        raise ValueError("FFT failed: empty result")
    amplitudes = np.array(ifft(onebit_bins(spectra), axis=-1), dtype=np.complex64).real
    if amplitudes.size == 0:
        raise ValueError("IFFT failed: empty result")
    return stream.replace(amplitudes=amplitudes)


def onebit_bins(spectra: np.ndarray) -> np.ndarray:
    """Each bin of `spectra` to its phase, its magnitude 1, as the one-bit whitenings make it; a
    bin of no magnitude (a dead trace's) left at 0, having no phase."""
    magnitudes = np.abs(spectra)
    return np.divide(spectra, magnitudes, out=np.zeros_like(spectra), where=magnitudes > 0)
