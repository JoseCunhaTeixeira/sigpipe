"""Each trace's spectrum whitened: each bin to its phase; call whiten_onebit."""

import numpy as np
from scipy.fft import fft, ifft

from sigpipe.objects.records.stream import Stream


def whiten_onebit(
    stream: Stream,
) -> Stream:
    """One-bit spectral whitening."""
    if stream.sample_count < 2:
        raise ValueError("the record is too short for FFT processing")
    spectra = np.array(fft(stream.amplitudes, axis=-1), dtype=np.complex64)
    if spectra.size == 0:
        raise ValueError("FFT failed: empty result")
    amplitudes = np.array(ifft(np.exp(1j * np.angle(spectra)), axis=-1), dtype=np.complex64).real
    if amplitudes.size == 0:
        raise ValueError("IFFT failed: empty result")
    return Stream(
        amplitudes=amplitudes,
        times_s=stream.times_s,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        acquisition=stream.acquisition,
    )
