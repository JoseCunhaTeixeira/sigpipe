"""Each trace's spectrum whitened: each bin to its phase within a band, its edges tapered; call
whiten_onebit_apodized."""

import numpy as np
from scipy.fft import fft, fftfreq, ifft

from sigpipe.objects.records.stream import Stream


def whiten_onebit_apodized(
    stream: Stream,
    *,
    min_frequency_hz: float = 0.0,
    max_frequency_hz: float,
    taper_bandwidth_hz: float = 5.0,
) -> Stream:
    """One-bit spectral whitening between `min_frequency_hz` and `max_frequency_hz`, the band's
    edges tapered by half cosines `taper_bandwidth_hz` (Hz) wide."""
    if not (0 <= min_frequency_hz < max_frequency_hz):
        raise ValueError(
            f"require 0 Hz <= min_frequency_hz ({min_frequency_hz} Hz) < max_frequency_hz "
            f"({max_frequency_hz} Hz)"
        )
    if max_frequency_hz - min_frequency_hz <= taper_bandwidth_hz:
        raise ValueError(
            f"taper_bandwidth_hz ({taper_bandwidth_hz} Hz) must be smaller than "
            f"the frequency band width ({max_frequency_hz - min_frequency_hz} Hz)"
        )
    if stream.sample_count < 2:
        raise ValueError(
            f"the record's length ({stream.sample_count} samples) is too small for FFT processing"
        )
    frequency_step_hz = stream.sampling_frequency_hz / stream.sample_count
    band_bin_count = int((max_frequency_hz - min_frequency_hz) / frequency_step_hz)
    if band_bin_count < 2:
        raise ValueError(
            f"frequency_hz range ({band_bin_count} samples) is too small, "
            f"for min_frequency_hz ({min_frequency_hz} Hz) and max_frequency_hz "
            f"({max_frequency_hz} Hz)"
        )
    frequencies_hz = fftfreq(stream.sample_count, d=1 / stream.sampling_frequency_hz)
    taper_bin_count = max(int(taper_bandwidth_hz / frequency_step_hz), 1)
    if taper_bin_count > band_bin_count:
        raise ValueError(
            f"taper width ({taper_bin_count} samples) is too small, "
            f"increase taper_bandwidth_hz ({taper_bandwidth_hz} Hz)"
        )
    magnitudes_hz = np.abs(frequencies_hz)
    band = (magnitudes_hz >= min_frequency_hz) & (magnitudes_hz <= max_frequency_hz)
    weights = np.zeros(stream.sample_count, dtype=np.float32)
    weights[band] = 1.0
    order = np.argsort(magnitudes_hz)
    in_band = np.where(band[order])[0]
    if len(in_band) > 2 * taper_bin_count:
        low_edge = in_band[:taper_bin_count]
        weights[order[low_edge]] = 0.5 * (1 - np.cos(np.linspace(0, np.pi, taper_bin_count)))
        high_edge = in_band[-taper_bin_count:]
        weights[order[high_edge]] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, taper_bin_count)))
    else:
        weights[order[in_band]] = 0.5 * (1 - np.cos(np.linspace(0, np.pi, len(in_band))))
    spectra = np.array(fft(stream.amplitudes, axis=-1), dtype=np.complex64)
    whitened = np.exp(1j * np.angle(spectra)) * weights
    amplitudes = np.array(ifft(whitened, axis=-1), dtype=np.complex64).real
    if amplitudes.size == 0:
        raise ValueError("IFFT failed: empty result")
    return Stream(
        amplitudes=amplitudes,
        times_s=stream.times_s,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        acquisition=stream.acquisition,
    )
