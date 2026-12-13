"""Each trace's spectrum whitened: each bin to its phase within a band, its edges tapered; call
whiten_onebit_apodized."""

import numpy as np
from scipy.fft import fft, fftfreq, ifft

from sigpipe.algorithms.records.processing.whitening.onebit import onebit_bins
from sigpipe.objects.records.stream import Stream, whole_sample_count


def whiten_onebit_apodized(
    stream: Stream,
    *,
    min_frequency_hz: float = 0.0,
    max_frequency_hz: float,
    taper_bandwidth_hz: float = 5.0,
) -> Stream:
    """One-bit spectral whitening between `min_frequency_hz` and `max_frequency_hz`: each bin to
    its phase (onebit_bins), weighted by a half cosine from 0 at `min_frequency_hz` up to 1
    `taper_bandwidth_hz` (Hz) above it, and down from 1 `taper_bandwidth_hz` under
    `max_frequency_hz` to 0 there (the two meeting short of 1 in a band narrower than both)."""
    if not (0 <= min_frequency_hz < max_frequency_hz):
        raise ValueError(
            "min_frequency_hz must be 0 Hz or more and below max_frequency_hz. Got "
            f"{min_frequency_hz} Hz and {max_frequency_hz} Hz."
        )
    if max_frequency_hz - min_frequency_hz <= taper_bandwidth_hz:
        raise ValueError(
            f"taper_bandwidth_hz must be smaller than the band width. Got {taper_bandwidth_hz} Hz "
            f"for a band of {max_frequency_hz - min_frequency_hz} Hz."
        )
    if stream.sample_count < 2:
        raise ValueError(
            f"The record is too short for an FFT. It has {stream.sample_count} samples."
        )
    frequency_step_hz = stream.sampling_frequency_hz / stream.sample_count
    # The band's whole frequency steps (the spectrum's samples), to whole_sample_count's margin.
    band_bin_count = whole_sample_count((max_frequency_hz - min_frequency_hz) / frequency_step_hz)
    if band_bin_count < 2:
        raise ValueError(
            f"The band from min_frequency_hz ({min_frequency_hz} Hz) to max_frequency_hz "
            f"({max_frequency_hz} Hz) must span at least 2 of the record's frequency steps "
            f"({frequency_step_hz:g} Hz). It spans {band_bin_count}."
        )
    magnitudes_hz = np.abs(fftfreq(stream.sample_count, d=1 / stream.sampling_frequency_hz))
    # Each frequency's way into the band from its nearer edge, in tapers: 0 outside, 1 past one.
    inside = np.minimum(magnitudes_hz - min_frequency_hz, max_frequency_hz - magnitudes_hz)
    tapered = np.clip(inside / taper_bandwidth_hz, 0.0, 1.0)
    weights = (0.5 * (1 - np.cos(np.pi * tapered))).astype(np.float32)
    spectra = np.array(fft(stream.amplitudes, axis=-1), dtype=np.complex64)
    amplitudes = np.array(ifft(onebit_bins(spectra) * weights, axis=-1), dtype=np.complex64).real
    if amplitudes.size == 0:
        raise ValueError("IFFT failed: empty result")
    return stream.replace(amplitudes=amplitudes)
