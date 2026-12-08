"""A source's wavelet as a display plots it (wavelet_plot): in time and its amplitude spectrum."""

import math

import numpy as np

from sigpipe.objects.forward.wavelet import Wavelet, WaveletPlot, wavelet_at

# A plot's points in time and in frequency.
PLOT_POINT_COUNT = 600
# A wavelet is plotted in time from its onset to where it last holds this fraction of its peak.
FADED_LEVEL = 0.01
# Its spectrum is plotted up to this many times its highest frequency, read FREQUENCY_RESOLUTION_HZ
# apart.
SPECTRUM_PAST_TOP_RATIO = 1.25
FREQUENCY_RESOLUTION_HZ = 0.1


def wavelet_plot(wavelet: Wavelet) -> WaveletPlot:
    """`wavelet` as a display plots it: PLOT_POINT_COUNT samples from its onset to where it last
    holds FADED_LEVEL of its peak, and its amplitude spectrum (its peak 1) up to
    SPECTRUM_PAST_TOP_RATIO times its highest frequency."""
    table = wavelet.sampled()
    held = np.flatnonzero(np.abs(table.amplitudes) >= FADED_LEVEL)
    end_s = (int(held[-1]) + 1) / table.sampling_frequency_hz - table.lead_time_s
    times_s = np.linspace(-table.lead_time_s, end_s, PLOT_POINT_COUNT)
    sample_count = 2 ** math.ceil(math.log2(table.sampling_frequency_hz / FREQUENCY_RESOLUTION_HZ))
    table_frequencies_hz = np.fft.rfftfreq(sample_count, 1 / table.sampling_frequency_hz)
    spectrum = np.abs(np.fft.rfft(table.amplitudes, sample_count))
    frequencies_hz = np.linspace(
        0.0, SPECTRUM_PAST_TOP_RATIO * wavelet.highest_frequency_hz, PLOT_POINT_COUNT
    )
    return WaveletPlot(
        times_s=times_s,
        samples=wavelet_at(wavelet, times_s),
        frequencies_hz=frequencies_hz,
        amplitudes=np.interp(frequencies_hz, table_frequencies_hz, spectrum / spectrum.max()),
        min_frequency_hz=wavelet.min_frequency_hz,
        max_frequency_hz=wavelet.max_frequency_hz,
        lowest_frequency_hz=wavelet.lowest_frequency_hz,
        highest_frequency_hz=wavelet.highest_frequency_hz,
        lead_time_s=wavelet.lead_time_s,
    )
