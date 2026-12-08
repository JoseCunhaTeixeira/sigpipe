"""Each trace's edges tapered by a Hanning window; call apodize_hanning."""

import numpy as np
from scipy.signal.windows import hann

from sigpipe.objects.records.stream import Stream


def apodize_hanning(
    stream: Stream,
    *,
    taper_fraction: float = 0.1,
) -> Stream:
    """`stream` with each trace's edges tapered by a Hanning window, over `taper_fraction` of
    its samples at each end (one at least)."""
    taper_sample_count = max(1, int(taper_fraction * stream.sample_count))
    window = hann(2 * taper_sample_count)
    weights = np.ones(stream.sample_count)
    weights[:taper_sample_count] = window[:taper_sample_count]
    weights[-taper_sample_count:] = window[taper_sample_count:]
    return Stream(
        amplitudes=stream.amplitudes * weights,
        times_s=stream.times_s,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        acquisition=stream.acquisition,
    )
