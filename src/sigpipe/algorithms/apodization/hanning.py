import numpy as np
from scipy.signal.windows import hann

from sigpipe.objects.stream import Stream


def apodize_hanning(
    stream: Stream,
    *,
    frac: float = 0.1,
) -> Stream:
    """
    Apply a Hanning taper to the edges of each trace.
    """
    n_taper = max(1, int(frac * stream.sample_count))
    wd_full = hann(2 * n_taper)
    taper_start = wd_full[:n_taper]
    taper_end = wd_full[n_taper:]
    wd = np.ones(stream.sample_count)
    wd[:n_taper] = taper_start
    wd[-n_taper:] = taper_end
    xt_apodized = stream.amplitudes * wd
    return Stream(
        amplitudes=xt_apodized,
        times=stream.times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=stream.acquisition,
    )
