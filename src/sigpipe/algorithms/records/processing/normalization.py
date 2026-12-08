"""Each sample to its sign; call normalize_onebit."""

import numpy as np

from sigpipe.objects.records.stream import Stream


def normalize_onebit(stream: Stream) -> Stream:
    return Stream(
        amplitudes=np.sign(stream.amplitudes),
        times_s=stream.times_s,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        acquisition=stream.acquisition,
    )
