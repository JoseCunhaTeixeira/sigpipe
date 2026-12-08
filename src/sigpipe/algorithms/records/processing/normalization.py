"""Each sample to its sign; call normalize_onebit."""

import numpy as np

from sigpipe.objects.records.stream import Stream


def normalize_onebit(stream: Stream) -> Stream:
    return Stream(
        amplitudes=np.sign(stream.amplitudes),
        times=stream.times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=stream.acquisition,
    )
