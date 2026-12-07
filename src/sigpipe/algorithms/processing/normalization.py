import numpy as np

from sigpipe.objects.stream import Stream


def normalize_onebit(stream: Stream) -> Stream:
    return Stream(
        amplitudes=np.sign(stream.amplitudes),
        times=stream.times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=stream.acquisition,
    )
