"""Each sample to its sign; call normalize_onebit."""

import numpy as np

from sigpipe.objects.records.stream import Stream


def normalize_onebit(stream: Stream) -> Stream:
    """`stream` with each sample to its sign: -1, 0 or 1."""
    return stream.replace(amplitudes=np.sign(stream.amplitudes))
