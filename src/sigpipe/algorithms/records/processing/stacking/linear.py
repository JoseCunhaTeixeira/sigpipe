"""Records stacked into one: their mean; call stack_linear."""

import numpy as np

from sigpipe.algorithms.records.processing.stacking.stacked import stack_reference, stacked_stream
from sigpipe.objects.records.stream import Stream


def stack_linear(
    streams: list[Stream],
) -> Stream:
    """The mean of `streams`, sample by sample: records that stack (stack_reference)."""
    stack_reference(streams)
    cube = np.stack([stream.amplitudes for stream in streams], axis=0)
    return stacked_stream(streams, np.mean(cube, axis=0))
