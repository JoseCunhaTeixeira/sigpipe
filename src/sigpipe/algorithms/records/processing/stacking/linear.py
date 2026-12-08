"""Records stacked into one: their mean; call stack_linear."""

import numpy as np

from sigpipe.objects.records.stream import Stream


def stack_linear(
    streams: list[Stream],
) -> Stream:
    """The mean of `streams`, sample by sample: records of one shape, sampling and time axis."""
    if not streams:
        raise ValueError("list cannot be empty.")
    reference = streams[0]

    if any(
        stream.trace_count != reference.trace_count or stream.sample_count != reference.sample_count
        for stream in streams
    ):
        raise ValueError("Inconsistent Stream dimensions.")

    if any(stream.sampling_frequency_hz != reference.sampling_frequency_hz for stream in streams):
        raise ValueError("Inconsistent sampling frequencies.")

    if any(not np.allclose(stream.times_s, reference.times_s) for stream in streams):
        raise ValueError("Inconsistent time axes.")

    return Stream(
        amplitudes=np.mean(np.stack([stream.amplitudes for stream in streams], axis=0), axis=0),
        times_s=reference.times_s,
        sampling_frequency_hz=reference.sampling_frequency_hz,
        acquisition=reference.acquisition,
    )
