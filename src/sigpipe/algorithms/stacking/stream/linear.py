import numpy as np

from sigpipe.objects.stream import Stream


def stack_linear(
    streams: list[Stream],
) -> Stream:
    if not streams:
        raise ValueError("list cannot be empty.")
    reference = streams[0]

    if any(
        stream.trace_count != reference.trace_count or stream.sample_count != reference.sample_count
        for stream in streams
    ):
        raise ValueError("Inconsistent Stream dimensions.")

    if any(stream.sampling_frequency != reference.sampling_frequency for stream in streams):
        raise ValueError("Inconsistent sampling frequencies.")

    if any(not np.allclose(stream.times, reference.times) for stream in streams):
        raise ValueError("Inconsistent time axes.")

    cube = np.stack([stream.amplitudes for stream in streams], axis=0)
    xt_stack = np.mean(cube, axis=0)

    return Stream(
        amplitudes=xt_stack,
        times=reference.times,
        sampling_frequency=reference.sampling_frequency,
        acquisition=reference.acquisition,
    )
