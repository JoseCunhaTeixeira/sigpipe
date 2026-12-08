"""Records stacked into one: their root stack (Schimmel and Paulssen, 1997); call stack_root."""

import numpy as np

from sigpipe.objects.records.stream import Stream


def stack_root(
    streams: list[Stream],
    *,
    root_order: int = 2,
) -> Stream:
    """The `root_order`th-root stack of `streams`, trace by trace (root_stack)."""
    reference = streams[0]
    if any(
        one.trace_count != reference.trace_count or one.sample_count != reference.sample_count
        for one in streams
    ):
        raise ValueError("Inconsistent Stream dimensions")
    cube = np.stack([one.amplitudes for one in streams], axis=0)
    stacked = np.zeros((reference.trace_count, reference.sample_count))
    for trace in range(reference.trace_count):
        stacked[trace, :] = root_stack(amplitudes=cube[:, trace, :], root_order=root_order)
    return Stream(
        amplitudes=stacked,
        times_s=reference.times_s,
        sampling_frequency_hz=reference.sampling_frequency_hz,
        acquisition=reference.acquisition,
    )


def root_stack(
    amplitudes: np.ndarray,
    *,
    root_order: int = 2,
) -> np.ndarray:
    """The `root_order`th-root stack of `amplitudes` [trace, sample] (Schimmel and Paulssen,
    1997): each sample's signed root averaged, then raised back to the power."""
    if not isinstance(amplitudes, np.ndarray) or amplitudes.ndim != 2:
        raise TypeError("amplitudes must be a 2D numpy array: [trace, sample]")
    if root_order < 1:
        raise ValueError(f"root_order ({root_order}) must be greater or equal to 1")
    mean_root = np.mean(np.sign(amplitudes) * np.abs(amplitudes) ** (1 / root_order), axis=0)
    return np.asarray(np.sign(mean_root) * np.abs(mean_root) ** root_order, dtype=amplitudes.dtype)
