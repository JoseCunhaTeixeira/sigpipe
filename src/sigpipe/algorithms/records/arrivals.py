"""Picking arrivals on records: each trace's envelope maximum within a time window, an arrival
labelled as asked."""

from collections.abc import Sequence

import numpy as np

from sigpipe.objects.records.stream import Arrival, Stream


def pick_arrivals(
    stream: Stream,
    label: str = "",
    traces_to_pick: Sequence[int] | None = None,
    min_times: Sequence[float] | None = None,
    max_times: Sequence[float] | None = None,
) -> Stream:
    """`stream` with one more arrival on each of `traces_to_pick` (every trace by default): the
    time of its envelope's maximum between `min_times` and `max_times` (s; the record's first and
    last times by default), labelled `label`. ValueError for bounds of other lengths than the
    traces, or for a window holding no sample."""
    if traces_to_pick is None:
        traces_to_pick = range(stream.trace_count)

    pick_count = len(traces_to_pick)

    if min_times is None:
        min_times = [float(stream.times[0])] * pick_count

    if max_times is None:
        max_times = [float(stream.times[-1])] * pick_count

    if not (pick_count == len(min_times) == len(max_times)):
        raise ValueError("traces_to_pick, min_times and max_times must have the same length")

    arrivals = list(stream.arrivals or ((),) * stream.trace_count)

    for trace_index, min_time, max_time in zip(
        traces_to_pick,
        min_times,
        max_times,
        strict=True,
    ):
        first_sample = np.searchsorted(stream.times, min_time, side="left")
        end_sample = np.searchsorted(stream.times, max_time, side="right")

        if first_sample >= end_sample:
            raise ValueError(
                f"Empty picking window for trace {trace_index}: "
                f"min_time={min_time}, max_time={max_time}"
            )

        local_peak = np.argmax(stream.envelopes[trace_index, first_sample:end_sample])
        peak_sample = first_sample + local_peak

        arrivals[trace_index] = (
            *arrivals[trace_index],
            Arrival(
                label=label,
                time=float(stream.times[peak_sample]),
                amplitude=float(stream.envelopes[trace_index, peak_sample]),
            ),
        )

    return Stream(
        amplitudes=stream.amplitudes,
        times=stream.times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=stream.acquisition,
        arrivals=tuple(arrivals),
    )
