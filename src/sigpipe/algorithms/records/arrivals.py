"""Picking arrivals on records: each trace's envelope maximum within a time window, an arrival
labelled as asked."""

from collections.abc import Sequence

import numpy as np

from sigpipe.objects.records.stream import Arrival, Stream


def pick_arrivals(
    stream: Stream,
    label: str = "",
    traces_to_pick: Sequence[int] | None = None,
    min_times_s: Sequence[float] | None = None,
    max_times_s: Sequence[float] | None = None,
) -> Stream:
    """`stream` with one more arrival on each of `traces_to_pick` (every trace by default): the
    time of its envelope's maximum between `min_times_s` and `max_times_s` (s; the record's first
    and last times by default), labelled `label`. ValueError for bounds of other lengths than the
    traces, or for a window holding no sample."""
    if traces_to_pick is None:
        traces_to_pick = range(stream.trace_count)

    pick_count = len(traces_to_pick)

    if min_times_s is None:
        min_times_s = [float(stream.times_s[0])] * pick_count

    if max_times_s is None:
        max_times_s = [float(stream.times_s[-1])] * pick_count

    if not (pick_count == len(min_times_s) == len(max_times_s)):
        raise ValueError("traces_to_pick, min_times_s and max_times_s must have the same length")

    arrivals = list(stream.arrivals or ((),) * stream.trace_count)

    for trace_index, min_time_s, max_time_s in zip(
        traces_to_pick,
        min_times_s,
        max_times_s,
        strict=True,
    ):
        first_sample = np.searchsorted(stream.times_s, min_time_s, side="left")
        end_sample = np.searchsorted(stream.times_s, max_time_s, side="right")

        if first_sample >= end_sample:
            raise ValueError(
                f"Empty picking window for trace {trace_index}: "
                f"min_time_s={min_time_s}, max_time_s={max_time_s}"
            )

        local_peak = np.argmax(stream.envelopes[trace_index, first_sample:end_sample])
        peak_sample = first_sample + local_peak

        arrivals[trace_index] = (
            *arrivals[trace_index],
            Arrival(
                label=label,
                time_s=float(stream.times_s[peak_sample]),
                amplitude=float(stream.envelopes[trace_index, peak_sample]),
            ),
        )

    return Stream(
        amplitudes=stream.amplitudes,
        times_s=stream.times_s,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        acquisition=stream.acquisition,
        arrivals=tuple(arrivals),
    )
