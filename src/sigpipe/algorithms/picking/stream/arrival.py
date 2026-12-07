from collections.abc import Sequence

import numpy as np

from sigpipe.objects.stream import Arrival, Stream


def pick_arrivals(
    stream: Stream,
    label: str = "",
    traces_to_pick: Sequence[int] | None = None,
    tmins: Sequence[float] | None = None,
    tmaxs: Sequence[float] | None = None,
) -> Stream:

    if traces_to_pick is None:
        traces_to_pick = range(stream.trace_count)

    n = len(traces_to_pick)

    if tmins is None:
        tmins = [float(stream.times[0])] * n

    if tmaxs is None:
        tmaxs = [float(stream.times[-1])] * n

    if not (n == len(tmins) == len(tmaxs)):
        raise ValueError("traces_to_pick, tmins and tmaxs must have the same length")

    arrivals = list(stream.arrivals or ((),) * stream.trace_count)

    for trace_idx, tmin, tmax in zip(
        traces_to_pick,
        tmins,
        tmaxs,
        strict=True,
    ):
        i0 = np.searchsorted(stream.times, tmin, side="left")
        i1 = np.searchsorted(stream.times, tmax, side="right")

        if i0 >= i1:
            raise ValueError(
                f"Empty picking window for trace {trace_idx}: tmin={tmin}, tmax={tmax}"
            )

        local_peak = np.argmax(stream.envelopes[trace_idx, i0:i1])
        k = i0 + local_peak

        arrivals[trace_idx] = (
            *arrivals[trace_idx],
            Arrival(
                label=label,
                time=float(stream.times[k]),
                amplitude=float(stream.envelopes[trace_idx, k]),
            ),
        )

    return Stream(
        amplitudes=stream.amplitudes,
        times=stream.times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=stream.acquisition,
        arrivals=tuple(arrivals),
    )
