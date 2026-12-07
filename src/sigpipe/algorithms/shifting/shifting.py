import numpy as np

from sigpipe.objects.stream import Stream


def shift(
    stream: Stream,
    *,
    t0: float,
) -> Stream:
    """
    Move the time origin to `t0` seconds, keeping the record's length: a
    trigger `t0` late drops the first `t0` seconds and pads zeros at the end,
    an early one (`t0` < 0) pads zeros at the start. Arrival times follow.
    """
    samples = round(t0 * stream.sampling_frequency)
    if samples == 0:
        return stream
    if abs(samples) >= stream.sample_count:
        raise ValueError(
            f"t0 ({t0} s) must be shorter than the record ({stream.sample_count} samples)"
        )

    xt = np.zeros_like(stream.amplitudes)
    if samples >= 0:
        xt[:, : stream.sample_count - samples] = stream.amplitudes[:, samples:]
    else:
        xt[:, -samples:] = stream.amplitudes[:, : stream.sample_count + samples]

    arrivals = None
    if stream.arrivals is not None:
        arrivals = tuple(
            tuple(
                arrival.replace(time=arrival.time - samples / stream.sampling_frequency)
                for arrival in trace
            )
            for trace in stream.arrivals
        )

    return Stream(
        amplitudes=xt,
        times=stream.times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=stream.acquisition,
        arrivals=arrivals,
    )
