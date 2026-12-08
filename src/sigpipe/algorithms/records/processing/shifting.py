"""The time origin moved to the trigger; call shift."""

import numpy as np

from sigpipe.objects.records.stream import Stream


def shift(
    stream: Stream,
    *,
    trigger_time: float,
) -> Stream:
    """Move the time origin to `trigger_time` seconds, keeping the record's length: a trigger
    late drops the first `trigger_time` seconds and pads zeros at the end, an early one
    (`trigger_time` < 0) pads zeros at the start. Arrival times follow."""
    samples = round(trigger_time * stream.sampling_frequency)
    if samples == 0:
        return stream
    if abs(samples) >= stream.sample_count:
        raise ValueError(
            f"trigger_time ({trigger_time} s) must be shorter than the record "
            f"({stream.sample_count} samples)"
        )

    amplitudes = np.zeros_like(stream.amplitudes)
    if samples >= 0:
        amplitudes[:, : stream.sample_count - samples] = stream.amplitudes[:, samples:]
    else:
        amplitudes[:, -samples:] = stream.amplitudes[:, : stream.sample_count + samples]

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
        amplitudes=amplitudes,
        times=stream.times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=stream.acquisition,
        arrivals=arrivals,
    )
