"""The time origin moved to the trigger; call shift."""

import numpy as np

from sigpipe.objects.records.stream import Stream


def shift(
    stream: Stream,
    *,
    trigger_time_s: float,
) -> Stream:
    """Move the time origin to `trigger_time_s` seconds, keeping the record's length: a trigger
    late drops the first `trigger_time_s` seconds and pads zeros at the end, an early one
    (`trigger_time_s` < 0) pads zeros at the start. Arrival times and the stream's own trigger
    (where known) follow."""
    samples = round(trigger_time_s * stream.sampling_frequency_hz)
    if samples == 0:
        return stream
    if abs(samples) >= stream.sample_count:
        raise ValueError(
            f"trigger_time_s must be shorter than the record ({stream.sample_count} samples). Got "
            f"{trigger_time_s} s."
        )

    amplitudes = np.zeros_like(stream.amplitudes)
    if samples >= 0:
        amplitudes[:, : stream.sample_count - samples] = stream.amplitudes[:, samples:]
    else:
        amplitudes[:, -samples:] = stream.amplitudes[:, : stream.sample_count + samples]

    shift_s = samples / stream.sampling_frequency_hz
    arrivals = None
    if stream.arrivals is not None:
        arrivals = tuple(
            tuple(arrival.replace(time_s=arrival.time_s - shift_s) for arrival in trace)
            for trace in stream.arrivals
        )
    own_s = stream.trigger_time_s
    return stream.replace(
        amplitudes=amplitudes,
        arrivals=arrivals,
        trigger_time_s=None if own_s is None else own_s - shift_s,
    )
