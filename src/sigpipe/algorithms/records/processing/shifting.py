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
    (`trigger_time_s` < 0) pads zeros at the start. Arrival times follow."""
    samples = round(trigger_time_s * stream.sampling_frequency_hz)
    if samples == 0:
        return stream
    if abs(samples) >= stream.sample_count:
        raise ValueError(
            f"trigger_time_s ({trigger_time_s} s) must be shorter than the record "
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
                arrival.replace(time_s=arrival.time_s - samples / stream.sampling_frequency_hz)
                for arrival in trace
            )
            for trace in stream.arrivals
        )

    return Stream(
        amplitudes=amplitudes,
        times_s=stream.times_s,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        acquisition=stream.acquisition,
        arrivals=arrivals,
    )
