"""A record cut into segments of one length; call slice_segments (segment_sample_count: a
segment's samples)."""

from sigpipe.objects.records.stream import Stream, time_margin_s


def segment_sample_count(segment_duration_s: float, sampling_frequency_hz: float) -> int:
    """The samples of a segment `segment_duration_s` long at `sampling_frequency_hz`, from its
    first to its last: its duration's nearest whole number of samples, plus one."""
    return round(segment_duration_s * sampling_frequency_hz) + 1


def slice_segments(
    stream: Stream,
    *,
    segment_duration_s: float,
    segment_step_s: float,
) -> list[Stream]:
    """The segments of `stream`, `segment_duration_s` seconds long, one every `segment_step_s`
    seconds, as long as they fit in the record (to time_margin_s): each the same number of samples
    at its sampling frequency (segment_sample_count), its start the sample nearest its time, so
    that they stack whatever the step (0.375 s at 500 Hz is 187.5 samples). Each a record of its
    own: no arrivals, no trigger."""
    if segment_duration_s <= 0:
        raise ValueError(f"segment_duration_s must be above 0 s. Got {segment_duration_s} s.")
    if segment_step_s <= 0:
        raise ValueError(f"segment_step_s must be above 0 s. Got {segment_step_s} s.")
    if segment_step_s > segment_duration_s:
        raise ValueError(
            f"segment_step_s must not exceed segment_duration_s. Got {segment_step_s} s and "
            f"{segment_duration_s} s."
        )
    sample_period_s = 1 / stream.sampling_frequency_hz
    record_duration_s = (stream.sample_count - 1) * sample_period_s
    margin_s = time_margin_s(stream.sampling_frequency_hz)
    if segment_duration_s > record_duration_s + margin_s:
        raise ValueError(
            f"segment_duration_s must not exceed the record duration. Got {segment_duration_s} s "
            f"and {record_duration_s} s."
        )
    # Samples after a segment's first.
    length = segment_sample_count(segment_duration_s, stream.sampling_frequency_hz) - 1
    segments: list[Stream] = []
    index = 0
    # Each start its step's multiple, not their sum: a sum of steps drifts (0.1 s 5_000 times).
    while (start_time_s := index * segment_step_s) + segment_duration_s <= (
        record_duration_s + margin_s
    ):
        start = round(start_time_s / sample_period_s)
        if start + length >= len(stream.times_s):
            break
        segments.append(
            Stream(
                amplitudes=stream.amplitudes[:, start : start + length + 1].copy(),
                times_s=stream.times_s[start : start + length + 1],
                sampling_frequency_hz=stream.sampling_frequency_hz,
                acquisition=stream.acquisition,
                quantity=stream.quantity,
            )
        )
        index += 1
    return segments
