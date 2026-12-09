"""A record cut into segments of one length; call slice_segments."""

from sigpipe.objects.records.stream import Stream


def slice_segments(
    stream: Stream,
    *,
    segment_duration_s: float,
    segment_step_s: float,
) -> list[Stream]:
    """The segments of `stream`, `segment_duration_s` seconds long, one every `segment_step_s`
    seconds, as long as they fit in the record: each the same number of samples at its sampling
    frequency, its start the sample nearest its time, so that they stack whatever the step
    (0.375 s at 500 Hz is 187.5 samples). Each a record of its own: no arrivals, no trigger."""
    if segment_duration_s <= 0:
        raise ValueError(f"requires segment_duration_s > 0 s, got {segment_duration_s} s")
    if segment_step_s <= 0:
        raise ValueError(f"requires segment_step_s > 0 s, got {segment_step_s} s")
    if segment_step_s > segment_duration_s:
        raise ValueError(
            f"requires segment_step_s <= segment_duration_s, got {segment_step_s} s and "
            f"{segment_duration_s} s"
        )
    sample_period_s = 1 / stream.sampling_frequency_hz
    record_duration_s = (stream.sample_count - 1) * sample_period_s
    if segment_duration_s > record_duration_s:
        raise ValueError(
            f"requires segment_duration_s <= record duration, got {segment_duration_s} s and "
            f"{record_duration_s} s"
        )
    length = round(segment_duration_s / sample_period_s)  # samples after a segment's first
    segments: list[Stream] = []
    start_time_s = 0.0
    while start_time_s + segment_duration_s <= record_duration_s + 1e-12:
        start = round(start_time_s / sample_period_s)
        if start + length >= len(stream.times_s):
            break
        segments.append(
            Stream(
                amplitudes=stream.amplitudes[:, start : start + length + 1].copy(),
                times_s=stream.times_s[start : start + length + 1],
                sampling_frequency_hz=stream.sampling_frequency_hz,
                acquisition=stream.acquisition,
            )
        )
        start_time_s += segment_step_s
    return segments
