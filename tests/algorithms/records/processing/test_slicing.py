"""A record cut into segments: every one the same number of samples, whatever the step."""

import numpy as np

from sigpipe.algorithms.records.processing.segmentation import slice_segments
from sigpipe.objects.records.stream import Stream


def test_segments_stack_when_the_step_is_no_whole_number_of_samples(stream: Stream) -> None:
    # 100 Hz: a step of 0.105 s is 10.5 samples, which rounding alone made 10 or 11 apart and the
    # segments 20 or 21 samples long, unstackable.
    segments = slice_segments(stream, segment_duration_s=0.2, segment_step_s=0.105)

    assert len(segments) == 3
    assert {segment.amplitudes.shape for segment in segments} == {(4, 21)}
    np.stack([segment.amplitudes for segment in segments])
    # Each starts at the sample nearest its time: within half a sample of it.
    starts = [float(segment.times_s[0]) for segment in segments]
    np.testing.assert_allclose(
        starts, [0.0, 0.105, 0.21], atol=0.5 / stream.sampling_frequency_hz + 1e-6
    )


def test_a_segments_length_comes_from_the_sampling_frequency(stream: Stream) -> None:
    # Times an hour in, as float32 kept them: their steps 1.95 to 2.20 ms at 500 Hz, not 2.
    sample_count = 2_000
    times_s = (3_600.0 + np.arange(sample_count) / 500.0).astype(np.float32).astype(np.float64)
    late = Stream(
        amplitudes=np.zeros((stream.trace_count, sample_count)),
        times_s=times_s,
        sampling_frequency_hz=500.0,
        acquisition=stream.acquisition,
    )

    segments = slice_segments(late, segment_duration_s=1.0, segment_step_s=1.0)

    # 1 s at 500 Hz: 501 samples, from its first to its last; 3 in the record's 3.998 s.
    assert [segment.sample_count for segment in segments] == [501, 501, 501]


def test_a_record_cut_in_many_steps_keeps_the_segment_ending_at_its_end(stream: Stream) -> None:
    # 500 s at 10 Hz cut into 0.1 s segments: the 5_000th ends at the record's end, however many
    # steps of 0.1 s (no binary fraction) lead there.
    sample_count = 5_001
    record = Stream(
        amplitudes=np.zeros((stream.trace_count, sample_count)),
        times_s=np.arange(sample_count) / 10.0,
        sampling_frequency_hz=10.0,
        acquisition=stream.acquisition,
    )

    segments = slice_segments(record, segment_duration_s=0.1, segment_step_s=0.1)

    assert len(segments) == 5_000
    assert segments[-1].times_s[-1] == record.times_s[-1]
