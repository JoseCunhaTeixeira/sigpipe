"""What lies outside a time window or between two velocities muted, tapered; call mute."""

import numpy as np

from sigpipe.objects.records.stream import Stream


def _cosine_taper(sample_count: int) -> np.ndarray:
    """Raised cosine taper from 0 to 1."""
    if sample_count <= 0:
        return np.empty(0)
    return 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, sample_count)))


def _apply_lower_mute(trace: np.ndarray, sample: int, taper_sample_count: int) -> None:
    """Mute everything before `sample`:

    0 0 0 | taper | 1 1 1
    """
    if sample > trace.size:
        return
    sample = int(np.clip(sample, 0, trace.size))
    if taper_sample_count <= 0:
        trace[:sample] = 0.0
        return
    start = max(0, sample - taper_sample_count)
    trace[:start] = 0.0
    if start < sample:
        # A ramp cut by the trace's start keeps its width: its last samples only.
        ramp = _cosine_taper(taper_sample_count)[taper_sample_count - (sample - start) :]
        trace[start:sample] *= ramp


def _apply_upper_mute(trace: np.ndarray, sample: int, taper_sample_count: int) -> None:
    """Mute everything after `sample`:

    1 1 1 | taper | 0 0 0
    """
    if sample > trace.size:
        return
    sample = int(np.clip(sample, 0, trace.size))
    if taper_sample_count <= 0:
        trace[sample:] = 0.0
        return
    stop = min(trace.size, sample + taper_sample_count)
    if sample < stop:
        # A ramp cut by the trace's end keeps its width: its first samples only.
        ramp = _cosine_taper(taper_sample_count)[::-1][: stop - sample]
        trace[sample:stop] *= ramp
    trace[stop:] = 0.0


def mute(
    stream: Stream,
    *,
    min_time: float | None = None,
    max_time: float | None = None,
    min_velocity: float | None = None,
    max_velocity: float | None = None,
    pulse_duration: float = 0.0,
    taper_sample_count: int = 0,
) -> Stream:
    """Squared-window mute with an optional cosine taper over `taper_sample_count` samples: each
    bound given keeps what lies inside it (a time window; the arrivals between `max_velocity` and
    `min_velocity`, `pulse_duration` seconds kept after the slowest, so that the window at the
    source keeps the shot's pulse)."""
    if min_time is None and max_time is None and min_velocity is None and max_velocity is None:
        raise ValueError(
            "At least one of min_time, max_time, min_velocity and max_velocity must be provided"
        )
    if min_time is not None and max_time is not None and min_time >= max_time:
        raise ValueError(
            f"Expected min_time < max_time, got min_time={min_time} and max_time={max_time}"
        )
    if min_velocity is not None and max_velocity is not None and min_velocity >= max_velocity:
        raise ValueError(
            "Expected min_velocity < max_velocity, got "
            f"min_velocity={min_velocity} and max_velocity={max_velocity}"
        )
    if pulse_duration < 0:
        raise ValueError(f"Expected pulse_duration >= 0, got pulse_duration={pulse_duration}")

    amplitudes = stream.amplitudes.copy()
    times = stream.times
    if min_time is not None:
        sample = int(np.searchsorted(times, min_time))
        for trace in amplitudes:
            _apply_lower_mute(trace, sample, taper_sample_count)
    if max_time is not None:
        sample = int(np.searchsorted(times, max_time))
        for trace in amplitudes:
            _apply_upper_mute(trace, sample, taper_sample_count)
    if min_velocity is not None:
        cut_times = stream.acquisition.offsets / (min_velocity + 1e-12) + pulse_duration
        for trace, cut_time in enumerate(cut_times):
            sample = int(np.searchsorted(times, cut_time))
            _apply_upper_mute(amplitudes[trace], sample, taper_sample_count)
    if max_velocity is not None:
        cut_times = stream.acquisition.offsets / (max_velocity + 1e-12)
        for trace, cut_time in enumerate(cut_times):
            sample = int(np.searchsorted(times, cut_time))
            _apply_lower_mute(amplitudes[trace], sample, taper_sample_count)

    return Stream(
        amplitudes=amplitudes,
        times=stream.times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=stream.acquisition,
    )
