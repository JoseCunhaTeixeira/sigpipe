"""What lies outside a time window or between two velocities muted, tapered; call mute."""

import numpy as np

from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.records.stream import Stream, time_margin_s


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
    min_time_s: float | None = None,
    max_time_s: float | None = None,
    min_velocity_m_per_s: float | None = None,
    max_velocity_m_per_s: float | None = None,
    pulse_duration_s: float = 0.0,
    taper_sample_count: int = 0,
) -> Stream:
    """Squared-window mute with an optional cosine taper over `taper_sample_count` samples: each
    bound given keeps what lies inside it (a time window; the arrivals between
    `max_velocity_m_per_s` and `min_velocity_m_per_s`, `pulse_duration_s` seconds kept after the
    slowest, so that the window at the source keeps the shot's pulse; a `min_velocity_m_per_s` of
    0 mutes none, every arrival being faster). A bound within time_margin_s of a sample is on it:
    a time typed or computed to float noise mutes as the sample's own."""
    if (
        min_time_s is None
        and max_time_s is None
        and min_velocity_m_per_s is None
        and max_velocity_m_per_s is None
    ):
        raise ValueError(
            "At least one of min_time_s, max_time_s, min_velocity_m_per_s and "
            "max_velocity_m_per_s must be provided"
        )
    if min_time_s is not None and max_time_s is not None and min_time_s >= max_time_s:
        raise ValueError(
            f"Expected min_time_s < max_time_s, got min_time_s={min_time_s} and "
            f"max_time_s={max_time_s}"
        )
    if (
        min_velocity_m_per_s is not None
        and max_velocity_m_per_s is not None
        and min_velocity_m_per_s >= max_velocity_m_per_s
    ):
        raise ValueError(
            "Expected min_velocity_m_per_s < max_velocity_m_per_s, got "
            f"min_velocity_m_per_s={min_velocity_m_per_s} and "
            f"max_velocity_m_per_s={max_velocity_m_per_s}"
        )
    if max_velocity_m_per_s is not None and max_velocity_m_per_s <= 0:
        raise ValueError(
            f"Expected max_velocity_m_per_s > 0, got max_velocity_m_per_s={max_velocity_m_per_s}"
        )
    if pulse_duration_s < 0:
        raise ValueError(f"Expected pulse_duration_s >= 0, got pulse_duration_s={pulse_duration_s}")

    amplitudes = stream.amplitudes.copy()
    times_s = stream.times_s
    margin_s = time_margin_s(stream.sampling_frequency_hz)
    if min_time_s is not None:
        sample = int(np.searchsorted(times_s, min_time_s - margin_s))
        for trace in amplitudes:
            _apply_lower_mute(trace, sample, taper_sample_count)
    if max_time_s is not None:
        sample = int(np.searchsorted(times_s, max_time_s - margin_s))
        for trace in amplitudes:
            _apply_upper_mute(trace, sample, taper_sample_count)
    if min_velocity_m_per_s is not None and min_velocity_m_per_s > 0:  # 0: every arrival faster
        offsets_m = known_acquisition(stream.acquisition).offsets_m
        cut_times_s = offsets_m / min_velocity_m_per_s + pulse_duration_s
        for trace, sample in enumerate(np.searchsorted(times_s, cut_times_s - margin_s)):
            _apply_upper_mute(amplitudes[trace], int(sample), taper_sample_count)
    if max_velocity_m_per_s is not None:
        offsets_m = known_acquisition(stream.acquisition).offsets_m
        cut_times_s = offsets_m / max_velocity_m_per_s
        for trace, sample in enumerate(np.searchsorted(times_s, cut_times_s - margin_s)):
            _apply_lower_mute(amplitudes[trace], int(sample), taper_sample_count)

    return stream.replace(amplitudes=amplitudes)
