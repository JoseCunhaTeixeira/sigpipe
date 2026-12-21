"""The surface waves' cone on shot gathers, and the energy arriving faster than it.

A shot's surface waves carry most of its energy: each trace's envelope peaks on them. The peaks'
apparent velocities (offset over peak time, from the shot) spread over the velocities the waves
cross the profile at; their interquartile range is the cone a mute keeps, widened by the caller.
Energy arriving before the cone's fast edge is body waves or refractions, which a mute around the
cone takes out of the dispersion image. Traces nearer the shot than a few receiver spacings are
left out: their peaks sit in the near field, at the source's own delay."""

from collections.abc import Sequence

import numpy as np
from scipy.signal import hilbert

from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.records.cone import Cone
from sigpipe.objects.records.stream import Stream

# The fewest traces a cone is drawn from: fewer, their quartiles say little.
MIN_TRACE_COUNT = 8


def peak_velocities_m_per_s(stream: Stream, shot_time_s: float, min_offset_m: float) -> np.ndarray:
    """Each trace's apparent velocity, m/s: its offset over the time of its envelope's peak after
    the shot (`shot_time_s`, on the record's time axis). Traces nearer the shot than
    `min_offset_m`, and those whose peak is not after the shot, are left out."""
    offsets_m = np.asarray(known_acquisition(stream.acquisition).offsets_m, dtype=float)
    times_s = np.asarray(stream.times_s, dtype=float) - shot_time_s
    after = times_s > 0
    if not after.any():
        return np.empty(0)
    envelopes = np.abs(np.asarray(hilbert(np.asarray(stream.amplitudes, dtype=float), axis=-1)))
    peaks_s = times_s[np.argmax(np.where(after, envelopes, -np.inf), axis=-1)]
    kept = (offsets_m >= min_offset_m) & (peaks_s > 0)
    return offsets_m[kept] / peaks_s[kept]


def surface_wave_cone(velocities_m_per_s: Sequence[np.ndarray]) -> Cone | None:
    """The cone of the gathers whose traces' apparent velocities are `velocities_m_per_s` (an
    array a gather): the interquartile range over every trace. None from fewer than
    MIN_TRACE_COUNT."""
    pooled = np.concatenate(
        [np.asarray(one, dtype=float) for one in velocities_m_per_s] or [np.empty(0)]
    )
    pooled = pooled[np.isfinite(pooled)]
    if pooled.size < MIN_TRACE_COUNT:
        return None
    low, middle, high = np.percentile(pooled, (25, 50, 75))
    return Cone(
        min_velocity_m_per_s=round(float(low), 1),
        median_velocity_m_per_s=round(float(middle), 1),
        max_velocity_m_per_s=round(float(high), 1),
        trace_count=int(pooled.size),
    )


def fast_fraction(
    stream: Stream,
    shot_time_s: float,
    max_velocity_m_per_s: float,
    slowest_velocity_m_per_s: float,
    padding_s: float,
    min_offset_m: float,
) -> float | None:
    """The fraction of the gather's signal energy that arrives faster than
    `max_velocity_m_per_s`: from the shot to offset / `max_velocity_m_per_s`, over the signal's,
    from the shot to offset / `slowest_velocity_m_per_s` + `padding_s`; traces nearer the shot than
    `min_offset_m` left out. None when no trace has signal."""
    offsets_m = np.asarray(known_acquisition(stream.acquisition).offsets_m, dtype=float)
    times_s = np.asarray(stream.times_s, dtype=float) - shot_time_s
    energies = np.asarray(stream.amplitudes, dtype=float) ** 2
    kept = offsets_m >= min_offset_m
    if not kept.any():
        return None
    after = times_s[None, :] > 0
    signal = after & (
        times_s[None, :] <= offsets_m[kept, None] / slowest_velocity_m_per_s + padding_s
    )
    early = after & (times_s[None, :] < offsets_m[kept, None] / max_velocity_m_per_s)
    total = float((energies[kept] * signal).sum())
    if total <= 0:
        return None
    return round(float((energies[kept] * early).sum()) / total, 4)
