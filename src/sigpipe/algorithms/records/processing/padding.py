"""Zeros after each trace, its end tapered to them; call pad."""

import numpy as np

from sigpipe.objects.records.stream import Stream


def pad(
    stream: Stream,
    *,
    sample_count: int,
    taper_sample_count: int = 0,
) -> Stream:
    """`stream` with `sample_count` zeros after each trace, its last `taper_sample_count` samples
    tapered to them by a half cosine."""
    if sample_count < 0:
        raise ValueError(f"sample_count ({sample_count}) must be non-negative")

    amplitudes = stream.amplitudes.copy()

    if taper_sample_count > 0:
        if taper_sample_count > amplitudes.shape[1]:
            raise ValueError(
                f"taper_sample_count ({taper_sample_count}) cannot exceed the record's "
                f"{amplitudes.shape[1]} samples"
            )
        window = 0.5 * (1 + np.cos(np.linspace(0, np.pi, taper_sample_count)))
        amplitudes[:, -taper_sample_count:] *= window

    amplitudes = np.pad(amplitudes, ((0, 0), (0, sample_count)), mode="constant")
    times_s = np.arange(amplitudes.shape[1], dtype=np.float32) / stream.sampling_frequency_hz
    if stream.times_s.size:
        times_s += stream.times_s[0]

    return Stream(
        amplitudes=amplitudes,
        times_s=times_s,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        acquisition=stream.acquisition,
    )
