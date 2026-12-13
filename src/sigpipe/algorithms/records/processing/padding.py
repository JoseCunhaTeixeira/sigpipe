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
    tapered to them by a half cosine, its times going on at its sampling frequency."""
    if sample_count < 0:
        raise ValueError(f"sample_count must be 0 or more. Got {sample_count}.")

    amplitudes = stream.amplitudes.copy()

    if taper_sample_count > 0:
        if taper_sample_count > amplitudes.shape[1]:
            raise ValueError(
                f"taper_sample_count cannot exceed the record's {amplitudes.shape[1]} samples. Got "
                f"{taper_sample_count}."
            )
        window = 0.5 * (1 + np.cos(np.linspace(0, np.pi, taper_sample_count)))
        amplitudes[:, -taper_sample_count:] *= window

    amplitudes = np.pad(amplitudes, ((0, 0), (0, sample_count)), mode="constant")
    first_s = float(stream.times_s[0]) if stream.sample_count else 0.0
    times_s = first_s + np.arange(amplitudes.shape[1]) / stream.sampling_frequency_hz
    return stream.replace(amplitudes=amplitudes, times_s=times_s)
