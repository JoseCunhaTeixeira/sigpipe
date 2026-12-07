from typing import Literal

import numpy as np
from scipy.fft import irfft, rfft
from scipy.fftpack import next_fast_len

from sigpipe.objects.stream import Stream


def correlate_cross(
    stream: Stream,
    virtual_source_index: int,
    part: Literal["causal", "acausal", "both"] = "both",
) -> tuple[Stream] | tuple[Stream, Stream]:
    """Every trace of `stream` cross-correlated with the trace at `virtual_source_index`, as
    records of that receiver as the source: the causal lags, the acausal ones, or both."""
    if not (-1 <= virtual_source_index < stream.trace_count):
        raise ValueError(
            f"virtual_source_index {virtual_source_index} outside [0, {stream.trace_count - 1}]"
        )

    if part.lower() not in {"causal", "acausal", "both"}:
        raise ValueError(f"part must be 'causal', 'acausal' or 'both, got {part.lower()!r}")

    times = np.arange(stream.sample_count) / stream.sampling_frequency
    # Every trace against the virtual source's at once, through their spectra: scipy's
    # correlate(trace, source, "full") at each lag, the causal lags 0 to sample_count-1 and the
    # acausal 0 to -(sample_count-1), padded so that no lag wraps onto another.
    sample_count = stream.sample_count
    fft_length = next_fast_len(2 * sample_count - 1)
    spectra = np.asarray(rfft(np.asarray(stream.amplitudes, dtype=float), n=fft_length, axis=1))
    source_spectrum = np.conj(spectra[virtual_source_index])[None, :]
    full = np.asarray(irfft(spectra * source_spectrum, n=fft_length, axis=1))
    causal = full[:, :sample_count]
    acausal = np.concatenate((full[:, :1], full[:, : fft_length - sample_count : -1]), axis=1)

    acquisition = type(stream.acquisition)(
        source=stream.acquisition.receivers[virtual_source_index],
        receivers=stream.acquisition.receivers,
    )

    if part.lower() == "causal":
        return (
            Stream(
                amplitudes=causal,
                times=times,
                sampling_frequency=stream.sampling_frequency,
                acquisition=acquisition,
            ),
        )
    if part.lower() == "acausal":
        return (
            Stream(
                amplitudes=acausal,
                times=times,
                sampling_frequency=stream.sampling_frequency,
                acquisition=acquisition,
            ),
        )
    return Stream(
        amplitudes=causal,
        times=times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=acquisition,
    ), Stream(
        amplitudes=acausal,
        times=times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=acquisition,
    )
