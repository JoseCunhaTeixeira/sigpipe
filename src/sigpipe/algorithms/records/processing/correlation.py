"""Every trace cross-correlated with a virtual source's; call correlate_cross, or
correlate_active_shot for a shot off the line's end, seen from its first receiver."""

from typing import Literal

import numpy as np
from scipy.fft import irfft, rfft
from scipy.fftpack import next_fast_len

from sigpipe.algorithms.records.processing.flipping import FlipAxis, flip
from sigpipe.objects.records.stream import Stream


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

    times_s = np.arange(stream.sample_count) / stream.sampling_frequency_hz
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
                times_s=times_s,
                sampling_frequency_hz=stream.sampling_frequency_hz,
                acquisition=acquisition,
            ),
        )
    if part.lower() == "acausal":
        return (
            Stream(
                amplitudes=acausal,
                times_s=times_s,
                sampling_frequency_hz=stream.sampling_frequency_hz,
                acquisition=acquisition,
            ),
        )
    return Stream(
        amplitudes=causal,
        times_s=times_s,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        acquisition=acquisition,
    ), Stream(
        amplitudes=acausal,
        times_s=times_s,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        acquisition=acquisition,
    )


def correlate_active_shot(stream: Stream) -> Stream | None:
    """`stream`, a shot's gather, cross-correlated on its receiver nearest the shot, its causal
    lags, seen from its first receiver: a shot left of the line on its first receiver, one right
    of it on its last, that gather then flipped in space. A shot inside the line gives None."""
    source, receivers = stream.acquisition.source, stream.acquisition.receivers
    if source.x_m <= receivers[0].x_m:
        return correlate_cross(stream, virtual_source_index=0, part="causal")[0]
    if source.x_m >= receivers[-1].x_m:
        correlated = correlate_cross(stream, virtual_source_index=-1, part="causal")[0]
        flipped = flip(correlated, axis=FlipAxis.SPACE, flip_acquisition=False)
        return seen_from_first_receiver(flipped)
    return None


def seen_from_first_receiver(stream: Stream) -> Stream:
    """A gather correlated on its last receiver, then flipped in space: its zero-lag trace, the
    virtual source, is now its first, so its offsets count from the first receiver. The flip
    keeps the receivers in place, which is exact for evenly spaced receivers."""
    receivers = stream.acquisition.receivers
    acquisition = type(stream.acquisition)(source=receivers[0], receivers=receivers)
    return stream.replace(acquisition=acquisition)
