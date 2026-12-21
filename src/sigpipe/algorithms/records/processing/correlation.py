"""Every trace cross-correlated with a virtual source's; call correlate_cross, or
correlate_active_shot for a shot off the profile's end, on the receiver nearest it."""

from typing import Literal

import numpy as np
from scipy.fft import irfft, rfft
from scipy.fftpack import next_fast_len

from sigpipe.algorithms.records.processing.flipping import flip
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.records.stream import FlipAxis, Stream


def correlate_cross(
    stream: Stream,
    virtual_source_index: int,
    part: Literal["causal", "acausal", "both"] = "both",
) -> list[Stream]:
    """Every trace of `stream` cross-correlated with the trace at `virtual_source_index` (as
    Python indexes them: from the last where negative), as records of that receiver as the
    source: the causal lags, the acausal ones, or both, the causal first."""
    trace_count = stream.trace_count
    if not (-trace_count <= virtual_source_index < trace_count):
        raise ValueError(
            f"virtual_source_index must be from {-trace_count} to {trace_count - 1} (the record "
            f"has {trace_count} traces). Got {virtual_source_index}."
        )
    if part not in ("causal", "acausal", "both"):
        raise ValueError(f"part must be 'causal', 'acausal' or 'both'. Got {part!r}.")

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

    acquisition = stream.acquisition
    if acquisition is not None:
        acquisition = type(acquisition)(
            source=acquisition.receivers[virtual_source_index], receivers=acquisition.receivers
        )
    times_s = np.arange(sample_count) / stream.sampling_frequency_hz
    lags = {"causal": (causal,), "acausal": (acausal,), "both": (causal, acausal)}[part]
    return [
        Stream(
            amplitudes=amplitudes,
            times_s=times_s,
            sampling_frequency_hz=stream.sampling_frequency_hz,
            acquisition=acquisition,
        )
        for amplitudes in lags
    ]


def correlate_active_shot(stream: Stream) -> Stream | None:
    """`stream`, a shot's gather, cross-correlated on its receiver nearest the shot, its causal
    lags, on its true geometry: that receiver the source, its traces from it outwards, each on
    its own receiver (a shot right of the profile correlated on its last receiver, the gather then
    flipped in space with its receivers), so each trace's offset is its distance from the virtual
    source along the ground. A shot inside the profile gives None."""
    acquisition = known_acquisition(stream.acquisition)
    source, receivers = acquisition.source, acquisition.receivers
    if source.x_m <= receivers[0].x_m:
        return correlate_cross(stream, virtual_source_index=0, part="causal")[0]
    if source.x_m >= receivers[-1].x_m:
        correlated = correlate_cross(stream, virtual_source_index=-1, part="causal")[0]
        return flip(correlated, axis=FlipAxis.SPACE, flip_acquisition=True)
    return None
