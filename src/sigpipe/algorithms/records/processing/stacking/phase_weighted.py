"""Records stacked into one: their mean weighted by their phases' coherence (Schimmel and Paulssen, 1997); call
stack_phase_weighted, or stack_phase_weighted_given with the phases made before."""

from collections.abc import Sequence

import numpy as np
from scipy.fft import next_fast_len
from scipy.signal import hilbert

from sigpipe.objects.records.stream import Stream


def stack_phase_weighted(
    streams: list[Stream],
    *,
    coherence_power: int = 2,
) -> Stream:
    """The streams' phase-weighted stack, receiver by receiver (phase_weighted_stack)."""
    return stack_phase_weighted_given(streams, None, coherence_power=coherence_power)


def stack_phase_weighted_given(
    streams: Sequence[Stream],
    phases: Sequence[np.ndarray] | None,
    *,
    coherence_power: int = 2,
) -> Stream:
    """stack_phase_weighted with each stream's instantaneous phase given (instantaneous_phase of
    its amplitudes), when made before, as for stacks of the same streams kept in several ways;
    None: each measured. Not a stacking method: the stages' parameters are its signature's."""
    reference = streams[0]
    if any(
        one.trace_count != reference.trace_count or one.sample_count != reference.sample_count
        for one in streams
    ):
        raise ValueError("Inconsistent Stream dimensions")
    if phases is not None and len(phases) != len(streams):
        raise ValueError(f"requires one phase a stream, got {len(phases)} for {len(streams)}")
    cube = np.stack([one.amplitudes for one in streams], axis=0)
    phase_cube = np.stack(phases, axis=0) if phases is not None else None
    stacked = np.zeros((reference.trace_count, reference.sample_count))
    for trace in range(reference.trace_count):
        stacked[trace, :] = phase_weighted_stack(
            amplitudes=cube[:, trace, :],
            coherence_power=coherence_power,
            phase=phase_cube[:, trace, :] if phase_cube is not None else None,
        )
    return Stream(
        amplitudes=stacked,
        times_s=reference.times_s,
        sampling_frequency_hz=reference.sampling_frequency_hz,
        acquisition=reference.acquisition,
    )


def instantaneous_phase(amplitudes: np.ndarray) -> np.ndarray:
    """The instantaneous phase of each row of `amplitudes` (a stream's traces, or a trace's
    streams): its analytic signal over its magnitude (a sample exactly 0 to 0), as
    phase_weighted_stack weighs it, whatever the records' unit."""
    sample_count = np.shape(amplitudes)[-1]
    fft_length = next_fast_len(sample_count)
    analytic = np.array(hilbert(amplitudes, N=fft_length, axis=-1), np.complex64)
    analytic = analytic[..., :sample_count]
    magnitudes = np.abs(analytic)
    return np.divide(analytic, magnitudes, out=np.zeros_like(analytic), where=magnitudes > 0)


def phase_weighted_stack(
    amplitudes: np.ndarray,
    *,
    coherence_power: int = 2,
    phase: np.ndarray | None = None,
) -> np.ndarray:
    """Phase-weighted stack according to Schimmel and Paulssen (1997): the linear stack of
    `amplitudes` [trace, sample] weighted by its rows' phase coherence to the power
    `coherence_power`; `phase`: the instantaneous phase of the rows, when made before."""
    if not isinstance(amplitudes, np.ndarray) or amplitudes.ndim != 2:
        raise TypeError("amplitudes must be a 2D numpy array: [trace, sample]")
    if coherence_power < 0:
        raise ValueError(f"coherence_power ({coherence_power}) must be greater or equal to 0")
    phases = instantaneous_phase(amplitudes) if phase is None else phase
    coherence = np.abs(np.mean(phases, axis=0)) ** coherence_power
    return np.asarray(np.mean(amplitudes, axis=0) * coherence, dtype=amplitudes.dtype)
