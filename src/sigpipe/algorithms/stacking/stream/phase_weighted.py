from collections.abc import Sequence

import numpy as np
from scipy.fft import next_fast_len
from scipy.signal import hilbert

from sigpipe.objects.stream import Stream


def stack_phase_weighted(
    streams: list[Stream],
    *,
    nu: int = 2,
) -> Stream:
    """The streams' phase-weighted stack, receiver by receiver (pws)."""
    return stack_phase_weighted_given(streams, None, nu=nu)


def stack_phase_weighted_given(
    streams: Sequence[Stream],
    phases: Sequence[np.ndarray] | None,
    *,
    nu: int = 2,
) -> Stream:
    """stack_phase_weighted with each stream's instantaneous phase given (instantaneous_phase of
    its xt), when made before, as for stacks of the same streams kept in several ways; None: each
    measured. Not a stacking method: the stages' parameters are its signature's."""
    ref_shot = streams[0]
    ref_nx = ref_shot.trace_count
    ref_nt = ref_shot.sample_count
    if any(s.trace_count != ref_nx or s.sample_count != ref_nt for s in streams):
        raise ValueError("Inconsistent Stream dimensions")
    if phases is not None and len(phases) != len(streams):
        raise ValueError(f"requires one phase a stream, got {len(phases)} for {len(streams)}")
    cube = np.stack([s.amplitudes for s in streams], axis=0)
    phase_cube = np.stack(phases, axis=0) if phases is not None else None
    out_xt = np.zeros((ref_shot.trace_count, ref_shot.sample_count))
    for i_receiver in range(ref_shot.trace_count):
        out_xt[i_receiver, :] = pws(
            amplitudes=cube[:, i_receiver, :],
            nu=nu,
            phase=phase_cube[:, i_receiver, :] if phase_cube is not None else None,
        )
    return Stream(
        amplitudes=out_xt,
        times=ref_shot.times,
        sampling_frequency=ref_shot.sampling_frequency,
        acquisition=ref_shot.acquisition,
    )


def instantaneous_phase(xt: np.ndarray) -> np.ndarray:
    """The instantaneous phase of each row of `xt` (a stream's traces, or a trace's streams): its
    analytic signal over its magnitude (a sample exactly 0 to 0), as pws weighs it, whatever the
    records' unit."""
    npts = np.shape(xt)[-1]
    nfft = next_fast_len(npts)
    anal_sig = np.array(hilbert(xt, N=nfft, axis=-1), np.complex64)[..., :npts]
    magnitudes = np.abs(anal_sig)
    return np.divide(anal_sig, magnitudes, out=np.zeros_like(anal_sig), where=magnitudes > 0)


def pws(
    amplitudes: np.ndarray,
    *,
    nu: int = 2,
    phase: np.ndarray | None = None,
) -> np.ndarray:
    """Phase-weighted stack according to Schimmel and Paulssen (1997); `phase`: the instantaneous
    phase of `amplitudes`'s rows, when made before."""
    if not isinstance(amplitudes, np.ndarray) or amplitudes.ndim != 2:
        raise TypeError("amplitudes must be a 2D numpy array: [trace, sample]")
    if nu < 0:
        msg = f"nu {nu} must be greater or equal to 0"
        raise ValueError(msg)
    instant_phase = instantaneous_phase(amplitudes) if phase is None else phase
    phase_stack = np.abs(np.mean(instant_phase, axis=0)) ** nu
    return np.asarray(np.mean(amplitudes, axis=0) * phase_stack, dtype=amplitudes.dtype)
