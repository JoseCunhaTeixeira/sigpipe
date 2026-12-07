import numpy as np

from sigpipe.objects.stream import Stream


def stack_root(
    streams: list[Stream],
    *,
    n: int = 2,
) -> Stream:
    ref_shot = streams[0]
    ref_nx = ref_shot.trace_count
    ref_nt = ref_shot.sample_count
    if any(s.trace_count != ref_nx or s.sample_count != ref_nt for s in streams):
        raise ValueError("Inconsistent Stream dimensions")
    cube = np.stack([s.amplitudes for s in streams], axis=0)
    out_xt = np.zeros((ref_shot.trace_count, ref_shot.sample_count))
    for i_receiver in range(ref_shot.trace_count):
        out_xt[i_receiver, :] = rs(
            amplitudes=cube[:, i_receiver, :],
            n=n,
        )
    return Stream(
        amplitudes=out_xt,
        times=ref_shot.times,
        sampling_frequency=ref_shot.sampling_frequency,
        acquisition=ref_shot.acquisition,
    )


def rs(
    amplitudes: np.ndarray,
    *,
    n: int = 2,
) -> np.ndarray:
    """nth-root stack according to Schimmel and Paulssen (1997)."""
    if not isinstance(amplitudes, np.ndarray) or amplitudes.ndim != 2:
        raise TypeError("amplitudes must be a 2D numpy array: [trace, sample]")
    if n < 1:
        msg = f"n {n} must be greater or equal to 1"
        raise ValueError(msg)
    r = np.mean(np.sign(amplitudes) * np.abs(amplitudes) ** (1 / n), axis=0)
    return np.asarray(np.sign(r) * np.abs(r) ** n, dtype=amplitudes.dtype)
