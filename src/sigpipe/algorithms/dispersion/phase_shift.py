import warnings

import numpy as np
import sigpipe_core
from scipy.fft import rfft, rfftfreq

from sigpipe.objects.dispersion import DispersionImage, WaveType
from sigpipe.objects.stream import Stream


def dispersion_phase_shift(
    stream: Stream,
    *,
    wave_type: WaveType,
    fmin: float,
    fmax: float,
    vmin: float,
    vmax: float,
    nv: int = 1_000,
) -> DispersionImage:
    """The phase velocity image of `stream`'s records, of the `wave_type` waves they hold
    (phase_shift)."""
    if stream.acquisition.is_unknown:
        raise ValueError("dispersion has unknown acquisition")
    fs, vs, fv_map = phase_shift(
        amplitudes=stream.amplitudes,
        sampling_frequency=stream.sampling_frequency,
        offsets=stream.acquisition.offsets,
        fmin=fmin,
        fmax=fmax,
        vmin=vmin,
        vmax=vmax,
        nv=nv,
    )
    return DispersionImage(
        energies=fv_map,
        frequencies=fs,
        velocities=vs,
        wave_type=wave_type,
        velocity_type="phase",
        acquisition=stream.acquisition,
    )


def phase_shift(
    amplitudes: np.ndarray,
    sampling_frequency: float,
    offsets: np.ndarray,
    *,
    fmin: float,
    fmax: float,
    vmin: float,
    vmax: float,
    nv: int = 1_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phase-shift transform.

    Computes phase-velocity versus frequency energy map
    using a delay and sum technique according to Park et al. (1998).

    The delay and sum runs in sigpipe-core (Rust, core/src/phase_shift.rs), the spectra's
    normalization here.
    """
    if not isinstance(amplitudes, np.ndarray) or amplitudes.ndim != 2:
        raise TypeError("amplitudes must be a 2D numpy array [trace, sample]")
    nx, nt = amplitudes.shape
    if not isinstance(offsets, np.ndarray) or offsets.ndim != 1 or offsets.size != nx:
        raise ValueError("offsets must be a 1D array with length nx")
    if sampling_frequency <= 0:
        raise ValueError(f"requires sampling_frequency > 0 Hz, got {sampling_frequency} Hz")
    if not (0 <= fmin < fmax):
        raise ValueError(f"requires 0 Hz <= fmin < fmax, got {fmin} Hz and {fmax} Hz")
    if not (vmin < vmax):
        raise ValueError(f"requires 0 <= vmin < vmax, got {vmin} m/s and {vmax} m/s")
    if nv <= 0:
        raise ValueError(f"requires nv > 0, got {nv}")

    amplitudes = amplitudes * np.sqrt(
        offsets[:, None]
    )  # Compensate geometrical attenuation sqrt(r)

    xf = np.array(rfft(amplitudes, axis=1, n=nt), dtype=np.complex64)
    fs = compute_frequency_vector(nt=nt, sampling_frequency=sampling_frequency)
    if fmax > fs[-1]:
        warnings.warn(
            f"fmax ({fmax} Hz) exceeds Nyquist frequency ({fs[-1]} Hz). "
            f"fmax will be clamped to the Nyquist frequency ({fs[-1]} Hz).",
            UserWarning,
            stacklevel=2,
        )
    mask = (fs >= fmin) & (fs <= fmax)
    if not np.any(mask):
        raise ValueError(f"no frequencies found in the requested band ({fmin} to {fmax} Hz)")
    fs = fs[mask]
    xf = xf[:, mask]
    vs = np.linspace(vmin, vmax, nv)
    if vs.size == 0:
        raise ValueError("velocity range produced an empty array")
    # Each bin taken to its phase (a bin exactly 0 to 0): the records' unit changes nothing.
    magnitudes = np.abs(xf)
    xf_norm = np.ascontiguousarray(
        np.divide(xf, magnitudes, out=np.zeros_like(xf), where=magnitudes > 0),
        dtype=np.complex64,
    )
    grid = regular_grid(offsets)
    if grid is None:
        energies = sigpipe_core.phase_shift_at_offsets(xf_norm, fs, vs, offsets)
    else:
        # The same sum by Horner's rule over the grid's steps (an empty step holds no trace):
        # two exponentials a frequency and velocity, where the sum takes one a trace.
        steps, x0, dx = grid
        held = np.zeros((int(steps.max()) + 1, len(fs)), dtype=np.complex128)
        np.add.at(held, steps, xf_norm)
        energies = sigpipe_core.phase_shift_on_grid(held, fs, vs, x0, dx)
    return fs, vs, energies / len(np.unique(offsets))


def regular_grid(
    offsets: np.ndarray, most_steps: int = 4
) -> tuple[np.ndarray, float, float] | None:
    """`offsets` as steps of a regular grid: each one's step from the nearest, the nearest and
    the step, when every offset lies on it (two may share a step, a step may hold none) within
    `most_steps` times as many steps as offsets; None otherwise."""
    distinct = np.unique(offsets)
    x0 = float(distinct[0])
    if distinct.size == 1:
        return np.zeros(offsets.size, dtype=int), x0, 1.0
    dx = float(np.diff(distinct).min())
    steps = np.rint((offsets - x0) / dx).astype(int)
    if steps.max() + 1 > most_steps * offsets.size:
        return None
    if not np.allclose(x0 + steps * dx, offsets, rtol=0.0, atol=1e-6 * max(1.0, abs(x0) + dx)):
        return None
    return steps, x0, dx


def compute_frequency_vector(nt: int, sampling_frequency: float) -> np.ndarray:
    if nt <= 0:
        raise ValueError(f"requires nt > 0, got {nt}")
    if sampling_frequency <= 0:
        raise ValueError(f"requires sampling_frequency > 0 Hz, got {sampling_frequency} Hz")
    return np.asarray(rfftfreq(n=nt, d=1 / sampling_frequency))
