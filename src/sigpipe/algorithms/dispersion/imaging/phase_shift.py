"""A window's phase velocity image, by the phase shift (Park et al., 1998); call
dispersion_phase_shift."""

import warnings

import numpy as np
import sigpipe_core
from scipy.fft import rfft, rfftfreq

from sigpipe.objects.dispersion.dispersion import DispersionImage, WaveType
from sigpipe.objects.records.stream import Stream


def dispersion_phase_shift(
    stream: Stream,
    *,
    wave_type: WaveType,
    min_frequency_hz: float,
    max_frequency_hz: float,
    min_velocity_m_per_s: float,
    max_velocity_m_per_s: float,
    velocity_count: int = 1_000,
) -> DispersionImage:
    """The phase velocity image of `stream`'s records, of the `wave_type` waves they hold
    (phase_shift)."""
    if stream.acquisition.is_unknown:
        raise ValueError("dispersion has unknown acquisition")
    frequencies_hz, velocities_m_per_s, energies = phase_shift(
        amplitudes=stream.amplitudes,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        offsets_m=stream.acquisition.offsets_m,
        min_frequency_hz=min_frequency_hz,
        max_frequency_hz=max_frequency_hz,
        min_velocity_m_per_s=min_velocity_m_per_s,
        max_velocity_m_per_s=max_velocity_m_per_s,
        velocity_count=velocity_count,
    )
    return DispersionImage(
        energies=energies,
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=velocities_m_per_s,
        wave_type=wave_type,
        velocity_type="phase",
        acquisition=stream.acquisition,
    )


def phase_shift(
    amplitudes: np.ndarray,
    sampling_frequency_hz: float,
    offsets_m: np.ndarray,
    *,
    min_frequency_hz: float,
    max_frequency_hz: float,
    min_velocity_m_per_s: float,
    max_velocity_m_per_s: float,
    velocity_count: int = 1_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phase-shift transform: the phase velocity by frequency energies of `amplitudes`
    [trace, sample], by a delay and sum according to Park et al. (1998), between
    `min_frequency_hz` and `max_frequency_hz` and over `velocity_count` velocities from
    `min_velocity_m_per_s` to `max_velocity_m_per_s`; its frequencies, velocities and energies.

    The delay and sum runs in sigpipe-core (Rust, core/src/phase_shift.rs), the spectra's
    normalization here.
    """
    if not isinstance(amplitudes, np.ndarray) or amplitudes.ndim != 2:
        raise TypeError("amplitudes must be a 2D numpy array [trace, sample]")
    trace_count, sample_count = amplitudes.shape
    if (
        not isinstance(offsets_m, np.ndarray)
        or offsets_m.ndim != 1
        or offsets_m.size != trace_count
    ):
        raise ValueError("offsets_m must be a 1D array with one offset a trace")
    if sampling_frequency_hz <= 0:
        raise ValueError(f"requires sampling_frequency_hz > 0 Hz, got {sampling_frequency_hz} Hz")
    if not (0 <= min_frequency_hz < max_frequency_hz):
        raise ValueError(
            "requires 0 Hz <= min_frequency_hz < max_frequency_hz, "
            f"got {min_frequency_hz} Hz and {max_frequency_hz} Hz"
        )
    if not (min_velocity_m_per_s < max_velocity_m_per_s):
        raise ValueError(
            "requires 0 <= min_velocity_m_per_s < max_velocity_m_per_s, "
            f"got {min_velocity_m_per_s} m/s and {max_velocity_m_per_s} m/s"
        )
    if velocity_count <= 0:
        raise ValueError(f"requires velocity_count > 0, got {velocity_count}")

    # Compensate the geometrical attenuation sqrt(r).
    amplitudes = amplitudes * np.sqrt(offsets_m[:, None])

    spectra = np.array(rfft(amplitudes, axis=1, n=sample_count), dtype=np.complex64)
    frequencies_hz = fft_frequencies(
        sample_count=sample_count, sampling_frequency_hz=sampling_frequency_hz
    )
    if max_frequency_hz > frequencies_hz[-1]:
        warnings.warn(
            f"max_frequency_hz ({max_frequency_hz} Hz) exceeds Nyquist frequency "
            f"({frequencies_hz[-1]} Hz). "
            f"max_frequency_hz will be clamped to the Nyquist frequency ({frequencies_hz[-1]} Hz).",
            UserWarning,
            stacklevel=2,
        )
    in_band = (frequencies_hz >= min_frequency_hz) & (frequencies_hz <= max_frequency_hz)
    if not np.any(in_band):
        raise ValueError(
            f"no frequencies found in the requested band ({min_frequency_hz} to "
            f"{max_frequency_hz} Hz)"
        )
    frequencies_hz = frequencies_hz[in_band]
    spectra = spectra[:, in_band]
    velocities_m_per_s = np.linspace(min_velocity_m_per_s, max_velocity_m_per_s, velocity_count)
    if velocities_m_per_s.size == 0:
        raise ValueError("velocity_m_per_s range produced an empty array")
    # Each bin taken to its phase (a bin exactly 0 to 0): the records' unit changes nothing.
    magnitudes = np.abs(spectra)
    phases = np.ascontiguousarray(
        np.divide(spectra, magnitudes, out=np.zeros_like(spectra), where=magnitudes > 0),
        dtype=np.complex64,
    )
    grid = regular_grid(offsets_m)
    if grid is None:
        energies = sigpipe_core.phase_shift_at_offsets(
            phases, frequencies_hz, velocities_m_per_s, offsets_m
        )
    else:
        # The same sum by Horner's rule over the grid's steps (an empty step holds no trace):
        # two exponentials a frequency and velocity, where the sum takes one a trace.
        steps, first_offset_m, step_m = grid
        held = np.zeros((int(steps.max()) + 1, len(frequencies_hz)), dtype=np.complex128)
        np.add.at(held, steps, phases)
        energies = sigpipe_core.phase_shift_on_grid(
            held, frequencies_hz, velocities_m_per_s, first_offset_m, step_m
        )
    return frequencies_hz, velocities_m_per_s, energies / len(np.unique(offsets_m))


def regular_grid(
    offsets_m: np.ndarray, most_steps: int = 4
) -> tuple[np.ndarray, float, float] | None:
    """`offsets_m` as steps of a regular grid: each one's step from the nearest, the nearest and
    the step, when every offset lies on it (two may share a step, a step may hold none) within
    `most_steps` times as many steps as offsets; None otherwise."""
    distinct_m = np.unique(offsets_m)
    first_offset_m = float(distinct_m[0])
    if distinct_m.size == 1:
        return np.zeros(offsets_m.size, dtype=int), first_offset_m, 1.0
    step_m = float(np.diff(distinct_m).min())
    steps = np.rint((offsets_m - first_offset_m) / step_m).astype(int)
    if steps.max() + 1 > most_steps * offsets_m.size:
        return None
    tolerance_m = 1e-6 * max(1.0, abs(first_offset_m) + step_m)
    if not np.allclose(first_offset_m + steps * step_m, offsets_m, rtol=0.0, atol=tolerance_m):
        return None
    return steps, first_offset_m, step_m


def fft_frequencies(sample_count: int, sampling_frequency_hz: float) -> np.ndarray:
    """The frequencies of a real FFT of `sample_count` samples taken at `sampling_frequency_hz`."""
    if sample_count <= 0:
        raise ValueError(f"requires sample_count > 0, got {sample_count}")
    if sampling_frequency_hz <= 0:
        raise ValueError(f"requires sampling_frequency_hz > 0 Hz, got {sampling_frequency_hz} Hz")
    return np.asarray(rfftfreq(n=sample_count, d=1 / sampling_frequency_hz))
