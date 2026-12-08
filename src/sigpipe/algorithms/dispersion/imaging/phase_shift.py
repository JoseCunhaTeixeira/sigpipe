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
    min_frequency: float,
    max_frequency: float,
    min_velocity: float,
    max_velocity: float,
    velocity_count: int = 1_000,
) -> DispersionImage:
    """The phase velocity image of `stream`'s records, of the `wave_type` waves they hold
    (phase_shift)."""
    if stream.acquisition.is_unknown:
        raise ValueError("dispersion has unknown acquisition")
    frequencies, velocities, energies = phase_shift(
        amplitudes=stream.amplitudes,
        sampling_frequency=stream.sampling_frequency,
        offsets=stream.acquisition.offsets,
        min_frequency=min_frequency,
        max_frequency=max_frequency,
        min_velocity=min_velocity,
        max_velocity=max_velocity,
        velocity_count=velocity_count,
    )
    return DispersionImage(
        energies=energies,
        frequencies=frequencies,
        velocities=velocities,
        wave_type=wave_type,
        velocity_type="phase",
        acquisition=stream.acquisition,
    )


def phase_shift(
    amplitudes: np.ndarray,
    sampling_frequency: float,
    offsets: np.ndarray,
    *,
    min_frequency: float,
    max_frequency: float,
    min_velocity: float,
    max_velocity: float,
    velocity_count: int = 1_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phase-shift transform: the phase velocity by frequency energies of `amplitudes`
    [trace, sample], by a delay and sum according to Park et al. (1998), between
    `min_frequency` and `max_frequency` and over `velocity_count` velocities from `min_velocity`
    to `max_velocity`; its frequencies, velocities and energies.

    The delay and sum runs in sigpipe-core (Rust, core/src/phase_shift.rs), the spectra's
    normalization here.
    """
    if not isinstance(amplitudes, np.ndarray) or amplitudes.ndim != 2:
        raise TypeError("amplitudes must be a 2D numpy array [trace, sample]")
    trace_count, sample_count = amplitudes.shape
    if not isinstance(offsets, np.ndarray) or offsets.ndim != 1 or offsets.size != trace_count:
        raise ValueError("offsets must be a 1D array with one offset a trace")
    if sampling_frequency <= 0:
        raise ValueError(f"requires sampling_frequency > 0 Hz, got {sampling_frequency} Hz")
    if not (0 <= min_frequency < max_frequency):
        raise ValueError(
            "requires 0 Hz <= min_frequency < max_frequency, "
            f"got {min_frequency} Hz and {max_frequency} Hz"
        )
    if not (min_velocity < max_velocity):
        raise ValueError(
            "requires 0 <= min_velocity < max_velocity, "
            f"got {min_velocity} m/s and {max_velocity} m/s"
        )
    if velocity_count <= 0:
        raise ValueError(f"requires velocity_count > 0, got {velocity_count}")

    # Compensate the geometrical attenuation sqrt(r).
    amplitudes = amplitudes * np.sqrt(offsets[:, None])

    spectra = np.array(rfft(amplitudes, axis=1, n=sample_count), dtype=np.complex64)
    frequencies = fft_frequencies(sample_count=sample_count, sampling_frequency=sampling_frequency)
    if max_frequency > frequencies[-1]:
        warnings.warn(
            f"max_frequency ({max_frequency} Hz) exceeds Nyquist frequency ({frequencies[-1]} Hz). "
            f"max_frequency will be clamped to the Nyquist frequency ({frequencies[-1]} Hz).",
            UserWarning,
            stacklevel=2,
        )
    in_band = (frequencies >= min_frequency) & (frequencies <= max_frequency)
    if not np.any(in_band):
        raise ValueError(
            f"no frequencies found in the requested band ({min_frequency} to {max_frequency} Hz)"
        )
    frequencies = frequencies[in_band]
    spectra = spectra[:, in_band]
    velocities = np.linspace(min_velocity, max_velocity, velocity_count)
    if velocities.size == 0:
        raise ValueError("velocity range produced an empty array")
    # Each bin taken to its phase (a bin exactly 0 to 0): the records' unit changes nothing.
    magnitudes = np.abs(spectra)
    phases = np.ascontiguousarray(
        np.divide(spectra, magnitudes, out=np.zeros_like(spectra), where=magnitudes > 0),
        dtype=np.complex64,
    )
    grid = regular_grid(offsets)
    if grid is None:
        energies = sigpipe_core.phase_shift_at_offsets(phases, frequencies, velocities, offsets)
    else:
        # The same sum by Horner's rule over the grid's steps (an empty step holds no trace):
        # two exponentials a frequency and velocity, where the sum takes one a trace.
        steps, first_offset, step = grid
        held = np.zeros((int(steps.max()) + 1, len(frequencies)), dtype=np.complex128)
        np.add.at(held, steps, phases)
        energies = sigpipe_core.phase_shift_on_grid(
            held, frequencies, velocities, first_offset, step
        )
    return frequencies, velocities, energies / len(np.unique(offsets))


def regular_grid(
    offsets: np.ndarray, most_steps: int = 4
) -> tuple[np.ndarray, float, float] | None:
    """`offsets` as steps of a regular grid: each one's step from the nearest, the nearest and
    the step, when every offset lies on it (two may share a step, a step may hold none) within
    `most_steps` times as many steps as offsets; None otherwise."""
    distinct = np.unique(offsets)
    first_offset = float(distinct[0])
    if distinct.size == 1:
        return np.zeros(offsets.size, dtype=int), first_offset, 1.0
    step = float(np.diff(distinct).min())
    steps = np.rint((offsets - first_offset) / step).astype(int)
    if steps.max() + 1 > most_steps * offsets.size:
        return None
    tolerance = 1e-6 * max(1.0, abs(first_offset) + step)
    if not np.allclose(first_offset + steps * step, offsets, rtol=0.0, atol=tolerance):
        return None
    return steps, first_offset, step


def fft_frequencies(sample_count: int, sampling_frequency: float) -> np.ndarray:
    """The frequencies of a real FFT of `sample_count` samples taken at `sampling_frequency`."""
    if sample_count <= 0:
        raise ValueError(f"requires sample_count > 0, got {sample_count}")
    if sampling_frequency <= 0:
        raise ValueError(f"requires sampling_frequency > 0 Hz, got {sampling_frequency} Hz")
    return np.asarray(rfftfreq(n=sample_count, d=1 / sampling_frequency))
