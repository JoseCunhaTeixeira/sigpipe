"""A window's phase velocity image, by the phase shift (Park et al., 1998); call
dispersion_phase_shift."""

import warnings

import numpy as np
import sigpipe_core
from scipy.fft import rfft, rfftfreq

from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.dispersion.dispersion import AXIS_MARGIN_IN_STEPS, DispersionImage, WaveType
from sigpipe.objects.records.stream import Stream

OFFSET_ROUNDING_MARGIN_M = 1e-6
"""How near two offsets are one offset, and an offset 0, in metres: a micrometre, their positions'
rounding (float64's on any coordinates on Earth, float32's on a profile's own), a thousandth of a
survey's millimetre. Offsets within it of a regular grid's steps move no trace's phase, summed on
the grid, by more than 1.3e-4 rad (at 1 kHz and 50 m/s)."""


def summed_traces(offsets_m: np.ndarray) -> np.ndarray:
    """The traces the phase shift sums, a mask over `offsets_m`: those off their source. A trace at
    its source (within OFFSET_ROUNDING_MARGIN_M) has one phase at every velocity and tells none."""
    return np.asarray(offsets_m) > OFFSET_ROUNDING_MARGIN_M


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
    (phase_shift), under its acquisition, at its receivers' middle. ValueError where its receivers
    are not known."""
    acquisition = known_acquisition(stream.acquisition)
    frequencies_hz, velocities_m_per_s, energies = phase_shift(
        amplitudes=stream.amplitudes,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        offsets_m=acquisition.offsets_m,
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
        acquisition=acquisition,
        position=acquisition.mid_position_m,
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

    The traces off their source are summed (summed_traces), each bin taken to its phase, and each
    frequency's sum divided by the phases it holds: a plane wave's image tops at 1, whatever
    traces share an offset or hold none (dead). The delay and sum runs in sigpipe-core (Rust,
    core/src/phase_shift.rs), the spectra's normalization here. ValueError for a gather with no
    trace off its source.
    """
    if not isinstance(amplitudes, np.ndarray) or amplitudes.ndim != 2:
        raise TypeError("amplitudes must be a 2D numpy array [trace, sample]")
    trace_count, sample_count = amplitudes.shape
    if (
        not isinstance(offsets_m, np.ndarray)
        or offsets_m.ndim != 1
        or offsets_m.size != trace_count
    ):
        raise ValueError("offsets_m must be a 1D array with one offset per trace")
    if sampling_frequency_hz <= 0:
        raise ValueError(f"Needs sampling_frequency_hz > 0 Hz. Got {sampling_frequency_hz} Hz.")
    if not (0 <= min_frequency_hz < max_frequency_hz):
        raise ValueError(
            f"Needs 0 Hz <= min_frequency_hz < max_frequency_hz. Got {min_frequency_hz} Hz and "
            f"{max_frequency_hz} Hz."
        )
    if not (min_velocity_m_per_s < max_velocity_m_per_s):
        raise ValueError(
            f"Needs 0 <= min_velocity_m_per_s < max_velocity_m_per_s. Got {min_velocity_m_per_s} "
            f"m/s and {max_velocity_m_per_s} m/s."
        )
    if velocity_count <= 0:
        raise ValueError(f"Needs velocity_count > 0. Got {velocity_count}.")
    summed = summed_traces(offsets_m)
    if not summed.any():
        raise ValueError(
            "No trace is away from its source. A trace at its source has one phase at every "
            "velocity."
        )
    amplitudes, offsets_m = amplitudes[summed], offsets_m[summed]

    spectra = np.array(rfft(amplitudes, axis=1, n=sample_count), dtype=np.complex64)
    frequencies_hz = fft_frequencies(
        sample_count=sample_count, sampling_frequency_hz=sampling_frequency_hz
    )
    # A frequency within AXIS_MARGIN_IN_STEPS of a band's edge is on it.
    margin_hz = AXIS_MARGIN_IN_STEPS * sampling_frequency_hz / sample_count
    if max_frequency_hz > frequencies_hz[-1] + margin_hz:
        warnings.warn(
            f"max_frequency_hz ({max_frequency_hz} Hz) is past the records' top frequency "
            f"({frequencies_hz[-1]:g} Hz, their spectrum's last: the Nyquist frequency for an even "
            "sample count, below it for an odd one): the image stops there",
            UserWarning,
            stacklevel=2,
        )
    in_band = (frequencies_hz >= min_frequency_hz - margin_hz) & (
        frequencies_hz <= max_frequency_hz + margin_hz
    )
    if not np.any(in_band):
        raise ValueError(
            f"No frequency lies in the requested band, {min_frequency_hz} to {max_frequency_hz} Hz."
        )
    frequencies_hz = frequencies_hz[in_band]
    spectra = spectra[:, in_band]
    velocities_m_per_s = np.linspace(min_velocity_m_per_s, max_velocity_m_per_s, velocity_count)
    # Each bin taken to its phase: the records' unit changes nothing. A bin of no energy at all
    # (a dead trace's: zeros, kept zeros through the processing) holds no phase, and is not counted.
    magnitudes = np.abs(spectra)
    with_phase = magnitudes > 0
    phases = np.ascontiguousarray(
        np.divide(spectra, magnitudes, out=np.zeros_like(spectra), where=with_phase),
        dtype=np.complex64,
    )
    phase_counts = np.count_nonzero(with_phase, axis=0)[:, None]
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
    mean_energies = np.divide(
        energies, phase_counts, out=np.zeros_like(energies), where=phase_counts > 0
    )
    return frequencies_hz, velocities_m_per_s, mean_energies


def regular_grid(
    offsets_m: np.ndarray, most_steps: int = 4
) -> tuple[np.ndarray, float, float] | None:
    """`offsets_m` as steps of a regular grid: each one's step from the nearest, the nearest and
    the step, when every offset lies on it within OFFSET_ROUNDING_MARGIN_M (two may share a step,
    a step may hold none) within `most_steps` times as many steps as offsets; None otherwise."""
    ordered_m = np.sort(offsets_m)
    distinct_m = ordered_m[np.concatenate(([True], np.diff(ordered_m) > OFFSET_ROUNDING_MARGIN_M))]
    first_offset_m = float(distinct_m[0])
    if distinct_m.size == 1:
        return np.zeros(offsets_m.size, dtype=int), first_offset_m, 1.0
    step_m = float(np.diff(distinct_m).min())
    steps = np.rint((offsets_m - first_offset_m) / step_m).astype(int)
    if steps.max() + 1 > most_steps * offsets_m.size:
        return None
    if np.max(np.abs(first_offset_m + steps * step_m - offsets_m)) > OFFSET_ROUNDING_MARGIN_M:
        return None
    return steps, first_offset_m, step_m


def fft_frequencies(sample_count: int, sampling_frequency_hz: float) -> np.ndarray:
    """The frequencies of a real FFT of `sample_count` samples taken at `sampling_frequency_hz`."""
    if sample_count <= 0:
        raise ValueError(f"Needs sample_count > 0. Got {sample_count}.")
    if sampling_frequency_hz <= 0:
        raise ValueError(f"Needs sampling_frequency_hz > 0 Hz. Got {sampling_frequency_hz} Hz.")
    return np.asarray(rfftfreq(n=sample_count, d=1 / sampling_frequency_hz))
