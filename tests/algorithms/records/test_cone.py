"""The surface waves' cone on synthetic shots of known velocity, and the energy arriving faster
than it: a refraction planted, measured; none, none measured."""

import numpy as np

from sigpipe.algorithms.records.cone import (
    MIN_TRACE_COUNT,
    fast_fraction,
    peak_velocities_m_per_s,
    surface_wave_cone,
)
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Stream

SAMPLING_FREQUENCY_HZ = 1_000.0
TRACE_COUNT = 24
SPACING_M = 1.0
VELOCITY_M_PER_S = 200.0  # the surface wave's
FREQUENCY_HZ = 20.0  # its wavelet's center
REFRACTION_M_PER_S = 1_200.0  # a head wave's, arriving before it


def _berlage(delays_s: np.ndarray) -> np.ndarray:
    """A causal wavelet starting at a delay of 0, peaking at 1."""
    pulse = np.where(
        delays_s >= 0,
        delays_s
        * np.exp(-2 * FREQUENCY_HZ * delays_s)
        * np.cos(2 * np.pi * FREQUENCY_HZ * delays_s),
        0.0,
    )
    return pulse / (np.exp(-1) / (2 * FREQUENCY_HZ))


def _shot(refraction: float = 0.0, shot_time_s: float = 0.0) -> Stream:
    """A surface wave moving out at VELOCITY_M_PER_S from a source 2 m before the first receiver,
    the shot at `shot_time_s`, over weak noise; with `refraction`, a head wave of that amplitude
    relative to the surface wave, at REFRACTION_M_PER_S."""
    rng = np.random.default_rng(0)
    times_s = np.arange(int(1.0 * SAMPLING_FREQUENCY_HZ)) / SAMPLING_FREQUENCY_HZ
    receivers = tuple(
        Coordinate(x_m=2.0 + index * SPACING_M, y_m=0.0, z_m=0.0) for index in range(TRACE_COUNT)
    )
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0), receivers=receivers
    )
    amplitudes = rng.standard_normal((TRACE_COUNT, times_s.size)) * 0.01
    for index, offset_m in enumerate(acquisition.offsets_m):
        decay = 1 / np.sqrt(offset_m / 2.0)
        delays_s = times_s - shot_time_s - offset_m / VELOCITY_M_PER_S
        refracted_s = times_s - shot_time_s - offset_m / REFRACTION_M_PER_S
        amplitudes[index] += (_berlage(delays_s) + refraction * _berlage(refracted_s)) * decay
    return Stream(
        amplitudes=amplitudes.astype(np.float32),
        times_s=times_s,
        sampling_frequency_hz=SAMPLING_FREQUENCY_HZ,
        acquisition=acquisition,
    )


def test_the_cone_brackets_the_surface_waves_from_their_peaks() -> None:
    velocities_m_per_s = peak_velocities_m_per_s(
        _shot(shot_time_s=0.1), shot_time_s=0.1, min_offset_m=3 * SPACING_M
    )

    cone = surface_wave_cone([velocities_m_per_s])

    # Traces nearer than 3 m left out; each peak a little after its arrival (the wavelet's
    # delay), so the apparent velocities sit below the wave's, nearer it far from the shot.
    assert velocities_m_per_s.size == TRACE_COUNT - 1
    assert cone is not None and cone.trace_count == TRACE_COUNT - 1
    assert (
        100
        < cone.min_velocity_m_per_s
        < cone.median_velocity_m_per_s
        < cone.max_velocity_m_per_s
        < VELOCITY_M_PER_S
    )
    # Widened as a mute's trial widens it, the cone keeps the wave's onset.
    assert cone.max_velocity_m_per_s * 1.5 > VELOCITY_M_PER_S


def test_too_few_traces_draw_no_cone() -> None:
    assert surface_wave_cone([np.full(MIN_TRACE_COUNT - 1, 200.0)]) is None
    assert surface_wave_cone([]) is None


def test_energy_faster_than_the_cone_is_measured() -> None:
    measured = {
        refraction: fast_fraction(
            _shot(refraction),
            0.0,
            max_velocity_m_per_s=1.5 * VELOCITY_M_PER_S,
            slowest_velocity_m_per_s=80.0,
            padding_s=0.05,
            min_offset_m=3.0,
        )
        for refraction in (0.0, 1.0)
    }

    # A clean shot: next to nothing before the cone; a head wave as strong as the surface
    # wave: several times more (its wavelet's tail crosses the cone's edge near the shot).
    clean, refracted = measured[0.0], measured[1.0]
    assert clean is not None and clean < 0.05
    assert refracted is not None and refracted > 0.15
