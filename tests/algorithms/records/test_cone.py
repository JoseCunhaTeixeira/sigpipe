"""The cone of a record's arrivals holding a fraction of its energy over noise (energy_cone): it
keeps a wave and cuts the noise after it, holds the fraction asked, and keeps everything of a
record without energy over its noise."""

import numpy as np
import pytest

from sigpipe.algorithms.records.cone import energy_cone, energy_over_noise
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Stream

SAMPLING_FREQUENCY_HZ = 500.0
VELOCITY_M_PER_S = 200.0  # the wave's
FREQUENCY_HZ = 20.0  # the wavelet's
BAND_HZ = (5.0, 60.0)


def _record(wave: bool, noise: float, duration_s: float = 4.0) -> Stream:
    """24 receivers 1 m apart from 1 m off the shot; a causal wavelet (Berlage) moving out at
    VELOCITY_M_PER_S, decaying with offset, when `wave`; white noise of RMS `noise`."""
    rng = np.random.default_rng(0)
    times_s = np.arange(int(duration_s * SAMPLING_FREQUENCY_HZ)) / SAMPLING_FREQUENCY_HZ
    receivers = tuple(Coordinate(x_m=1.0 + i, y_m=0.0, z_m=0.0) for i in range(24))
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0), receivers=receivers
    )
    amplitudes = noise * rng.standard_normal((24, times_s.size))
    for i, offset_m in enumerate(acquisition.offsets_m):
        tau = times_s - offset_m / VELOCITY_M_PER_S
        pulse = np.where(
            tau >= 0,
            tau * np.exp(-2 * FREQUENCY_HZ * tau) * np.cos(2 * np.pi * FREQUENCY_HZ * tau),
            0,
        )
        amplitudes[i] += wave * 40 * pulse / np.sqrt(offset_m)
    return Stream(
        amplitudes=amplitudes.astype(np.float32),
        times_s=times_s,
        sampling_frequency_hz=SAMPLING_FREQUENCY_HZ,
        acquisition=acquisition,
    )


def test_the_cone_keeps_the_wave_and_cuts_the_noise_after_it() -> None:
    # The wavelet lasts about 0.15 s, 4 s of faint noise after it. Its whitened envelope, smoothed
    # over a period of the band's low edge, spreads before its arrival at the nearest traces: no
    # front, or one before every arrival.
    stream = _record(wave=True, noise=0.001)
    offsets_m = np.arange(1.0, 25.0)

    cone = energy_cone(stream, BAND_HZ, 0.99)

    arrivals_s = offsets_m / VELOCITY_M_PER_S
    if cone.max_velocity_m_per_s is not None:
        assert np.all(offsets_m / cone.max_velocity_m_per_s <= arrivals_s)
    assert cone.min_velocity_m_per_s is not None
    back_s = offsets_m / cone.min_velocity_m_per_s + cone.pulse_duration_s
    assert np.all(back_s >= arrivals_s + 0.1)  # its pulse kept
    assert np.all(back_s <= 1.0)  # most of the noise after it cut


@pytest.mark.parametrize("kept_fraction", [0.9, 0.99])
def test_the_cone_holds_the_fraction_of_the_energy_over_noise_asked(kept_fraction: float) -> None:
    # Before its back, that fraction at least; before its front, what is left at most.
    stream = _record(wave=True, noise=0.01)
    energy = energy_over_noise(stream, BAND_HZ)
    times_s = np.asarray(stream.times_s)
    offsets_m = np.arange(1.0, 25.0)

    cone = energy_cone(stream, BAND_HZ, kept_fraction)

    def before(cut_times_s: np.ndarray) -> float:
        return float(sum(energy[i, times_s < cut_s].sum() for i, cut_s in enumerate(cut_times_s)))

    total = float(energy.sum())
    if cone.max_velocity_m_per_s is not None:
        assert before(offsets_m / cone.max_velocity_m_per_s) <= (1 - kept_fraction) * total
    assert cone.min_velocity_m_per_s is not None
    back_s = offsets_m / cone.min_velocity_m_per_s + cone.pulse_duration_s
    assert before(back_s) >= kept_fraction * total


def test_a_silent_record_keeps_everything() -> None:
    silent = _record(wave=False, noise=0.0)

    cone = energy_cone(silent, BAND_HZ, 0.99)

    assert (cone.max_velocity_m_per_s, cone.min_velocity_m_per_s) == (None, None)
    with pytest.raises(ValueError, match="kept_fraction must be between 0 and 1"):
        energy_cone(silent, BAND_HZ, 1.0)
