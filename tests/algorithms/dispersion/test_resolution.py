"""What an acquisition resolves: a perfect plane wave's columns are the phase shift's image of one,
through the distances the phase shift sums (along the ground, from the source, folded on a split
spread)."""

import numpy as np
import pytest

from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.algorithms.dispersion.resolution import noise_floor, plane_wave_columns
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionImage

SAMPLE_COUNT = 1_001  # at 500 Hz: no Nyquist bin
FREQUENCY_HZ = 40 * 500.0 / SAMPLE_COUNT  # a bin of the records' spectra, near 20 Hz
WAVE_M_PER_S = 300.0


def _line(source_x_m: float, slope: float = 0.0) -> LinearAcquisition:
    """Twelve receivers 1.5 m apart in x from 0 m, on a slope `slope` (dz / dx), the source at
    `source_x_m` on it."""
    receivers = tuple(Coordinate(x_m=1.5 * k, y_m=0.0, z_m=slope * 1.5 * k) for k in range(12))
    source = Coordinate(x_m=source_x_m, y_m=0.0, z_m=slope * source_x_m)
    return LinearAcquisition(source=source, receivers=receivers)


@pytest.mark.parametrize(
    "acquisition",
    [
        pytest.param(_line(-4.5), id="a-shot-off-the-end"),
        pytest.param(_line(-4.5, slope=1.0), id="a-slope"),
        pytest.param(_line(7.5), id="a-split-spread-from-a-receiver"),
        pytest.param(_line(0.0), id="a-correlation-from-its-first-receiver"),
    ],
)
def test_a_plane_waves_columns_are_its_phase_shift_image(acquisition: LinearAcquisition) -> None:
    offsets_m = acquisition.offsets_m
    frequencies_hz = np.fft.rfftfreq(SAMPLE_COUNT, 1 / 500.0)
    traces = np.fft.irfft(
        np.exp(-2j * np.pi * offsets_m[:, None] * frequencies_hz / WAVE_M_PER_S),
        n=SAMPLE_COUNT,
        axis=1,
    )
    image_frequencies_hz, velocities_m_per_s, energies = phase_shift(
        traces,
        500.0,
        offsets_m,
        min_frequency_hz=FREQUENCY_HZ - 0.4,
        max_frequency_hz=FREQUENCY_HZ + 0.4,
        min_velocity_m_per_s=100.0,
        max_velocity_m_per_s=800.0,
        velocity_count=141,
    )
    image = DispersionImage(
        energies=energies,
        frequencies_hz=image_frequencies_hz,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=acquisition,
        position=acquisition.mid_position_m,
    )

    (columns,) = plane_wave_columns(image, np.array([FREQUENCY_HZ]), np.array([WAVE_M_PER_S]))

    (row,) = np.flatnonzero(np.isclose(image_frequencies_hz, FREQUENCY_HZ))
    imaged = np.clip(energies[row] - noise_floor(image), 0, None)
    np.testing.assert_allclose(columns, imaged, atol=1e-5)
