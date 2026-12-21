"""What an acquisition resolves: a perfect plane wave's columns are the phase shift's image of one,
through the distances the phase shift sums (along the ground, from the source, folded on a split
spread)."""

import numpy as np
import pytest

from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.algorithms.dispersion.picking.tracking.modes import pick_modes
from sigpipe.algorithms.dispersion.resolution import (
    noise_floor,
    plane_wave_columns,
    told_from_infinite,
)
from sigpipe.algorithms.measures.image import measure_image
from sigpipe.algorithms.measures.pick import measure_pick
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.measures.limits import ImageLimits

SAMPLE_COUNT = 1_001  # at 500 Hz: no Nyquist bin
FREQUENCY_HZ = 40 * 500.0 / SAMPLE_COUNT  # a bin of the records' spectra, near 20 Hz
WAVE_M_PER_S = 300.0


def _profile(source_x_m: float, slope: float = 0.0) -> LinearAcquisition:
    """Twelve receivers 1.5 m apart in x from 0 m, on a slope `slope` (dz / dx), the source at
    `source_x_m` on it."""
    receivers = tuple(Coordinate(x_m=1.5 * k, y_m=0.0, z_m=slope * 1.5 * k) for k in range(12))
    source = Coordinate(x_m=source_x_m, y_m=0.0, z_m=slope * source_x_m)
    return LinearAcquisition(source=source, receivers=receivers)


@pytest.mark.parametrize(
    "acquisition",
    [
        pytest.param(_profile(-4.5), id="a-shot-off-the-end"),
        pytest.param(_profile(-4.5, slope=1.0), id="a-slope"),
        pytest.param(_profile(7.5), id="a-split-spread-from-a-receiver"),
        pytest.param(_profile(0.0), id="a-correlation-from-its-first-receiver"),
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


@pytest.mark.parametrize(
    "acquisition",
    [
        pytest.param(_profile(-4.5), id="a-shot-off-the-end"),
        pytest.param(_profile(0.0), id="a-correlation-from-its-first-receiver"),
    ],
)
def test_the_noise_floor_is_the_level_random_phases_sum_to(acquisition: LinearAcquisition) -> None:
    # Each bin of each trace a random phase: the image's root mean square is 1 / sqrt(N) over the
    # N traces the phase shift sums, the trace at the source not one (eleven on the correlation).
    sample_count = 20_001  # at 500 Hz: ten thousand bins
    phases = np.random.default_rng(0).random((12, sample_count // 2 + 1))
    traces = np.fft.irfft(np.exp(2j * np.pi * phases), n=sample_count, axis=1)
    frequencies_hz, velocities_m_per_s, energies = phase_shift(
        traces,
        500.0,
        acquisition.offsets_m,
        min_frequency_hz=1.0,
        max_frequency_hz=249.0,
        min_velocity_m_per_s=100.0,
        max_velocity_m_per_s=800.0,
        velocity_count=2,
    )
    image = DispersionImage(
        energies=energies,
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=acquisition,
        position=acquisition.mid_position_m,
    )

    root_mean_square = np.sqrt(np.mean(np.square(energies, dtype=float)))
    assert root_mean_square == pytest.approx(noise_floor(image), rel=0.02)


def test_an_image_with_no_trace_off_its_source_has_no_noise_floor() -> None:
    acquisition = _profile(0.0)
    image = DispersionImage(
        energies=np.ones((2, 3), dtype=np.float32),
        frequencies_hz=np.array([10.0, 20.0]),
        velocities_m_per_s=np.array([100.0, 200.0, 300.0]),
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=acquisition.replace(receivers=acquisition.receivers[:1]),
        position=acquisition.mid_position_m,
    )

    with pytest.raises(ValueError, match="No trace has an offset from its source"):
        noise_floor(image)


def test_a_group_velocity_image_is_neither_picked_nor_measured_as_a_phase_shift_one() -> None:
    # FTAN's image, a trace's: no 1/sqrt(N) floor, no plane wave's peaks, which the tracking
    # picker and the image's measures read.
    acquisition = _profile(-4.5)
    image = DispersionImage(
        energies=np.ones((4, 5), dtype=np.float32),
        frequencies_hz=np.linspace(5.0, 20.0, 4),
        velocities_m_per_s=np.linspace(100.0, 500.0, 5),
        wave_type="rayleigh",
        velocity_type="group",
        acquisition=acquisition.replace(receivers=acquisition.receivers[:1]),
        position=acquisition.mid_position_m,
    )

    for refused in (
        lambda: noise_floor(image),
        lambda: pick_modes(image),
        lambda: measure_image(image, ImageLimits()),
    ):
        with pytest.raises(ValueError, match="of group velocities"):
            refused()

    # A curve picked on it by box or lasso: measured with what holds for any image (its points on
    # their column's brightest, its wavelengths), none of a plane wave's.
    energies = np.zeros((4, 5), dtype=np.float32)
    energies[np.arange(4), [1, 2, 3, 3]] = 1.0
    curve = DispersionCurve(
        frequencies_hz=image.frequencies_hz,
        velocities_m_per_s=image.velocities_m_per_s[[1, 2, 3, 3]],
        wave_type="rayleigh",
        mode=0,
        velocity_type="group",
        acquisition=image.acquisition,
        position=image.position,
    )
    measures = measure_pick(image.replace(energies=energies), curve)
    assert (measures.point_count, measures.sharpness, measures.prominence) == (4, None, None)
    assert measures.on_data_fraction == 1.0
    assert measures.constant_wavelength_fraction is not None


def test_a_window_tells_a_velocity_from_an_infinite_one_at_wavelengths_under_its_aperture() -> None:
    # Twelve receivers 1.5 m apart: a 16.5 m aperture, against wavelengths of 15, 20 and 30 m.
    told = told_from_infinite(
        np.array([20.0, 20.0, 10.0]), np.array([300.0, 400.0, 300.0]), _profile(-3.0)
    )

    assert told.tolist() == [True, False, False]


def test_a_window_of_unknown_geometry_tells_no_velocity_from_an_infinite_one() -> None:
    assert not told_from_infinite(np.array([50.0]), np.array([100.0]), None).any()
