"""The phase shift: on a regular grid of offsets, Horner's rule gives the image the sum over the
traces gives, whatever the grid's gaps and shared offsets. The image makers say the wave they are
told the records hold, and their method's velocity type."""

import numpy as np
import pytest
from scipy.fft import rfft

from sigpipe.algorithms.dispersion.imaging.ftan import dispersion_ftan
from sigpipe.algorithms.dispersion.imaging.phase_shift import (
    dispersion_phase_shift,
    fft_frequencies,
    phase_shift,
    regular_grid,
)
from sigpipe.objects.records.stream import Stream


def _summed(xt: np.ndarray, sampling_frequency_hz: float, offsets_m: np.ndarray) -> np.ndarray:
    """The image as the sum over the traces makes it, velocity after velocity."""
    xt = xt * np.sqrt(offsets_m[:, None])
    xf = np.array(rfft(xt, axis=1), dtype=np.complex64)
    frequencies_hz = fft_frequencies(
        sample_count=xt.shape[1], sampling_frequency_hz=sampling_frequency_hz
    )
    mask = (frequencies_hz >= 0.0) & (frequencies_hz <= 100.0)
    frequencies_hz, xf = frequencies_hz[mask], xf[:, mask]
    magnitudes = np.abs(xf)
    xf_norm = np.divide(xf, magnitudes, out=np.zeros_like(xf), where=magnitudes > 0)
    velocities_m_per_s = np.linspace(50.0, 1_000.0, 200)
    image = np.zeros((frequencies_hz.size, velocities_m_per_s.size), dtype=np.float32)
    for i, velocity_m_per_s in enumerate(velocities_m_per_s):
        dphi = 2 * np.pi * offsets_m[:, None] * frequencies_hz / (velocity_m_per_s + 1e-12)
        image[:, i] = np.abs(np.sum(xf_norm * np.exp(1j * dphi), axis=0))
    return image / len(np.unique(offsets_m))


@pytest.mark.parametrize(
    "offsets_m",
    [
        4.5 + 1.5 * np.arange(12),  # a shot off the window's end
        np.array([4.5, 6.0, 9.0, 10.5, 12.0]),  # a receiver left out
        np.array([3.0, 1.5, 0.0, 1.5, 3.0]),  # a shot within the window: offsets shared
        np.array([7.0]),
        np.array([1.0, 2.3, 4.1, 4.2]),  # no regular grid: summed over the traces
    ],
)
def test_the_image_is_the_sum_over_the_traces(offsets_m: np.ndarray) -> None:
    rng = np.random.default_rng(1)
    xt = rng.standard_normal((offsets_m.size, 400)).astype(np.float32)

    _, _, image = phase_shift(
        xt,
        500.0,
        offsets_m,
        min_frequency_hz=0.0,
        max_frequency_hz=100.0,
        min_velocity_m_per_s=50.0,
        max_velocity_m_per_s=1_000.0,
        velocity_count=200,
    )

    np.testing.assert_allclose(image, _summed(xt, 500.0, offsets_m), rtol=1e-5, atol=1e-6)


def test_a_grid_holds_every_offset_on_its_steps() -> None:
    found = regular_grid(np.array([4.5, 6.0, 9.0, 4.5]))

    assert found is not None
    steps, first_position_m, spacing_m = found
    assert (first_position_m, spacing_m) == (4.5, 1.5)
    assert steps.tolist() == [0, 1, 3, 0]
    assert regular_grid(np.array([1.0, 2.3, 4.1])) is None
    # A grid of many more steps than offsets is no gain: none.
    assert regular_grid(np.array([0.0, 0.01, 50.0])) is None


def test_an_image_maker_needs_the_wave_type(stream: Stream) -> None:
    with pytest.raises(TypeError, match="wave_type"):
        dispersion_phase_shift(
            stream,
            min_frequency_hz=5.0,
            max_frequency_hz=40.0,
            min_velocity_m_per_s=100.0,
            max_velocity_m_per_s=600.0,
        )  # pyright: ignore[reportCallIssue]
    with pytest.raises(TypeError, match="wave_type"):
        dispersion_ftan(
            stream,
            min_frequency_hz=5.0,
            max_frequency_hz=40.0,
            min_velocity_m_per_s=100.0,
            max_velocity_m_per_s=600.0,
        )  # pyright: ignore[reportCallIssue]

    image = dispersion_phase_shift(
        stream,
        wave_type="love",
        min_frequency_hz=5.0,
        max_frequency_hz=40.0,
        min_velocity_m_per_s=100.0,
        max_velocity_m_per_s=600.0,
        velocity_count=20,
    )
    images = dispersion_ftan(
        stream,
        wave_type="love",
        min_frequency_hz=5.0,
        max_frequency_hz=40.0,
        min_velocity_m_per_s=100.0,
        max_velocity_m_per_s=600.0,
        frequency_count=10,
        velocity_count=20,
    )

    assert (image.wave_type, image.velocity_type) == ("love", "phase")
    assert {(one.wave_type, one.velocity_type) for one in images} == {("love", "group")}


@pytest.mark.parametrize("unit", [1e-10, 1e10])
def test_the_image_is_the_same_whatever_the_records_unit(unit: float) -> None:
    # A shot in metres per newton peaks near 1e-10: each bin is taken to its phase, and a dead
    # trace adds nothing.
    xt = np.random.default_rng(5).standard_normal((12, 500))
    xt[3] = 0.0
    images = [
        phase_shift(
            amplitudes=amplitudes,
            sampling_frequency_hz=500.0,
            offsets_m=4.5 + 1.5 * np.arange(12),
            min_frequency_hz=5.0,
            max_frequency_hz=100.0,
            min_velocity_m_per_s=50.0,
            max_velocity_m_per_s=1_000.0,
            velocity_count=200,
        )[2]
        for amplitudes in (xt, xt * unit)
    ]
    assert np.isfinite(images[1]).all()
    np.testing.assert_allclose(images[1], images[0], rtol=1e-5, atol=1e-6 * images[0].max())
