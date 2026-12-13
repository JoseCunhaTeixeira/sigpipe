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
    """The image as the sum over the traces makes it, velocity after velocity: the traces off
    their source, each frequency's sum over the phases it holds."""
    off_source = offsets_m > 0
    xt, offsets_m = xt[off_source], offsets_m[off_source]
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
        dphi = 2 * np.pi * offsets_m[:, None] * frequencies_hz / velocity_m_per_s
        image[:, i] = np.abs(np.sum(xf_norm * np.exp(1j * dphi), axis=0))
    return image / np.count_nonzero(magnitudes > 0, axis=0)[:, None]


# A plane wave of 300 m/s from its source: 1_001 samples at 500 Hz (no Nyquist bin), the image's
# velocities 5 m/s apart through 300 m/s.
PLANE_WAVE_M_PER_S = 300.0
PLANE_SAMPLE_COUNT = 1_001


def _plane_wave(offsets_m: np.ndarray) -> np.ndarray:
    """Traces of a plane wave travelling from its source at PLANE_WAVE_M_PER_S, each trace at its
    offset: every bin of unit magnitude, its phase the wave's delay."""
    frequencies_hz = fft_frequencies(sample_count=PLANE_SAMPLE_COUNT, sampling_frequency_hz=500.0)
    spectra = np.exp(-2j * np.pi * offsets_m[:, None] * frequencies_hz / PLANE_WAVE_M_PER_S)
    return np.fft.irfft(spectra, n=PLANE_SAMPLE_COUNT, axis=1)


def _image(amplitudes: np.ndarray, offsets_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The phase-shift image of `amplitudes` at `offsets_m`, 5 to 100 Hz, and its velocities."""
    _, velocities_m_per_s, energies = phase_shift(
        amplitudes,
        500.0,
        offsets_m,
        min_frequency_hz=5.0,
        max_frequency_hz=100.0,
        min_velocity_m_per_s=50.0,
        max_velocity_m_per_s=1_000.0,
        velocity_count=191,
    )
    return velocities_m_per_s, energies


@pytest.mark.parametrize(
    ("offsets_m", "dead"),
    [
        pytest.param(4.5 + 1.5 * np.arange(12), None, id="a-shot-off-the-end"),
        pytest.param(1.5 * np.arange(12), None, id="a-correlation-holding-its-virtual-source"),
        pytest.param(np.array([4.5, 3.0, 1.5, 0.0, 1.5, 3.0, 4.5]), None, id="a-split-spread"),
        pytest.param(4.5 + 1.5 * np.arange(12), 3, id="a-dead-trace"),
    ],
)
def test_a_plane_wave_tops_at_one_whatever_its_gather(
    offsets_m: np.ndarray, dead: int | None
) -> None:
    # Divided by the traces summed: a trace at its source tells no velocity and is left out, a
    # dead trace holds no phase, two traces at one offset are two traces.
    amplitudes = _plane_wave(offsets_m)
    if dead is not None:
        amplitudes[dead] = 0.0

    velocities_m_per_s, energies = _image(amplitudes, offsets_m)

    at_wave = np.argmin(np.abs(velocities_m_per_s - PLANE_WAVE_M_PER_S))
    np.testing.assert_allclose(energies[:, at_wave], 1.0, atol=1e-5)
    assert energies.max() <= 1.0 + 1e-5


def test_a_trace_at_its_source_is_left_out_within_float_noise() -> None:
    # 0.1 + 0.2 - 0.3 m: a receiver on its source, its position's rounding left.
    offsets_m = 1.5 * np.arange(12)
    noisy_m = offsets_m.copy()
    noisy_m[0] = 0.1 + 0.2 - 0.3
    amplitudes = np.random.default_rng(3).standard_normal((12, PLANE_SAMPLE_COUNT))

    _, exact = _image(amplitudes, offsets_m)
    _, rounded = _image(amplitudes, noisy_m)

    np.testing.assert_allclose(rounded, exact, atol=1e-6)


def test_a_gather_all_at_its_source_has_no_image() -> None:
    with pytest.raises(ValueError, match="No trace is away from its source"):
        _image(np.ones((2, PLANE_SAMPLE_COUNT)), np.zeros(2))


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


def test_offsets_a_rounding_apart_are_one_step_of_the_grid() -> None:
    # Two traces at one offset, one of them computed (1.5 * 3 m from 4.5 m, a rounding off).
    found = regular_grid(np.array([4.5, 6.0, 9.0, 4.5 + 1e-12]))

    assert found is not None
    steps, first_position_m, spacing_m = found
    assert steps.tolist() == [0, 1, 3, 0]
    assert first_position_m == pytest.approx(4.5, abs=1e-9)
    assert spacing_m == pytest.approx(1.5, abs=1e-9)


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


@pytest.mark.parametrize(
    ("sample_count", "edge_hz", "band_hz"),
    # 156 samples at 100 Hz: rfftfreq's 25 Hz a hair under (24.999999999999996); 142: its 50 Hz a
    # hair over (50.00000000000001).
    [(156, 25.0, (25.0, 40.0)), (142, 50.0, (10.0, 50.0))],
    ids=["a hair under the low edge", "a hair over the high edge"],
)
def test_a_band_keeps_the_frequency_on_its_edge_to_float_noise(
    sample_count: int, edge_hz: float, band_hz: tuple[float, float]
) -> None:
    offsets_m = np.arange(1.0, 13.0)
    amplitudes = np.random.default_rng(0).standard_normal((offsets_m.size, sample_count))

    frequencies_hz, _, _ = phase_shift(
        amplitudes,
        100.0,
        offsets_m,
        min_frequency_hz=band_hz[0],
        max_frequency_hz=band_hz[1],
        min_velocity_m_per_s=50.0,
        max_velocity_m_per_s=1_000.0,
        velocity_count=20,
    )

    assert np.isclose(frequencies_hz, edge_hz, rtol=0, atol=1e-9).any()


def test_a_band_past_the_records_top_frequency_is_cut_there_saying_which() -> None:
    # 101 samples at 100 Hz: the spectrum's top bin 50 * 100 / 101 Hz, under Nyquist's 50 Hz.
    offsets_m = np.arange(1.0, 13.0)
    amplitudes = np.random.default_rng(0).standard_normal((offsets_m.size, 101))

    with pytest.warns(UserWarning) as warned:
        frequencies_hz, _, _ = phase_shift(
            amplitudes,
            100.0,
            offsets_m,
            min_frequency_hz=5.0,
            max_frequency_hz=80.0,
            min_velocity_m_per_s=50.0,
            max_velocity_m_per_s=1_000.0,
            velocity_count=20,
        )

    top_hz = 50 * 100 / 101
    assert np.isclose(frequencies_hz[-1], top_hz, rtol=0, atol=1e-9)
    (message,) = [str(one.message) for one in warned]
    assert message == (
        f"max_frequency_hz (80.0 Hz) is past the records' top frequency ({top_hz:g} Hz, their "
        "spectrum's last: the Nyquist frequency for an even sample count, below it for an odd "
        "one): the image stops there"
    )


def test_an_image_stands_at_its_receivers_middle_under_them(stream: Stream) -> None:
    image = dispersion_phase_shift(
        stream,
        wave_type="rayleigh",
        min_frequency_hz=5.0,
        max_frequency_hz=40.0,
        min_velocity_m_per_s=100.0,
        max_velocity_m_per_s=600.0,
    )
    (ftan_image, *_) = dispersion_ftan(
        stream,
        wave_type="rayleigh",
        min_frequency_hz=5.0,
        max_frequency_hz=40.0,
        min_velocity_m_per_s=100.0,
        max_velocity_m_per_s=600.0,
    )

    assert stream.acquisition is not None
    assert (image.acquisition, image.position) == (
        stream.acquisition,
        stream.acquisition.mid_position_m,
    )
    assert ftan_image.position is not None


def test_an_image_needs_the_receivers_of_its_record(stream: Stream) -> None:
    with pytest.raises(ValueError, match="receivers"):
        dispersion_phase_shift(
            stream.replace(acquisition=None),
            wave_type="rayleigh",
            min_frequency_hz=5.0,
            max_frequency_hz=40.0,
            min_velocity_m_per_s=100.0,
            max_velocity_m_per_s=600.0,
        )
