"""The spectral whitenings: each trace's spectrum over its smoothed magnitude, the floor under it
a fraction of the trace's largest, or each bin to its phase (one-bit), so the records' unit leaves
them as they are and a dead trace stays dead; the apodized one's tapers as wide as asked; the
short-time ones on records of any length."""

from collections.abc import Callable

import numpy as np
import pytest

from sigpipe.algorithms.records.processing.whitening.onebit import whiten_onebit
from sigpipe.algorithms.records.processing.whitening.onebit_apodized import whiten_onebit_apodized
from sigpipe.algorithms.records.processing.whitening.savgol import whiten_savgol
from sigpipe.algorithms.records.processing.whitening.stft_onebit import whiten_stft_onebit
from sigpipe.algorithms.records.processing.whitening.stft_savgol import whiten_stft_savgol
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.steps.records import WhitenSTFTOnebit, WhitenSTFTSavgol

WHITENINGS: dict[str, Callable[..., Stream]] = {
    "savgol": whiten_savgol,
    "stft_savgol": whiten_stft_savgol,
    "onebit": whiten_onebit,
    "onebit_apodized": whiten_onebit_apodized,
    "stft_onebit": whiten_stft_onebit,
}
SETTINGS: dict[str, dict[str, float]] = {
    "savgol": {},
    "stft_savgol": {"frame_duration_s": 0.2},
    "onebit": {},
    "onebit_apodized": {"max_frequency_hz": 40.0},
    "stft_onebit": {"frame_duration_s": 0.2},
}


def _noise(
    acquisition: LinearAcquisition, sample_count: int, sampling_frequency_hz: float
) -> Stream:
    """White noise on `acquisition`, `sample_count` samples at `sampling_frequency_hz`."""
    trace_count = len(acquisition.receivers)
    return Stream(
        amplitudes=np.random.default_rng(1).standard_normal((trace_count, sample_count)),
        times_s=np.arange(sample_count) / sampling_frequency_hz,
        sampling_frequency_hz=sampling_frequency_hz,
        acquisition=acquisition,
    )


@pytest.mark.parametrize("method", list(SETTINGS))
@pytest.mark.parametrize("unit", [2.0**-33, 2.0**33])
def test_the_whitened_records_are_the_same_whatever_their_unit(
    stream: Stream, method: str, unit: float
) -> None:
    # A shot in metres per newton peaks near 1e-10 (2^-33); a dead trace stays dead. Each unit a
    # power of two, which scales float32 records exactly: a product by 1e10 is rounded, and a
    # short frame's whitening raised that above the margin on OpenBLAS's AVX2 kernels.
    amplitudes = stream.amplitudes.copy()
    amplitudes[1] = 0.0
    whitened = [
        WHITENINGS[method](stream.replace(amplitudes=one), **SETTINGS[method]).amplitudes
        for one in (amplitudes, amplitudes * unit)
    ]
    assert np.isfinite(whitened[1]).all() and not whitened[1][1].any()
    np.testing.assert_allclose(
        whitened[1], whitened[0], rtol=1e-4, atol=1e-5 * np.abs(whitened[0]).max()
    )


def test_the_apodized_whitening_tapers_its_bands_edges_as_wide_as_asked(
    linear_acquisition: LinearAcquisition,
) -> None:
    # 10 to 100 Hz, its edges tapered over 10 Hz, bins 0.5 Hz apart: each bin's weight is the
    # whitened spectrum's magnitude, its phase the trace's.
    stream = _noise(linear_acquisition, 1_000, 500.0)

    whitened = whiten_onebit_apodized(
        stream, min_frequency_hz=10.0, max_frequency_hz=100.0, taper_bandwidth_hz=10.0
    )

    weights = np.abs(np.fft.rfft(whitened.amplitudes.astype(np.float64), axis=1))
    expected = {9.5: 0.0, 10.0: 0.0, 15.0: 0.5, 20.0: 1.0, 55.0: 1.0, 90.0: 1.0, 95.0: 0.5}
    expected |= {100.0: 0.0, 100.5: 0.0}
    for frequency_hz, weight in expected.items():
        at = weights[:, round(frequency_hz / 0.5)]
        np.testing.assert_allclose(at, weight, atol=1e-4, err_msg=f"{frequency_hz} Hz")


def test_a_band_two_frequency_steps_wide_to_rounding_is_whitened(
    linear_acquisition: LinearAcquisition,
) -> None:
    # 0.4 to 0.6 Hz in steps of 0.1 Hz: two steps (0.6 - 0.4 is 0.19999999999999996 Hz).
    stream = _noise(linear_acquisition, 1_000, 100.0)

    whitened = whiten_onebit_apodized(
        stream, min_frequency_hz=0.4, max_frequency_hz=0.6, taper_bandwidth_hz=0.05
    )

    assert np.isfinite(whitened.amplitudes).all()


@pytest.mark.parametrize("sample_count", [1_000, 1_001, 997, 1_024, 250])
@pytest.mark.parametrize(
    ("whitening", "step"),
    [(whiten_stft_onebit, WhitenSTFTOnebit), (whiten_stft_savgol, WhitenSTFTSavgol)],
)
def test_a_short_time_whitening_keeps_a_record_of_any_length(
    linear_acquisition: LinearAcquisition,
    sample_count: int,
    whitening: Callable[..., Stream],
    step: type[WhitenSTFTOnebit | WhitenSTFTSavgol],
) -> None:
    # Frames of 0.1 s at 500 Hz: 50 samples, the record's length no multiple of half of it.
    stream = _noise(linear_acquisition, sample_count, 500.0)

    whitened = whitening(stream, frame_duration_s=0.1)

    assert whitened.amplitudes.shape == stream.amplitudes.shape
    np.testing.assert_array_equal(whitened.times_s, stream.times_s)
    assert np.abs(whitened.amplitudes).max() > 0
    # Its step the same, as the pipelines run it.
    np.testing.assert_array_equal(
        step(frame_duration_s=0.1)(stream).amplitudes, whitened.amplitudes
    )


@pytest.mark.parametrize("whitening", [whiten_stft_onebit, whiten_stft_savgol])
def test_a_frame_a_whole_number_of_samples_to_float_noise_holds_them(
    linear_acquisition: LinearAcquisition, whitening: Callable[..., Stream]
) -> None:
    # 0.29 s at 100 Hz: 29 samples (its float product 28.999999999999996), as a hair longer.
    stream = _noise(linear_acquisition, 300, 100.0)

    np.testing.assert_array_equal(
        whitening(stream, frame_duration_s=0.29).amplitudes,
        whitening(stream, frame_duration_s=0.290_000_1).amplitudes,
    )


def _line(
    acquisition: LinearAcquisition,
    sample_count: int,
    sampling_frequency_hz: float,
    frequency_hz: float,
) -> Stream:
    """A line at `frequency_hz` over an offset a tenth of it and noise a thousandth, on
    `acquisition`, `sample_count` samples at `sampling_frequency_hz`."""
    noise = _noise(acquisition, sample_count, sampling_frequency_hz)
    return noise.replace(
        amplitudes=0.1 + np.sin(2 * np.pi * frequency_hz * noise.times_s) + 1e-3 * noise.amplitudes
    )


@pytest.mark.parametrize("smoothing_order", [1, 3])
def test_a_savitzky_golay_whitening_flips_no_bin_and_raises_none_past_its_window(
    linear_acquisition: LinearAcquisition, smoothing_order: int
) -> None:
    # A line 9 bins above 0 Hz (0.9 Hz, the bins 0.1 Hz apart): a straight line fitted through the
    # 11 lowest bins falls below zero at 0 Hz, and a cubic undershoots beside the line. Each bin is
    # the record's times a positive gain (float32's rounding turns the faintest whitened bins, a
    # millionth of the strongest, by up to a hundredth of a radian; a flipped bin by pi), its
    # whitened magnitude at most the window's 11 bins.
    magnitude_margin = 1e-4
    stream = _line(linear_acquisition, 1_000, 100.0, 0.9)

    whitened = whiten_savgol(stream, smoothing_order=smoothing_order)

    record_spectra, whitened_record_spectra = (np.fft.fft(s.amplitudes) for s in (stream, whitened))
    assert (np.real(whitened_record_spectra / record_spectra) > 0).all()
    assert np.abs(whitened_record_spectra).max() < 11 * (1 + magnitude_margin)


@pytest.mark.parametrize(("smoothing_order", "line_frequency_hz"), [(1, 18.0), (3, 8.0)])
def test_a_short_time_savitzky_golay_whitening_keeps_the_sign_of_a_records_offset(
    linear_acquisition: LinearAcquisition, smoothing_order: int, line_frequency_hz: float
) -> None:
    # Frames of 0.5 s at 100 Hz, their bins 2 Hz apart, and a positive offset under a line where
    # each smoothing undershoots at 0 Hz: a straight line fitted through the 11 lowest bins falls
    # below zero with the line 9 bins up (18 Hz), a cubic with it 4 bins up (8 Hz).
    stream = _line(linear_acquisition, 1_000, 100.0, line_frequency_hz)

    whitened = whiten_stft_savgol(stream, frame_duration_s=0.5, smoothing_order=smoothing_order)

    assert (whitened.amplitudes.mean(axis=-1) > 0).all()
