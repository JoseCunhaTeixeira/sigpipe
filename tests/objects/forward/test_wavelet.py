"""The sources' wavelets (objects.forward.wavelet): a band's, a Ricker, an Ormsby and a Klauder, each read
from its time zero (a band's onset, a zero-phase one's peak), nothing before its onset, its peak
1, its band where its spectrum puts it; each high-passed for the air wave."""

from collections.abc import Callable

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.objects.forward.wavelet import (
    BandWavelet,
    Klauder,
    Ormsby,
    Ricker,
    Wavelet,
    wavelet_at,
)

KINDS: dict[str, Wavelet] = {
    "band": BandWavelet(min_frequency_hz=4.0, max_frequency_hz=80.0),
    "ricker": Ricker(peak_frequency_hz=30.0),
    "ormsby": Ormsby(
        rise_start_frequency_hz=4.0,
        rise_end_frequency_hz=8.0,
        fall_start_frequency_hz=60.0,
        fall_end_frequency_hz=80.0,
    ),
    "klauder": Klauder(start_frequency_hz=4.0, end_frequency_hz=80.0),
}
ZERO_PHASE = ["ricker", "ormsby", "klauder"]
RATE = 20_000.0  # Hz, the tests' sampling of a wavelet


def _times(wavelet: Wavelet) -> np.ndarray:
    """Times (s) from its time zero, every 1/RATE over its whole length."""
    return np.arange(-wavelet.lead_time_s, wavelet.duration_s - wavelet.lead_time_s, 1 / RATE)


def _spectrum(wavelet: Wavelet) -> tuple[np.ndarray, np.ndarray]:
    """Its amplitude spectrum, its peak 1, and its frequencies (Hz), 0.04 Hz apart: read from 3 s
    before its time zero to 12 s after, past the longest of them (a band's tail)."""
    samples = wavelet_at(wavelet, np.arange(-3.0, 12.0, 1 / RATE))
    n = 2**19
    a = np.abs(np.fft.rfft(samples, n))
    return np.fft.rfftfreq(n, 1 / RATE), a / a.max()


@pytest.mark.parametrize("name", KINDS)
def test_a_wavelet_is_nothing_before_its_onset_nor_after_its_end_its_peak_1(name: str) -> None:
    wavelet = KINDS[name]
    onset_s, end_s = -wavelet.lead_time_s, wavelet.duration_s - wavelet.lead_time_s
    outside_s = np.array([onset_s - 1.0, onset_s - 1e-6, end_s + 1e-6, end_s + 1.0])
    assert wavelet_at(wavelet, outside_s).tolist() == [0.0, 0.0, 0.0, 0.0]
    assert np.abs(wavelet_at(wavelet, _times(wavelet))).max() == pytest.approx(1.0, abs=1e-3)


def test_a_band_wavelet_s_time_zero_is_its_onset() -> None:
    wavelet = KINDS["band"]
    assert wavelet.lead_time_s == 0.0
    t = _times(wavelet)
    assert t[np.argmax(np.abs(wavelet_at(wavelet, t)))] > 0.0  # its peak after its onset


@pytest.mark.parametrize("name", ZERO_PHASE)
def test_a_zero_phase_wavelet_peaks_at_its_time_zero_even_about_it(name: str) -> None:
    wavelet = KINDS[name]
    assert wavelet.lead_time_s > 0.0
    assert wavelet_at(wavelet, np.array([0.0]))[0] == pytest.approx(1.0, abs=1e-9)
    t_s = np.linspace(0.0, wavelet.lead_time_s, 1_001)
    np.testing.assert_allclose(
        wavelet_at(wavelet, t_s), wavelet_at(wavelet, -t_s), rtol=0, atol=1e-9
    )


def test_a_ricker_peaks_at_f0_its_band_its_half_amplitude_points() -> None:
    wavelet = Ricker(peak_frequency_hz=30.0)
    f, a = _spectrum(wavelet)
    assert f[np.argmax(a)] == pytest.approx(30.0, rel=0.005)
    # (f/f0)² e^(1 - (f/f0)²) is ½ at f/f0 0.4816 and 1.6366, e^-8 at 0.0111 and 3.382.
    assert wavelet.min_frequency_hz == pytest.approx(0.4816 * 30.0, rel=0.005)
    assert wavelet.max_frequency_hz == pytest.approx(1.6366 * 30.0, rel=0.005)
    assert wavelet.lowest_frequency_hz == pytest.approx(0.0111 * 30.0, rel=0.05)
    assert wavelet.highest_frequency_hz == pytest.approx(3.382 * 30.0, rel=0.005)
    # It leads its peak by what lies over 1e-5 of it before: 1.227 periods.
    assert wavelet.lead_time_s * 30.0 == pytest.approx(1.227, abs=0.002)


def test_an_ormsby_is_flat_between_its_inner_corners_its_band_its_ramps_middles() -> None:
    wavelet = Ormsby(
        rise_start_frequency_hz=4.0,
        rise_end_frequency_hz=8.0,
        fall_start_frequency_hz=60.0,
        fall_end_frequency_hz=80.0,
        pulse_duration_s=0.4,
    )
    f, a = _spectrum(wavelet)
    # Flat within its window's reach (±2/pulse_duration_s) of its inner corners.
    assert a[(f >= 13.0) & (f <= 55.0)].min() >= 0.99
    assert wavelet.min_frequency_hz == pytest.approx(
        6.0, abs=0.5
    ) and wavelet.max_frequency_hz == pytest.approx(70.0, abs=0.5)
    assert wavelet.lead_time_s == pytest.approx(0.2, abs=0.01)  # half its length


def test_a_klauder_spans_its_sweep() -> None:
    wavelet = Klauder(
        start_frequency_hz=4.0,
        end_frequency_hz=80.0,
        sweep_duration_s=8.0,
        taper_duration_s=0.25,
        pulse_duration_s=0.4,
    )
    f, a = _spectrum(wavelet)
    assert a[(f >= 10.0) & (f <= 75.0)].min() >= 0.95
    assert wavelet.min_frequency_hz == pytest.approx(
        4.0, abs=2.0
    ) and wavelet.max_frequency_hz == pytest.approx(80.0, abs=2.0)
    assert wavelet.lead_time_s == pytest.approx(0.2, abs=0.01)


@pytest.mark.parametrize("name", ZERO_PHASE)
def test_a_zero_phase_wavelet_holds_nothing_past_its_e_minus_8_points(name: str) -> None:
    wavelet = KINDS[name]
    f, a = _spectrum(wavelet)
    faint = np.exp(-8.0) * 1.01
    assert (
        a[f > wavelet.highest_frequency_hz].max() <= faint
        and a[f < wavelet.lowest_frequency_hz].max() <= faint
    )
    assert (
        wavelet.lowest_frequency_hz
        < wavelet.min_frequency_hz
        < wavelet.max_frequency_hz
        < wavelet.highest_frequency_hz
    )


@pytest.mark.parametrize("name", ZERO_PHASE)
def test_a_zero_phase_wavelet_has_no_net_area(name: str) -> None:
    # A force with a net area moves the ground for good: SPECFEM2D's half-integral of it grows.
    samples = wavelet_at(KINDS[name], _times(KINDS[name]))
    assert abs(samples.sum()) <= 1e-3 * np.abs(samples).sum()


@pytest.mark.parametrize(
    ("make", "match"),
    [
        pytest.param(
            lambda: BandWavelet(min_frequency_hz=80.0, max_frequency_hz=3.0),
            "band",
            id="band reversed",
        ),
        pytest.param(
            lambda: BandWavelet(min_frequency_hz=3.0, max_frequency_hz=3.0), "band", id="band empty"
        ),
        pytest.param(
            lambda: Ricker(peak_frequency_hz=0.0), "peak_frequency_hz", id="ricker at 0 Hz"
        ),
        pytest.param(
            lambda: Ormsby(
                rise_start_frequency_hz=8.0,
                rise_end_frequency_hz=4.0,
                fall_start_frequency_hz=60.0,
                fall_end_frequency_hz=80.0,
            ),
            "corners",
            id="ormsby",
        ),
        pytest.param(
            lambda: Ormsby(
                rise_start_frequency_hz=4.0,
                rise_end_frequency_hz=8.0,
                fall_start_frequency_hz=90.0,
                fall_end_frequency_hz=80.0,
            ),
            "corners",
            id="ormsby top",
        ),
        pytest.param(
            lambda: Ormsby(pulse_duration_s=0.0), "pulse_duration_s", id="ormsby no length"
        ),
        pytest.param(
            lambda: Klauder(start_frequency_hz=80.0, end_frequency_hz=4.0),
            "sweep",
            id="klauder reversed",
        ),
        pytest.param(
            lambda: Klauder(sweep_duration_s=0.0), "sweep_duration_s", id="klauder no sweep"
        ),
        pytest.param(
            lambda: Klauder(sweep_duration_s=1.0, taper_duration_s=0.6), "taper", id="klauder taper"
        ),
        pytest.param(
            lambda: Klauder(pulse_duration_s=-1.0), "pulse_duration_s", id="klauder no length"
        ),
    ],
)
def test_a_wavelet_refuses_what_has_no_meaning(make: Callable[[], object], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        make()
