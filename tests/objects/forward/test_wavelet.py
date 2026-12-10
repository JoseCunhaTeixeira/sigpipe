"""The sources' wavelets (objects.forward.wavelet): a band's, a Ricker, an Ormsby, a Klauder, a
sinusoid and a user's file, each read from its time zero (a band's onset, a zero-phase one's
peak, a file's t = 0), nothing before its onset, its peak 1, its band where its spectrum puts it;
a file read once, by its content, each of its refusals a sentence."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.objects.forward.wavelet import (
    TAIL_LEVEL,
    BandWavelet,
    FileWavelet,
    Klauder,
    Ormsby,
    Ricker,
    Sinusoid,
    Wavelet,
    wavelet_at,
)
from sigpipe.objects.model import Model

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
    "sinusoid": Sinusoid(frequency_hz=30.0, cycle_count=3.0),
}
ZERO_PHASE = ["ricker", "ormsby", "klauder", "sinusoid"]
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


@pytest.mark.parametrize("cycle_count", [2.0, 3.0, 6.0])
def test_a_sinusoids_band_lies_about_its_frequency_and_narrows_with_more_cycles(
    cycle_count: float,
) -> None:
    # Its spectrum is its window's about its frequency: half of it frequency_hz/cycle_count either
    # side, two cycles and more.
    wavelet = Sinusoid(frequency_hz=30.0, cycle_count=cycle_count)
    f, a = _spectrum(wavelet)
    assert f[np.argmax(a)] == pytest.approx(30.0, rel=0.01)
    assert wavelet.min_frequency_hz == pytest.approx(30.0 - 30.0 / cycle_count, rel=0.01)
    assert wavelet.max_frequency_hz == pytest.approx(30.0 + 30.0 / cycle_count, rel=0.01)
    more = Sinusoid(frequency_hz=30.0, cycle_count=2 * cycle_count)
    assert more.max_frequency_hz - more.min_frequency_hz < 0.6 * (
        wavelet.max_frequency_hz - wavelet.min_frequency_hz
    )


def test_a_sinusoid_is_a_cosine_under_its_window_its_lead_half_its_length() -> None:
    wavelet = Sinusoid(frequency_hz=20.0, cycle_count=4.0)  # 0.2 s long
    assert wavelet.lead_time_s == pytest.approx(0.1, rel=0.01)
    t_s = np.linspace(-0.1, 0.1, 801)
    hann = np.cos(np.pi * t_s / 0.2) ** 2
    np.testing.assert_allclose(
        wavelet_at(wavelet, t_s), np.cos(2 * np.pi * 20.0 * t_s) * hann, rtol=0, atol=1e-3
    )


# A user's file: a Ricker of 25 Hz sampled at 1 kHz, from 50 ms before its time zero.
FILE_TIMES_S = np.arange(-50, 251) / 1_000.0
FILE_AMPLITUDES = (
    (1 - 2 * (np.pi * 25.0 * FILE_TIMES_S) ** 2)
    * np.exp(-((np.pi * 25.0 * FILE_TIMES_S) ** 2))
    * 3.0
)  # its unit not known: its peak 3


def _written(path: Path, rows: str) -> Path:
    path.write_text(rows, encoding="utf-8")
    return path


def _columns(times_s: np.ndarray, amplitudes: np.ndarray, delimiter: str = " ") -> str:
    return "".join(
        f"{time_s!r}{delimiter}{amplitude!r}\n"
        for time_s, amplitude in zip(times_s.tolist(), amplitudes.tolist(), strict=True)
    )


def test_a_files_samples_sit_at_its_times_its_lead_its_first_time_before_0(
    tmp_path: Path,
) -> None:
    # Its columns apart by a comma or spaces, what follows a # a comment.
    for delimiter in (" ", ", "):
        path = _written(
            tmp_path / "pulse.csv",
            "# time (s), amplitude\n" + _columns(FILE_TIMES_S, FILE_AMPLITUDES, delimiter),
        )
        wavelet = FileWavelet(path=path)
        assert wavelet.lead_time_s == pytest.approx(0.05, abs=1e-12)
        np.testing.assert_allclose(  # its tail cut where it last falls under TAIL_LEVEL
            wavelet_at(wavelet, FILE_TIMES_S), FILE_AMPLITUDES / 3.0, rtol=0, atol=2 * TAIL_LEVEL
        )
        assert wavelet.sampled().sampling_frequency_hz == pytest.approx(1_000.0)
        # Its band, a Ricker's (0.48 and 1.64 f0), within its Nyquist frequency.
        assert wavelet.min_frequency_hz == pytest.approx(0.4816 * 25.0, rel=0.01)
        assert wavelet.max_frequency_hz == pytest.approx(1.6366 * 25.0, rel=0.01)
        assert (
            0.0
            < wavelet.lowest_frequency_hz
            < wavelet.min_frequency_hz
            < wavelet.max_frequency_hz
            < wavelet.highest_frequency_hz
            <= 500.0
        )


def test_a_file_starting_after_0_is_padded_with_zeros_up_to_its_start(tmp_path: Path) -> None:
    later_s = FILE_TIMES_S + 0.07  # from 20 ms after its time zero
    wavelet = FileWavelet(path=_written(tmp_path / "late.txt", _columns(later_s, FILE_AMPLITUDES)))
    assert wavelet.lead_time_s == 0.0
    assert wavelet_at(wavelet, np.array([0.0, 0.01, 0.019])).tolist() == [0.0, 0.0, 0.0]
    np.testing.assert_allclose(
        wavelet_at(wavelet, later_s), FILE_AMPLITUDES / 3.0, rtol=0, atol=2 * TAIL_LEVEL
    )


def test_a_file_wavelet_is_its_files_content_read_once(tmp_path: Path) -> None:
    path = _written(tmp_path / "pulse.txt", _columns(FILE_TIMES_S, FILE_AMPLITUDES))
    first = FileWavelet(path=path)
    samples = wavelet_at(first, FILE_TIMES_S)
    # The same path, another content: another wavelet, whatever is keyed on it its own.
    _written(path, _columns(FILE_TIMES_S, np.roll(FILE_AMPLITUDES, 5)))
    second = FileWavelet(path=path)
    assert second != first and hash(second) != hash(first)
    assert not np.allclose(wavelet_at(second, FILE_TIMES_S), samples)
    np.testing.assert_array_equal(wavelet_at(first, FILE_TIMES_S), samples)  # read once
    assert FileWavelet(path=path) == second and hash(FileWavelet(path=path)) == hash(second)
    assert first.model_dump(mode="json") == {"kind": "file", "path": str(path)}


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        pytest.param(None, "does not exist", id="missing"),
        pytest.param("0.0\n0.001\n0.002\n", "two columns", id="one column"),
        pytest.param("0.0 1.0 2.0\n0.001 1.0 2.0\n", "two columns", id="three columns"),
        pytest.param("time amplitude\n0.0 1.0\n0.001 0.0\n", "numbers", id="a header"),
        pytest.param("0.0 0.0\n0.002 1.0\n0.001 0.0\n", "increas", id="not increasing"),
        pytest.param(
            _columns(np.array([0.0, 0.001, 0.002, 0.0035, 0.004]), np.zeros(5) + 1.0),
            "evenly sampled",
            id="not evenly sampled",
        ),
        pytest.param("0.0 1.0\n", "too few samples", id="one sample"),
        pytest.param("0.0 0.0\n0.001 1.0\n0.002 0.0\n", "too few samples", id="a spike"),
        pytest.param(
            _columns(FILE_TIMES_S, np.exp(-((FILE_TIMES_S / 0.01) ** 2))), "above 0 Hz", id="a bump"
        ),
        pytest.param(_columns(FILE_TIMES_S, 0 * FILE_TIMES_S), "no signal", id="zeros"),
    ],
)
def test_a_wavelets_file_is_refused_in_a_sentence(
    tmp_path: Path, rows: str | None, match: str
) -> None:
    path = tmp_path / "wavelet.txt"
    if rows is not None:
        _written(path, rows)
    with pytest.raises(ValueError, match=match) as refused:
        FileWavelet(path=path).sampled()
    said = str(refused.value)
    assert said.startswith(f"The wavelet's file {path} ") and ". " not in said


@pytest.mark.parametrize(
    ("make", "match"),
    [
        pytest.param(lambda: Sinusoid(frequency_hz=0.0), "frequency_hz", id="sinusoid at 0 Hz"),
        pytest.param(
            lambda: Sinusoid(frequency_hz=30.0, cycle_count=0.0),
            "cycle_count",
            id="sinusoid of no cycle",
        ),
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
            lambda: Ormsby(
                rise_start_frequency_hz=4.0,
                rise_end_frequency_hz=8.0,
                fall_start_frequency_hz=60.0,
                fall_end_frequency_hz=80.0,
                pulse_duration_s=0.0,
            ),
            "pulse_duration_s",
            id="ormsby no length",
        ),
        pytest.param(
            lambda: Klauder(start_frequency_hz=80.0, end_frequency_hz=4.0),
            "sweep",
            id="klauder reversed",
        ),
        pytest.param(
            lambda: Klauder(start_frequency_hz=4.0, end_frequency_hz=80.0, sweep_duration_s=0.0),
            "sweep_duration_s",
            id="klauder no sweep",
        ),
        pytest.param(
            lambda: Klauder(
                start_frequency_hz=4.0,
                end_frequency_hz=80.0,
                sweep_duration_s=1.0,
                taper_duration_s=0.6,
            ),
            "taper",
            id="klauder taper",
        ),
        pytest.param(
            lambda: Klauder(start_frequency_hz=4.0, end_frequency_hz=80.0, pulse_duration_s=-1.0),
            "pulse_duration_s",
            id="klauder no length",
        ),
    ],
)
def test_a_wavelet_refuses_what_has_no_meaning(make: Callable[[], object], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        make()


@pytest.mark.parametrize("kind", [BandWavelet, Ricker, Ormsby, Klauder, Sinusoid])
def test_a_wavelets_band_is_said_by_whoever_makes_it(kind: type[Model]) -> None:
    # A source's band says what a synthetic record is, as a forward model's Vp/Vs does: none by
    # default (the user, through the lead, 2026-12-10).
    frequencies = [name for name in kind.model_fields if name.endswith("frequency_hz")]
    assert frequencies
    assert [name for name in frequencies if not kind.model_fields[name].is_required()] == []
