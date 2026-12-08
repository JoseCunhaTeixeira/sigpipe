"""The modal shot (algorithms.forward.waveform.modal): the surface waves summed mode by mode in the
Hankel form, the body waves and the air wave at their arrival times, and the truth of each."""

import json
import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import sigpipe_core
from data_folder import DATA
from layered_grounds import layered, varying
from scipy.special import hankel2

from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.algorithms.forward.dispersion.seismic import vertical_force_excitations
from sigpipe.algorithms.forward.waveform.modal import modes, paths, shots
from sigpipe.algorithms.forward.waveform.modal.modes import (
    attenuated_phase_velocities,
    attenuated_velocities,
)
from sigpipe.algorithms.forward.waveform.modal.paths import GRID_FREQUENCIES_HZ, phase_velocities
from sigpipe.algorithms.forward.waveform.modal.shots import modal_shot
from sigpipe.objects.forward.modeling import ModeExcitation, ShotContent, ShotTruth
from sigpipe.objects.forward.wavelet import BandWavelet, Ricker, Wavelet, wavelet_at
from sigpipe.objects.grounds.ground import Ground, LateralChange, LineGround
from sigpipe.objects.grounds.velocity_model import VelocityModel

# Task 1's soil: interfaces at 2 and 6 m over a stiff half-space. Its mode 1 begins near 12.5 Hz and
# its mode 2 near 21.5 Hz, so both have a cut-off inside the wavelet's band.
SOIL = layered(
    thicknesses_m=(2.0, 4.0, 10.0),
    shear_velocities_m_per_s=(150.0, 250.0, 600.0),
    compressional_velocities_m_per_s=(400.0, 600.0, 1_400.0),
    densities_kg_per_m3=(1_700.0, 1_800.0, 2_000.0),
)
LINE = LineGround(
    change=LateralChange.NONE, left=SOIL, right=SOIL, change_start_m=0.0, change_end_m=0.0
)
# A stiff crust over a soft layer: mode 0 falls steeply where the soft layer's modes meet it, its
# group velocity down to 24 m/s.
CRUST_OVER_SOFT = layered(
    thicknesses_m=(1.8, 7.0, 1_000.0),
    shear_velocities_m_per_s=(370.0, 143.0, 890.0),
    compressional_velocities_m_per_s=(740.0, 286.0, 1_780.0),
    densities_kg_per_m3=(1_900.0, 1_700.0, 2_000.0),
)
# A 10 m top layer: its P head wave begins 5.96 m from the source, its S head wave 5.16 m.
TEN_METRES = layered(
    thicknesses_m=(10.0, 10.0),
    shear_velocities_m_per_s=(150.0, 600.0),
    compressional_velocities_m_per_s=(400.0, 1_400.0),
    densities_kg_per_m3=(1_700.0, 2_000.0),
)
RECEIVERS = np.arange(24) * 2.0
SOURCE_POSITION_M = -3.3  # off the receivers' grid: the arrivals fall between samples
SAMPLING_FREQUENCY_HZ = 1_000.0
DURATION_S = 2.0
WAVELET = BandWavelet(min_frequency_hz=3.0, max_frequency_hz=80.0)
MODE_0_ONLY = ((0, 1.0, 1.0, 120.0),)
THREE_MODES = ((0, 1.0, 1.0, 120.0), (1, 0.8, 1.0, 120.0), (2, 0.6, 1.0, 120.0))


@pytest.fixture
def fresh_curves() -> Iterator[None]:
    """No curve kept before or after: a test that changes how curves are computed must not be
    given one computed before, nor leave its own."""
    paths.cache_clear()
    yield
    paths.cache_clear()


def content(
    excitations: tuple[tuple[int, float, float, float], ...] = (),
    direct_p_wave: float = 0.0,
    head_waves: float = 0.0,
    reflections: float = 0.0,
    air_wave: float = 0.0,
    quality_factor: float = 30.0,
) -> ShotContent:
    """A shot's content, each of its `excitations` a mode, its strength and its band."""
    return ShotContent(
        mode_excitations=tuple(
            ModeExcitation(
                mode=mode, strength=strength, min_frequency_hz=low, max_frequency_hz=high
            )
            for mode, strength, low, high in excitations
        ),
        direct_p_wave=direct_p_wave,
        head_waves=head_waves,
        reflections=reflections,
        air_wave=air_wave,
        quality_factor=quality_factor,
    )


def shot(
    what: ShotContent,
    source_position_m: float = SOURCE_POSITION_M,
    line: LineGround = LINE,
    receiver_positions_m: np.ndarray = RECEIVERS,
    duration_s: float = DURATION_S,
    shot_time_s: float = 0.0,
) -> tuple[np.ndarray, ShotTruth]:
    return modal_shot(
        line,
        source_position_m,
        receiver_positions_m,
        SAMPLING_FREQUENCY_HZ,
        duration_s,
        WAVELET,
        what,
        shot_time_s,
        quantity="displacement",
    )


def offsets(
    source_position_m: float = SOURCE_POSITION_M, receiver_positions_m: np.ndarray = RECEIVERS
) -> np.ndarray:
    return np.abs(receiver_positions_m - source_position_m)


def first_breaks(traces: np.ndarray) -> np.ndarray:
    """The time (s) of the first sample over 5 % of each trace's peak."""
    above = np.abs(traces) > 0.05 * np.abs(traces).max(axis=1, keepdims=True)
    return above.argmax(axis=1) / SAMPLING_FREQUENCY_HZ


def times(sample_count: int) -> np.ndarray:
    return np.arange(sample_count) / SAMPLING_FREQUENCY_HZ


def ridge(quality_factor: float) -> tuple[np.ndarray, np.ndarray]:
    """The frequencies (10 to 60 Hz) and the velocities of the phase-shift image's maximum of a
    noise-free shot of mode 0 alone, damped by `quality_factor`."""
    traces, _ = shot(content(MODE_0_ONLY, quality_factor=quality_factor))
    frequencies_hz, velocities_m_per_s, image = phase_shift(
        traces,
        SAMPLING_FREQUENCY_HZ,
        offsets(),
        min_frequency_hz=10.0,
        max_frequency_hz=60.0,
        min_velocity_m_per_s=50.0,
        max_velocity_m_per_s=1_000.0,
        velocity_count=1_901,
    )
    return frequencies_hz, velocities_m_per_s[image.argmax(axis=1)]


def test_the_image_ridge_follows_the_true_mode_0() -> None:
    frequencies_hz, picked = ridge(30.0)
    true = modes.attenuated_phase_velocities(SOIL, 0, frequencies_hz, 30.0)
    assert np.median(np.abs(picked / true - 1)) < 0.02


def test_a_window_beyond_a_fault_images_its_truth_from_a_shot_on_either_side() -> None:
    # A fault at 10.3 m between top layers of 150 and 300 m/s, and a window of 9 receivers wholly
    # beyond it (14 to 30 m). A shot past the line's start reaches the window across the fault,
    # one past its end does not; travel times add up along the line, so the fault delays every
    # receiver of the window alike, and both images of the window have their ridge on the truth
    # under it (a mean of 1/c over the path's points put the first 2.8 % off).
    soft = layered(
        thicknesses_m=(4.0, 10.0),
        shear_velocities_m_per_s=(150.0, 600.0),
        compressional_velocities_m_per_s=(400.0, 1_400.0),
        densities_kg_per_m3=(1_700.0, 2_000.0),
    )
    stiff = layered(soft.thicknesses_m, (300.0, 900.0), (700.0, 2_000.0), soft.densities_kg_per_m3)
    fault = LineGround(
        change=LateralChange.FAULT, left=soft, right=stiff, change_start_m=10.3, change_end_m=10.3
    )
    window = (RECEIVERS >= 14.0) & (RECEIVERS <= 30.0)
    for source_position_m in (-4.0, 50.0):
        traces, _ = modal_shot(
            fault,
            source_position_m,
            RECEIVERS,
            SAMPLING_FREQUENCY_HZ,
            DURATION_S,
            WAVELET,
            content(MODE_0_ONLY),
            0.0,
            quantity="displacement",
        )
        image_frequencies_hz, velocities_m_per_s, image = phase_shift(
            traces[window],
            SAMPLING_FREQUENCY_HZ,
            np.abs(RECEIVERS[window] - source_position_m),
            min_frequency_hz=25.0,
            max_frequency_hz=60.0,
            min_velocity_m_per_s=150.0,
            max_velocity_m_per_s=1_000.0,
            velocity_count=8_501,
        )
        shifted = modes.shifted_frequencies(image_frequencies_hz, 30.0)
        true = attenuated_velocities(
            1 / paths.path_slowness(fault, 14.0, 30.0, 0, shifted), image_frequencies_hz, 30.0
        )
        picked_m_per_s = velocities_m_per_s[image.argmax(axis=1)]
        assert np.median(np.abs(picked_m_per_s / true - 1)) < 0.001, (
            source_position_m
        )  # 0.005 to 0.014 % measured


def test_the_records_carry_the_attenuation_s_dispersion() -> None:
    # At Q 10 the attenuated mode 0 is 7 % faster than the elastic one at 35 Hz: the image follows
    # the attenuated one, not the elastic.
    frequencies_hz, picked = ridge(10.0)
    attenuated = modes.attenuated_phase_velocities(SOIL, 0, frequencies_hz, 10.0)
    assert np.median(np.abs(picked / attenuated - 1)) < 0.005
    assert np.median(np.abs(picked / phase_velocities(SOIL, 0, frequencies_hz) - 1)) > 0.03


def test_a_quality_factor_of_30_takes_the_30_hz_waves_46_m_further_down_to_0_6() -> None:
    # Kjartansson's constant Q damps as exp(-pi f r / (Q c)): on a half-space (c = 0.9325 Vs, 1 %
    # faster at 30 Hz for Q's dispersion), the 30 Hz part of mode 0 on the trace 46 m past the
    # nearest is exp(-0.51) = 0.600 of what it is with Q off, its spreading set aside.
    half_space = layered(
        thicknesses_m=(10.0, 10.0),
        shear_velocities_m_per_s=(300.0, 300.0),
        compressional_velocities_m_per_s=(600.0, 600.0),
        densities_kg_per_m3=(1_800.0, 1_800.0),
    )
    line = LineGround(
        change=LateralChange.NONE,
        left=half_space,
        right=half_space,
        change_start_m=0.0,
        change_end_m=0.0,
    )

    def far_over_near_at_30_hz(quality_factor: float) -> float:
        traces, _ = shot(content(MODE_0_ONLY, quality_factor=quality_factor), line=line)
        spectrum = np.abs(np.fft.rfft(traces, axis=1))
        at = np.argmin(np.abs(np.fft.rfftfreq(traces.shape[1], 1 / SAMPLING_FREQUENCY_HZ) - 30.0))
        return float(spectrum[-1, at] / spectrum[0, at])

    assert far_over_near_at_30_hz(30.0) / far_over_near_at_30_hz(1e6) == pytest.approx(
        0.600, abs=0.003
    )


def gamma_of(quality_factor: float) -> float:
    """Kjartansson's gamma: the phase velocity goes as the frequency to this power."""
    return float(np.arctan(1 / quality_factor) / np.pi)


def amplitude_at(traces: np.ndarray, frequency_hz: float) -> np.ndarray:
    """Each trace's spectral amplitude at the frequency f (Hz), its nearest bin."""
    at = np.argmin(
        np.abs(np.fft.rfftfreq(traces.shape[1], 1 / SAMPLING_FREQUENCY_HZ) - frequency_hz)
    )
    return np.abs(np.fft.rfft(traces, axis=1))[:, at]


def turned_back(traces: np.ndarray) -> np.ndarray:
    """`traces` turned back by a quarter period (their spectrum times i): a half-space's surface
    waves, -i times a causal wave (the force's half-integral takes back the excitation's growth as
    k), are so causal, and far off the wavelet itself, delayed."""
    return np.fft.irfft(1j * np.fft.rfft(traces, axis=-1), traces.shape[-1], axis=-1)


def test_a_mode_decays_by_its_group_velocity() -> None:
    # Mode 0 at 20 Hz on SOIL's layers thinned to 3/4 (SOIL's 15 Hz there) travels its energy at U,
    # 0.65 of c: at 60 m it holds exp(-2π·f_s·tan(π·gamma/2)·30 / U(f_s)) of what it holds at 30 m
    # besides its spreading, about exp(-ω·r/(2Q·U)); damped by c, a quarter more. Read from its
    # spectra before the record is cut at the shot: its excitation rises a thousandfold from 15 to
    # 25 Hz there, a step that spreads it on both sides of its arrival, and the cut takes 12 % of
    # the far trace's 20 Hz with what comes before the shot.
    thin = layered(
        tuple(0.75 * thickness for thickness in SOIL.thicknesses_m),
        SOIL.shear_velocities_m_per_s,
        SOIL.compressional_velocities_m_per_s,
        SOIL.densities_kg_per_m3,
    )
    line = LineGround(
        change=LateralChange.NONE, left=thin, right=thin, change_start_m=0.0, change_end_m=0.0
    )
    quality_factor, frequency_hz = 10.0, 20.0
    receivers = np.array([30.0, 60.0])
    spectra = shots._mode(  # pyright: ignore[reportPrivateUsage]
        line, 0.0, receivers, receivers, frequency_hz + np.array([-0.5, 0.0, 0.5]), np.arange(3),
        np.ones(3, dtype=np.complex128), 0, quality_factor, 1.0,
    )  # fmt: skip
    shifted_frequency_hz = float(
        modes.shifted_frequencies(np.array([frequency_hz]), quality_factor)[0]
    )
    around_hz = np.linspace(shifted_frequency_hz - 0.5, shifted_frequency_hz + 0.5, 11)
    group_velocity_m_per_s = float(paths.group_velocities(thin, 0, around_hz)[5])
    assert group_velocity_m_per_s < 0.7 * float(phase_velocities(thin, 0, around_hz)[5])
    damping = np.exp(
        -2
        * np.pi
        * shifted_frequency_hz
        * np.tan(np.pi * gamma_of(quality_factor) / 2)
        * 30.0
        / group_velocity_m_per_s
    )
    near, far = np.abs(spectra[:, 1])
    assert far / near == pytest.approx(np.sqrt(30.0 / 60.0) * damping, rel=0.01)


def test_the_attenuations_strength_on_a_half_space() -> None:
    # On a half-space at Q 30 and 30 Hz, the trace at 50 m holds sqrt(20/50)·exp(-2π·f_s·
    # tan(π·gamma/2)·30 / c) of the one at 20 m, c the elastic phase velocity: Kjartansson's
    # strength itself, not only its ratio to a record with Q off.
    half_space = layered(
        thicknesses_m=(10.0, 10.0),
        shear_velocities_m_per_s=(300.0, 300.0),
        compressional_velocities_m_per_s=(600.0, 600.0),
        densities_kg_per_m3=(1_800.0, 1_800.0),
    )
    line = LineGround(
        change=LateralChange.NONE,
        left=half_space,
        right=half_space,
        change_start_m=0.0,
        change_end_m=0.0,
    )
    quality_factor, frequency_hz = 30.0, 30.0
    traces, _ = shot(
        content(MODE_0_ONLY, quality_factor=quality_factor),
        source_position_m=0.0,
        line=line,
        receiver_positions_m=np.array([20.0, 50.0]),
    )
    shifted = modes.shifted_frequencies(np.array([frequency_hz]), quality_factor)
    velocity_m_per_s = float(phase_velocities(half_space, 0, shifted)[0])
    damping = np.exp(
        -2
        * np.pi
        * float(shifted[0])
        * np.tan(np.pi * gamma_of(quality_factor) / 2)
        * 30.0
        / velocity_m_per_s
    )
    near, far = amplitude_at(traces, frequency_hz)
    assert far / near == pytest.approx(np.sqrt(20.0 / 50.0) * damping, rel=0.02)


def test_the_truth_is_what_the_image_holds_at_q10() -> None:
    # A shot line at Q 10 on SOIL: the image's ridge is the truth, the elastic mode 0 at the shifted
    # frequency times Kjartansson's factor, where the elastic mode 0 at f times it is more than 1 %
    # off somewhere in the band (by about (c/U - 1)·gamma·ln(f/10)).
    frequencies_hz, picked = ridge(10.0)
    true = modes.attenuated_phase_velocities(SOIL, 0, frequencies_hz, 10.0)
    assert np.median(np.abs(picked / true - 1)) < 0.005
    at_f = attenuated_velocities(phase_velocities(SOIL, 0, frequencies_hz), frequencies_hz, 10.0)
    apart = np.abs(true / at_f - 1) > 0.01
    assert apart.any()
    assert np.median(np.abs(picked / true - 1)[apart]) < np.median(np.abs(picked / at_f - 1)[apart])


def test_where_the_group_velocity_is_not_defined_the_phase_velocity_damps() -> None:
    # A higher mode's first frequency has no group velocity (its neighbour below is missing): its
    # phase velocity damps it there. SOIL's mode 1 begins inside the band, and a stiff crust's mode
    # 0 falls steeply (its U down to 24 m/s): the records hold no NaN or inf.
    frequencies_hz = np.linspace(10.0, 30.0, 401)
    position = np.array([0.0])
    phase = paths.slowness_along(LINE, (0.0, 0.0), 1, frequencies_hz).mean(position, position)[0]
    group = paths.group_slowness_along(LINE, (0.0, 0.0), 1, frequencies_hz).mean(
        position, position
    )[0]
    velocities_m_per_s, group_velocities_m_per_s = (
        phase_velocities(SOIL, 1, frequencies_hz),
        paths.group_velocities(SOIL, 1, frequencies_hz),
    )
    undefined = np.isfinite(velocities_m_per_s) & ~(
        np.isfinite(group_velocities_m_per_s) & (group_velocities_m_per_s > 0)
    )
    assert undefined.sum() == 1
    np.testing.assert_array_equal(group[undefined], phase[undefined])
    np.testing.assert_allclose(
        group[np.isfinite(velocities_m_per_s) & ~undefined],
        1 / group_velocities_m_per_s[np.isfinite(velocities_m_per_s) & ~undefined],
    )
    np.testing.assert_array_equal(np.isnan(group), np.isnan(velocities_m_per_s))
    crust = LineGround(
        change=LateralChange.NONE,
        left=CRUST_OVER_SOFT,
        right=CRUST_OVER_SOFT,
        change_start_m=0.0,
        change_end_m=0.0,
    )
    for line in (LINE, crust):
        traces, truth = shot(content(THREE_MODES, quality_factor=10.0), line=line)
        assert np.isfinite(traces).all() and np.abs(traces).max() > 0
        assert np.isfinite(truth.surface_window_s).all()


def test_surface_waves_carry_nothing_before_their_arrival_but_the_cut_s() -> None:
    # A half-space's mode 0 on the 49 m trace, turned back by a quarter period. Q's dispersion
    # makes it faster than the elastic mode 0 above Q_REFERENCE_FREQUENCY_HZ: it arrives first at
    # the attenuated group velocity of the grid's top. Before that, the modes hold only what cutting
    # the wavelet at 120 Hz leaves, as with Q off (2.1e-3 of the energy, 6 % of the peak); a damping
    # without phase put 1.2e-2 and 22 % before the elastic arrival at Q 30, and 6.4e-2 and 72 % at
    # Q 10. This is where the damping's causality shows: every frequency arrives at once (on a
    # layered ground, a mode's own fast low frequencies come before its arrival, damped causally
    # or not).
    half_space = layered(
        thicknesses_m=(10.0, 10.0),
        shear_velocities_m_per_s=(300.0, 300.0),
        compressional_velocities_m_per_s=(600.0, 600.0),
        densities_kg_per_m3=(1_800.0, 1_800.0),
    )
    line = LineGround(
        change=LateralChange.NONE,
        left=half_space,
        right=half_space,
        change_start_m=0.0,
        change_end_m=0.0,
    )

    def before_its_arrival(quality_factor: float) -> tuple[float, float]:
        """The share of the energy, and of the peak, before the arrival less 2 samples."""
        traces, _ = shot(content(MODE_0_ONLY, quality_factor=quality_factor), line=line)
        trace, offset_m = turned_back(traces[-1]), offsets()[-1]
        top = np.linspace(119.0, 120.0, 5)
        velocities_m_per_s = attenuated_velocities(
            np.full(top.size, 0.9325 * 300.0), top, quality_factor
        )
        group = velocities_m_per_s / (
            1 - top / velocities_m_per_s * np.gradient(velocities_m_per_s, top)
        )
        early = trace[times(trace.size) < offset_m / group[-1] - 2 / SAMPLING_FREQUENCY_HZ]
        energy = (early**2).sum() / (trace**2).sum()
        return float(energy), float(np.abs(early).max() / np.abs(trace).max())

    cut_alone = before_its_arrival(1e6)
    assert cut_alone[0] < 2.5e-3 and cut_alone[1] < 0.07
    for quality_factor in (30.0, 10.0):
        energy, peak = before_its_arrival(quality_factor)
        assert energy <= cut_alone[0] and peak <= cut_alone[1], quality_factor


def test_a_wavelet_whose_top_edge_ends_inside_grid_starts_the_surface_waves_at_their_arrival() -> (
    None
):
    # The modes are known up to the grid's top: a wavelet reaching past it loses the rest of its top
    # edge in the surface waves, which then start before their arrival (the attenuated group
    # velocity at the grid's top). On a half-space at Q 30, on the trace 4 m from the shot turned
    # back by a quarter period, 2 ms before it: a few % of the peak for the library's widest
    # wavelet, whose top edge ends inside GRID_FREQUENCIES_HZ, against a sixth of it for a wavelet
    # flat to 120 Hz.
    half_space = layered(
        thicknesses_m=(10.0, 10.0),
        shear_velocities_m_per_s=(300.0, 300.0),
        compressional_velocities_m_per_s=(600.0, 600.0),
        densities_kg_per_m3=(1_800.0, 1_800.0),
    )
    line = LineGround(
        change=LateralChange.NONE,
        left=half_space,
        right=half_space,
        change_start_m=0.0,
        change_end_m=0.0,
    )
    top = np.linspace(119.0, 120.0, 5)
    velocities_m_per_s = attenuated_velocities(np.full(top.size, 0.9325 * 300.0), top, 30.0)
    arrival = (
        4.0
        / (
            velocities_m_per_s
            / (1 - top / velocities_m_per_s * np.gradient(velocities_m_per_s, top))
        )[-1]
    )

    def peak_before(wavelet: Wavelet) -> float:
        traces, _ = modal_shot(
            line,
            -4.0,
            RECEIVERS,
            SAMPLING_FREQUENCY_HZ,
            DURATION_S,
            wavelet,
            content(MODE_0_ONLY),
            0.0,
            quantity="displacement",
        )
        trace = turned_back(traces[0])
        early = trace[times(trace.size) < arrival - 2 / SAMPLING_FREQUENCY_HZ]
        return float(np.abs(early).max() / np.abs(trace).max())

    inside = BandWavelet(min_frequency_hz=3.0, max_frequency_hz=66.6)
    assert (
        inside.highest_frequency_hz
        <= GRID_FREQUENCIES_HZ[-1]
        < BandWavelet(min_frequency_hz=3.0, max_frequency_hz=120.0).highest_frequency_hz
    )
    assert (
        peak_before(inside) < 0.04
        and peak_before(BandWavelet(min_frequency_hz=3.0, max_frequency_hz=120.0)) > 0.12
    )


def test_surface_window_holds_the_modal_energy() -> None:
    traces, truth = shot(content(THREE_MODES))
    assert np.array_equal(traces, truth.surface) and not truth.body.any()  # surface waves only

    sample_times_s = times(traces.shape[1])[None, :]
    start_s, end_s = truth.surface_window_s[:, :1], truth.surface_window_s[:, 1:]
    energy = traces**2
    total = energy.sum(axis=1)
    inside = np.where((sample_times_s >= start_s) & (sample_times_s <= end_s), energy, 0.0).sum(
        axis=1
    )
    assert np.all(inside / total >= 0.99)
    # Measured from each trace: 0.5 % of its energy before the window, 0.5 % after.
    assert np.all(np.where(sample_times_s < start_s, energy, 0.0).sum(axis=1) / total <= 0.005)
    assert np.all(np.where(sample_times_s > end_s, energy, 0.0).sum(axis=1) / total <= 0.005)
    assert np.all(end_s - start_s < DURATION_S / 2)  # a window, not the whole record
    assert start_s[-1, 0] > start_s[0, 0]  # the waves reach the far trace later


def test_direct_p_first_break_is_at_r_over_vp1() -> None:
    traces, truth = shot(content(direct_p_wave=1.0))
    np.testing.assert_allclose(truth.arrival_times_s["direct_p"], offsets() / 400.0)
    assert np.allclose(
        first_breaks(traces), truth.arrival_times_s["direct_p"], atol=3 / SAMPLING_FREQUENCY_HZ
    )


def test_nothing_precedes_an_arrival() -> None:
    traces, truth = shot(content(direct_p_wave=1.0, air_wave=0.5))
    first_s = np.minimum(truth.arrival_times_s["direct_p"], truth.arrival_times_s["air"])[:, None]
    sample_times_s = times(traces.shape[1])[None, :]
    assert not np.where(
        sample_times_s < first_s, traces, 0.0
    ).any()  # exactly zero before the onset
    assert np.all(
        np.abs(np.where(sample_times_s < first_s + 2 / SAMPLING_FREQUENCY_HZ, traces, 0.0)).max(
            axis=1
        )
        > 0
    )


def test_the_truth_lists_the_arrivals_the_record_holds_and_no_other() -> None:
    # SOIL has two interfaces: a head wave of each kind, and a reflection, from each.
    _, truth = shot(content(MODE_0_ONLY, direct_p_wave=0.3))
    assert set(truth.arrival_times_s) == {"direct_p"}
    _, truth = shot(content(head_waves=0.2, air_wave=0.2))
    assert set(truth.arrival_times_s) == {"head_p_1", "head_s_1", "head_p_2", "head_s_2", "air"}
    _, truth = shot(content(reflections=0.1))
    assert set(truth.arrival_times_s) == {"reflection_1", "reflection_2"}
    _, truth = shot(content(MODE_0_ONLY))
    assert truth.arrival_times_s == {}  # surface waves only


def test_head_wave_only_beyond_its_critical_distance() -> None:
    line = LineGround(
        change=LateralChange.NONE,
        left=TEN_METRES,
        right=TEN_METRES,
        change_start_m=0.0,
        change_end_m=0.0,
    )
    _, truth = shot(content(head_waves=1.0), source_position_m=float(RECEIVERS[0]), line=line)
    for name in ("head_p_1", "head_s_1"):
        crit = np.isnan(truth.arrival_times_s[name])
        assert crit[:3].all() and not crit[-3:].any(), name

    beyond = ~np.isnan(truth.arrival_times_s["head_p_1"])
    distances_m = offsets(float(RECEIVERS[0]))[beyond]
    intercept = 2 * 10.0 * np.sqrt(1 / 400.0**2 - 1 / 1_400.0**2)  # the intercept-time line
    np.testing.assert_allclose(
        truth.arrival_times_s["head_p_1"][beyond], distances_m / 1_400.0 + intercept
    )


def test_a_refractor_slower_than_a_layer_above_makes_no_head_wave() -> None:
    inversion = layered(
        thicknesses_m=(3.0, 3.0, 10.0),
        shear_velocities_m_per_s=(250.0, 150.0, 600.0),
        compressional_velocities_m_per_s=(600.0, 400.0, 1_400.0),
        densities_kg_per_m3=(1_800.0, 1_700.0, 2_000.0),
    )
    line = LineGround(
        change=LateralChange.NONE,
        left=inversion,
        right=inversion,
        change_start_m=0.0,
        change_end_m=0.0,
    )
    _, truth = shot(content(head_waves=1.0), line=line)
    assert np.isnan(truth.arrival_times_s["head_p_1"]).all()
    assert np.isnan(truth.arrival_times_s["head_s_1"]).all()
    assert np.isfinite(truth.arrival_times_s["head_p_2"][-3:]).all()  # the half-space's still is


def test_reflections_follow_the_hyperbola_of_the_layers_above() -> None:
    _, truth = shot(content(reflections=1.0))
    distances_m = offsets()
    # Interface 1 under 2 m at 400 m/s; interface 2 under 4 m more at 600 m/s: t0 the two-way
    # vertical time, v_rms of the layers above.
    np.testing.assert_allclose(
        truth.arrival_times_s["reflection_1"],
        np.sqrt((2 * 2.0 / 400.0) ** 2 + (distances_m / 400.0) ** 2),
    )
    two_way_time_s = 2 * 2.0 / 400.0 + 2 * 4.0 / 600.0
    v_rms = np.sqrt((2 * 2.0 * 400.0 + 2 * 4.0 * 600.0) / two_way_time_s)
    np.testing.assert_allclose(
        truth.arrival_times_s["reflection_2"],
        np.sqrt(two_way_time_s**2 + (distances_m / v_rms) ** 2),
    )


def test_air_wave_at_343_m_per_s() -> None:
    traces, truth = shot(content(air_wave=1.0))
    assert np.allclose(truth.arrival_times_s["air"], offsets() / 343.0)
    assert np.allclose(
        first_breaks(traces), truth.arrival_times_s["air"], atol=3 / SAMPLING_FREQUENCY_HZ
    )

    spectrum = np.abs(np.fft.rfft(traces, axis=1)) ** 2
    frequencies_hz = np.fft.rfftfreq(traces.shape[1], 1 / SAMPLING_FREQUENCY_HZ)
    assert (
        spectrum[:, frequencies_hz >= 20.0].sum() / spectrum.sum() > 0.99
    )  # high-passed above 30 Hz


def test_no_nan_when_a_mode_has_a_cut_off_and_a_receiver_sits_on_the_source() -> None:
    assert np.isnan(
        phase_velocities(SOIL, 1, GRID_FREQUENCIES_HZ)
    ).any()  # Mode 1 has a cut-off in the band
    everything = content(
        THREE_MODES, direct_p_wave=0.3, head_waves=0.2, reflections=0.1, air_wave=0.2
    )
    traces, truth = shot(
        everything, source_position_m=float(RECEIVERS[3])
    )  # a receiver at the source
    assert np.isfinite(traces).all() and np.abs(traces[3]).max() > 0
    assert np.isfinite(truth.surface_window_s).all()


def test_a_mode_arrives_no_sooner_than_its_phase_velocity_allows() -> None:
    # A half-space: mode 0 travels at 0.9325 Vs at every frequency, so its 2-D Green's function
    # starts at r / c, and so do its traces turned back by a quarter period. A wavelet ending well
    # inside GRID_FREQUENCIES_HZ loses little to the modes' top, and no damping smears it: the
    # Hankel function alone (its phase time-reversed) puts 3e-3 before.
    half_space = layered(
        thicknesses_m=(10.0, 10.0),
        shear_velocities_m_per_s=(300.0, 300.0),
        compressional_velocities_m_per_s=(600.0, 600.0),
        densities_kg_per_m3=(1_800.0, 1_800.0),
    )
    line = LineGround(
        change=LateralChange.NONE,
        left=half_space,
        right=half_space,
        change_start_m=0.0,
        change_end_m=0.0,
    )
    low_wavelet, undamped = (
        BandWavelet(min_frequency_hz=5.0, max_frequency_hz=40.0),
        content(MODE_0_ONLY, quality_factor=1e6),
    )
    traces, _ = modal_shot(
        line,
        SOURCE_POSITION_M,
        RECEIVERS,
        SAMPLING_FREQUENCY_HZ,
        DURATION_S,
        low_wavelet,
        undamped,
        0.0,
        quantity="displacement",
    )
    onset = (offsets() / (0.9325 * 300.0) - 2 / SAMPLING_FREQUENCY_HZ)[:, None]
    traces = turned_back(traces)
    early = np.where(times(traces.shape[1])[None, :] < onset, traces, 0.0)
    assert np.all((early**2).sum(axis=1) / (traces**2).sum(axis=1) < 1e-3)


def test_a_higher_mode_fades_in_from_its_cut_off() -> None:
    # Mode 1 alone, excited at every frequency: starting short at 12.5 Hz, it would ring through the
    # record (1e-3 of its energy after 1 s, long after it has passed).
    traces, _ = shot(content(((1, 1.0, 1.0, 120.0),)))
    assert np.all((traces[:, 1_000:] ** 2).sum(axis=1) / (traces**2).sum(axis=1) < 1e-4)


# A Poisson half-space (its Rayleigh velocity sqrt(2 - 2/sqrt(3)) of its Vs), and the frequencies
# of the wavelet's band at which the tests below read its shots.
HALF_SPACE = layered((1_000.0,), (200.0,), (200.0 * math.sqrt(3.0),), (1_800.0,))
HALF_SPACE_RAYLEIGH_VELOCITY_M_PER_S = math.sqrt(2.0 - 2.0 / math.sqrt(3.0)) * 200.0
BAND_FREQUENCIES_HZ = np.arange(8.0, 61.0, 4.0)


def _half_space_spectra(receivers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The displacement spectra at BAND_FREQUENCIES_HZ of a shot at 0 into `receivers` on
    HALF_SPACE at a Q this high (no damping to speak of), and the wavelet's from its time zero."""
    line = LineGround(
        change=LateralChange.NONE,
        left=HALF_SPACE,
        right=HALF_SPACE,
        change_start_m=0.0,
        change_end_m=0.0,
    )
    traces, _ = modal_shot(
        line, 0.0, receivers, SAMPLING_FREQUENCY_HZ, 4.0, WAVELET,
        content(MODE_0_ONLY, quality_factor=1e6), 0.0, quantity="displacement",
    )  # fmt: skip
    sample_times_s = times(traces.shape[1])
    turns = (
        np.exp(-2j * np.pi * np.outer(BAND_FREQUENCIES_HZ, sample_times_s)) / SAMPLING_FREQUENCY_HZ
    )
    return traces @ turns.T, turns @ wavelet_at(WAVELET, sample_times_s)


def test_a_half_space_shot_is_lambs_rayleigh_wave_of_the_force() -> None:
    # A vertical force whose time function is the wavelet's causal half-integral (N), as
    # SPECFEM2D's: the record at r is the Rayleigh pole of Lamb's problem, the force's spectrum
    # (the wavelet's times (i2πf)^-1/2) times the excitation (m/N, Lamb's) and -i·H0⁽²⁾(kr).
    receivers = 10.0 + np.arange(24) * 2.0
    spectra, wavelet_spectrum = _half_space_spectra(receivers)
    expected = (
        wavelet_spectrum
        * (2j * np.pi * BAND_FREQUENCIES_HZ) ** -0.5
        * vertical_force_excitations(HALF_SPACE, BAND_FREQUENCIES_HZ, mode=0)
        * -1j
        * hankel2(
            0,
            np.outer(
                receivers, 2 * np.pi * BAND_FREQUENCIES_HZ / HALF_SPACE_RAYLEIGH_VELOCITY_M_PER_S
            ),
        )
    )
    np.testing.assert_allclose(spectra, expected, rtol=1e-2)


def test_a_half_space_shot_far_off_is_the_wavelet_turned_by_a_quarter_period() -> None:
    # A half-space's excitation grows as k, its far field as sqrt(k)·e^(-iπ/4) / sqrt(r), which
    # the force's half-integral takes back: far from the shot (kr over 27 here) its Rayleigh wave
    # is the wavelet's band, -i times it (its Hilbert transform), delayed by r / c_R and falling
    # as 1 / sqrt(r).
    receivers = np.array([100.0, 150.0, 200.0])
    spectra, wavelet_spectrum = _half_space_spectra(receivers)
    delays_s = np.exp(
        -2j
        * np.pi
        * np.outer(receivers / HALF_SPACE_RAYLEIGH_VELOCITY_M_PER_S, BAND_FREQUENCIES_HZ)
    )
    ratios = spectra * np.sqrt(receivers)[:, None] / (wavelet_spectrum * delays_s)
    np.testing.assert_allclose(ratios / np.abs(ratios).mean(), -1j, rtol=0, atol=1e-2)


def test_the_lines_factor_scales_its_mode() -> None:
    # A mode excited at strength 1 is the physics alone (as a vertical force excites it); the
    # line's factor scales it over its band.
    alone = shot(content(((1, 1.0, 1.0, 120.0),)))[1].surface
    scaled = shot(content(((1, 2.5, 1.0, 120.0),)))[1].surface
    np.testing.assert_allclose(scaled, 2.5 * alone, rtol=0, atol=1e-12 * np.abs(alone).max())


def test_a_denser_ground_makes_a_weaker_shot() -> None:
    # A mode's excitation is its displacement per unit force: a ground of the same velocities
    # twice as dense moves half as much, its body waves (relative to mode 0's peak) with it. Its
    # modes travel at the same velocities to the root count's tolerance (mode 1's within 1e-7 of
    # each other), so the halves agree to 1e-8 of the peak, not to the last digit.
    assert SOIL.densities_kg_per_m3 is not None
    denser = SOIL.replace(densities_kg_per_m3=2 * SOIL.densities_kg_per_m3)
    line = LineGround(
        change=LateralChange.NONE, left=denser, right=denser, change_start_m=0.0, change_end_m=0.0
    )
    what = content(THREE_MODES, direct_p_wave=0.3)
    traces, _ = shot(what)
    denser_traces, _ = shot(what, line=line)
    np.testing.assert_allclose(denser_traces, traces / 2, rtol=0, atol=1e-8 * np.abs(traces).max())


def test_a_shot_is_reciprocal_on_a_varying_ground() -> None:
    # A vertical force and a vertical receiver swapped give the same trace: a path's slowness is
    # its integral of 1/c either way, its excitation the geometric mean of its two ends' columns'.
    line = varying(SOIL, (0.0, 46.0))

    def trace(source: int, receiver: int) -> np.ndarray:
        _, truth = modal_shot(
            line, float(RECEIVERS[source]), RECEIVERS, SAMPLING_FREQUENCY_HZ, DURATION_S, WAVELET,
            content(THREE_MODES), 0.0, quantity="displacement", reach_m=50.0,
        )  # fmt: skip
        return truth.surface[receiver]

    there = trace(3, 17)
    np.testing.assert_allclose(trace(17, 3), there, rtol=0, atol=1e-12 * np.abs(there).max())


def test_a_mode_excited_at_no_strength_is_not_in_the_shot() -> None:
    with_none, _ = shot(content(((0, 1.0, 1.0, 120.0), (1, 0.0, 1.0, 120.0))))
    without, _ = shot(content(MODE_0_ONLY))
    assert np.array_equal(with_none, without)


def test_the_traces_are_their_surface_and_body_parts() -> None:
    everything = content(
        THREE_MODES, direct_p_wave=0.3, head_waves=0.2, reflections=0.1, air_wave=0.2
    )
    traces, truth = shot(everything)
    assert np.array_equal(traces, truth.surface + truth.body)
    assert truth.surface.any() and truth.body.any() and traces.dtype == np.float64
    assert traces.shape == truth.surface.shape == truth.body.shape == (24, 2_000)

    body_only, truth = shot(content(direct_p_wave=0.3))
    assert np.array_equal(body_only, truth.body) and not truth.surface.any()
    assert np.isnan(truth.surface_window_s).all()  # no surface waves, no window


@pytest.mark.parametrize("mode_0_strength", [1.0, 2.0])
def test_strengths_are_relative_to_the_mode_0_part_s_peak(mode_0_strength: float) -> None:
    excitation = ((0, mode_0_strength, 1.0, 120.0),)

    def nearest_body_over_mode_0(source_position_m: float) -> float:
        _, truth = shot(content(excitation, direct_p_wave=0.5), source_position_m=source_position_m)
        nearest = np.argmin(offsets(source_position_m))
        return np.abs(truth.body[nearest]).max() / np.abs(truth.surface).max()

    # On the trace nearest the source, the direct P is half the mode 0 part's peak, near or far.
    assert nearest_body_over_mode_0(SOURCE_POSITION_M) == pytest.approx(0.5, rel=0.02)
    assert nearest_body_over_mode_0(-20.0) == pytest.approx(0.5, rel=0.02)

    # Twice as far, half as strong (1/r).
    _, truth = shot(content(excitation, direct_p_wave=0.5), source_position_m=-2.0)
    peaks = np.abs(truth.body).max(axis=1)
    assert peaks[1] / peaks[0] == pytest.approx(0.5, rel=0.02)  # offsets 2 and 4 m


def test_a_shot_without_mode_0_takes_the_mode_0_the_wavelet_alone_would_give() -> None:
    _, alone = shot(content(direct_p_wave=0.5))
    _, flat_mode_0 = shot(
        content(((0, 1.0, 1e-3, 1e3),), direct_p_wave=0.5)
    )  # Mode 0 at 1 everywhere
    np.testing.assert_allclose(alone.body, flat_mode_0.body, rtol=1e-6, atol=1e-12)


@pytest.mark.usefixtures("fresh_curves")
def test_a_shot_needs_mode_0_along_its_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    def none_found(periods_s: np.ndarray, *args: object, **_kwargs: object) -> np.ndarray:
        max_mode = args[4]
        assert isinstance(max_mode, int)
        return np.full((max_mode + 1, periods_s.size), np.nan)

    monkeypatch.setattr(sigpipe_core, "mode_curves", none_found)
    traces, _ = shot(content())  # nothing in the shot: nothing to scale
    assert not traces.any()
    # Mode 0's own waves, and the body waves, whose strengths are relative to mode 0's peak.
    for what in (content(MODE_0_ONLY), content(direct_p_wave=0.5)):
        with pytest.raises(ValueError, match="fundamental mode"):
            shot(what)


@pytest.mark.usefixtures("fresh_curves")
def test_mode_0_missing_at_a_frequency_of_the_record_is_refused_not_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Mode 0 is drawn to exist on the grid's half hertz; between them the root search may miss it. A
    # shot whose paths lack it at one frequency of its record is refused, not made with a hole
    # there.
    real = paths.mode_velocities

    def with_a_hole(model: VelocityModel, frequencies_hz: np.ndarray, **asked: Any) -> np.ndarray:  # noqa: ANN401
        curves = real(model, frequencies_hz, **asked)
        if (
            frequencies_hz.size > GRID_FREQUENCIES_HZ.size
        ):  # a record's frequencies, not the grid's: mode 0 lost at one
            curves[0, np.argmin(np.abs(frequencies_hz - 33.3))] = np.nan
        return curves

    monkeypatch.setattr(paths, "mode_velocities", with_a_hole)
    with pytest.raises(ValueError, match=r"fundamental mode is missing.* at 33\.\d+ Hz"):
        shot(content(MODE_0_ONLY))


def test_a_late_shot_delays_every_arrival_and_the_traces() -> None:
    everything = content(
        THREE_MODES, direct_p_wave=0.3, head_waves=0.2, reflections=0.1, air_wave=0.2
    )
    on_time, truth = shot(everything)
    late, late_truth = shot(everything, shot_time_s=0.0137)

    assert not late[:, :14].any()  # nothing before the shot, as an on-time record starts at it
    assert late_truth.arrival_times_s.keys() == truth.arrival_times_s.keys()
    for name, onset in truth.arrival_times_s.items():
        np.testing.assert_allclose(late_truth.arrival_times_s[name], onset + 0.0137, err_msg=name)
    np.testing.assert_allclose(
        late_truth.surface_window_s, truth.surface_window_s + 0.0137, atol=2 / SAMPLING_FREQUENCY_HZ
    )
    # The surface waves themselves: a later shot's are the same, later (a fractional delay).
    surface = truth.surface
    delayed = np.fft.irfft(
        np.fft.rfft(surface, axis=1)
        * np.exp(
            -2j * np.pi * np.fft.rfftfreq(surface.shape[1], 1 / SAMPLING_FREQUENCY_HZ) * 0.0137
        ),
        surface.shape[1],
        axis=1,
    )
    inside = slice(100, 1_800)  # away from the record's two ends, where this delay wraps
    scale = np.abs(surface).max()
    np.testing.assert_allclose(late_truth.surface[:, inside], delayed[:, inside], atol=1e-3 * scale)
    assert np.allclose(
        first_breaks(late) - first_breaks(on_time), 0.0137, atol=1.5 / SAMPLING_FREQUENCY_HZ
    )


def test_waves_arriving_after_the_record_do_not_wrap_round_to_its_start() -> None:
    far = np.arange(12) * 2.0 + 300.0  # 303 to 325 m from the source: mode 0 reaches them late
    what = content(THREE_MODES, head_waves=0.3)  # the half-space's P head wave comes first
    short, short_truth = shot(what, receiver_positions_m=far, duration_s=0.4)
    _, long_truth = shot(what, receiver_positions_m=far, duration_s=3.0)

    # A record's first samples do not depend on how long it is: nothing comes back from its end.
    scale = np.abs(long_truth.surface).max()
    np.testing.assert_allclose(short_truth.surface, long_truth.surface[:, :400], atol=1e-4 * scale)
    # The body waves too: they follow mode 0's peak over the whole of its waves, not over the
    # record.
    np.testing.assert_allclose(short_truth.body, long_truth.body[:, :400], rtol=1e-4)
    assert np.abs(short).max() > 0 and np.abs(long_truth.surface[:, :400]).max() < 0.05 * scale


def test_a_reach_under_the_shot_s_own_changes_nothing_and_a_longer_one_only_pads_more() -> None:
    what = content(THREE_MODES, direct_p_wave=0.3, head_waves=0.2, air_wave=0.2)
    own, own_truth = shot(what)
    under, _ = modal_shot(
        LINE,
        SOURCE_POSITION_M,
        RECEIVERS,
        SAMPLING_FREQUENCY_HZ,
        DURATION_S,
        WAVELET,
        what,
        0.0,
        quantity="displacement",
        reach_m=1.0,
    )
    assert np.array_equal(under, own)  # the farthest receiver's distance is its own reach

    longer, longer_truth = modal_shot(
        LINE,
        SOURCE_POSITION_M,
        RECEIVERS,
        SAMPLING_FREQUENCY_HZ,
        DURATION_S,
        WAVELET,
        what,
        0.0,
        quantity="displacement",
        reach_m=400.0,
    )
    # The same shot: more padding only moves what wraps round from the end of a shorter one.
    assert not np.array_equal(longer, own)
    np.testing.assert_allclose(longer, own, atol=3e-3 * np.abs(own).max())
    assert all(
        np.array_equal(
            longer_truth.arrival_times_s[kind], own_truth.arrival_times_s[kind], equal_nan=True
        )
        for kind in own_truth.arrival_times_s
    )


def test_shots_padded_for_the_same_reach_share_the_curves_of_their_modes() -> None:
    gradual = varying(SOIL, (5.0, 40.0))  # a ground at every metre
    what = content(THREE_MODES)

    def curves_computed(source_position_m: float, reach_m: float | None) -> int:
        modal_shot(
            gradual,
            source_position_m,
            RECEIVERS,
            SAMPLING_FREQUENCY_HZ,
            DURATION_S,
            WAVELET,
            what,
            0.0,
            quantity="displacement",
            reach_m=reach_m,
        )
        return paths.cache_info().misses

    # The receivers and the shots on whole metres: every shot's paths cross the same grounds.
    paths.cache_clear()
    first = curves_computed(-3.0, 120.0)
    assert first > 30  # the grounds between the two ends, each ground's three modes at once
    assert curves_computed(61.0, 120.0) == first  # the same frequencies: its curves are known
    assert curves_computed(-9.0, 120.0) == first
    assert curves_computed(61.0, None) > first  # padded by its own geometry: other frequencies


def test_the_grounds_along_each_path_are_taken_at_the_step_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = shots.slowness_along
    steps: list[float] = []

    def spy(
        ground: Ground,
        span_m: tuple[float, float],
        mode: int,
        frequencies_hz: np.ndarray,
        path_step_m: float = 1.0,
    ) -> paths.SlownessAlong:
        steps.append(path_step_m)
        return real(ground, span_m, mode, frequencies_hz, path_step_m)

    monkeypatch.setattr(shots, "slowness_along", spy)
    what = content(THREE_MODES)
    default, _ = shot(what)
    assert steps and set(steps) == {1.0}  # a metre, as slowness_along's own default

    steps.clear()
    half_metre, _ = modal_shot(
        LINE,
        SOURCE_POSITION_M,
        RECEIVERS,
        SAMPLING_FREQUENCY_HZ,
        DURATION_S,
        WAVELET,
        what,
        0.0,
        quantity="displacement",
        path_step_m=0.5,
    )
    assert steps and set(steps) == {0.5}
    # A uniform ground is the same ground at any step, to the rounding of an integral.
    np.testing.assert_allclose(half_metre, default, atol=1e-9 * np.abs(default).max())


def test_a_shot_s_paths_cross_as_few_grounds_as_the_line_s_lattice_has_points() -> None:
    gradual = varying(SOIL, (5.0, 40.0))  # a ground at every point
    what = content(MODE_0_ONLY)

    def curves_computed(source_position_m: float, path_step_m: float) -> int:
        paths.cache_clear()
        modal_shot(
            gradual,
            source_position_m,
            RECEIVERS,
            SAMPLING_FREQUENCY_HZ,
            DURATION_S,
            WAVELET,
            what,
            0.0,
            quantity="displacement",
            path_step_m=path_step_m,
        )
        return paths.cache_info().misses

    # Receivers 2 m apart: the grounds at the lattice's points over them (34 of a metre's varied
    # grounds between 5 and 40 m, and the two ends'), or of half a metre's, wherever the shot
    # stands: off the lattice, its paths still read the lattice's grounds, 1/c linear between them.
    assert curves_computed(-3.0, 1.0) <= 34 + 2
    assert curves_computed(-3.0, 0.5) <= 69 + 2
    assert curves_computed(-3.3, 1.0) == curves_computed(-3.0, 1.0)
    paths.cache_clear()


def test_a_mode_excited_over_a_band_holds_its_energy_there() -> None:
    traces, _ = shot(content(((0, 1.0, 20.0, 40.0),)))  # Gaussian edges 4 and 8 Hz wide
    spectrum = np.abs(np.fft.rfft(traces, axis=1)) ** 2
    frequencies_hz = np.fft.rfftfreq(traces.shape[1], 1 / SAMPLING_FREQUENCY_HZ)
    assert (
        spectrum[:, (frequencies_hz > 10.0) & (frequencies_hz < 60.0)].sum() / spectrum.sum() > 0.99
    )


def test_a_higher_quality_factor_damps_the_far_traces_less() -> None:
    def far_over_near(quality_factor: float) -> float:
        traces, _ = shot(content(MODE_0_ONLY, quality_factor=quality_factor))
        energy = (traces**2).sum(axis=1)
        return float(energy[-1] / energy[0])

    assert far_over_near(10.0) < far_over_near(30.0) < far_over_near(100.0)


def test_the_same_shot_gives_the_same_arrays() -> None:
    everything = content(
        THREE_MODES, direct_p_wave=0.3, head_waves=0.2, reflections=0.1, air_wave=0.2
    )
    first, truth = shot(everything)
    again, truth_again = shot(everything.replace())
    assert np.array_equal(first, again)
    assert np.array_equal(truth.surface_window_s, truth_again.surface_window_s)


def test_the_truth_cannot_be_changed() -> None:
    _, truth = shot(content(MODE_0_ONLY, direct_p_wave=0.3))
    for array in (
        truth.surface_window_s,
        truth.surface,
        truth.body,
        *truth.arrival_times_s.values(),
    ):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0.0


def _excited(mode: int, strength: float, low: float, high: float) -> dict[str, object]:
    return {"mode": mode, "strength": strength, "min_frequency_hz": low, "max_frequency_hz": high}


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        pytest.param(
            {"mode_excitations": (_excited(0, -1.0, 3.0, 80.0),)},
            "strength",
            id="a negative strength",
        ),
        pytest.param(
            {"mode_excitations": (_excited(0, 1.0, 80.0, 3.0),)},
            "min_frequency_hz < max_frequency_hz",
            id="a reversed band",
        ),
        pytest.param(
            {"mode_excitations": (_excited(-1, 1.0, 3.0, 80.0),)}, "mode", id="a negative mode"
        ),
        pytest.param({"direct_p_wave": -0.1}, "direct_p_wave", id="a negative body wave"),
        pytest.param({"air_wave": float("nan")}, "air_wave", id="a NaN strength"),
        pytest.param({"quality_factor": 0.0}, "quality_factor", id="no quality factor"),
    ],
)
def test_shot_content_refuses_what_has_no_meaning(changes: dict[str, object], said: str) -> None:
    with pytest.raises(ValueError, match=said):
        content(MODE_0_ONLY).replace(**changes)


@pytest.mark.parametrize(
    ("kwargs", "said"),
    [
        pytest.param({"shot_time_s": -0.01}, "shot_time_s", id="a shot before the record"),
        pytest.param({"shot_time_s": 2.0}, "shot_time_s", id="a shot after the record"),
        pytest.param(
            {"sampling_frequency_hz": 200.0}, "Nyquist", id="a wavelet the sampling aliases"
        ),
        pytest.param({"duration_s": 0.0}, "duration_s", id="no record"),
        pytest.param({"receiver_positions_m": np.array([5.0])}, "receivers", id="one receiver"),
        pytest.param({"receiver_positions_m": np.zeros(3)}, "apart", id="receivers in one place"),
        pytest.param(
            {"source_position_m": float("nan")}, "source_position_m", id="no source position"
        ),
        pytest.param({"sampling_frequency_hz": 0.0}, "sampling_frequency_hz", id="no sampling"),
        pytest.param({"path_step_m": 0.0}, "path_step_m", id="no step"),
        pytest.param({"path_step_m": float("nan")}, "path_step_m", id="a step that is no number"),
        pytest.param({"reach_m": -1.0}, "reach_m", id="a negative reach"),
        pytest.param({"reach_m": float("nan")}, "reach_m", id="no reach"),
        pytest.param(
            {"wavelet": BandWavelet(min_frequency_hz=0.5, max_frequency_hz=80.0)},
            "modes' grid",
            id="a band below the modes' grid",
        ),
        pytest.param(
            {
                "wavelet": BandWavelet(min_frequency_hz=3.0, max_frequency_hz=25.0),
                "content": content(air_wave=0.5),
            },
            "air wave",
            id="an air wave with no band above 30 Hz",
        ),
    ],
)
def test_a_modal_shot_refuses_a_record_it_cannot_make(kwargs: dict[str, object], said: str) -> None:
    arguments: dict[str, object] = {
        "ground": LINE,
        "source_position_m": SOURCE_POSITION_M,
        "receiver_positions_m": RECEIVERS,
        "sampling_frequency_hz": SAMPLING_FREQUENCY_HZ,
        "duration_s": DURATION_S,
        "wavelet": WAVELET,
        "content": content(MODE_0_ONLY),
        "shot_time_s": 0.0,
        "quantity": "displacement",
    } | kwargs
    with pytest.raises(ValueError, match=said):
        modal_shot(**arguments)  # type: ignore[arg-type]  # a dict of mixed values


REFERENCES = DATA / "references"


@pytest.mark.parametrize("name", ["varying", "fault", "channel", "unchanged", "clean"])
def test_the_references_clean_shots_are_made_again(name: str) -> None:
    # The references' shots (data/references: the first generator's lines, made by this one): over
    # each line's ground, each shot where and when it was, padded for the line's farthest shot as a
    # line pads them.
    entry = json.loads((REFERENCES / "shots.json").read_text(encoding="utf-8"))[name]
    ground = LineGround.model_validate(entry["ground"])
    receiver_positions_m = np.array(entry["receiver_positions_m"])
    sources = np.array(list(entry["source_positions_m"].values()))
    reach = float(np.abs(receiver_positions_m[:, None] - sources[None, :]).max())
    with np.load(REFERENCES / f"{name}.npz") as reference:
        records = sorted({key.split("/")[0] for key in reference.files})
        assert len(records) == 2
        for record in records:
            traces, truth = modal_shot(
                ground,
                entry["source_positions_m"][record],
                receiver_positions_m,
                entry["sampling_frequency_hz"],
                entry["duration_s"],
                BandWavelet.model_validate(entry["wavelet"]),
                ShotContent.model_validate(entry["content"]),
                entry["shot_times_s"][record],
                quantity="displacement",
                reach_m=reach,
                path_step_m=entry["path_step_m"],
            )
            expected = reference[f"{record}/traces"]
            np.testing.assert_allclose(traces, expected, rtol=0, atol=1e-6 * np.abs(expected).max())
            np.testing.assert_array_equal(
                truth.surface_window_s, reference[f"{record}/surface_window"]
            )
            kinds = {
                key.split("/")[-1]
                for key in reference.files
                if key.startswith(f"{record}/arrivals/")
            }
            assert set(truth.arrival_times_s) == kinds
            for kind, onsets in truth.arrival_times_s.items():
                np.testing.assert_array_equal(onsets, reference[f"{record}/arrivals/{kind}"])


def test_velocity_and_acceleration_are_the_displacement_s_derivatives() -> None:
    # Differentiated on the padded record the shot is made on (its spectrum times i2πf), then
    # cut: a record cut while the waves arrive is a longer one's start, nothing wrapping round
    # from its end. Its surface waves, band-limited, are the quantity before's fourth-order
    # differences (within 1 % of their peak); its body waves, whose sharp onsets defeat those,
    # are its derivative over the band on a record they have left (within 1e-3).
    what = ShotContent(direct_p_wave=0.5, head_waves=0.3)

    def made(quantity: str, duration_s: float) -> tuple[np.ndarray, ShotTruth]:
        return modal_shot(
            LINE, SOURCE_POSITION_M, RECEIVERS, SAMPLING_FREQUENCY_HZ, duration_s, WAVELET, what,
            0.0, quantity=quantity,  # pyright: ignore[reportArgumentType]
        )  # fmt: skip

    def derivative(traces: np.ndarray) -> np.ndarray:  # inside the record
        return (
            (8 * (traces[:, 3:-1] - traces[:, 1:-3]) - (traces[:, 4:] - traces[:, :-4]))
            * SAMPLING_FREQUENCY_HZ
            / 12
        )

    quantities = ("displacement", "velocity", "acceleration")
    short = [made(quantity, 0.3) for quantity in quantities]
    long = [made(quantity, 3.0) for quantity in quantities]
    record_frequencies_hz = np.fft.rfftfreq(long[0][0].shape[1], 1 / SAMPLING_FREQUENCY_HZ)
    band = (record_frequencies_hz >= WAVELET.min_frequency_hz) & (record_frequencies_hz <= 100.0)
    for (_, lower), (higher, truth), (_, lower_long), (record_long, truth_long) in zip(
        short, short[1:], long, long[1:], strict=False
    ):
        expected = derivative(lower.surface)
        assert np.abs(truth.surface[:, 2:-2] - expected).max() <= 0.01 * np.abs(expected).max()
        body = np.fft.rfft(truth_long.body)[:, band]
        derived = (2j * np.pi * record_frequencies_hz * np.fft.rfft(lower_long.body))[:, band]
        assert np.abs(body - derived).max() <= 1e-3 * np.abs(body).max()
        np.testing.assert_allclose(truth.surface + truth.body, higher)
        scale = np.abs(record_long).max()
        np.testing.assert_allclose(higher, record_long[:, :300], rtol=0, atol=1e-4 * scale)


def test_a_zero_phase_wavelet_s_surface_waves_peak_on_their_arrival() -> None:
    # On a half-space without damping mode 0 travels at one velocity, and its far field is the
    # wavelet turned by a quarter period and delayed by r/c: turned back, a Ricker's surface waves
    # peak there, their time zero their arrival.
    half_space = layered((10.0, 1_000.0), (200.0, 200.0), (400.0, 400.0), (1_800.0, 1_800.0))
    ground = LineGround(
        change=LateralChange.NONE,
        left=half_space,
        right=half_space,
        change_start_m=0.0,
        change_end_m=0.0,
    )
    receivers = np.arange(20.0, 61.0, 10.0)
    _, truth = modal_shot(
        ground,
        0.0,
        receivers,
        1_000.0,
        1.0,
        Ricker(peak_frequency_hz=20.0),
        content(MODE_0_ONLY, quality_factor=1e6),
        0.0,
        quantity="displacement",
    )
    velocity_m_per_s = float(attenuated_phase_velocities(half_space, 0, np.array([20.0]), 1e6)[0])
    peaks = np.argmax(np.abs(turned_back(truth.surface)), axis=1) / 1_000.0
    np.testing.assert_allclose(peaks, receivers / velocity_m_per_s, rtol=0, atol=0.002)
