"""The synthetic shots (sigpipe.synthetic.shots): the surface waves summed mode by mode in the
Hankel form, the body waves and the air wave at their arrival times, and the truth of each."""

import dataclasses
from collections.abc import Iterator

import numpy as np
import pytest
import sigpipe_core

from sigpipe.algorithms.dispersion.phase_shift import phase_shift
from sigpipe.synthetic import lines, modes, shots
from sigpipe.synthetic.grounds import Ground, Lateral, LineGround, draw_variation
from sigpipe.synthetic.modes import GRID, phase_velocities
from sigpipe.synthetic.shots import (
    Q_REFERENCE_HZ,
    ShotContent,
    ShotTruth,
    Wavelet,
    attenuated_velocities,
    synthesize_shot,
)

# Task 1's soil: interfaces at 2 and 6 m over a stiff half-space. Its M1 begins near 12.5 Hz and
# its M2 near 21.5 Hz, so both have a cut-off inside the wavelet's band.
SOIL = Ground(
    thickness=(2.0, 4.0, 10.0),
    vs=(150.0, 250.0, 600.0),
    vp=(400.0, 600.0, 1400.0),
    rho=(1700.0, 1800.0, 2000.0),
)
LINE = LineGround(Lateral.NONE, SOIL, SOIL, 0.0, 0.0)
# A stiff crust over a soft layer: M0 falls steeply where the soft layer's modes meet it, its
# group velocity down to 24 m/s.
CRUST_OVER_SOFT = Ground(
    thickness=(1.8, 7.0, 1000.0),
    vs=(370.0, 143.0, 890.0),
    vp=(740.0, 286.0, 1780.0),
    rho=(1900.0, 1700.0, 2000.0),
)
# A 10 m top layer: its P head wave begins 5.96 m from the source, its S head wave 5.16 m.
TEN_METRES = Ground(
    thickness=(10.0, 10.0), vs=(150.0, 600.0), vp=(400.0, 1400.0), rho=(1700.0, 2000.0)
)
RECEIVERS = np.arange(24) * 2.0
SOURCE_X = -3.3  # off the receivers' grid: the arrivals fall between samples
SAMPLING_HZ = 1000.0
DURATION_S = 2.0
WAVELET = Wavelet(3.0, 80.0)
M0_ONLY = ((0, 1.0, 1.0, 120.0),)
THREE_MODES = ((0, 1.0, 1.0, 120.0), (1, 0.8, 1.0, 120.0), (2, 0.6, 1.0, 120.0))


def varying(ground: Ground, span_m: tuple[float, float], seed: int = 0) -> LineGround:
    """A line whose `ground` varies over `span_m` (m; a drawn variation), the same beyond."""
    variation = draw_variation(ground.n_layers, span_m, np.random.default_rng(seed))
    return LineGround(Lateral.VARYING, ground, ground, *span_m, variation=variation)


@pytest.fixture
def fresh_curves() -> Iterator[None]:
    """No curve kept before or after: a test that changes how curves are computed must not be
    given one computed before, nor leave its own."""
    modes._curves.cache_clear()  # pyright: ignore[reportPrivateUsage]
    yield
    modes._curves.cache_clear()  # pyright: ignore[reportPrivateUsage]


def content(
    excitation: tuple[tuple[int, float, float, float], ...] = (),
    direct_p: float = 0.0,
    head_waves: float = 0.0,
    reflections: float = 0.0,
    air_wave: float = 0.0,
    q: float = 30.0,
) -> ShotContent:
    return ShotContent(excitation, direct_p, head_waves, reflections, air_wave, q)


def shot(
    what: ShotContent,
    source_x: float = SOURCE_X,
    line: LineGround = LINE,
    receiver_x: np.ndarray = RECEIVERS,
    duration_s: float = DURATION_S,
    shot_time_s: float = 0.0,
) -> tuple[np.ndarray, ShotTruth]:
    return synthesize_shot(
        line, source_x, receiver_x, SAMPLING_HZ, duration_s, WAVELET, what, shot_time_s
    )


def offsets(source_x: float = SOURCE_X, receiver_x: np.ndarray = RECEIVERS) -> np.ndarray:
    return np.abs(receiver_x - source_x)


def first_breaks(xt: np.ndarray) -> np.ndarray:
    """The time (s) of the first sample over 5 % of each trace's peak."""
    above = np.abs(xt) > 0.05 * np.abs(xt).max(axis=1, keepdims=True)
    return above.argmax(axis=1) / SAMPLING_HZ


def times(n_samples: int) -> np.ndarray:
    return np.arange(n_samples) / SAMPLING_HZ


def ridge(q: float) -> tuple[np.ndarray, np.ndarray]:
    """The frequencies (10 to 60 Hz) and the velocities of the phase-shift image's maximum of a
    noise-free shot of M0 alone, damped by q."""
    xt, _ = shot(content(M0_ONLY, q=q))
    fs, vs, image = phase_shift(
        xt, SAMPLING_HZ, offsets(), fmin=10.0, fmax=60.0, vmin=50.0, vmax=1000.0, nv=1901
    )
    return fs.astype(np.float64), vs[image.argmax(axis=1)]


def test_the_image_ridge_follows_the_true_m0() -> None:
    fs, picked = ridge(30.0)
    true = shots.attenuated_phase_velocities(SOIL, 0, fs, 30.0)
    assert np.median(np.abs(picked / true - 1)) < 0.02


def test_a_window_beyond_a_fault_images_its_truth_from_a_shot_on_either_side() -> None:
    # A fault at 10.3 m between top layers of 150 and 300 m/s, and a window of 9 receivers wholly
    # beyond it (14 to 30 m). A shot past the line's start reaches the window across the fault,
    # one past its end does not; travel times add up along the line, so the fault delays every
    # receiver of the window alike, and both images of the window have their ridge on the truth
    # under it (a mean of 1/c over the path's points put the first 2.8 % off).
    soft = Ground(
        thickness=(4.0, 10.0), vs=(150.0, 600.0), vp=(400.0, 1400.0), rho=(1700.0, 2000.0)
    )
    stiff = dataclasses.replace(soft, vs=(300.0, 900.0), vp=(700.0, 2000.0))
    fault = LineGround(Lateral.FAULT, soft, stiff, 10.3, 10.3)
    window = (RECEIVERS >= 14.0) & (RECEIVERS <= 30.0)
    for source_x in (-4.0, 50.0):
        xt, _ = synthesize_shot(
            fault, source_x, RECEIVERS, SAMPLING_HZ, DURATION_S, WAVELET, content(M0_ONLY)
        )
        fs, vs, image = phase_shift(
            xt[window],
            SAMPLING_HZ,
            np.abs(RECEIVERS[window] - source_x),
            fmin=25.0,
            fmax=60.0,
            vmin=150.0,
            vmax=1000.0,
            nv=8501,
        )
        f = fs.astype(np.float64)
        shifted = shots.shifted_frequencies(f, 30.0)
        true = attenuated_velocities(
            1 / modes.path_slowness(fault, 14.0, 30.0, 0, shifted), f, 30.0
        )
        picked = vs[image.argmax(axis=1)]
        assert np.median(np.abs(picked / true - 1)) < 0.001, source_x  # 0.005 to 0.014 % measured


def test_the_records_carry_the_attenuation_s_dispersion() -> None:
    # At Q 10 the attenuated M0 is 7 % faster than the elastic one at 35 Hz: the image follows
    # the attenuated one, not the elastic.
    fs, picked = ridge(10.0)
    attenuated = shots.attenuated_phase_velocities(SOIL, 0, fs, 10.0)
    assert np.median(np.abs(picked / attenuated - 1)) < 0.005
    assert np.median(np.abs(picked / phase_velocities(SOIL, 0, fs) - 1)) > 0.03


def test_q_30_takes_the_30_hz_waves_46_m_further_down_to_0_6() -> None:
    # Kjartansson's constant Q damps as exp(-pi f r / (Q c)): on a half-space (c = 0.9325 Vs, 1 %
    # faster at 30 Hz for Q's dispersion), the 30 Hz part of M0 on the trace 46 m past the
    # nearest is exp(-0.51) = 0.600 of what it is with Q off, its spreading set aside.
    half_space = Ground(
        thickness=(10.0, 10.0), vs=(300.0, 300.0), vp=(600.0, 600.0), rho=(1800.0, 1800.0)
    )
    line = LineGround(Lateral.NONE, half_space, half_space, 0.0, 0.0)

    def far_over_near_at_30_hz(q: float) -> float:
        xt, _ = shot(content(M0_ONLY, q=q), line=line)
        spectrum = np.abs(np.fft.rfft(xt, axis=1))
        at = np.argmin(np.abs(np.fft.rfftfreq(xt.shape[1], 1 / SAMPLING_HZ) - 30.0))
        return float(spectrum[-1, at] / spectrum[0, at])

    assert far_over_near_at_30_hz(30.0) / far_over_near_at_30_hz(1e6) == pytest.approx(
        0.600, abs=0.003
    )


def test_attenuated_velocities_are_kjartansson_s_constant_q() -> None:
    fs = np.array([1.0, 5.0, 10.0, 35.0, 100.0, 120.0])
    elastic = np.array([500.0, 400.0, 300.0, np.nan, 200.0, 150.0])
    for q in (10.0, 30.0, 100.0):
        gamma = np.arctan(1 / q) / np.pi  # the phase velocity goes as the frequency^gamma
        expected = elastic * (fs / Q_REFERENCE_HZ) ** gamma
        np.testing.assert_allclose(attenuated_velocities(elastic, fs, q), expected)
    assert Q_REFERENCE_HZ == 10.0  # inside GRID: the elastic velocity there
    at_30 = attenuated_velocities(elastic, fs, 30.0) / elastic
    assert at_30[2] == 1.0 and at_30[4] == pytest.approx(1.0247, abs=1e-4)  # 2.5 % at 100 Hz
    assert np.isnan(at_30[3])
    for q, frequencies in ((0.0, fs), (30.0, np.array([0.0, 10.0]))):
        with pytest.raises(ValueError, match=r"q|frequencies"):
            attenuated_velocities(np.ones(frequencies.size), frequencies, q)


def gamma_of(q: float) -> float:
    """Kjartansson's gamma: the phase velocity goes as the frequency to this power."""
    return float(np.arctan(1 / q) / np.pi)


def amplitude_at(xt: np.ndarray, f: float) -> np.ndarray:
    """Each trace's spectral amplitude at the frequency f (Hz), its nearest bin."""
    at = np.argmin(np.abs(np.fft.rfftfreq(xt.shape[1], 1 / SAMPLING_HZ) - f))
    return np.abs(np.fft.rfft(xt, axis=1))[:, at]


def test_a_half_spaces_wavenumber_is_kjartanssons() -> None:
    # Where the group velocity is the phase velocity, the wavenumber is Kjartansson's:
    # k = 2π·f·S·(f/10)^-gamma·(1 - i·tan(π·gamma/2)).
    fs = np.array([1.0, 5.0, 10.0, 35.0, 120.0])
    slowness = np.full(fs.size, 1 / 279.75)
    for q in (10.0, 30.0, 100.0):
        gamma = gamma_of(q)
        expected = (
            2 * np.pi * fs * slowness * (fs / 10.0) ** -gamma * (1 - 1j * np.tan(np.pi * gamma / 2))
        )
        np.testing.assert_allclose(shots.wavenumbers(slowness, slowness, fs, q), expected)


def test_the_wavenumber_reads_the_curves_at_the_shifted_frequency() -> None:
    # One Q in every layer gives every velocity Kjartansson's factor: the mode at f is the elastic
    # one at f_s = f·(f/10)^-gamma, its velocity times the factor; its damping goes by the elastic
    # group velocity there. On SOIL, dispersive, that is not the elastic M0 at f attenuated.
    q, fs = 10.0, np.linspace(5.0, 60.0, 111)
    gamma = gamma_of(q)
    shifted = shots.shifted_frequencies(fs, q)
    np.testing.assert_allclose(shifted, fs * (fs / Q_REFERENCE_HZ) ** -gamma)
    c, u = phase_velocities(SOIL, 0, shifted), modes.group_velocities(SOIL, 0, shifted)
    k = shots.wavenumbers(1 / c, 1 / u, fs, q)
    np.testing.assert_allclose(np.real(k), 2 * np.pi * shifted / c)
    np.testing.assert_allclose(np.imag(k), -2 * np.pi * shifted * np.tan(np.pi * gamma / 2) / u)
    attenuated = shots.attenuated_phase_velocities(SOIL, 0, fs, q)
    np.testing.assert_allclose(2 * np.pi * fs / np.real(k), attenuated)
    np.testing.assert_allclose(attenuated, (fs / Q_REFERENCE_HZ) ** gamma * c)
    at_f = attenuated_velocities(phase_velocities(SOIL, 0, fs), fs, q)
    assert np.abs(attenuated / at_f - 1).max() > 0.01


def test_a_mode_decays_by_its_group_velocity() -> None:
    # M0 at 20 Hz on SOIL's layers thinned to 3/4 (SOIL's 15 Hz there) travels its energy at U,
    # 0.65 of c: the trace at 60 m holds exp(-2π·f_s·tan(π·gamma/2)·30 / U(f_s)) of the one at
    # 30 m besides its spreading, about exp(-ω·r/(2Q·U)); damped by c, a quarter more. (SOIL's own
    # 20 Hz is its Airy phase, U's least, where the far trace holds so little that what the record
    # leaves before the shot weighs 30 % on it.)
    thin = dataclasses.replace(SOIL, thickness=tuple(0.75 * h for h in SOIL.thickness))
    line = LineGround(Lateral.NONE, thin, thin, 0.0, 0.0)
    q, f = 10.0, 20.0
    xt, _ = shot(content(M0_ONLY, q=q), source_x=0.0, line=line, receiver_x=np.array([30.0, 60.0]))
    f_s = float(shots.shifted_frequencies(np.array([f]), q)[0])
    around = np.linspace(f_s - 0.5, f_s + 0.5, 11)
    u = float(modes.group_velocities(thin, 0, around)[5])
    assert u < 0.7 * float(phase_velocities(thin, 0, around)[5])
    damping = np.exp(-2 * np.pi * f_s * np.tan(np.pi * gamma_of(q) / 2) * 30.0 / u)
    near, far = amplitude_at(xt, f)
    assert far / near == pytest.approx(np.sqrt(30.0 / 60.0) * damping, rel=0.03)


def test_the_attenuations_strength_on_a_half_space() -> None:
    # On a half-space at Q 30 and 30 Hz, the trace at 50 m holds sqrt(20/50)·exp(-2π·f_s·
    # tan(π·gamma/2)·30 / c) of the one at 20 m, c the elastic phase velocity: Kjartansson's
    # strength itself, not only its ratio to a record with Q off.
    half_space = Ground(
        thickness=(10.0, 10.0), vs=(300.0, 300.0), vp=(600.0, 600.0), rho=(1800.0, 1800.0)
    )
    line = LineGround(Lateral.NONE, half_space, half_space, 0.0, 0.0)
    q, f = 30.0, 30.0
    xt, _ = shot(content(M0_ONLY, q=q), source_x=0.0, line=line, receiver_x=np.array([20.0, 50.0]))
    f_s = shots.shifted_frequencies(np.array([f]), q)
    c = float(phase_velocities(half_space, 0, f_s)[0])
    damping = np.exp(-2 * np.pi * float(f_s[0]) * np.tan(np.pi * gamma_of(q) / 2) * 30.0 / c)
    near, far = amplitude_at(xt, f)
    assert far / near == pytest.approx(np.sqrt(20.0 / 50.0) * damping, rel=0.02)


def test_the_truth_is_what_the_image_holds_at_q10() -> None:
    # A shot line at Q 10 on SOIL: the image's ridge is the truth, the elastic M0 at the shifted
    # frequency times Kjartansson's factor, where the elastic M0 at f times it is more than 1 %
    # off somewhere in the band (by about (c/U - 1)·gamma·ln(f/10)).
    truth = lines.Truth(LINE, 10.0, 1.0, {}, {}, frozenset())
    fs, picked = ridge(10.0)
    true = truth.m0_under(float(RECEIVERS[0]), float(RECEIVERS[-1]), fs)
    np.testing.assert_allclose(true, shots.attenuated_phase_velocities(SOIL, 0, fs, 10.0))
    assert np.median(np.abs(picked / true - 1)) < 0.005
    at_f = attenuated_velocities(phase_velocities(SOIL, 0, fs), fs, 10.0)
    apart = np.abs(true / at_f - 1) > 0.01
    assert apart.any()
    assert np.median(np.abs(picked / true - 1)[apart]) < np.median(np.abs(picked / at_f - 1)[apart])


def test_little_comes_before_the_arrival_at_q10() -> None:
    # On SOIL at Q 10, the trace 4 m from the shot: before the fastest attenuated group velocity
    # of its band brings it (2 samples' rise aside), under 2 % of its energy, as with Q off. What
    # comes that early is the mode's own low frequencies, fast but long: a damping without its
    # phase smears each frequency about its own, later arrival (22 % of the peak before it on a
    # half-space's far trace at Q 30, R19), which the half-space's test above catches.
    q = 10.0
    xt, _ = shot(content(M0_ONLY, q=q), source_x=0.0, receiver_x=np.array([4.0, 8.0]))
    fs = np.arange(1.0, 120.0, 0.05)
    c = shots.attenuated_phase_velocities(SOIL, 0, fs, q)
    group = c / (1 - fs / c * np.gradient(c, fs))
    trace = xt[0]
    early = trace[times(trace.size) < 4.0 / float(np.nanmax(group)) - 2 / SAMPLING_HZ]
    assert (early**2).sum() / (trace**2).sum() < 0.02


def test_where_the_group_velocity_is_not_defined_the_phase_velocity_damps() -> None:
    # A higher mode's first frequency has no group velocity (its neighbour below is missing): its
    # phase velocity damps it there. SOIL's M1 begins inside the band, and a stiff crust's M0
    # falls steeply (its U down to 24 m/s): the records hold no NaN or inf.
    fs = np.linspace(10.0, 30.0, 401)
    x = np.array([0.0])
    phase = modes.slowness_along(LINE, (0.0, 0.0), 1, fs).mean(x, x)[0]
    group = modes.group_slowness_along(LINE, (0.0, 0.0), 1, fs).mean(x, x)[0]
    c, u = phase_velocities(SOIL, 1, fs), modes.group_velocities(SOIL, 1, fs)
    undefined = np.isfinite(c) & ~(np.isfinite(u) & (u > 0))
    assert undefined.sum() == 1
    np.testing.assert_array_equal(group[undefined], phase[undefined])
    np.testing.assert_allclose(
        group[np.isfinite(c) & ~undefined], 1 / u[np.isfinite(c) & ~undefined]
    )
    np.testing.assert_array_equal(np.isnan(group), np.isnan(c))
    crust = LineGround(Lateral.NONE, CRUST_OVER_SOFT, CRUST_OVER_SOFT, 0.0, 0.0)
    for line in (LINE, crust):
        xt, truth = shot(content(THREE_MODES, q=10.0), line=line)
        assert np.isfinite(xt).all() and np.abs(xt).max() > 0
        assert np.isfinite(truth.surface_window).all()


def test_surface_waves_carry_nothing_before_their_arrival_but_the_cut_s() -> None:
    # A half-space's M0 on the 49 m trace. Q's dispersion makes it faster than the elastic M0
    # above Q_REFERENCE_HZ: it arrives first at the attenuated group velocity of GRID's top.
    # Before that, the modes hold only what cutting the wavelet at 120 Hz leaves, as with Q off
    # (2.1e-3 of the energy, 6 % of the peak); a damping without phase put 1.2e-2 and 22 % before
    # the elastic arrival at Q 30, and 6.4e-2 and 72 % at Q 10.
    half_space = Ground(
        thickness=(10.0, 10.0), vs=(300.0, 300.0), vp=(600.0, 600.0), rho=(1800.0, 1800.0)
    )
    line = LineGround(Lateral.NONE, half_space, half_space, 0.0, 0.0)

    def before_its_arrival(q: float) -> tuple[float, float]:
        """The share of the energy, and of the peak, before the arrival less 2 samples."""
        xt, _ = shot(content(M0_ONLY, q=q), line=line)
        trace, r = xt[-1], offsets()[-1]
        top = np.linspace(119.0, 120.0, 5)
        c = attenuated_velocities(np.full(top.size, 0.9325 * 300.0), top, q)
        group = c / (1 - top / c * np.gradient(c, top))
        early = trace[times(trace.size) < r / group[-1] - 2 / SAMPLING_HZ]
        energy = (early**2).sum() / (trace**2).sum()
        return float(energy), float(np.abs(early).max() / np.abs(trace).max())

    cut_alone = before_its_arrival(1e6)
    assert cut_alone[0] < 2.5e-3 and cut_alone[1] < 0.07
    for q in (30.0, 10.0):
        energy, peak = before_its_arrival(q)
        assert energy <= cut_alone[0] and peak <= cut_alone[1], q


def test_a_wavelet_whose_top_edge_ends_inside_grid_starts_the_surface_waves_at_their_arrival() -> (
    None
):
    # The modes are known up to GRID's top: a wavelet reaching past it loses the rest of its top
    # edge in the surface waves, which then start before their arrival (the attenuated group
    # velocity at GRID's top). On a half-space at Q 30, on the trace 4 m from the shot, 2 ms
    # before it: a few % of the peak for the library's widest wavelet, whose top edge ends inside
    # GRID, against a sixth of it for a wavelet flat to 120 Hz.
    half_space = Ground(
        thickness=(10.0, 10.0), vs=(300.0, 300.0), vp=(600.0, 600.0), rho=(1800.0, 1800.0)
    )
    line = LineGround(Lateral.NONE, half_space, half_space, 0.0, 0.0)
    top = np.linspace(119.0, 120.0, 5)
    c = attenuated_velocities(np.full(top.size, 0.9325 * 300.0), top, 30.0)
    arrival = 4.0 / (c / (1 - top / c * np.gradient(c, top)))[-1]

    def peak_before(wavelet: Wavelet) -> float:
        xt, _ = synthesize_shot(
            line, -4.0, RECEIVERS, SAMPLING_HZ, DURATION_S, wavelet, content(M0_ONLY)
        )
        early = xt[0, times(xt.shape[1]) < arrival - 2 / SAMPLING_HZ]
        return float(np.abs(early).max() / np.abs(xt[0]).max())

    inside = Wavelet(3.0, 66.6)
    assert inside.top_hz <= GRID[-1] < Wavelet(3.0, 120.0).top_hz
    assert peak_before(inside) < 0.04 and peak_before(Wavelet(3.0, 120.0)) > 0.12


def test_surface_window_holds_the_modal_energy() -> None:
    xt, truth = shot(content(THREE_MODES))
    assert np.array_equal(xt, truth.surface) and not truth.body.any()  # surface waves only

    t = times(xt.shape[1])[None, :]
    start, end = truth.surface_window[:, :1], truth.surface_window[:, 1:]
    energy = xt**2
    total = energy.sum(axis=1)
    inside = np.where((t >= start) & (t <= end), energy, 0.0).sum(axis=1)
    assert np.all(inside / total >= 0.99)
    # Measured from each trace: 0.5 % of its energy before the window, 0.5 % after.
    assert np.all(np.where(t < start, energy, 0.0).sum(axis=1) / total <= 0.005)
    assert np.all(np.where(t > end, energy, 0.0).sum(axis=1) / total <= 0.005)
    assert np.all(end - start < DURATION_S / 2)  # a window, not the whole record
    assert start[-1, 0] > start[0, 0]  # the waves reach the far trace later


def test_direct_p_first_break_is_at_r_over_vp1() -> None:
    xt, truth = shot(content(direct_p=1.0))
    np.testing.assert_allclose(truth.arrivals["direct_p"], offsets() / 400.0)
    assert np.allclose(first_breaks(xt), truth.arrivals["direct_p"], atol=3 / SAMPLING_HZ)


def test_nothing_precedes_an_arrival() -> None:
    xt, truth = shot(content(direct_p=1.0, air_wave=0.5))
    first = np.minimum(truth.arrivals["direct_p"], truth.arrivals["air"])[:, None]
    t = times(xt.shape[1])[None, :]
    assert not np.where(t < first, xt, 0.0).any()  # exactly zero before the onset
    assert np.all(np.abs(np.where(t < first + 2 / SAMPLING_HZ, xt, 0.0)).max(axis=1) > 0)


def test_the_truth_lists_the_arrivals_the_record_holds_and_no_other() -> None:
    # SOIL has two interfaces: a head wave of each kind, and a reflection, from each.
    _, truth = shot(content(M0_ONLY, direct_p=0.3))
    assert set(truth.arrivals) == {"direct_p"}
    _, truth = shot(content(head_waves=0.2, air_wave=0.2))
    assert set(truth.arrivals) == {"head_p_1", "head_s_1", "head_p_2", "head_s_2", "air"}
    _, truth = shot(content(reflections=0.1))
    assert set(truth.arrivals) == {"reflection_1", "reflection_2"}
    _, truth = shot(content(M0_ONLY))
    assert truth.arrivals == {}  # surface waves only


def test_head_wave_only_beyond_its_critical_distance() -> None:
    line = LineGround(Lateral.NONE, TEN_METRES, TEN_METRES, 0.0, 0.0)
    _, truth = shot(content(head_waves=1.0), source_x=float(RECEIVERS[0]), line=line)
    for name in ("head_p_1", "head_s_1"):
        crit = np.isnan(truth.arrivals[name])
        assert crit[:3].all() and not crit[-3:].any(), name

    beyond = ~np.isnan(truth.arrivals["head_p_1"])
    x = offsets(float(RECEIVERS[0]))[beyond]
    intercept = 2 * 10.0 * np.sqrt(1 / 400.0**2 - 1 / 1400.0**2)  # the intercept-time line
    np.testing.assert_allclose(truth.arrivals["head_p_1"][beyond], x / 1400.0 + intercept)


def test_a_refractor_slower_than_a_layer_above_makes_no_head_wave() -> None:
    inversion = Ground(
        thickness=(3.0, 3.0, 10.0),
        vs=(250.0, 150.0, 600.0),
        vp=(600.0, 400.0, 1400.0),
        rho=(1800.0, 1700.0, 2000.0),
    )
    line = LineGround(Lateral.NONE, inversion, inversion, 0.0, 0.0)
    _, truth = shot(content(head_waves=1.0), line=line)
    assert np.isnan(truth.arrivals["head_p_1"]).all()
    assert np.isnan(truth.arrivals["head_s_1"]).all()
    assert np.isfinite(truth.arrivals["head_p_2"][-3:]).all()  # the half-space's still is


def test_reflections_follow_the_hyperbola_of_the_layers_above() -> None:
    _, truth = shot(content(reflections=1.0))
    x = offsets()
    # Interface 1 under 2 m at 400 m/s; interface 2 under 4 m more at 600 m/s: t0 the two-way
    # vertical time, v_rms of the layers above.
    np.testing.assert_allclose(
        truth.arrivals["reflection_1"], np.sqrt((2 * 2.0 / 400.0) ** 2 + (x / 400.0) ** 2)
    )
    t0 = 2 * 2.0 / 400.0 + 2 * 4.0 / 600.0
    v_rms = np.sqrt((2 * 2.0 * 400.0 + 2 * 4.0 * 600.0) / t0)
    np.testing.assert_allclose(truth.arrivals["reflection_2"], np.sqrt(t0**2 + (x / v_rms) ** 2))


def test_air_wave_at_343_m_per_s() -> None:
    xt, truth = shot(content(air_wave=1.0))
    assert np.allclose(truth.arrivals["air"], offsets() / 343.0)
    assert np.allclose(first_breaks(xt), truth.arrivals["air"], atol=3 / SAMPLING_HZ)

    spectrum = np.abs(np.fft.rfft(xt, axis=1)) ** 2
    fs = np.fft.rfftfreq(xt.shape[1], 1 / SAMPLING_HZ)
    assert spectrum[:, fs >= 20.0].sum() / spectrum.sum() > 0.99  # high-passed above 30 Hz


def test_no_nan_when_a_mode_has_a_cut_off_and_a_receiver_sits_on_the_source() -> None:
    assert np.isnan(phase_velocities(SOIL, 1, GRID)).any()  # M1 has a cut-off in the band
    everything = content(THREE_MODES, direct_p=0.3, head_waves=0.2, reflections=0.1, air_wave=0.2)
    xt, truth = shot(everything, source_x=float(RECEIVERS[3]))  # a receiver at the source
    assert np.isfinite(xt).all() and np.abs(xt[3]).max() > 0
    assert np.isfinite(truth.surface_window).all()


def test_a_mode_arrives_no_sooner_than_its_phase_velocity_allows() -> None:
    # A half-space: M0 travels at 0.9325 Vs at every frequency, so its 2-D Green's function
    # starts at r / c. A wavelet ending well inside GRID loses little to the modes' top, and no
    # damping smears it: the Hankel function alone (its phase time-reversed) puts 3e-3 before.
    half_space = Ground(
        thickness=(10.0, 10.0), vs=(300.0, 300.0), vp=(600.0, 600.0), rho=(1800.0, 1800.0)
    )
    line = LineGround(Lateral.NONE, half_space, half_space, 0.0, 0.0)
    low_wavelet, undamped = Wavelet(5.0, 40.0), content(M0_ONLY, q=1e6)
    xt, _ = synthesize_shot(
        line, SOURCE_X, RECEIVERS, SAMPLING_HZ, DURATION_S, low_wavelet, undamped
    )
    onset = (offsets() / (0.9325 * 300.0) - 2 / SAMPLING_HZ)[:, None]
    early = np.where(times(xt.shape[1])[None, :] < onset, xt, 0.0)
    assert np.all((early**2).sum(axis=1) / (xt**2).sum(axis=1) < 1e-3)


def test_a_higher_mode_fades_in_from_its_cut_off() -> None:
    # M1 alone, excited at every frequency: starting short at 12.5 Hz, it would ring through the
    # record (1e-3 of its energy after 1 s, long after it has passed).
    xt, _ = shot(content(((1, 1.0, 1.0, 120.0),)))
    assert np.all((xt[:, 1000:] ** 2).sum(axis=1) / (xt**2).sum(axis=1) < 1e-4)


def test_a_mode_fades_in_and_out_where_it_exists() -> None:
    fs = np.arange(1.0, 120.25, 0.25)
    exists = (fs >= 10.0) & (fs <= 100.0)  # a mode from 10 Hz, gone above 100 Hz
    weight = shots._fades(exists, fs)
    assert not weight[~exists].any()
    np.testing.assert_allclose(weight[(fs > 20.0) & (fs < 30.0)], 1.0, atol=0.01)
    # In over a fifth of 10 Hz, out over a fifth of 100 Hz, each from 0 at its edge.
    assert weight[exists][0] < 0.01 and weight[exists][-1] < 0.01
    assert np.all(np.diff(weight[exists & (fs <= 15.0)]) > 0)
    assert np.all(np.diff(weight[exists & (fs >= 40.0)]) < 0)


def test_a_mode_excited_at_no_strength_is_not_in_the_shot() -> None:
    with_none, _ = shot(content(((0, 1.0, 1.0, 120.0), (1, 0.0, 1.0, 120.0))))
    without, _ = shot(content(M0_ONLY))
    assert np.array_equal(with_none, without)


def test_the_traces_are_their_surface_and_body_parts() -> None:
    everything = content(THREE_MODES, direct_p=0.3, head_waves=0.2, reflections=0.1, air_wave=0.2)
    xt, truth = shot(everything)
    assert np.array_equal(xt, truth.surface + truth.body)
    assert truth.surface.any() and truth.body.any() and xt.dtype == np.float64
    assert xt.shape == truth.surface.shape == truth.body.shape == (24, 2000)

    body_only, truth = shot(content(direct_p=0.3))
    assert np.array_equal(body_only, truth.body) and not truth.surface.any()
    assert np.isnan(truth.surface_window).all()  # no surface waves, no window


@pytest.mark.parametrize("m0_strength", [1.0, 2.0])
def test_strengths_are_relative_to_the_m0_part_s_peak(m0_strength: float) -> None:
    excitation = ((0, m0_strength, 1.0, 120.0),)

    def nearest_body_over_m0(source_x: float) -> float:
        _, truth = shot(content(excitation, direct_p=0.5), source_x=source_x)
        nearest = np.argmin(offsets(source_x))
        return np.abs(truth.body[nearest]).max() / np.abs(truth.surface).max()

    # On the trace nearest the source, the direct P is half the M0 part's peak, near or far.
    assert nearest_body_over_m0(SOURCE_X) == pytest.approx(0.5, rel=0.02)
    assert nearest_body_over_m0(-20.0) == pytest.approx(0.5, rel=0.02)

    # Twice as far, half as strong (1/r).
    _, truth = shot(content(excitation, direct_p=0.5), source_x=-2.0)
    peaks = np.abs(truth.body).max(axis=1)
    assert peaks[1] / peaks[0] == pytest.approx(0.5, rel=0.02)  # offsets 2 and 4 m


def test_a_shot_without_m0_takes_the_m0_the_wavelet_alone_would_give() -> None:
    _, alone = shot(content(direct_p=0.5))
    _, flat_m0 = shot(content(((0, 1.0, 1e-3, 1e3),), direct_p=0.5))  # M0 at 1 everywhere
    np.testing.assert_allclose(alone.body, flat_m0.body, rtol=1e-6, atol=1e-12)


@pytest.mark.usefixtures("fresh_curves")
def test_a_shot_needs_m0_along_its_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    def none_found(periods: np.ndarray, *args: object, **_kwargs: object) -> np.ndarray:
        max_mode = args[4]
        assert isinstance(max_mode, int)
        return np.full((max_mode + 1, periods.size), np.nan)

    monkeypatch.setattr(sigpipe_core, "mode_curves", none_found)
    xt, _ = shot(content())  # nothing in the shot: nothing to scale
    assert not xt.any()
    # M0's own waves, and the body waves, whose strengths are relative to M0's peak.
    for what in (content(M0_ONLY), content(direct_p=0.5)):
        with pytest.raises(ValueError, match="fundamental mode"):
            shot(what)


@pytest.mark.usefixtures("fresh_curves")
def test_m0_missing_at_a_frequency_of_the_record_is_refused_not_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # M0 is drawn to exist on GRID's half hertz; between them the root search may miss it. A shot
    # whose paths lack it at one frequency of its record is refused, not made with a hole there.
    real = modes._computed  # pyright: ignore[reportPrivateUsage]

    def with_a_hole(ground: Ground, count: int, fs: np.ndarray) -> np.ndarray:
        curves = real(ground, count, fs)
        if fs.size > GRID.size:  # a record's frequencies, not GRID's: M0 lost at one
            curves[0, np.argmin(np.abs(fs - 33.3))] = np.nan
        return curves

    monkeypatch.setattr(modes, "_computed", with_a_hole)
    with pytest.raises(ValueError, match=r"fundamental mode is missing.* at 33\.\d+ Hz"):
        shot(content(M0_ONLY))


def test_a_late_shot_delays_every_arrival_and_the_traces() -> None:
    everything = content(THREE_MODES, direct_p=0.3, head_waves=0.2, reflections=0.1, air_wave=0.2)
    on_time, truth = shot(everything)
    late, late_truth = shot(everything, shot_time_s=0.0137)

    assert not late[:, :14].any()  # nothing before the shot, as an on-time record starts at it
    assert late_truth.arrivals.keys() == truth.arrivals.keys()
    for name, onset in truth.arrivals.items():
        np.testing.assert_allclose(late_truth.arrivals[name], onset + 0.0137, err_msg=name)
    np.testing.assert_allclose(
        late_truth.surface_window, truth.surface_window + 0.0137, atol=2 / SAMPLING_HZ
    )
    # The surface waves themselves: a later shot's are the same, later (a fractional delay).
    surface = truth.surface
    delayed = np.fft.irfft(
        np.fft.rfft(surface, axis=1)
        * np.exp(-2j * np.pi * np.fft.rfftfreq(surface.shape[1], 1 / SAMPLING_HZ) * 0.0137),
        surface.shape[1],
        axis=1,
    )
    inside = slice(100, 1800)  # away from the record's two ends, where this delay wraps
    scale = np.abs(surface).max()
    np.testing.assert_allclose(late_truth.surface[:, inside], delayed[:, inside], atol=1e-3 * scale)
    assert np.allclose(first_breaks(late) - first_breaks(on_time), 0.0137, atol=1.5 / SAMPLING_HZ)


def test_waves_arriving_after_the_record_do_not_wrap_round_to_its_start() -> None:
    far = np.arange(12) * 2.0 + 300.0  # 303 to 325 m from the source: M0 reaches them late
    what = content(THREE_MODES, head_waves=0.3)  # the half-space's P head wave comes first
    short, short_truth = shot(what, receiver_x=far, duration_s=0.4)
    _, long_truth = shot(what, receiver_x=far, duration_s=3.0)

    # A record's first samples do not depend on how long it is: nothing comes back from its end.
    scale = np.abs(long_truth.surface).max()
    np.testing.assert_allclose(short_truth.surface, long_truth.surface[:, :400], atol=1e-4 * scale)
    # The body waves too: they follow M0's peak over the whole of its waves, not over the record.
    np.testing.assert_allclose(short_truth.body, long_truth.body[:, :400], rtol=1e-4)
    assert np.abs(short).max() > 0 and np.abs(long_truth.surface[:, :400]).max() < 0.05 * scale


def test_a_reach_under_the_shot_s_own_changes_nothing_and_a_longer_one_only_pads_more() -> None:
    what = content(THREE_MODES, direct_p=0.3, head_waves=0.2, air_wave=0.2)
    own, own_truth = shot(what)
    under, _ = synthesize_shot(
        LINE, SOURCE_X, RECEIVERS, SAMPLING_HZ, DURATION_S, WAVELET, what, reach_m=1.0
    )
    assert np.array_equal(under, own)  # the farthest receiver's distance is its own reach

    longer, longer_truth = synthesize_shot(
        LINE, SOURCE_X, RECEIVERS, SAMPLING_HZ, DURATION_S, WAVELET, what, reach_m=400.0
    )
    # The same shot: more padding only moves what wraps round from the end of a shorter one.
    assert not np.array_equal(longer, own)
    np.testing.assert_allclose(longer, own, atol=3e-3 * np.abs(own).max())
    assert all(
        np.array_equal(longer_truth.arrivals[k], own_truth.arrivals[k], equal_nan=True)
        for k in own_truth.arrivals
    )


def test_shots_padded_for_the_same_reach_share_the_curves_of_their_modes() -> None:
    gradual = varying(SOIL, (5.0, 40.0))  # a ground at every metre
    what = content(THREE_MODES)

    def curves_computed(source_x: float, reach_m: float | None) -> int:
        synthesize_shot(
            gradual, source_x, RECEIVERS, SAMPLING_HZ, DURATION_S, WAVELET, what, reach_m=reach_m
        )
        return modes._curves.cache_info().misses  # pyright: ignore[reportPrivateUsage]

    # The receivers and the shots on whole metres: every shot's paths cross the same grounds.
    modes._curves.cache_clear()  # pyright: ignore[reportPrivateUsage]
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
        line: LineGround,
        span: tuple[float, float],
        mode: int,
        fs: np.ndarray,
        step_m: float = 1.0,
    ) -> modes.SlownessAlong:
        steps.append(step_m)
        return real(line, span, mode, fs, step_m)

    monkeypatch.setattr(shots, "slowness_along", spy)
    what = content(THREE_MODES)
    default, _ = shot(what)
    assert steps and set(steps) == {1.0}  # a metre, as slowness_along's own default

    steps.clear()
    half_metre, _ = synthesize_shot(
        LINE, SOURCE_X, RECEIVERS, SAMPLING_HZ, DURATION_S, WAVELET, what, step_m=0.5
    )
    assert steps and set(steps) == {0.5}
    # A uniform ground is the same ground at any step, to the rounding of an integral.
    np.testing.assert_allclose(half_metre, default, atol=1e-9 * np.abs(default).max())


def test_a_shot_s_paths_cross_as_few_grounds_as_the_line_s_lattice_has_points() -> None:
    gradual = varying(SOIL, (5.0, 40.0))  # a ground at every point
    what = content(M0_ONLY)

    def curves_computed(source_x: float, step_m: float) -> int:
        modes._curves.cache_clear()  # pyright: ignore[reportPrivateUsage]
        synthesize_shot(
            gradual, source_x, RECEIVERS, SAMPLING_HZ, DURATION_S, WAVELET, what, step_m=step_m
        )
        return modes._curves.cache_info().misses  # pyright: ignore[reportPrivateUsage]

    # Receivers 2 m apart: the grounds at the lattice's points over them (34 of a metre's varied
    # grounds between 5 and 40 m, and the two ends'), or of half a metre's, wherever the shot stands: off
    # the lattice, its paths still read the lattice's grounds, 1/c linear between them.
    assert curves_computed(-3.0, 1.0) <= 34 + 2
    assert curves_computed(-3.0, 0.5) <= 69 + 2
    assert curves_computed(-3.3, 1.0) == curves_computed(-3.0, 1.0)
    modes._curves.cache_clear()  # pyright: ignore[reportPrivateUsage]


def test_a_mode_excited_over_a_band_holds_its_energy_there() -> None:
    xt, _ = shot(content(((0, 1.0, 20.0, 40.0),)))  # Gaussian edges 4 and 8 Hz wide
    spectrum = np.abs(np.fft.rfft(xt, axis=1)) ** 2
    fs = np.fft.rfftfreq(xt.shape[1], 1 / SAMPLING_HZ)
    assert spectrum[:, (fs > 10.0) & (fs < 60.0)].sum() / spectrum.sum() > 0.99


def test_a_higher_quality_factor_damps_the_far_traces_less() -> None:
    def far_over_near(q: float) -> float:
        xt, _ = shot(content(M0_ONLY, q=q))
        energy = (xt**2).sum(axis=1)
        return float(energy[-1] / energy[0])

    assert far_over_near(10.0) < far_over_near(30.0) < far_over_near(100.0)


def test_the_same_shot_gives_the_same_arrays() -> None:
    everything = content(THREE_MODES, direct_p=0.3, head_waves=0.2, reflections=0.1, air_wave=0.2)
    first, truth = shot(everything)
    again, truth_again = shot(dataclasses.replace(everything))
    assert np.array_equal(first, again)
    assert np.array_equal(truth.surface_window, truth_again.surface_window)


def test_the_truth_cannot_be_changed() -> None:
    _, truth = shot(content(M0_ONLY, direct_p=0.3))
    for array in (truth.surface_window, truth.surface, truth.body, *truth.arrivals.values()):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0.0


@pytest.mark.parametrize(
    ("fmin", "fmax"),
    [
        pytest.param(80.0, 3.0, id="reversed"),
        pytest.param(3.0, 3.0, id="empty"),
        pytest.param(0.5, 80.0, id="below the modes' grid"),
        pytest.param(3.0, 150.0, id="above the modes' grid"),
    ],
)
def test_a_wavelet_needs_a_band_inside_the_modes_grid(fmin: float, fmax: float) -> None:
    with pytest.raises(ValueError, match="band"):
        Wavelet(fmin, fmax)


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"excitation": ((0, -1.0, 3.0, 80.0),)}, id="a negative strength"),
        pytest.param({"excitation": ((0, 1.0, 80.0, 3.0),)}, id="a reversed band"),
        pytest.param({"excitation": ((-1, 1.0, 3.0, 80.0),)}, id="a negative mode"),
        pytest.param({"direct_p": -0.1}, id="a negative body wave"),
        pytest.param({"air_wave": float("nan")}, id="a NaN strength"),
        pytest.param({"q": 0.0}, id="no quality factor"),
    ],
)
def test_shot_content_refuses_what_has_no_meaning(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"excitation|strength|band|mode|q"):
        dataclasses.replace(content(M0_ONLY), **changes)


@pytest.mark.parametrize(
    ("kwargs", "said"),
    [
        pytest.param({"shot_time_s": -0.01}, "shot_time_s", id="a shot before the record"),
        pytest.param({"shot_time_s": 2.0}, "shot_time_s", id="a shot after the record"),
        pytest.param({"sampling_hz": 200.0}, "Nyquist", id="a wavelet the sampling aliases"),
        pytest.param({"duration_s": 0.0}, "duration_s", id="no record"),
        pytest.param({"receiver_x": np.array([5.0])}, "receivers", id="one receiver"),
        pytest.param({"receiver_x": np.zeros(3)}, "apart", id="receivers in one place"),
        pytest.param({"source_x": float("nan")}, "source_x", id="no source position"),
        pytest.param({"sampling_hz": 0.0}, "sampling_hz", id="no sampling"),
        pytest.param({"step_m": 0.0}, "step_m", id="no step"),
        pytest.param({"step_m": float("nan")}, "step_m", id="a step that is no number"),
        pytest.param({"reach_m": -1.0}, "reach_m", id="a negative reach"),
        pytest.param({"reach_m": float("nan")}, "reach_m", id="no reach"),
        pytest.param(
            {"wavelet": Wavelet(3.0, 25.0), "content": content(air_wave=0.5)},
            "air wave",
            id="an air wave with no band above 30 Hz",
        ),
    ],
)
def test_synthesize_shot_refuses_a_record_it_cannot_make(
    kwargs: dict[str, object], said: str
) -> None:
    arguments: dict[str, object] = {
        "line": LINE,
        "source_x": SOURCE_X,
        "receiver_x": RECEIVERS,
        "sampling_hz": SAMPLING_HZ,
        "duration_s": DURATION_S,
        "wavelet": WAVELET,
        "content": content(M0_ONLY),
    } | kwargs
    with pytest.raises(ValueError, match=said):
        synthesize_shot(**arguments)  # type: ignore[arg-type]  # a dict of mixed values
