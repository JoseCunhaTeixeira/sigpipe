import math
from collections.abc import Callable, Sequence

import numpy as np
import pytest

from sigpipe.algorithms.imaging.phase_shift import phase_shift
from sigpipe.algorithms.picking.dispersion.tracking import PickingParameters, pick_modes
from sigpipe.algorithms.picking.dispersion.tracking.ridges import (
    corridor,
    followed_ridge,
    lowest_ridge,
    track,
)
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion import DispersionImage

type Dispersion = Callable[[np.ndarray], np.ndarray]

# A synthetic line longer than the demo windows, so that its images resolve the modes: 48
# receivers 1 m apart (a 47 m window), 2 s records at 500 Hz, and the default dispersion grid.
SPACING = 1.0  # m
ACQUISITION = LinearAcquisition(
    source=Coordinate(x=0.0, y=0.0, z=0.0),
    receivers=tuple(Coordinate(x=2.0 + k * SPACING, y=0.0, z=0.0) for k in range(48)),
)
WINDOW_LENGTH = 47.0  # m
SAMPLING_FREQ = 500.0  # Hz
N_SAMPLES = 1_000


def mode_0(frequencies: np.ndarray) -> np.ndarray:
    """A fundamental mode: 400 m/s at 0 Hz, down to 150 m/s at high frequencies."""
    return 150 + 250 * np.exp(-frequencies / 15)


def mode_1(frequencies: np.ndarray) -> np.ndarray:
    return 1.8 * mode_0(frequencies)


def _shot(
    modes: Sequence[tuple[Dispersion, float | Dispersion]], noise: float, seed: int = 0
) -> DispersionImage:
    """The dispersion image of a synthetic shot: each mode a plane wave with phase velocity c(f)
    and amplitude a (or a(f)), plus white noise, through sigpipe's phase shift."""
    rng = np.random.default_rng(seed)
    offsets = ACQUISITION.offsets.astype(float)
    frequencies = np.fft.rfftfreq(N_SAMPLES, 1 / SAMPLING_FREQ)
    shape = (offsets.size, frequencies.size)
    spectra = noise * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / math.sqrt(2)
    for velocity, amplitude in modes:
        scale = amplitude(frequencies) if callable(amplitude) else amplitude
        spectra += scale * np.exp(
            -2j * np.pi * offsets[:, None] * frequencies / velocity(frequencies)
        )
    traces = np.fft.irfft(spectra, n=N_SAMPLES, axis=1)
    fs, vs, fv_map = phase_shift(
        traces,
        SAMPLING_FREQ,
        offsets,
        min_frequency=0.0,
        max_frequency=100.0,
        min_velocity=1.0,
        max_velocity=1_000.0,
    )
    return DispersionImage(
        energies=fv_map,
        frequencies=fs,
        velocities=vs,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
    )


# ---------------------------------------------------------------- synthetic shots


def test_mode_0_follows_the_true_curve() -> None:
    (mode,) = pick_modes(_shot([(mode_0, 1.0)], noise=0.3))
    band = (mode.frequencies >= 5) & (mode.frequencies <= 60)

    assert mode.number == 0
    assert mode.kept[band].all()
    # Within 3 %, though at 5 Hz the ridge is several hundred m/s wide.
    assert mode.velocities[band] == pytest.approx(mode_0(mode.frequencies[band]), rel=0.03)


def test_mode_0_is_the_lowest_ridge_not_the_brightest() -> None:
    image = _shot([(mode_0, 0.8), (mode_1, 1.0)], noise=0.3)
    # At 30 Hz, the brightest value of the image is on mode 1.
    row = int(np.searchsorted(image.frequencies, 30.0))
    brightest = float(image.velocities[np.argmax(image.energies[row])])
    assert brightest == pytest.approx(float(mode_1(np.array(30.0))), rel=0.05)

    modes = pick_modes(image, PickingParameters(max_modes=2))

    assert [mode.number for mode in modes] == [0, 1]
    for mode, own, other in [(modes[0], mode_0, mode_1), (modes[1], mode_1, mode_0)]:
        band = mode.kept & (mode.frequencies >= 20) & (mode.frequencies <= 60)
        f, v = mode.frequencies[band], mode.velocities[band]
        # Each mode stays on its own branch.
        assert np.mean(np.abs(v - own(f)) < np.abs(v - other(f))) > 0.9


def test_the_default_is_mode_0_only() -> None:
    modes = pick_modes(_shot([(mode_0, 0.8), (mode_1, 1.0)], noise=0.3))

    assert [mode.number for mode in modes] == [0]


def test_the_pick_stops_where_its_ridge_breaks() -> None:
    # At 40 Hz the ridge jumps onto a branch 60 % faster: two runs, and the one spanning more
    # octaves within the window's reach is kept: below the jump, where the wavelengths are longest.
    def jumping(frequencies: np.ndarray) -> np.ndarray:
        return np.where(frequencies < 40, mode_0(frequencies), 1.6 * mode_0(frequencies))

    image = _shot([(jumping, 1.0)], noise=0.3)

    (mode,) = pick_modes(image)
    (everything,) = pick_modes(image, PickingParameters(max_gap_hz=None))

    assert mode.frequencies[mode.kept].max() < 40
    assert everything.frequencies[everything.kept].max() > 40


def test_the_pick_goes_on_over_a_dimmer_ridge_under_it() -> None:
    # Below 20 Hz, a slow wave under mode 0, dimmer but over 0.35 of its column's maximum: the
    # lowest ridge there. Past its run the pick follows mode 0 on, as over a short window's
    # sidelobes and aliases at its band's ends (on active_p2).
    def slow(frequencies: np.ndarray) -> np.ndarray:
        return np.full_like(frequencies, 60.0)

    def below_20_hz(frequencies: np.ndarray) -> np.ndarray:
        return np.where(frequencies < 20, 0.6, 0.0)

    (mode,) = pick_modes(_shot([(mode_0, 1.0), (slow, below_20_hz)], noise=0.3))
    band = (mode.frequencies >= 6) & (mode.frequencies < 20)

    assert mode.kept[band].all()
    assert mode.velocities[band] == pytest.approx(mode_0(mode.frequencies[band]), rel=0.05)


def test_a_brighter_ridge_under_the_one_followed_ends_the_following() -> None:
    # Searched from 25 Hz: above 40 Hz a branch 60 % faster than mode 0 alone, the pick (the run
    # widest in octaves); below, mode 0 appears under it, brighter than the branch going on: the
    # fundamental mode, not a sidelobe.
    def fast(frequencies: np.ndarray) -> np.ndarray:
        return 1.6 * mode_0(frequencies)

    def dimmer_below_40_hz(frequencies: np.ndarray) -> np.ndarray:
        return np.where(frequencies < 40, 0.8, 1.0)

    def below_40_hz(frequencies: np.ndarray) -> np.ndarray:
        return np.where(frequencies < 40, 1.0, 0.0)

    image = _shot([(fast, dimmer_below_40_hz), (mode_0, below_40_hz)], noise=0.3)
    (mode,) = pick_modes(image, PickingParameters(fmin=25.0))
    below = (mode.frequencies >= 26) & (mode.frequencies <= 35)

    # The pick stays the branch's run; below it, mode 0 is tracked, not the dimmer branch.
    assert mode.frequencies[mode.kept].min() >= 40
    f, v = mode.frequencies[below], mode.velocities[below]
    assert np.mean(np.abs(v - mode_0(f)) < np.abs(v - fast(f))) > 0.9


def test_a_band_cut_keeps_the_pick_within() -> None:
    # G3's first fix for a mode jump: the frequencies searched stop where the jump starts.
    (mode,) = pick_modes(_shot([(mode_0, 1.0)], noise=0.3), PickingParameters(fmin=12.0, fmax=30.0))

    kept = mode.frequencies[mode.kept]
    assert kept.min() >= 12.0 and kept.max() <= 30.0
    assert kept.max() - kept.min() > 10


def _silent(low: float, high: float) -> Dispersion:
    """An amplitude of 1 except between `low` and `high` Hz, where the wave carries nothing."""
    return lambda frequencies: np.where((frequencies >= low) & (frequencies < high), 0.0, 1.0)


def test_a_short_gap_in_the_ridge_is_bridged_a_wide_one_ends_it() -> None:
    (short,) = pick_modes(_shot([(mode_0, _silent(30.0, 30.5))], noise=0.3))
    (wide,) = pick_modes(_shot([(mode_0, _silent(30.0, 36.0))], noise=0.3))

    # One silent column drops 1.5 Hz of them, under 2 Hz: one run on both sides.
    kept = short.frequencies[short.kept]
    assert kept.min() < 20 and kept.max() > 60
    # 6 Hz: the run ends there, and the side spanning more octaves within the window's reach
    # (under 30 Hz, its wavelengths the longest) is the pick.
    kept = wide.frequencies[wide.kept]
    assert kept.max() < 30


def _ridges(*ridges: tuple[np.ndarray, np.ndarray]) -> DispersionImage:
    """An image of Gaussian ridges, 10 % wide, at 0.9 over a 0.05 background: each its band
    (a mask over FS_FINE) and its velocities there."""
    fv_map = np.full((FS_FINE.size, VS_FINE.size), 0.05)
    for band, centre in ridges:
        ridge = 0.9 * np.exp(-0.5 * ((VS_FINE - centre[:, None]) / (0.1 * centre[:, None])) ** 2)
        fv_map[band] = np.maximum(fv_map[band], 0.05 + ridge)
    return DispersionImage(
        energies=fv_map,
        frequencies=FS_FINE,
        velocities=VS_FINE,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
    )


FS_FINE = np.arange(1.0, 95.25, 0.25)
VS_FINE = np.arange(1.0, 1_001.0)


def test_a_run_at_a_constant_wavelength_is_no_modes() -> None:
    # Mode 0 from 5 to 35 Hz; from 40 to 95 Hz, a wider run at 1.5 m whatever the frequency (an
    # alias at one receiver spacing, its velocity rising as the frequency): mode 0 is the pick.
    low, high = (FS_FINE >= 5) & (FS_FINE <= 35), (FS_FINE >= 40) & (FS_FINE <= 95)
    (mode,) = pick_modes(_ridges((low, mode_0(FS_FINE[low])), (high, 1.5 * FS_FINE[high])))

    kept = mode.frequencies[mode.kept]
    assert kept.max() <= 35
    assert mode.velocities[mode.kept] == pytest.approx(mode_0(kept), rel=0.03)


def test_a_faster_run_with_no_slower_ridge_under_it_stays_mode_0s() -> None:
    # From 13 to 16 Hz a run dipping from 209 to 153 m/s, then from 33 to 48 Hz a ridge at
    # 222 m/s spanning more octaves, 45 % faster, nothing under it: not a higher mode over mode 0,
    # but mode 0 itself, the pick (as on active_test_profile's 24-receiver window at 53.25 m).
    dip, flat = (FS_FINE >= 13) & (FS_FINE <= 16), (FS_FINE >= 33) & (FS_FINE <= 48)
    falling = 209 - (FS_FINE[dip] - 13) * 56 / 3
    (mode,) = pick_modes(_ridges((dip, falling), (flat, np.full(flat.sum(), 222.0))))

    kept = mode.frequencies[mode.kept]
    assert kept.min() >= 33 and kept.max() <= 48


def test_a_run_slower_than_any_surface_wave_is_no_modes() -> None:
    # From 1 to 18 Hz an artefact at 20 m/s (a correlation's zero lag), wider than mode 0's run
    # from 20 to 34 Hz: mode 0 is the pick.
    low, high = (FS_FINE >= 1) & (FS_FINE <= 18), (FS_FINE >= 20) & (FS_FINE <= 34)
    (mode,) = pick_modes(_ridges((low, np.full(low.sum(), 20.0)), (high, mode_0(FS_FINE[high]))))

    kept = mode.frequencies[mode.kept]
    assert kept.min() >= 20
    assert mode.velocities[mode.kept] == pytest.approx(mode_0(kept), rel=0.03)


def test_of_two_runs_nearly_as_wide_the_lowest_is_kept() -> None:
    # Mode 0 from 10 to 20 Hz and from 30 to 62 Hz, silent between: the lower run spans an octave
    # (a factor 2), the upper a little more (2.07), and 22 Hz more; the lower, nearly as wide
    # in octaves, its wavelengths longer, is kept.
    low, high = (FS_FINE >= 10) & (FS_FINE <= 20), (FS_FINE >= 30) & (FS_FINE <= 62)
    (mode,) = pick_modes(_ridges((low, mode_0(FS_FINE[low])), (high, mode_0(FS_FINE[high]))))

    kept = mode.frequencies[mode.kept]
    assert kept.max() <= 20


def _slowing_below(frequency: float, fall: float) -> Dispersion:
    """Mode 0 down to `frequency`; below it, slower toward 0 Hz by `fall` of its velocity there a
    Hz: what the near field, or a ridge the window no longer resolves, makes of a pick's low end."""
    at = float(mode_0(np.array(frequency)))
    return lambda frequencies: np.where(
        frequencies < frequency, at * (1 - fall * (frequency - frequencies)), mode_0(frequencies)
    )


def test_a_pick_slowing_down_toward_its_lowest_frequencies_loses_that_end() -> None:
    image = _shot([(_slowing_below(5.0, 0.06), 1.0)], noise=0.3)

    (mode,) = pick_modes(image)
    (everything,) = pick_modes(image, PickingParameters(max_low_fall=None))

    # Below 5 Hz, at wavelengths over the 47 m window, it slows 6 % a Hz: where over 5 % slower
    # than the fastest point above, it is cut; without the cut, the pick goes on down.
    assert mode.frequencies[mode.kept].min() >= 3.5
    assert everything.frequencies[everything.kept].min() < 2
    # Above, the pick is the one without the cut: smoothed over the points kept, a hair apart.
    above = mode.kept & (mode.frequencies >= 5)
    assert everything.kept[above].all()
    assert mode.velocities[above] == pytest.approx(everything.velocities[above], rel=1e-3)


def test_a_long_gentle_slowing_at_the_low_end_is_cut_too() -> None:
    # Below 6 Hz it slows 4 % an octave toward 0 Hz: no octave falls 5 %, two do, and the lowest
    # points, over 5 % slower than at 6 Hz, are cut.
    top = float(mode_0(np.array(6.0)))

    def gentle(frequencies: np.ndarray) -> np.ndarray:
        return np.where(
            frequencies < 6, top * (np.maximum(frequencies, 0.5) / 6) ** 0.06, mode_0(frequencies)
        )

    image = _shot([(gentle, 1.0)], noise=0.3)
    (mode,) = pick_modes(image)
    (everything,) = pick_modes(image, PickingParameters(max_low_fall=None))

    assert mode.frequencies[mode.kept].min() >= 2.5
    assert everything.frequencies[everything.kept].min() < 2


def test_a_slowing_at_wavelengths_within_the_window_stays() -> None:
    # From 12 down to 5 Hz it slows 3 % a Hz, at wavelengths of 22 to 41 m, within the 47 m
    # window: kept as picked (the checks flag an inverse trend).
    law = _slowing_below(12.0, 0.03)
    (mode,) = pick_modes(_shot([(law, 1.0)], noise=0.3))
    band = (mode.frequencies >= 5) & (mode.frequencies <= 12)

    assert mode.kept[band].all()
    assert mode.velocities[band] == pytest.approx(law(mode.frequencies[band]), rel=0.05)


def test_a_bump_higher_up_stays() -> None:
    # From 30 to 45 Hz the velocity rises 17 %, then falls again, as a stiff layer between
    # softer ones may make it: far over 5 %, but the low end does not slow down, nothing is cut.
    def bumped(frequencies: np.ndarray) -> np.ndarray:
        return mode_0(frequencies) + 60 * np.exp(-0.5 * ((frequencies - 45) / 7) ** 2)

    (mode,) = pick_modes(_shot([(bumped, 1.0)], noise=0.3))
    band = (mode.frequencies >= 5) & (mode.frequencies <= 60)

    assert mode.kept[band].all()
    assert mode.velocities[band] == pytest.approx(bumped(mode.frequencies[band]), rel=0.05)


def _bumped(lower: float, upper: float) -> DispersionImage:
    """Mode 0 from 5 to 60 Hz, but from `lower` to `upper` Hz a ridge 60 % faster instead: a higher
    mode brighter there, mode 0 under it no ridge of its own."""
    fs = FS_FINE
    faster = (fs >= lower) & (fs < upper)
    around = (fs >= 5) & (fs <= 60) & ~faster
    return _ridges((around, mode_0(fs[around])), (faster, 1.6 * mode_0(fs[faster])))


def test_a_faster_ridge_the_pick_leaves_mode_0_for_and_comes_back_from_is_bridged() -> None:
    # From 20 to 25 Hz the lowest ridge is 60 % faster than mode 0 on either side, reached by a jump
    # and left by one back to mode 0's level, as on active_p2's 21-receiver windows near xmid 93: no
    # point of mode 0's there, the pick going on along mode 0 across it, the curve bridging it.
    (mode,) = pick_modes(_bumped(20.0, 25.0))
    kept = mode.frequencies[mode.kept]

    assert kept.min() < 6 and kept.max() > 55
    assert not ((kept >= 20) & (kept < 25)).any()
    assert mode.velocities[mode.kept] == pytest.approx(mode_0(kept), rel=0.05)
    assert mode.curve is not None
    assert np.asarray(mode.curve.velocities) == pytest.approx(
        mode_0(np.asarray(mode.curve.frequencies)), rel=0.06
    )


def test_a_wide_faster_stretch_is_not_bridged() -> None:
    # The same ridge from 20 to 45 Hz, over an octave: no higher mode brighter over a short band
    # (it may be the mode's own ridge), nothing bridged: the pick is one run, never across it.
    (mode,) = pick_modes(_bumped(20.0, 45.0))
    kept = mode.frequencies[mode.kept]

    assert not (kept.min() < 20 and kept.max() > 45)


@pytest.mark.parametrize("spacings", [1.0, 2.0])
def test_the_search_stays_between_its_shortest_and_longest_wavelengths(spacings: float) -> None:
    parameters = PickingParameters(max_wavelength=1.0, min_wavelength=spacings)
    (mode,) = pick_modes(_shot([(mode_0, 1.0)], noise=0.3), parameters)
    f, v = mode.frequencies, mode.velocities

    # Wavelengths from `spacings` receiver spacings (one by default, two the spatial Nyquist
    # limit) up to the window length.
    assert (v >= spacings * SPACING * f).all()
    assert (v <= WINDOW_LENGTH * f).all()
    # Points pinned to a bound, or below the noise floor, are never kept.
    assert mode.pinned.any()
    assert not (mode.kept & mode.pinned).any()
    assert (mode.coherence[mode.kept] >= mode.noise_floor).all()


RIDGE_FREQUENCIES = np.arange(5.0, 60.5, 0.5)  # Hz


def _ridge_image(heights: float | np.ndarray) -> DispersionImage:
    """A noise-free ridge along mode 0, `heights` times the noise floor at its peak: one height for
    all frequencies, or one per frequency."""
    vs = np.arange(1.0, 1_001.0)
    velocities = mode_0(RIDGE_FREQUENCIES)[:, None]
    ridge = np.exp(-0.5 * ((vs - velocities) / (0.1 * velocities)) ** 2)
    peaks = np.broadcast_to(heights, RIDGE_FREQUENCIES.shape)[:, None]
    noise_floor = 1 / math.sqrt(len(ACQUISITION.receivers))
    return DispersionImage(
        energies=peaks * noise_floor * ridge,
        frequencies=RIDGE_FREQUENCIES,
        velocities=vs,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
    )


@pytest.mark.parametrize(
    ("height", "numbers"),
    [
        pytest.param(0.5, [], id="peak-below-the-floor"),
        pytest.param(1.2, [], id="peak-under-1.5-floors"),
        pytest.param(2.0, [0], id="peak-at-2-floors"),
    ],
)
def test_a_mode_needs_a_ridge_above_the_noise_floor(height: float, numbers: list[int]) -> None:
    assert [mode.number for mode in pick_modes(_ridge_image(height))] == numbers


def _two_ridges(lower: tuple[float, float], upper: tuple[float, float]) -> DispersionImage:
    """Two noise-free ridges, each (its velocity over mode 0's, its peak in noise floors)."""
    vs = np.arange(1.0, 1_001.0)
    noise_floor = 1 / math.sqrt(len(ACQUISITION.receivers))

    def ridge(factor: float, height: float) -> np.ndarray:
        velocities = factor * mode_0(RIDGE_FREQUENCIES)[:, None]
        return height * noise_floor * np.exp(-0.5 * ((vs - velocities) / (0.1 * velocities)) ** 2)

    return DispersionImage(
        energies=np.maximum(ridge(*lower), ridge(*upper)),
        frequencies=RIDGE_FREQUENCIES,
        velocities=vs,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
    )


def test_faint_maxima_under_a_ridge_above_the_noise_are_skipped() -> None:
    # Under a ridge at 3 noise floors, a fainter one at 1.2 (noise or an alias, at 0.4 of its
    # velocity): along the lowest maxima, no mode; the ridge above them is mode 0.
    (mode,) = pick_modes(_two_ridges((0.4, 1.2), (1.0, 3.0)))

    np.testing.assert_allclose(
        mode.velocities[mode.kept], mode_0(mode.frequencies[mode.kept]), rtol=0.05
    )


def test_a_fundamental_mode_at_a_modes_level_stays_under_a_brighter_one() -> None:
    # Mode 0 at 1.8 noise floors, over the level a mode must reach, under mode 1 at 3: mode 0 is
    # picked, not skipped for the brighter mode above it.
    (mode,) = pick_modes(_two_ridges((1.0, 1.8), (1.8, 3.0)))

    np.testing.assert_allclose(
        mode.velocities[mode.kept], mode_0(mode.frequencies[mode.kept]), rtol=0.05
    )


def test_points_below_the_noise_floor_are_dropped() -> None:
    # A faint mode: 1.6 times the noise floor, but 0.9 times from 30 to 40 Hz. Those points are
    # above half the mode's median coherence, so only the noise floor drops them.
    faint = (RIDGE_FREQUENCIES >= 30) & (RIDGE_FREQUENCIES <= 40)

    # The ridge's continuity aside: 10 Hz of dropped points would end the pick's run.
    parameters = PickingParameters(max_gap_hz=None)
    (mode,) = pick_modes(_ridge_image(np.where(faint, 0.9, 1.6)), parameters)

    assert not mode.kept[faint].any()
    assert mode.kept[~faint].all()


def test_a_ridge_cut_by_a_bound_is_not_kept() -> None:
    # The relative-coherence rule nearly off, so only the pinning can drop these points.
    parameters = PickingParameters(max_wavelength=1.0, min_relative_coherence=0.01)
    (mode,) = pick_modes(_shot([(mode_0, 1.0)], noise=0.3), parameters)

    # Below 5 Hz, mode 0's wavelength is over 1.4 times the window length: its ridge lies above the
    # search, so the bound decides instead of the data, even where the smoothing moved the pick
    # off the corridor's edge.
    assert not mode.kept[mode.frequencies < 5].any()


def test_nothing_is_kept_where_mode_0_is_below_the_search_floor() -> None:
    # Stopped at the spatial Nyquist limit (two spacings): above 76 Hz, mode 0 is slower than it
    # allows. Above that floor, the first sidelobe of its ridge still beats the noise floor, but
    # not half the mode's coherence.
    (mode,) = pick_modes(_shot([(mode_0, 1.0)], noise=0.3), PickingParameters(min_wavelength=2.0))
    f = mode.frequencies

    assert not mode.kept[mode_0(f) < 2 * SPACING * f].any()


def test_a_clear_ridge_is_followed_into_the_aliasing_zone_by_default() -> None:
    # Down to one spacing: mode 0 kept on to 100 Hz, its points under two spacings among them, for
    # the checks to flag.
    (mode,) = pick_modes(_shot([(mode_0, 1.0)], noise=0.3))
    f, kept = mode.frequencies, mode.kept

    assert f[kept].max() == 100.0
    assert kept[mode_0(f) < 2 * SPACING * f].all()


@pytest.mark.parametrize("zero_hz_row", ["flat", "ridge"])
def test_0_hz_is_never_kept(zero_hz_row: str) -> None:
    # A ridge at 55 m/s, above a 50 m/s vmin. In a phase-shift image, the 0 Hz row is flat, as no
    # velocity shifts a phase at 0 Hz; another transform could show the ridge there too.
    fs = np.arange(0.0, 10.5, 0.5)
    vs = np.arange(50.0, 101.0)
    fv_map = np.tile(0.05 + 0.85 * np.exp(-0.5 * ((vs - 55) / 3) ** 2), (fs.size, 1))
    if zero_hz_row == "flat":
        fv_map[0] = 0.9
    image = DispersionImage(
        energies=fv_map,
        frequencies=fs,
        velocities=vs,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
    )

    (mode,) = pick_modes(image)

    assert not mode.kept[mode.frequencies == 0].any()


def test_the_curve_is_the_kept_points_over_wavelength() -> None:
    (mode,) = pick_modes(_shot([(mode_0, 1.0)], noise=0.3))
    curve = mode.curve

    assert curve is not None
    assert curve.mode == 0
    assert curve.velocity_stds is not None
    assert (curve.velocity_stds > 0).all()
    # Like PAC's picks: one point per metre of wavelength, sorted by frequency.
    assert (np.diff(curve.frequencies) > 0).all()
    assert np.diff(curve.velocities / curve.frequencies) == pytest.approx(-1.0, rel=1e-3)  # float32
    kept_wavelengths = mode.velocities[mode.kept] / mode.frequencies[mode.kept]
    assert kept_wavelengths.min() <= (curve.velocities / curve.frequencies).min()
    assert (curve.velocities / curve.frequencies).max() <= kept_wavelengths.max()


def test_the_curve_follows_a_steep_branch_and_its_knee() -> None:
    """Six receivers 5 m apart, whose ridges are broad at low frequencies, and a soft layer over a
    stiff one: from 225 m/s at 4.7 Hz down to 105 at 6, flat at 82 above 9. Where the ridge turns
    fast the tracking's smoothness holds it off the crest, by up to 5 %; the curve, each point at
    its column's peak in the corridor (a lasso along the ridge), keeps to it."""
    acquisition = LinearAcquisition(
        source=Coordinate(x=0.0, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=5.0 + 5.0 * k, y=0.0, z=0.0) for k in range(6)),
    )
    offsets = acquisition.offsets.astype(float)

    def knee(frequencies: np.ndarray) -> np.ndarray:
        return 82 + 143 * np.exp(-(frequencies - 4.7) / 0.85)

    sampling_frequency, n_samples = 100.0, 1_000  # 10 s records: 0.1 Hz columns
    frequencies = np.fft.rfftfreq(n_samples, 1 / sampling_frequency)
    rng = np.random.default_rng(0)
    shape = (offsets.size, frequencies.size)
    spectra = 0.1 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / math.sqrt(2)
    spectra += np.exp(
        -2j * np.pi * offsets[:, None] * frequencies / knee(np.maximum(frequencies, 1e-3))
    )
    traces = np.fft.irfft(spectra, n=n_samples, axis=1)
    fs, vs, fv_map = phase_shift(
        traces,
        sampling_frequency,
        offsets,
        min_frequency=0.0,
        max_frequency=30.0,
        min_velocity=30.0,
        max_velocity=400.0,
        velocity_count=371,
    )
    image = DispersionImage(
        energies=fv_map,
        frequencies=fs,
        velocities=vs,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=acquisition,
    )

    (mode,) = pick_modes(image)
    curve = mode.curve

    assert curve is not None
    band = (curve.frequencies >= 6) & (curve.frequencies <= 16)
    assert band.sum() >= 10
    assert curve.velocities[band] == pytest.approx(knee(curve.frequencies[band]), rel=0.01)
    # Its steepest stretch, within the window's reach, is one run with the rest: a ridge turning
    # fast, at 2 to 3.3 in |d ln v / d ln f|, steps less than a jump.
    steepest = (mode.frequencies >= 4.7) & (mode.frequencies <= 6)
    assert mode.kept[steepest].all()
    assert mode.velocities[steepest] == pytest.approx(knee(mode.frequencies[steepest]), rel=0.02)


def test_beyond_the_reach_a_steep_climb_ends_the_run() -> None:
    """A ridge climbing at 3 in |d ln v / d ln f| toward its lowest frequencies, under 10 Hz, past
    three window lengths (141 m) under 6.8 Hz: within the reach, a ridge turning fast, kept;
    beyond it, the smear of a ridge the window no longer resolves, where the run ends."""
    fs = np.arange(5.0, 30.25, 0.25)
    vs = np.arange(1.0, 1_501.0)
    centre = np.where(fs >= 10, 300.0, 300.0 * (fs / 10) ** -3)[:, None]
    image = DispersionImage(
        energies=0.05 + 0.9 * np.exp(-0.5 * ((vs - centre) / (0.1 * centre)) ** 2),
        frequencies=fs,
        velocities=vs,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
    )

    (mode,) = pick_modes(image)
    (climbing,) = pick_modes(image, PickingParameters(reach_slope=4.0))
    (strict,) = pick_modes(image, PickingParameters(break_slope=2.0))

    assert mode.frequencies[mode.kept].min() == pytest.approx(7.0)
    assert mode.velocities[mode.kept] == pytest.approx(centre[mode.kept, 0], rel=0.02)
    assert climbing.frequencies[climbing.kept].min() < 6.5
    # A limit of 2 within the reach too cuts the climb where it starts.
    assert strict.frequencies[strict.kept].min() == pytest.approx(10.0)


def test_mode_0_is_picked_where_a_higher_mode_is_brighter_at_high_frequencies() -> None:
    """Mode 1, 70 % faster, outshines mode 0 above 35 Hz, its widest run: the pick stays on mode 0,
    the slowest mode, followed under mode 1 as far as it stands above the noise floor."""

    def mode_1_rising(frequencies: np.ndarray) -> np.ndarray:
        return np.clip((frequencies - 20) / 15, 0, 1.6)

    (mode,) = pick_modes(
        _shot([(mode_0, 1.0), (lambda f: 1.7 * mode_0(f), mode_1_rising)], noise=0.6)
    )

    kept = mode.frequencies[mode.kept]
    velocities = mode.velocities[mode.kept]
    # Every kept point on mode 0, none on mode 1, past where mode 1 outshines it; within the
    # window's reach (from 5 Hz), within 6 % on this noisy shot.
    assert (np.abs(velocities - mode_0(kept)) < np.abs(velocities - 1.7 * mode_0(kept))).all()
    assert kept.max() > 60
    reached = kept >= 5
    assert velocities[reached] == pytest.approx(mode_0(kept[reached]), rel=0.06)


def test_a_maximum_under_the_noise_floor_does_not_pull_the_pick() -> None:
    """Nine receivers 1.5 m apart (a noise floor of 1/3) and, in five columns scattered over the
    run's low end, a bump at 40 m/s under the ridge: over 0.35 of its column's maximum, so the
    lowest maximum there, but under the noise floor, so noise (as at active_p2's 6 m, 9 receivers
    a window). Within the run the ridge followed held them, its corridor pulled down to them,
    losing them and their neighbours; the pick keeps every column, on mode 0."""
    acquisition = LinearAcquisition(
        source=Coordinate(x=0.0, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=1.5 * k, y=0.0, z=0.0) for k in range(9)),
    )
    fs = np.round(np.arange(10.0, 30.01, 1 / 3), 2)  # 3 s records
    vs = np.arange(10.0, 601.0, 1.0)
    centre = mode_0(fs)[:, None]
    fv_map = 0.05 + 0.85 * np.exp(-0.5 * ((vs[None, :] - centre) / (0.15 * centre)) ** 2)
    bump = np.isin(fs, [11.33, 11.67, 13.0, 13.33, 15.0])
    fv_map[bump] += 0.27 * np.exp(-0.5 * ((vs[None, :] - 40.0) / 2.0) ** 2)
    floor = 1 / 3
    assert (fv_map[bump][:, 30] < floor).all() and (fv_map[bump][:, 30] > 0.35 * 0.9).all()
    image = DispersionImage(
        energies=fv_map.astype(np.float32),
        frequencies=fs,
        velocities=vs,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=acquisition,
    )

    (mode,) = pick_modes(image)

    assert mode.kept.all()
    assert mode.velocities == pytest.approx(mode_0(mode.frequencies), rel=0.02)


# ---------------------------------------------------------------- the three stages


@pytest.mark.parametrize(
    ("column", "start", "stop", "expected"),
    [
        # A bump under 0.35 times the brightest value is not a ridge.
        pytest.param([0.1, 0.3, 0.2, 0.6, 0.3, 1.0, 0.4], 0, 6, 3, id="first-bump-over-threshold"),
        pytest.param([0.9, 0.2, 0.1, 0.5, 0.2, 0.1], 1, 5, 3, id="searched-from-start"),
        pytest.param([0.1, 0.2, 0.4, 0.8, 1.0, 0.3], 0, 4, 4, id="still-rising-at-stop"),
        # Even past a bump: the ridge above stop can throw sidelobes below it.
        pytest.param([0.1, 0.5, 0.3, 0.6, 0.8, 1.0], 0, 5, 5, id="rising-at-stop-past-a-bump"),
        pytest.param([0.3, 1.0, 0.8, 0.5, 0.3, 0.2], 1, 5, 1, id="still-falling-at-start"),
    ],
)
def test_lowest_ridge(column: list[float], start: int, stop: int, expected: int) -> None:
    ridge = lowest_ridge(np.array([column]), np.array([start]), np.array([stop]), threshold=0.35)

    assert ridge.tolist() == [expected]


@pytest.mark.parametrize(
    ("ridge", "start", "stop", "half_width", "expected"),
    [
        pytest.param(50, 0, 100, 0.2, (20, 80), id="ridge-plus-or-minus-20-percent"),
        pytest.param(50, 30, 70, 0.2, (30, 70), id="within-start-and-stop"),
        pytest.param(50, 0, 100, 0.001, (50, 51), id="at-least-two-cells"),
        pytest.param(100, 0, 100, 0.001, (99, 100), id="two-cells-at-stop"),
    ],
)
def test_corridor(
    ridge: int, start: int, stop: int, half_width: float, expected: tuple[int, int]
) -> None:
    velocities = np.arange(100.0, 201.0)  # index i is 100 + i m/s

    low, high = corridor(
        velocities, np.array([ridge]), np.array([start]), np.array([stop]), half_width
    )

    assert (int(low[0]), int(high[0])) == expected


# Three frequencies, 1 Hz apart; velocities from 100 to 200 m/s, 10 m/s apart.
TRACK_VELOCITIES = np.linspace(100.0, 200.0, 11)
TRACK_FREQUENCIES = np.array([10.0, 11.0, 12.0])


def test_track_without_smoothness_takes_the_brightest_cells() -> None:
    image = np.zeros((3, 11))
    image[0, 5] = image[1, 2] = image[2, 8] = 1.0
    low, high = np.zeros(3, dtype=int), np.full(3, 10)

    path, on_edge = track(image, TRACK_VELOCITIES, TRACK_FREQUENCIES, low, high, smoothness=0.0)

    assert path.tolist() == [5, 2, 8]
    assert not on_edge.any()


def test_smoothness_keeps_the_track_off_a_lone_bright_cell() -> None:
    image = np.zeros((3, 11))
    image[:, 5] = 0.6
    image[1, 9] = 1.0
    low, high = np.zeros(3, dtype=int), np.full(3, 10)

    free, _ = track(image, TRACK_VELOCITIES, TRACK_FREQUENCIES, low, high, smoothness=0.0)
    smooth, _ = track(image, TRACK_VELOCITIES, TRACK_FREQUENCIES, low, high, smoothness=10.0)

    assert free.tolist() == [5, 9, 5]
    assert smooth.tolist() == [5, 5, 5]


def test_track_stays_in_its_corridor_and_flags_its_edges() -> None:
    image = np.zeros((3, 11))
    image[0, 3] = image[1, 5] = image[2, 7] = 1.0
    image[1, 9] = 2.0  # brighter, but outside the corridor
    low, high = np.full(3, 3), np.full(3, 7)

    path, on_edge = track(image, TRACK_VELOCITIES, TRACK_FREQUENCIES, low, high, smoothness=0.0)

    assert path.tolist() == [3, 5, 7]
    assert on_edge.tolist() == [True, False, True]


@pytest.mark.parametrize(
    ("height", "expected"),
    [
        pytest.param(0.5, [6, 6, 6, 6, 6], id="dimmer-bump-under-it"),
        pytest.param(1.5, [6, 6, 6, 2, 2], id="brighter-bump-under-it"),
    ],
)
def test_followed_ridge(height: float, expected: list[int]) -> None:
    # A pick on the first three of five frequencies, its ridge at 160 m/s; on the last two, a
    # bump at 120 m/s, the lowest ridge there, 25 % under it: further than the 20 % a ridge is
    # followed across.
    image = np.full((5, 11), 0.05)
    image[:, 6] = 1.0
    image[3:, 2] = height
    start, stop = np.zeros(5, dtype=int), np.full(5, 10)

    ridge = followed_ridge(image, TRACK_VELOCITIES, start, stop, 0.35, jump=0.2, stretch=(0, 2))

    assert ridge.tolist() == expected


def test_a_guide_centres_the_corridor_on_the_curve_given() -> None:
    """Two ridges of the same height; the lowest is mode 0 by default, the guide picks the one it
    follows (G4's re-pick on the neighbouring windows' median curve)."""
    vs = np.arange(1.0, 1_001.0)
    noise_floor = 1 / math.sqrt(len(ACQUISITION.receivers))

    def ridge(velocities: np.ndarray) -> np.ndarray:
        centres = velocities[:, None]
        return 2.0 * noise_floor * np.exp(-0.5 * ((vs - centres) / (0.1 * centres)) ** 2)

    lower, upper = mode_0(RIDGE_FREQUENCIES), 1.8 * mode_0(RIDGE_FREQUENCIES)
    image = DispersionImage(
        energies=np.maximum(ridge(lower), ridge(upper)),
        frequencies=RIDGE_FREQUENCIES,
        velocities=vs,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
    )
    guide = tuple(
        (float(f), float(v)) for f, v in zip(RIDGE_FREQUENCIES[::5], upper[::5], strict=True)
    )

    (default,) = pick_modes(image, PickingParameters())
    (guided,) = pick_modes(image, PickingParameters(guide=guide))
    (short,) = pick_modes(image, PickingParameters(guide=guide[2:6]))

    assert default.velocities[default.kept] == pytest.approx(lower[default.kept], rel=0.05)
    assert guided.velocities[guided.kept] == pytest.approx(upper[guided.kept], rel=0.05)
    # A guide steers within its band: beyond its ends it says nothing, and nothing is kept.
    kept = short.frequencies[short.kept]
    assert kept.min() >= guide[2][0] and kept.max() <= guide[5][0]
