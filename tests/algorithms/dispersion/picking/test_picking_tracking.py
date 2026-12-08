import math
from collections.abc import Callable, Sequence

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.algorithms.dispersion.picking.tracking.modes import pick_modes
from sigpipe.algorithms.dispersion.picking.tracking.ridges import (
    corridor,
    followed_ridge,
    lowest_ridge,
    track,
)
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.dispersion.picking import Picking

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


def _curves(image: DispersionImage, picking: Picking | None = None) -> tuple[DispersionCurve, ...]:
    """The curves the tracker picks on `image`, from mode 0 up."""
    picked = pick_modes(image, picking or Picking())
    return picked.curves if picked is not None else ()


def _by_wavelength(curve: DispersionCurve) -> dict[int, float]:
    """A curve's velocities by its whole metres of wavelength."""
    lengths = np.round(curve.velocities / curve.frequencies).astype(int)
    return dict(zip(lengths.tolist(), curve.velocities.astype(float).tolist(), strict=True))


# ---------------------------------------------------------------- synthetic shots


def test_mode_0_follows_the_true_curve() -> None:
    (curve,) = _curves(_shot([(mode_0, 1.0)], noise=0.3))
    band = (curve.frequencies >= 5) & (curve.frequencies <= 60)

    assert curve.mode == 0
    # From under 5 Hz to its last whole metre of wavelength (2 m, at 76 Hz).
    assert curve.frequencies.min() < 5 and curve.frequencies.max() > 60
    # Within 3 %, though at 5 Hz the ridge is several hundred m/s wide.
    assert curve.velocities[band] == pytest.approx(mode_0(curve.frequencies[band]), rel=0.03)


def test_mode_0_is_the_lowest_ridge_not_the_brightest() -> None:
    image = _shot([(mode_0, 0.8), (mode_1, 1.0)], noise=0.3)
    # At 30 Hz, the brightest value of the image is on mode 1.
    row = int(np.searchsorted(image.frequencies, 30.0))
    brightest = float(image.velocities[np.argmax(image.energies[row])])
    assert brightest == pytest.approx(float(mode_1(np.array(30.0))), rel=0.05)

    curves = _curves(image, Picking(mode_count=2))

    assert [curve.mode for curve in curves] == [0, 1]
    for curve, own, other in [(curves[0], mode_0, mode_1), (curves[1], mode_1, mode_0)]:
        band = (curve.frequencies >= 20) & (curve.frequencies <= 60)
        f, v = curve.frequencies[band], curve.velocities[band]
        # Each mode stays on its own branch.
        assert np.mean(np.abs(v - own(f)) < np.abs(v - other(f))) > 0.9


def test_the_default_is_mode_0_only() -> None:
    curves = _curves(_shot([(mode_0, 0.8), (mode_1, 1.0)], noise=0.3))

    assert [curve.mode for curve in curves] == [0]


def test_the_pick_stops_where_its_ridge_breaks() -> None:
    # At 40 Hz the ridge jumps onto a branch 60 % faster: two runs, and the one spanning more
    # octaves within the window's reach is kept: below the jump, where the wavelengths are longest.
    def jumping(frequencies: np.ndarray) -> np.ndarray:
        return np.where(frequencies < 40, mode_0(frequencies), 1.6 * mode_0(frequencies))

    image = _shot([(jumping, 1.0)], noise=0.3)

    (curve,) = _curves(image)
    (everything,) = _curves(image, Picking(max_frequency_gap=None))

    assert curve.frequencies.max() < 40
    assert everything.frequencies.max() > 40


def test_the_pick_goes_on_over_a_dimmer_ridge_under_it() -> None:
    # Below 20 Hz, a slow wave under mode 0, dimmer but over 0.35 of its column's maximum: the
    # lowest ridge there. Past its run the pick follows mode 0 on, as over a short window's
    # sidelobes and aliases at its band's ends (on active_p2).
    def slow(frequencies: np.ndarray) -> np.ndarray:
        return np.full_like(frequencies, 60.0)

    def below_20_hz(frequencies: np.ndarray) -> np.ndarray:
        return np.where(frequencies < 20, 0.6, 0.0)

    (curve,) = _curves(_shot([(mode_0, 1.0), (slow, below_20_hz)], noise=0.3))
    band = (curve.frequencies >= 6) & (curve.frequencies < 20)

    assert curve.frequencies.min() < 6 and curve.frequencies.max() > 20
    assert curve.velocities[band] == pytest.approx(mode_0(curve.frequencies[band]), rel=0.05)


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
    (curve,) = _curves(image, Picking(min_frequency=25.0))

    # The pick stays the branch's run, from 40 Hz up: below, mode 0 is tracked under the branch
    # going on dimmer, and the run ends there.
    assert curve.frequencies.min() >= 40
    assert curve.velocities == pytest.approx(fast(curve.frequencies), rel=0.05)


def test_a_band_cut_keeps_the_pick_within() -> None:
    # G3's first fix for a mode jump: the frequencies searched stop where the jump starts.
    picking = Picking(min_frequency=12.0, max_frequency=30.0)
    (curve,) = _curves(_shot([(mode_0, 1.0)], noise=0.3), picking)

    assert curve.frequencies.min() >= 12.0 and curve.frequencies.max() <= 30.0
    assert curve.frequencies.max() - curve.frequencies.min() > 10


def _silent(low: float, high: float) -> Dispersion:
    """An amplitude of 1 except between `low` and `high` Hz, where the wave carries nothing."""
    return lambda frequencies: np.where((frequencies >= low) & (frequencies < high), 0.0, 1.0)


def test_a_short_gap_in_the_ridge_is_bridged_a_wide_one_ends_it() -> None:
    (short,) = _curves(_shot([(mode_0, _silent(30.0, 30.5))], noise=0.3))
    (wide,) = _curves(_shot([(mode_0, _silent(30.0, 36.0))], noise=0.3))

    # One silent column drops 1.5 Hz of them, under 2 Hz: one run on both sides.
    assert short.frequencies.min() < 20 and short.frequencies.max() > 60
    # 6 Hz: the run ends there, and the side spanning more octaves within the window's reach
    # (under 30 Hz, its wavelengths the longest) is the pick.
    assert wide.frequencies.max() < 30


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
    (curve,) = _curves(_ridges((low, mode_0(FS_FINE[low])), (high, 1.5 * FS_FINE[high])))

    assert curve.frequencies.max() <= 35
    assert curve.velocities == pytest.approx(mode_0(curve.frequencies), rel=0.03)


def test_a_faster_run_with_no_slower_ridge_under_it_stays_mode_0s() -> None:
    # From 13 to 16 Hz a run dipping from 209 to 153 m/s, then from 33 to 48 Hz a ridge at
    # 222 m/s spanning more octaves, 45 % faster, nothing under it: not a higher mode over mode 0,
    # but mode 0 itself, the pick (as on active_test_profile's 24-receiver window at 53.25 m).
    dip, flat = (FS_FINE >= 13) & (FS_FINE <= 16), (FS_FINE >= 33) & (FS_FINE <= 48)
    falling = 209 - (FS_FINE[dip] - 13) * 56 / 3
    (curve,) = _curves(_ridges((dip, falling), (flat, np.full(flat.sum(), 222.0))))

    assert curve.frequencies.min() >= 33 and curve.frequencies.max() <= 48


def test_a_run_slower_than_any_surface_wave_is_no_modes() -> None:
    # From 1 to 18 Hz an artefact at 20 m/s (a correlation's zero lag), wider than mode 0's run
    # from 20 to 34 Hz: mode 0 is the pick.
    low, high = (FS_FINE >= 1) & (FS_FINE <= 18), (FS_FINE >= 20) & (FS_FINE <= 34)
    (curve,) = _curves(_ridges((low, np.full(low.sum(), 20.0)), (high, mode_0(FS_FINE[high]))))

    assert curve.frequencies.min() >= 20
    assert curve.velocities == pytest.approx(mode_0(curve.frequencies), rel=0.03)


def test_of_two_runs_nearly_as_wide_the_lowest_is_kept() -> None:
    # Mode 0 from 10 to 20 Hz and from 30 to 62 Hz, silent between: the lower run spans an octave
    # (a factor 2), the upper a little more (2.07), and 22 Hz more; the lower, nearly as wide
    # in octaves, its wavelengths longer, is kept.
    low, high = (FS_FINE >= 10) & (FS_FINE <= 20), (FS_FINE >= 30) & (FS_FINE <= 62)
    (curve,) = _curves(_ridges((low, mode_0(FS_FINE[low])), (high, mode_0(FS_FINE[high]))))

    assert curve.frequencies.max() <= 20


def _slowing_below(frequency: float, fall: float) -> Dispersion:
    """Mode 0 down to `frequency`; below it, slower toward 0 Hz by `fall` of its velocity there a
    Hz: what the near field, or a ridge the window no longer resolves, makes of a pick's low end."""
    at = float(mode_0(np.array(frequency)))
    return lambda frequencies: np.where(
        frequencies < frequency, at * (1 - fall * (frequency - frequencies)), mode_0(frequencies)
    )


def test_a_pick_slowing_down_toward_its_lowest_frequencies_loses_that_end() -> None:
    image = _shot([(_slowing_below(5.0, 0.06), 1.0)], noise=0.3)

    (curve,) = _curves(image)
    (everything,) = _curves(image, Picking(max_low_fall=None))

    # Below 5 Hz, at wavelengths over the 47 m window, it slows 6 % a Hz: where over 5 % slower
    # than the fastest point above, it is cut; without the cut, the pick goes on down.
    assert curve.frequencies.min() >= 3.5
    assert everything.frequencies.min() < 2
    # Above, the pick is the one without the cut: smoothed over the points kept, a hair apart at
    # each whole metre of wavelength.
    cut, whole = _by_wavelength(curve), _by_wavelength(everything)
    above = [length for length, velocity in cut.items() if velocity / length >= 5]
    assert above and set(above) <= set(whole)
    assert [cut[one] for one in above] == pytest.approx([whole[one] for one in above], rel=1e-3)


def test_a_long_gentle_slowing_at_the_low_end_is_cut_too() -> None:
    # Below 6 Hz it slows 4 % an octave toward 0 Hz: no octave falls 5 %, two do, and the lowest
    # points, over 5 % slower than at 6 Hz, are cut.
    top = float(mode_0(np.array(6.0)))

    def gentle(frequencies: np.ndarray) -> np.ndarray:
        return np.where(
            frequencies < 6, top * (np.maximum(frequencies, 0.5) / 6) ** 0.06, mode_0(frequencies)
        )

    image = _shot([(gentle, 1.0)], noise=0.3)
    (curve,) = _curves(image)
    (everything,) = _curves(image, Picking(max_low_fall=None))

    assert curve.frequencies.min() >= 2.5
    assert everything.frequencies.min() < 2


def test_a_slowing_at_wavelengths_within_the_window_stays() -> None:
    # From 12 down to 5 Hz it slows 3 % a Hz, at wavelengths of 22 to 41 m, within the 47 m
    # window: kept as picked (the checks flag an inverse trend).
    law = _slowing_below(12.0, 0.03)
    (curve,) = _curves(_shot([(law, 1.0)], noise=0.3))
    band = (curve.frequencies >= 5) & (curve.frequencies <= 12)

    assert curve.frequencies.min() < 5 and curve.frequencies.max() > 12
    assert curve.velocities[band] == pytest.approx(law(curve.frequencies[band]), rel=0.05)


def test_a_bump_higher_up_stays() -> None:
    # From 30 to 45 Hz the velocity rises 17 %, then falls again, as a stiff layer between
    # softer ones may make it: far over 5 %, but the low end does not slow down, nothing is cut.
    def bumped(frequencies: np.ndarray) -> np.ndarray:
        return mode_0(frequencies) + 60 * np.exp(-0.5 * ((frequencies - 45) / 7) ** 2)

    (curve,) = _curves(_shot([(bumped, 1.0)], noise=0.3))
    band = (curve.frequencies >= 5) & (curve.frequencies <= 60)

    assert curve.frequencies.min() < 5 and curve.frequencies.max() > 60
    assert curve.velocities[band] == pytest.approx(bumped(curve.frequencies[band]), rel=0.05)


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
    (curve,) = _curves(_bumped(20.0, 25.0))
    bridged = (curve.frequencies >= 20) & (curve.frequencies < 25)

    # From under 6 Hz to its last whole metre of wavelength (3 m, at 52 Hz), on mode 0 across the
    # faster ridge too.
    assert curve.frequencies.min() < 6 and curve.frequencies.max() > 50
    assert bridged.any()
    assert curve.velocities == pytest.approx(mode_0(curve.frequencies), rel=0.06)


def test_a_wide_faster_stretch_is_not_bridged() -> None:
    # The same ridge from 20 to 45 Hz, over an octave: no higher mode brighter over a short band
    # (it may be the mode's own ridge), nothing bridged: the pick is one run, never across it.
    (curve,) = _curves(_bumped(20.0, 45.0))

    assert not (curve.frequencies.min() < 20 and curve.frequencies.max() > 45)


@pytest.mark.parametrize("spacings", [1.0, 2.0])
def test_the_search_stays_between_its_shortest_and_longest_wavelengths(spacings: float) -> None:
    picking = Picking(max_wavelength_in_window_lengths=1.0, min_wavelength_in_spacings=spacings)
    (curve,) = _curves(_shot([(mode_0, 1.0)], noise=0.3), picking)
    wavelengths = curve.velocities / curve.frequencies

    # Wavelengths from `spacings` receiver spacings (one by default, two the spatial Nyquist
    # limit) up to the window length.
    assert wavelengths.min() >= spacings * SPACING * (1 - 1e-6)
    assert wavelengths.max() <= WINDOW_LENGTH * (1 + 1e-6)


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
    assert [curve.mode for curve in _curves(_ridge_image(height))] == numbers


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
    (curve,) = _curves(_two_ridges((0.4, 1.2), (1.0, 3.0)))

    np.testing.assert_allclose(curve.velocities, mode_0(curve.frequencies), rtol=0.05)


def test_a_fundamental_mode_at_a_modes_level_stays_under_a_brighter_one() -> None:
    # Mode 0 at 1.8 noise floors, over the level a mode must reach, under mode 1 at 3: mode 0 is
    # picked, not skipped for the brighter mode above it.
    (curve,) = _curves(_two_ridges((1.0, 1.8), (1.8, 3.0)))

    np.testing.assert_allclose(curve.velocities, mode_0(curve.frequencies), rtol=0.05)


def test_points_below_the_noise_floor_are_dropped() -> None:
    # A faint mode: 1.6 times the noise floor, but 0.9 times from 30 to 40 Hz. Those points are
    # above half the mode's median coherence, so only the noise floor drops them.
    faint = (RIDGE_FREQUENCIES >= 30) & (RIDGE_FREQUENCIES <= 40)

    image = _ridge_image(np.where(faint, 0.9, 1.6))
    (curve,) = _curves(image)
    (bridged,) = _curves(image, Picking(max_frequency_gap=None))

    # 10 Hz of dropped points end the pick's run, the side spanning more octaves kept (under 30
    # Hz); bridged over, the run goes on past them.
    assert curve.frequencies.min() < 6 and curve.frequencies.max() < 30
    assert bridged.frequencies.max() > 50


def test_a_ridge_cut_by_a_bound_is_not_kept() -> None:
    # The relative-coherence rule nearly off, so only the pinning can drop these points.
    picking = Picking(max_wavelength_in_window_lengths=1.0, min_relative_coherence=0.01)
    (curve,) = _curves(_shot([(mode_0, 1.0)], noise=0.3), picking)

    # Below 5 Hz, mode 0's wavelength is over 1.4 times the window length: its ridge lies above the
    # search, so the bound decides instead of the data, even where the smoothing moved the pick
    # off the corridor's edge.
    assert curve.frequencies.min() >= 5


def test_nothing_is_kept_where_mode_0_is_below_the_search_floor() -> None:
    # Stopped at the spatial Nyquist limit (two spacings): above 76 Hz, mode 0 is slower than it
    # allows. Above that floor, the first sidelobe of its ridge still beats the noise floor, but
    # not half the mode's coherence.
    picking = Picking(min_wavelength_in_spacings=2.0)
    (curve,) = _curves(_shot([(mode_0, 1.0)], noise=0.3), picking)
    f = curve.frequencies

    assert not (mode_0(f) < 2 * SPACING * f).any()


def test_a_clear_ridge_is_followed_into_the_aliasing_zone_by_default() -> None:
    # Down to one spacing: mode 0 followed on to 100 Hz (1.5 spacings), its curve to its last
    # whole metre of wavelength, two spacings at 76 Hz, past where a search stopped at two
    # spacings ends (3 m, at 52 Hz).
    (curve,) = _curves(_shot([(mode_0, 1.0)], noise=0.3))

    assert (curve.velocities / curve.frequencies).min() == pytest.approx(2 * SPACING)
    assert curve.frequencies.max() > 70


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

    (curve,) = _curves(image)

    assert curve.frequencies.min() > 0


def test_the_curve_is_the_kept_points_over_wavelength() -> None:
    (curve,) = _curves(_shot([(mode_0, 1.0)], noise=0.3))

    assert curve.mode == 0
    assert curve.velocity_stds is not None
    assert (curve.velocity_stds > 0).all()
    # Like PAC's picks: one point per whole metre of wavelength, sorted by frequency.
    assert (np.diff(curve.frequencies) > 0).all()
    wavelengths = curve.velocities / curve.frequencies
    assert np.diff(wavelengths) == pytest.approx(-1.0, rel=1e-3)  # float32
    assert wavelengths == pytest.approx(np.round(wavelengths), abs=1e-3)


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

    (curve,) = _curves(image)

    band = (curve.frequencies >= 6) & (curve.frequencies <= 16)
    assert band.sum() >= 10
    assert curve.velocities[band] == pytest.approx(knee(curve.frequencies[band]), rel=0.01)
    # Its steepest stretch, within the window's reach, is one run with the rest: a ridge turning
    # fast, at 2 to 3.3 in |d ln v / d ln f|, steps less than a jump.
    steepest = (curve.frequencies >= 4.7) & (curve.frequencies <= 6)
    assert curve.frequencies.min() < 4.7
    assert curve.velocities[steepest] == pytest.approx(knee(curve.frequencies[steepest]), rel=0.02)


def test_beyond_the_reach_a_steep_climb_ends_the_run() -> None:
    """A ridge climbing at 3 in |d ln v / d ln f| toward its lowest frequencies, under 10 Hz, past
    three window lengths (141 m) under 6.8 Hz: within the reach, a ridge turning fast, kept;
    beyond it, the smear of a ridge the window no longer resolves, where the run ends."""
    fs = np.arange(5.0, 30.25, 0.25)
    vs = np.arange(1.0, 1_501.0)

    def climb(frequencies: np.ndarray) -> np.ndarray:
        return np.where(frequencies >= 10, 300.0, 300.0 * (frequencies / 10) ** -3)

    centre = climb(fs)[:, None]
    image = DispersionImage(
        energies=0.05 + 0.9 * np.exp(-0.5 * ((vs - centre) / (0.1 * centre)) ** 2),
        frequencies=fs,
        velocities=vs,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
    )

    (curve,) = _curves(image)
    (climbing,) = _curves(image, Picking(reach_slope=4.0))
    (strict,) = _curves(image, Picking(break_slope=2.0))

    # From 7 Hz, at its first whole metre of wavelength there.
    assert curve.frequencies.min() == pytest.approx(7.0, abs=0.05)
    assert curve.velocities == pytest.approx(climb(curve.frequencies), rel=0.02)
    assert climbing.frequencies.min() < 6.5
    # A limit of 2 within the reach too cuts the climb where it starts (10 Hz; its first whole
    # metre of wavelength at 10.3).
    assert strict.frequencies.min() == pytest.approx(10.0, abs=0.5)


def test_mode_0_is_picked_where_a_higher_mode_is_brighter_at_high_frequencies() -> None:
    """Mode 1, 70 % faster, outshines mode 0 above 35 Hz, its widest run: the pick stays on mode 0,
    the slowest mode, followed under mode 1 as far as it stands above the noise floor."""

    def mode_1_rising(frequencies: np.ndarray) -> np.ndarray:
        return np.clip((frequencies - 20) / 15, 0, 1.6)

    (curve,) = _curves(
        _shot([(mode_0, 1.0), (lambda f: 1.7 * mode_0(f), mode_1_rising)], noise=0.6)
    )

    f, v = curve.frequencies, curve.velocities
    # Every point on mode 0, none on mode 1, past where mode 1 outshines it; within the window's
    # reach (from 5 Hz), within 6 % on this noisy shot.
    assert (np.abs(v - mode_0(f)) < np.abs(v - 1.7 * mode_0(f))).all()
    assert f.max() > 60
    reached = f >= 5
    assert v[reached] == pytest.approx(mode_0(f[reached]), rel=0.06)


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

    (curve,) = _curves(image)

    # Every column kept: from its first whole metre of wavelength (10.2 Hz) to its last (27 Hz).
    assert curve.frequencies.min() < 10.5 and curve.frequencies.max() > 27
    assert curve.velocities == pytest.approx(mode_0(curve.frequencies), rel=0.02)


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

    (default,) = _curves(image, Picking())
    (guided,) = _curves(image, Picking(guide_points=guide))
    (short,) = _curves(image, Picking(guide_points=guide[2:6]))

    assert default.velocities == pytest.approx(mode_0(default.frequencies), rel=0.05)
    assert guided.velocities == pytest.approx(1.8 * mode_0(guided.frequencies), rel=0.05)
    # A guide steers within its band: beyond its ends it says nothing, and nothing is kept.
    assert short.frequencies.min() >= guide[2][0] and short.frequencies.max() <= guide[5][0]


def test_a_picking_named_as_before_is_refused_by_name() -> None:
    old = {"fmin": 5.0, "max_gap_hz": 2.0, "max_modes": 2, "min_frequencies": 5, "lasso": None}

    with pytest.raises(ValidationError) as caught:
        Picking.model_validate(old)

    assert {error["loc"][0] for error in caught.value.errors()} == set(old)
