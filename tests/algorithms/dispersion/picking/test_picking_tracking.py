import math
from collections.abc import Callable, Sequence

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.algorithms.dispersion.picking.peaks import curve_from_picks, resample_wavelength
from sigpipe.algorithms.dispersion.picking.tracking import modes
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

# A synthetic profile longer than the demo windows, so that its images resolve the modes: 48
# receivers 1 m apart (a 47 m window), 2 s records at 500 Hz, and the default dispersion grid.
SPACING_M = 1.0  # m
# A resampled curve's end lies within this fraction of its pick's.
END_MARGIN_FRACTION = 1e-4
ACQUISITION = LinearAcquisition(
    source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    receivers=tuple(Coordinate(x_m=2.0 + k * SPACING_M, y_m=0.0, z_m=0.0) for k in range(48)),
)
WINDOW_LENGTH_M = 47.0  # m
SAMPLING_FREQUENCY_HZ = 500.0  # Hz
N_SAMPLES = 1_000


def mode_0(frequencies_hz: np.ndarray) -> np.ndarray:
    """A fundamental mode: 400 m/s at 0 Hz, down to 150 m/s at high frequencies."""
    return 150 + 250 * np.exp(-frequencies_hz / 15)


def mode_1(frequencies_hz: np.ndarray) -> np.ndarray:
    return 1.8 * mode_0(frequencies_hz)


def _shot(
    modes: Sequence[tuple[Dispersion, float | Dispersion]], noise: float, seed: int = 0
) -> DispersionImage:
    """The dispersion image of a synthetic shot: each mode a plane wave with phase velocity c(f)
    and amplitude a (or a(f)), plus white noise, through sigpipe's phase shift."""
    rng = np.random.default_rng(seed)
    offsets_m = ACQUISITION.offsets_m.astype(float)
    frequencies_hz = np.fft.rfftfreq(N_SAMPLES, 1 / SAMPLING_FREQUENCY_HZ)
    shape = (offsets_m.size, frequencies_hz.size)
    spectra = noise * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / math.sqrt(2)
    for velocity_m_per_s, amplitude in modes:
        scale = amplitude(frequencies_hz) if callable(amplitude) else amplitude
        spectra += scale * np.exp(
            -2j * np.pi * offsets_m[:, None] * frequencies_hz / velocity_m_per_s(frequencies_hz)
        )
    traces = np.fft.irfft(spectra, n=N_SAMPLES, axis=1)
    grid_frequencies_hz, grid_velocities_m_per_s, fv_map = phase_shift(
        traces,
        SAMPLING_FREQUENCY_HZ,
        offsets_m,
        min_frequency_hz=0.0,
        max_frequency_hz=100.0,
        min_velocity_m_per_s=1.0,
        max_velocity_m_per_s=1_000.0,
    )
    return DispersionImage(
        energies=fv_map,
        frequencies_hz=grid_frequencies_hz,
        velocities_m_per_s=grid_velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )


def _curves(image: DispersionImage, picking: Picking | None = None) -> tuple[DispersionCurve, ...]:
    """The curves the tracker picks on `image`, from mode 0 up."""
    picked = pick_modes(image, picking or Picking())
    return picked.curves if picked is not None else ()


def _by_wavelength(curve: DispersionCurve) -> dict[int, float]:
    """A curve's velocities by its whole metres of wavelength."""
    lengths_m = np.round(curve.velocities_m_per_s / curve.frequencies_hz).astype(int)
    return dict(
        zip(lengths_m.tolist(), curve.velocities_m_per_s.astype(float).tolist(), strict=True)
    )


# ---------------------------------------------------------------- synthetic shots


def test_mode_0_follows_the_true_curve() -> None:
    (curve,) = _curves(_shot([(mode_0, 1.0)], noise=0.3))
    band = (curve.frequencies_hz >= 5) & (curve.frequencies_hz <= 60)

    assert curve.mode == 0
    # From under 5 Hz to its last whole metre of wavelength (2 m, at 76 Hz).
    assert curve.frequencies_hz.min() < 5 and curve.frequencies_hz.max() > 60
    # Within 3 %, though at 5 Hz the ridge is several hundred m/s wide.
    assert curve.velocities_m_per_s[band] == pytest.approx(
        mode_0(curve.frequencies_hz[band]), rel=0.03
    )


def test_mode_0_is_the_lowest_ridge_not_the_brightest() -> None:
    image = _shot([(mode_0, 0.8), (mode_1, 1.0)], noise=0.3)
    # At 30 Hz, the brightest value of the image is on mode 1.
    row = int(np.searchsorted(image.frequencies_hz, 30.0))
    brightest_m_per_s = float(image.velocities_m_per_s[np.argmax(image.energies[row])])
    assert brightest_m_per_s == pytest.approx(float(mode_1(np.array(30.0))), rel=0.05)

    curves = _curves(image, Picking(mode_count=2))

    assert [curve.mode for curve in curves] == [0, 1]
    for curve, own, other in [(curves[0], mode_0, mode_1), (curves[1], mode_1, mode_0)]:
        band = (curve.frequencies_hz >= 20) & (curve.frequencies_hz <= 60)
        curve_frequencies_hz, curve_velocities_m_per_s = (
            curve.frequencies_hz[band],
            curve.velocities_m_per_s[band],
        )
        # Each mode stays on its own branch.
        assert (
            np.mean(
                np.abs(curve_velocities_m_per_s - own(curve_frequencies_hz))
                < np.abs(curve_velocities_m_per_s - other(curve_frequencies_hz))
            )
            > 0.9
        )


def test_the_default_is_mode_0_only() -> None:
    curves = _curves(_shot([(mode_0, 0.8), (mode_1, 1.0)], noise=0.3))

    assert [curve.mode for curve in curves] == [0]


def test_the_pick_stops_where_its_ridge_breaks() -> None:
    # At 40 Hz the ridge jumps onto a branch 60 % faster: mode 0 slows down with frequency, the
    # pick stops at the jump, with or without its runs split at gaps.
    def jumping(frequencies_hz: np.ndarray) -> np.ndarray:
        return np.where(frequencies_hz < 40, mode_0(frequencies_hz), 1.6 * mode_0(frequencies_hz))

    image = _shot([(jumping, 1.0)], noise=0.3)

    (curve,) = _curves(image)
    (everything,) = _curves(image, Picking(max_frequency_gap_hz=None))

    assert curve.frequencies_hz.max() < 40
    assert curve.frequencies_hz.min() < 5
    assert everything.frequencies_hz.max() < 40


def test_the_low_end_cut_off_a_chain_is_what_its_trim_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A trim that drops points inside the chain's low end, not its first ones (its first points
    # shorter than the window): what is then judged as a ridge of its own is those points.
    image = _shot([(mode_0, 1.0)], noise=0.3)
    dropped_hz: list[list[float]] = []
    judged_hz: list[list[float]] = []
    trimmed, trend = modes._trimmed, modes.chains.trend  # pyright: ignore[reportPrivateUsage]

    def dropping_inside(
        found: modes.chains.Peaks,
        chain: np.ndarray,
        frequencies_hz: np.ndarray,
        resolutions: np.ndarray,
        max_low_fall: float | None,
        length_m: float,
    ) -> np.ndarray:
        keep = trimmed(found, chain, frequencies_hz, resolutions, max_low_fall, length_m)
        if keep.all() and keep.size > 4:
            keep[[1, 2]] = False
            dropped_hz.append(frequencies_hz[found.columns[chain[~keep]]].tolist())
        return keep

    def judging(found: modes.chains.Peaks, chain: np.ndarray, frequencies_hz: np.ndarray) -> float:
        judged_hz.append(frequencies_hz[found.columns[chain]].tolist())
        return trend(found, chain, frequencies_hz)

    monkeypatch.setattr(modes, "_trimmed", dropping_inside)
    monkeypatch.setattr(modes.chains, "trend", judging)
    _curves(image)

    assert dropped_hz and all(one in judged_hz for one in dropped_hz)


def test_with_no_gap_limit_the_pick_links_over_any_gap() -> None:
    # The ridge dark at every fifth column: bridged at the default 2 Hz, and with no limit (None)
    # as well, never cut at each hole.
    image = _shot([(mode_0, 1.0)], noise=0.3)
    energies = image.energies.copy()
    energies[::5] = 0.0
    holed = image.model_copy(update={"energies": energies})

    (bridged,) = _curves(holed)
    (everything,) = _curves(holed, Picking(max_frequency_gap_hz=None))

    assert everything.frequencies_hz.min() <= bridged.frequencies_hz.min()
    assert everything.frequencies_hz.max() >= bridged.frequencies_hz.max()


def test_the_pick_goes_on_over_a_dimmer_ridge_under_it() -> None:
    # Below 20 Hz, a slow wave under mode 0, dimmer but over 0.35 of its column's maximum: the
    # lowest ridge there. Past its run the pick follows mode 0 on, as over a short window's
    # sidelobes and aliases at its band's ends (on active_p2).
    def slow(frequencies_hz: np.ndarray) -> np.ndarray:
        return np.full_like(frequencies_hz, 60.0)

    def below_20_hz(frequencies_hz: np.ndarray) -> np.ndarray:
        return np.where(frequencies_hz < 20, 0.6, 0.0)

    (curve,) = _curves(_shot([(mode_0, 1.0), (slow, below_20_hz)], noise=0.3))
    band = (curve.frequencies_hz >= 6) & (curve.frequencies_hz < 20)

    assert curve.frequencies_hz.min() < 6 and curve.frequencies_hz.max() > 20
    assert curve.velocities_m_per_s[band] == pytest.approx(
        mode_0(curve.frequencies_hz[band]), rel=0.05
    )


def test_a_ridge_seen_above_mode_0_is_a_higher_mode_past_it_too() -> None:
    # Searched from 25 Hz: below 40 Hz mode 0 under a branch 60 % faster (and dimmer); above, the
    # branch alone. Mode 0 is the slowest mode: the pick is mode 0's, the branch a higher mode's
    # past it too, where it goes on 60 % faster than mode 0 ended.
    def fast(frequencies_hz: np.ndarray) -> np.ndarray:
        return 1.6 * mode_0(frequencies_hz)

    def dimmer_below_40_hz(frequencies_hz: np.ndarray) -> np.ndarray:
        return np.where(frequencies_hz < 40, 0.8, 1.0)

    def below_40_hz(frequencies_hz: np.ndarray) -> np.ndarray:
        return np.where(frequencies_hz < 40, 1.0, 0.0)

    image = _shot([(fast, dimmer_below_40_hz), (mode_0, below_40_hz)], noise=0.3)
    (curve,) = _curves(image, Picking(min_frequency_hz=25.0))

    # From its first whole metre of wavelength above 25 Hz (7 m, at 27.2 Hz).
    assert curve.frequencies_hz.min() < 28 and curve.frequencies_hz.max() < 41
    assert curve.velocities_m_per_s == pytest.approx(mode_0(curve.frequencies_hz), rel=0.05)


def test_a_band_cut_keeps_the_pick_within() -> None:
    # G3's first fix for a mode jump: the frequencies searched stop where the jump starts.
    picking = Picking(min_frequency_hz=12.0, max_frequency_hz=30.0)
    (curve,) = _curves(_shot([(mode_0, 1.0)], noise=0.3), picking)

    assert curve.frequencies_hz.min() >= 12.0 and curve.frequencies_hz.max() <= 30.0
    assert curve.frequencies_hz.max() - curve.frequencies_hz.min() > 10


def _silent(low: float, high: float) -> Dispersion:
    """An amplitude of 1 except between `low` and `high` Hz, where the wave carries nothing."""
    return lambda frequencies_hz: np.where(
        (frequencies_hz >= low) & (frequencies_hz < high), 0.0, 1.0
    )


def test_mode_0_goes_on_past_a_gap_in_its_ridge() -> None:
    # One silent column, or 6 Hz of them: mode 0 on both sides, where the image holds it, the side
    # above not rising from the one below (the curve, over wavelength, interpolated across).
    for silent in (_silent(30.0, 30.5), _silent(30.0, 36.0)):
        (curve,) = _curves(_shot([(mode_0, silent)], noise=0.3))

        assert curve.frequencies_hz.min() < 20 and curve.frequencies_hz.max() > 60
        assert curve.velocities_m_per_s == pytest.approx(mode_0(curve.frequencies_hz), rel=0.05)


def test_mode_0_as_picked_is_its_kept_points_on_the_images_rows() -> None:
    # Across 6 silent hertz, the curve interpolates over wavelength; as picked (kept with the
    # curve), mode 0 is the points the tracker kept, each on its row of the image, none in the
    # gap. Made a curve and resampled as pick_modes makes every mode's, they are its curve.
    image = _shot([(mode_0, _silent(30.0, 36.0))], noise=0.3)
    (curve,) = _curves(image)
    assert curve.picked_frequencies_hz is not None and curve.picked_velocities_m_per_s is not None
    points = curve_from_picks(
        image, curve.picked_frequencies_hz, curve.picked_velocities_m_per_s, 0
    )

    assert np.isin(points.frequencies_hz, image.frequencies_hz).all()
    assert not ((points.frequencies_hz > 30.5) & (points.frequencies_hz < 35.5)).any()
    assert ((curve.frequencies_hz > 30.5) & (curve.frequencies_hz < 35.5)).any()
    again = resample_wavelength(
        points,
        step_fraction=Picking().wavelength_step_fraction,
        min_point_count=Picking().min_point_count,
    )
    assert again.frequencies_hz == pytest.approx(curve.frequencies_hz)
    assert again.velocities_m_per_s == pytest.approx(curve.velocities_m_per_s)


def _ridges(*ridges: tuple[np.ndarray, np.ndarray]) -> DispersionImage:
    """An image of Gaussian ridges, 10 % wide, at 0.9 over a 0.05 background: each its band
    (a mask over FINE_FREQUENCIES_HZ) and its velocities there."""
    fv_map = np.full((FINE_FREQUENCIES_HZ.size, FINE_VELOCITIES_M_PER_S.size), 0.05)
    for band, center in ridges:
        ridge = 0.9 * np.exp(
            -0.5 * ((FINE_VELOCITIES_M_PER_S - center[:, None]) / (0.1 * center[:, None])) ** 2
        )
        fv_map[band] = np.maximum(fv_map[band], 0.05 + ridge)
    return DispersionImage(
        energies=fv_map,
        frequencies_hz=FINE_FREQUENCIES_HZ,
        velocities_m_per_s=FINE_VELOCITIES_M_PER_S,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )


FINE_FREQUENCIES_HZ = np.arange(1.0, 95.25, 0.25)
FINE_VELOCITIES_M_PER_S = np.arange(1.0, 1_001.0)


def test_a_run_at_a_constant_wavelength_is_no_modes() -> None:
    # Mode 0 from 5 to 35 Hz; from 40 to 95 Hz, a wider run at 1.5 m whatever the frequency (an
    # alias at one receiver spacing, its velocity rising as the frequency): mode 0 is the pick.
    low, high = (
        (FINE_FREQUENCIES_HZ >= 5) & (FINE_FREQUENCIES_HZ <= 35),
        (FINE_FREQUENCIES_HZ >= 40) & (FINE_FREQUENCIES_HZ <= 95),
    )
    (curve,) = _curves(
        _ridges((low, mode_0(FINE_FREQUENCIES_HZ[low])), (high, 1.5 * FINE_FREQUENCIES_HZ[high]))
    )

    assert curve.frequencies_hz.max() <= 35
    assert curve.velocities_m_per_s == pytest.approx(mode_0(curve.frequencies_hz), rel=0.03)


def test_a_faster_run_with_no_slower_ridge_under_it_stays_mode_0s() -> None:
    # From 13 to 16 Hz a run dipping from 209 to 153 m/s, then from 33 to 48 Hz a ridge at
    # 222 m/s spanning more octaves, 45 % faster, nothing under it: not a higher mode over mode 0,
    # but mode 0 itself, the pick (as on test_active_profile's 24-receiver window at 53.25 m).
    dip, flat = (
        (FINE_FREQUENCIES_HZ >= 13) & (FINE_FREQUENCIES_HZ <= 16),
        (FINE_FREQUENCIES_HZ >= 33) & (FINE_FREQUENCIES_HZ <= 48),
    )
    falling = 209 - (FINE_FREQUENCIES_HZ[dip] - 13) * 56 / 3
    (curve,) = _curves(_ridges((dip, falling), (flat, np.full(flat.sum(), 222.0))))

    # Its ends within the resampling's margin of the ridge's (a grid wavelength a hair past one).
    assert curve.frequencies_hz.min() >= 33 * (1 - END_MARGIN_FRACTION)
    assert curve.frequencies_hz.max() <= 48 * (1 + END_MARGIN_FRACTION)


def test_a_run_slower_than_any_surface_wave_is_no_modes() -> None:
    # From 1 to 18 Hz an artefact at 20 m/s (a correlation's zero lag), wider than mode 0's run
    # from 20 to 34 Hz: mode 0 is the pick.
    low, high = (
        (FINE_FREQUENCIES_HZ >= 1) & (FINE_FREQUENCIES_HZ <= 18),
        (FINE_FREQUENCIES_HZ >= 20) & (FINE_FREQUENCIES_HZ <= 34),
    )
    (curve,) = _curves(
        _ridges((low, np.full(low.sum(), 20.0)), (high, mode_0(FINE_FREQUENCIES_HZ[high])))
    )

    assert curve.frequencies_hz.min() >= 20
    assert curve.velocities_m_per_s == pytest.approx(mode_0(curve.frequencies_hz), rel=0.03)


def test_mode_0_on_both_sides_of_a_silent_band_is_kept() -> None:
    # Mode 0 from 10 to 20 Hz and from 30 to 62 Hz, silent between: both runs are mode 0's (the
    # upper goes on below the lower's end, as mode 0 slows down).
    low, high = (
        (FINE_FREQUENCIES_HZ >= 10) & (FINE_FREQUENCIES_HZ <= 20),
        (FINE_FREQUENCIES_HZ >= 30) & (FINE_FREQUENCIES_HZ <= 62),
    )
    (curve,) = _curves(
        _ridges((low, mode_0(FINE_FREQUENCIES_HZ[low])), (high, mode_0(FINE_FREQUENCIES_HZ[high])))
    )

    # Up to its last whole metre of wavelength (3 m, at 52.5 Hz).
    assert curve.frequencies_hz.min() <= 11 and curve.frequencies_hz.max() >= 50


def _slowing_below(frequency_hz: float, fall: float) -> Dispersion:
    """Mode 0 down to `frequency_hz`; below it, slower toward 0 Hz by `fall` of its velocity there a
    Hz: what the near field, or a ridge the window no longer resolves, makes of a pick's low end."""
    at = float(mode_0(np.array(frequency_hz)))
    return lambda frequencies_hz: np.where(
        frequencies_hz < frequency_hz,
        at * (1 - fall * (frequency_hz - frequencies_hz)),
        mode_0(frequencies_hz),
    )


def test_a_pick_slowing_down_toward_its_lowest_frequencies_loses_that_end() -> None:
    image = _shot([(_slowing_below(5.0, 0.06), 1.0)], noise=0.3)

    (curve,) = _curves(image)
    (everything,) = _curves(image, Picking(max_low_fall=None))

    # Below 5 Hz, at wavelengths over the 47 m window, it slows 6 % a Hz: where over 5 % slower
    # than the fastest point above, it is cut; without the cut, the pick goes on down.
    assert curve.frequencies_hz.min() >= 3.5
    assert everything.frequencies_hz.min() < 2
    # Above, the pick is the one without the cut, the cut leaving it no further from mode 0 at
    # each whole metre of wavelength (its points smoothed over their neighbours, the slowing
    # end's no longer among them).
    cut, whole = _by_wavelength(curve), _by_wavelength(everything)
    above = [length for length, velocity_m_per_s in cut.items() if velocity_m_per_s / length >= 5]
    assert above and set(above) <= set(whole)

    def error(velocity_m_per_s: float, length_m: int) -> float:
        return abs(velocity_m_per_s / float(mode_0(np.array(velocity_m_per_s / length_m))) - 1)

    assert all(error(cut[one], one) <= error(whole[one], one) + 0.01 for one in above)


def test_a_long_gentle_slowing_at_the_low_end_is_not_followed() -> None:
    # Below 6 Hz it slows 4 % an octave toward 0 Hz. The tracker cuts mode 0's track where it
    # slows down more than max_low_fall below its fastest point above (the lobe rises toward the
    # low frequencies): the pick, the image's peaks along what is kept, slows down less than that;
    # without the cut it follows the slowing on down, below 2 Hz.
    top = float(mode_0(np.array(6.0)))

    def gentle(frequencies_hz: np.ndarray) -> np.ndarray:
        return np.where(
            frequencies_hz < 6,
            top * (np.maximum(frequencies_hz, 0.5) / 6) ** 0.06,
            mode_0(frequencies_hz),
        )

    image = _shot([(gentle, 1.0)], noise=0.3)
    (curve,) = _curves(image)
    (everything,) = _curves(image, Picking(max_low_fall=None))

    fall = Picking().max_low_fall
    assert fall is not None
    assert _slowing(curve) <= fall < _slowing(everything)
    assert everything.frequencies_hz.min() < 2
    assert curve.frequencies_hz.min() > everything.frequencies_hz.min()


def _slowing(curve: DispersionCurve) -> float:
    """The most `curve` slows down toward low frequencies: each point's fraction below the
    fastest of the points above it, the largest."""
    velocities_m_per_s = curve.velocities_m_per_s[np.argsort(curve.frequencies_hz)]
    fastest_m_per_s = np.maximum.accumulate(velocities_m_per_s[::-1])[::-1]
    return float(np.max(1 - velocities_m_per_s / fastest_m_per_s))


def test_a_low_end_slowing_down_more_than_a_bump_is_left_out() -> None:
    # From 12 down to 5 Hz it slows 3 % a Hz, 21 % in all, at wavelengths within the 47 m window:
    # mode 0 rises toward the low frequencies, its low end slowing down so is no mode 0's. The
    # rest stays, and the pick nowhere rises more than a bump above the slowest point below it.
    law = _slowing_below(12.0, 0.03)
    (curve,) = _curves(_shot([(law, 1.0)], noise=0.3))
    order = np.argsort(curve.frequencies_hz)
    velocities_m_per_s = curve.velocities_m_per_s[order]

    assert 5 < curve.frequencies_hz.min() <= 12 and curve.frequencies_hz.max() > 60
    assert (velocities_m_per_s / np.minimum.accumulate(velocities_m_per_s)).max() <= 1.16


def test_a_bump_higher_up_stays() -> None:
    # From 30 to 45 Hz the velocity rises 17 %, then falls again, as a stiff layer between
    # softer ones may make it: far over 5 %, but the low end does not slow down, nothing is cut.
    def bumped(frequencies_hz: np.ndarray) -> np.ndarray:
        return mode_0(frequencies_hz) + 60 * np.exp(-0.5 * ((frequencies_hz - 45) / 7) ** 2)

    (curve,) = _curves(_shot([(bumped, 1.0)], noise=0.3))
    band = (curve.frequencies_hz >= 5) & (curve.frequencies_hz <= 60)

    assert curve.frequencies_hz.min() < 5 and curve.frequencies_hz.max() > 60
    assert curve.velocities_m_per_s[band] == pytest.approx(
        bumped(curve.frequencies_hz[band]), rel=0.05
    )


def _bumped(lower: float, upper: float) -> DispersionImage:
    """Mode 0 from 5 to 60 Hz, but from `lower` to `upper` Hz a ridge 60 % faster instead: a higher
    mode brighter there, mode 0 under it no ridge of its own."""
    grid_frequencies_hz = FINE_FREQUENCIES_HZ
    faster = (grid_frequencies_hz >= lower) & (grid_frequencies_hz < upper)
    around = (grid_frequencies_hz >= 5) & (grid_frequencies_hz <= 60) & ~faster
    return _ridges(
        (around, mode_0(grid_frequencies_hz[around])),
        (faster, 1.6 * mode_0(grid_frequencies_hz[faster])),
    )


def test_a_faster_ridge_the_pick_leaves_mode_0_for_and_comes_back_from_is_bridged() -> None:
    # From 20 to 25 Hz the lowest ridge is 60 % faster than mode 0 on either side, reached by a jump
    # and left by one back to mode 0's level, as on active_p2's 21-receiver windows near xmid 93: no
    # point of mode 0's there, the pick going on along mode 0 across it, the curve bridging it.
    (curve,) = _curves(_bumped(20.0, 25.0))
    bridged = (curve.frequencies_hz >= 20) & (curve.frequencies_hz < 25)

    # From under 6 Hz to its last whole metre of wavelength (3 m, at 52 Hz), on mode 0 across the
    # faster ridge too.
    assert curve.frequencies_hz.min() < 6 and curve.frequencies_hz.max() > 50
    assert bridged.any()
    assert curve.velocities_m_per_s == pytest.approx(mode_0(curve.frequencies_hz), rel=0.06)


def test_a_wide_faster_stretch_is_not_bridged() -> None:
    # The same ridge from 20 to 45 Hz, over an octave: no higher mode brighter over a short band
    # (it may be the mode's own ridge), nothing bridged: the pick is one run, never across it.
    (curve,) = _curves(_bumped(20.0, 45.0))

    assert not (curve.frequencies_hz.min() < 20 and curve.frequencies_hz.max() > 45)


def _within(
    low: float, high: float, inside: float, outside: float, edge: float = 1.0
) -> Dispersion:
    """An amplitude of `inside` from `low` to `high` Hz (its edges `edge` Hz wide), else
    `outside`."""

    def amplitude(frequencies_hz: np.ndarray) -> np.ndarray:
        rise = np.clip((frequencies_hz - low + edge) / edge, 0, 1)
        fall = np.clip((high + edge - frequencies_hz) / edge, 0, 1)
        return outside + (inside - outside) * rise * fall

    return amplitude


def test_mode_0_goes_on_after_a_vertical_blob() -> None:
    # From 16 to 24 Hz a blob far brighter than mode 0, its flank falling from 1.9 times mode 0
    # down to it (a log-log slope of about -2), mode 0 faint under it, as after the lobe on
    # active_p2's 12 m windows: the pick holds the lobe and mode 0 after the blob, never the
    # blob's top.
    def blob(frequencies_hz: np.ndarray) -> np.ndarray:
        return mode_0(frequencies_hz) * (1 + 0.9 * np.clip((24 - frequencies_hz) / 8, 0, 1))

    image = _shot(
        [(mode_0, _within(16, 24, 0.1, 1.0)), (blob, _within(16, 24, 1.3, 0.0))], noise=0.3
    )
    (curve,) = _curves(image)
    frequencies_hz, velocities_m_per_s = curve.frequencies_hz, curve.velocities_m_per_s

    lobe, after = (frequencies_hz >= 5) & (frequencies_hz <= 15), frequencies_hz >= 26
    assert lobe.sum() >= 5 and after.sum() >= 3
    assert velocities_m_per_s[lobe | after] == pytest.approx(
        mode_0(frequencies_hz[lobe | after]), rel=0.03
    )
    # Across the blob, level with the lobe's end at most a bump above it: no climb onto it.
    across = (frequencies_hz > 15) & (frequencies_hz < 26)
    assert (velocities_m_per_s[across] <= 1.15 * velocities_m_per_s[lobe].min()).all()


def test_mode_0_levelling_off_at_sounds_speed_is_kept() -> None:
    # Mode 0 flat at 340 m/s at high frequencies (a top layer's Vs near 370 m/s): straight at the
    # air wave's speed, with no ridge above it, it is mode 0's, not the air wave's.
    def flat(frequencies_hz: np.ndarray) -> np.ndarray:
        return 340 + 300 * np.exp(-frequencies_hz / 12)

    (curve,) = _curves(_shot([(flat, 1.0)], noise=0.3))
    plateau = (curve.frequencies_hz >= 30) & (curve.frequencies_hz <= 90)

    assert curve.frequencies_hz.max() >= 85 and plateau.any()
    assert curve.velocities_m_per_s[plateau] == pytest.approx(
        flat(curve.frequencies_hz[plateau]), rel=0.03
    )


def test_the_air_wave_under_a_faster_mode_0_is_left_out() -> None:
    # A stiff ground's mode 0, faster than 480 m/s, over an air wave at 343 m/s from 20 to 80 Hz:
    # the slowest ridge there is the air wave, a straight one under mode 0, left out.
    def stiff(frequencies_hz: np.ndarray) -> np.ndarray:
        return 480 + 500 * np.exp(-frequencies_hz / 20)

    def air(frequencies_hz: np.ndarray) -> np.ndarray:
        return np.full_like(frequencies_hz, 343.0)

    image = _shot([(stiff, 1.0), (air, _within(20, 80, 0.9, 0.0, edge=5.0))], noise=0.3)
    (curve,) = _curves(image)
    band = (curve.frequencies_hz >= 20) & (curve.frequencies_hz <= 80)

    assert not (np.abs(curve.velocities_m_per_s / 343 - 1) < 0.05).any()
    on_mode_0 = np.abs(curve.velocities_m_per_s[band] / stiff(curve.frequencies_hz[band]) - 1)
    assert band.sum() >= 10 and np.mean(on_mode_0 < 0.05) >= 0.8


@pytest.mark.parametrize("spacings_m", [1.0, 2.0])
def test_the_search_stays_between_its_shortest_and_longest_wavelengths(spacings_m: float) -> None:
    picking = Picking(max_wavelength_in_window_lengths=1.0, min_wavelength_in_spacings=spacings_m)
    (curve,) = _curves(_shot([(mode_0, 1.0)], noise=0.3), picking)
    wavelengths_m = curve.velocities_m_per_s / curve.frequencies_hz

    # Wavelengths from `spacings_m` receiver spacings (one by default, two the spatial Nyquist
    # limit) up to the window length.
    assert wavelengths_m.min() >= spacings_m * SPACING_M * (1 - 1e-6)
    assert wavelengths_m.max() <= WINDOW_LENGTH_M * (1 + 1e-6)


def test_the_search_reaches_a_window_length_along_the_ground() -> None:
    # On a 45° slope the window is 47 m long in x, 47√2 m along the ground: its length.
    sloped = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=tuple(
            Coordinate(x_m=2.0 + k * SPACING_M, y_m=0.0, z_m=2.0 + k * SPACING_M) for k in range(48)
        ),
    )
    everywhere = np.ones(FINE_FREQUENCIES_HZ.size, dtype=bool)
    image = _ridges((everywhere, mode_0(FINE_FREQUENCIES_HZ))).replace(acquisition=sloped)

    (curve,) = _curves(image, Picking(max_wavelength_in_window_lengths=1.0))

    wavelengths_m = curve.velocities_m_per_s / curve.frequencies_hz
    assert WINDOW_LENGTH_M < wavelengths_m.max() <= WINDOW_LENGTH_M * math.sqrt(2) * (1 + 1e-6)


RIDGE_FREQUENCIES_HZ = np.arange(5.0, 60.5, 0.5)  # Hz


def _ridge_image(heights: float | np.ndarray) -> DispersionImage:
    """A noise-free ridge along mode 0, `heights` times the noise floor at its peak: one height for
    all frequencies, or one per frequency."""
    grid_velocities_m_per_s = np.arange(1.0, 1_001.0)
    velocities_m_per_s = mode_0(RIDGE_FREQUENCIES_HZ)[:, None]
    ridge = np.exp(
        -0.5 * ((grid_velocities_m_per_s - velocities_m_per_s) / (0.1 * velocities_m_per_s)) ** 2
    )
    peaks = np.broadcast_to(heights, RIDGE_FREQUENCIES_HZ.shape)[:, None]
    noise_floor = 1 / math.sqrt(len(ACQUISITION.receivers))
    return DispersionImage(
        energies=peaks * noise_floor * ridge,
        frequencies_hz=RIDGE_FREQUENCIES_HZ,
        velocities_m_per_s=grid_velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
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


def test_a_mode_is_judged_over_the_octaves_it_spans() -> None:
    # Mode 0 at 3 noise floors from 5 to 20 Hz (2 of its 3.6 octaves), at 1.2 from 20 to 60 Hz:
    # most of the image's columns, even in hertz, are its faint ones, but over the octaves it
    # spans, the depths it informs, its median is 3 floors. A mode, picked over both.
    (curve,) = _curves(_ridge_image(np.where(RIDGE_FREQUENCIES_HZ <= 20, 3.0, 1.2)))

    assert curve.frequencies_hz.min() < 6 and curve.frequencies_hz.max() > 50
    np.testing.assert_allclose(curve.velocities_m_per_s, mode_0(curve.frequencies_hz), rtol=0.05)


def _two_ridges(lower: tuple[float, float], upper: tuple[float, float]) -> DispersionImage:
    """Two noise-free ridges, each (its velocity over mode 0's, its peak in noise floors)."""
    grid_velocities_m_per_s = np.arange(1.0, 1_001.0)
    noise_floor = 1 / math.sqrt(len(ACQUISITION.receivers))

    def ridge(factor: float, height: float) -> np.ndarray:
        velocities_m_per_s = factor * mode_0(RIDGE_FREQUENCIES_HZ)[:, None]
        return (
            height
            * noise_floor
            * np.exp(
                -0.5
                * ((grid_velocities_m_per_s - velocities_m_per_s) / (0.1 * velocities_m_per_s)) ** 2
            )
        )

    return DispersionImage(
        energies=np.maximum(ridge(*lower), ridge(*upper)),
        frequencies_hz=RIDGE_FREQUENCIES_HZ,
        velocities_m_per_s=grid_velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )


def test_faint_maxima_under_a_ridge_above_the_noise_are_skipped() -> None:
    # Under a ridge at 3 noise floors, a fainter one at 1.2 (noise or an alias, at 0.4 of its
    # velocity): along the lowest maxima, no mode; the ridge above them is mode 0.
    (curve,) = _curves(_two_ridges((0.4, 1.2), (1.0, 3.0)))

    np.testing.assert_allclose(curve.velocities_m_per_s, mode_0(curve.frequencies_hz), rtol=0.05)


def test_a_fundamental_mode_at_a_modes_level_stays_under_a_brighter_one() -> None:
    # Mode 0 at 1.8 noise floors, over the level a mode must reach, under mode 1 at 3: mode 0 is
    # picked, not skipped for the brighter mode above it.
    (curve,) = _curves(_two_ridges((1.0, 1.8), (1.8, 3.0)))

    np.testing.assert_allclose(curve.velocities_m_per_s, mode_0(curve.frequencies_hz), rtol=0.05)


def test_points_below_the_noise_floor_are_dropped() -> None:
    # A faint mode: 1.6 times the noise floor, but 0.9 times from 30 to 40 Hz. Those points are
    # above half the mode's median coherence, so only the noise floor drops them: mode 0 kept on
    # both sides, with or without its runs split at gaps.
    faint = (RIDGE_FREQUENCIES_HZ >= 30) & (RIDGE_FREQUENCIES_HZ <= 40)

    image = _ridge_image(np.where(faint, 0.9, 1.6))
    (curve,) = _curves(image)
    (bridged,) = _curves(image, Picking(max_frequency_gap_hz=None))

    for picked in (curve, bridged):
        assert picked.frequencies_hz.min() < 6 and picked.frequencies_hz.max() > 50


def test_a_ridge_cut_by_a_bound_is_not_kept() -> None:
    # The relative-coherence rule nearly off, so only the pinning can drop these points.
    picking = Picking(max_wavelength_in_window_lengths=1.0, min_relative_coherence=0.01)
    (curve,) = _curves(_shot([(mode_0, 1.0)], noise=0.3), picking)

    # Below 5 Hz, mode 0's wavelength is over 1.4 times the window length: its ridge lies above the
    # search, so the bound decides instead of the data, even where the smoothing moved the pick
    # off the corridor's edge.
    assert curve.frequencies_hz.min() >= 5


def test_nothing_is_kept_where_mode_0_is_below_the_search_floor() -> None:
    # Stopped at the spatial Nyquist limit (two spacings): above 76 Hz, mode 0 is slower than it
    # allows. Above that floor, the first sidelobe of its ridge still beats the noise floor, but
    # not half the mode's coherence.
    picking = Picking(min_wavelength_in_spacings=2.0)
    (curve,) = _curves(_shot([(mode_0, 1.0)], noise=0.3), picking)
    curve_frequencies_hz = curve.frequencies_hz

    assert not (mode_0(curve_frequencies_hz) < 2 * SPACING_M * curve_frequencies_hz).any()


def test_a_clear_ridge_is_followed_into_the_aliasing_zone_by_default() -> None:
    # Down to one spacing: mode 0 followed on to 100 Hz (1.5 spacings), its curve to its last
    # wavelength of the 10 % grid, 1.1^5 m (1.6 spacings) at 93 Hz, past where a search stopped at
    # two spacings ends (3 m, at 52 Hz).
    (curve,) = _curves(_shot([(mode_0, 1.0)], noise=0.3))

    assert (curve.velocities_m_per_s / curve.frequencies_hz).min() == pytest.approx(1.1**5)
    assert curve.frequencies_hz.max() > 90


@pytest.mark.parametrize("zero_hz_row", ["flat", "ridge"])
def test_0_hz_is_never_kept(zero_hz_row: str) -> None:
    # A ridge at 55 m/s, above a 50 m/s vmin. In a phase-shift image, the 0 Hz row is flat, as no
    # velocity shifts a phase at 0 Hz; another transform could show the ridge there too.
    grid_frequencies_hz = np.arange(0.0, 10.5, 0.5)
    grid_velocities_m_per_s = np.arange(50.0, 101.0)
    fv_map = np.tile(
        0.05 + 0.85 * np.exp(-0.5 * ((grid_velocities_m_per_s - 55) / 3) ** 2),
        (grid_frequencies_hz.size, 1),
    )
    if zero_hz_row == "flat":
        fv_map[0] = 0.9
    image = DispersionImage(
        energies=fv_map,
        frequencies_hz=grid_frequencies_hz,
        velocities_m_per_s=grid_velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )

    (curve,) = _curves(image)

    assert curve.frequencies_hz.min() > 0


def test_the_curve_is_the_kept_points_over_wavelength() -> None:
    (curve,) = _curves(_shot([(mode_0, 1.0)], noise=0.3))

    assert curve.mode == 0
    assert curve.velocity_stds_m_per_s is not None
    assert (curve.velocity_stds_m_per_s > 0).all()
    # Like PAC's picks: one point a wavelength of the 10 % grid, each a whole power of 1.1 m, the
    # next 10 % shorter, sorted by frequency.
    assert (np.diff(curve.frequencies_hz) > 0).all()
    steps = np.log(curve.velocities_m_per_s / curve.frequencies_hz) / np.log(1.1)
    assert np.diff(steps) == pytest.approx(-1.0, rel=1e-3)  # float32
    assert steps == pytest.approx(np.round(steps), abs=1e-3)


def test_the_curve_follows_a_steep_branch_and_its_knee() -> None:
    """Six receivers 5 m apart, whose ridges are broad at low frequencies, and a soft layer over a
    stiff one: from 311 m/s at 4.3 Hz down to 105 at 6, flat at 82 above 9. Where the ridge turns
    fast the medians over the chain's neighbouring peaks keep to the crest, within 2 %."""
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=5.0 + 5.0 * k, y_m=0.0, z_m=0.0) for k in range(6)),
    )
    offsets_m = acquisition.offsets_m.astype(float)

    def knee(frequencies_hz: np.ndarray) -> np.ndarray:
        return 82 + 143 * np.exp(-(frequencies_hz - 4.7) / 0.85)

    sampling_frequency_hz, n_samples = 100.0, 1_000  # 10 s records: 0.1 Hz columns
    frequencies_hz = np.fft.rfftfreq(n_samples, 1 / sampling_frequency_hz)
    rng = np.random.default_rng(0)
    shape = (offsets_m.size, frequencies_hz.size)
    spectra = 0.1 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / math.sqrt(2)
    spectra += np.exp(
        -2j * np.pi * offsets_m[:, None] * frequencies_hz / knee(np.maximum(frequencies_hz, 1e-3))
    )
    traces = np.fft.irfft(spectra, n=n_samples, axis=1)
    grid_frequencies_hz, grid_velocities_m_per_s, fv_map = phase_shift(
        traces,
        sampling_frequency_hz,
        offsets_m,
        min_frequency_hz=0.0,
        max_frequency_hz=30.0,
        min_velocity_m_per_s=30.0,
        max_velocity_m_per_s=600.0,
        velocity_count=571,
    )
    image = DispersionImage(
        energies=fv_map,
        frequencies_hz=grid_frequencies_hz,
        velocities_m_per_s=grid_velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=acquisition,
        position=acquisition.mid_position_m,
    )

    (curve,) = _curves(image)

    band = (curve.frequencies_hz >= 6) & (curve.frequencies_hz <= 16)
    assert band.sum() >= 10
    assert curve.velocities_m_per_s[band] == pytest.approx(
        knee(curve.frequencies_hz[band]), rel=0.02
    )
    # Its steepest stretch is one run with the rest, a ridge turning fast (2 to 3.7 in
    # |d ln v / d ln f|, steps less than a jump): mode 0's lobe, followed as deep as the window
    # tells a velocity at all, six window lengths (150 m).
    steepest = (curve.frequencies_hz >= 4.3) & (curve.frequencies_hz <= 6)
    assert curve.frequencies_hz.min() < 4.3
    assert (curve.velocities_m_per_s / curve.frequencies_hz).max() <= 6 * 25.0 + 1.0
    assert curve.velocities_m_per_s[steepest] == pytest.approx(
        knee(curve.frequencies_hz[steepest]), rel=0.03
    )


def test_a_steep_climb_is_followed_down_to_six_window_lengths() -> None:
    """A ridge climbing at 3 in |d ln v / d ln f| toward its lowest frequencies, under 10 Hz, past
    three window lengths (141 m) under 6.79 Hz: mode 0's lobe, followed as deep as the window
    tells a velocity at all, six window lengths (282 m, at 5.7 Hz)."""
    grid_frequencies_hz = np.arange(5.0, 30.25, 0.25)
    grid_velocities_m_per_s = np.arange(1.0, 1_501.0)

    def climb(frequencies_hz: np.ndarray) -> np.ndarray:
        return np.where(frequencies_hz >= 10, 300.0, 300.0 * (frequencies_hz / 10) ** -3)

    center = climb(grid_frequencies_hz)[:, None]
    image = DispersionImage(
        energies=0.05
        + 0.9 * np.exp(-0.5 * ((grid_velocities_m_per_s - center) / (0.1 * center)) ** 2),
        frequencies_hz=grid_frequencies_hz,
        velocities_m_per_s=grid_velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )

    (curve,) = _curves(image)

    assert 5.5 <= curve.frequencies_hz.min() <= 6.5
    assert curve.velocities_m_per_s == pytest.approx(climb(curve.frequencies_hz), rel=0.03)


def test_mode_0_is_picked_where_a_higher_mode_is_brighter_at_high_frequencies() -> None:
    """Mode 1, 70 % faster, outshines mode 0 above 35 Hz, its widest run: the pick stays on mode 0,
    the slowest mode, followed under mode 1 as far as it stands above the noise floor."""

    def mode_1_rising(frequencies_hz: np.ndarray) -> np.ndarray:
        return np.clip((frequencies_hz - 20) / 15, 0, 1.6)

    (curve,) = _curves(
        _shot(
            [
                (mode_0, 1.0),
                (lambda curve_frequencies_hz: 1.7 * mode_0(curve_frequencies_hz), mode_1_rising),
            ],
            noise=0.6,
        )
    )

    curve_frequencies_hz, curve_velocities_m_per_s = curve.frequencies_hz, curve.velocities_m_per_s
    # Every point on mode 0, none on mode 1, past where mode 1 outshines it; within the window's
    # reach (from 5 Hz), within 6 % on this noisy shot.
    assert (
        np.abs(curve_velocities_m_per_s - mode_0(curve_frequencies_hz))
        < np.abs(curve_velocities_m_per_s - 1.7 * mode_0(curve_frequencies_hz))
    ).all()
    assert curve_frequencies_hz.max() > 60
    reached = curve_frequencies_hz >= 5
    assert curve_velocities_m_per_s[reached] == pytest.approx(
        mode_0(curve_frequencies_hz[reached]), rel=0.06
    )


def test_a_maximum_under_the_noise_floor_does_not_pull_the_pick() -> None:
    """Nine receivers 1.5 m apart (a noise floor of 1/3) and, in five columns scattered over the
    run's low end, a bump at 40 m/s under the ridge: over 0.35 of its column's maximum, so the
    lowest maximum there, but under the noise floor, so noise (as at active_p2's 6 m, 9 receivers
    a window). Within the run the ridge followed held them, its corridor pulled down to them,
    losing them and their neighbours; the pick keeps every column, on mode 0."""
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=1.5 * k, y_m=0.0, z_m=0.0) for k in range(9)),
    )
    grid_frequencies_hz = np.round(np.arange(10.0, 30.01, 1 / 3), 2)  # 3 s records
    grid_velocities_m_per_s = np.arange(10.0, 601.0, 1.0)
    center = mode_0(grid_frequencies_hz)[:, None]
    fv_map = 0.05 + 0.85 * np.exp(
        -0.5 * ((grid_velocities_m_per_s[None, :] - center) / (0.15 * center)) ** 2
    )
    bump = np.isin(grid_frequencies_hz, [11.33, 11.67, 13.0, 13.33, 15.0])
    fv_map[bump] += 0.27 * np.exp(-0.5 * ((grid_velocities_m_per_s[None, :] - 40.0) / 2.0) ** 2)
    floor = 1 / 3
    assert (fv_map[bump][:, 30] < floor).all() and (fv_map[bump][:, 30] > 0.35 * 0.9).all()
    image = DispersionImage(
        energies=fv_map.astype(np.float32),
        frequencies_hz=grid_frequencies_hz,
        velocities_m_per_s=grid_velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=acquisition,
        position=acquisition.mid_position_m,
    )

    (curve,) = _curves(image)

    # Every column kept: from its longest wavelength of the 10 % grid (10.7 Hz) to its shortest
    # (28 Hz), each a step from the band's ends.
    assert curve.frequencies_hz.min() < 11 and curve.frequencies_hz.max() > 27
    assert curve.velocities_m_per_s == pytest.approx(mode_0(curve.frequencies_hz), rel=0.02)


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
    velocities_m_per_s = np.arange(100.0, 201.0)  # index i is 100 + i m/s

    low, high = corridor(
        velocities_m_per_s, np.array([ridge]), np.array([start]), np.array([stop]), half_width
    )

    assert (int(low[0]), int(high[0])) == expected


# Three frequencies, 1 Hz apart; velocities from 100 to 200 m/s, 10 m/s apart.
TRACK_VELOCITIES_M_PER_S = np.linspace(100.0, 200.0, 11)
TRACK_FREQUENCIES_HZ = np.array([10.0, 11.0, 12.0])


def test_track_without_smoothness_takes_the_brightest_cells() -> None:
    image = np.zeros((3, 11))
    image[0, 5] = image[1, 2] = image[2, 8] = 1.0
    low, high = np.zeros(3, dtype=int), np.full(3, 10)

    path, on_edge = track(
        image, TRACK_VELOCITIES_M_PER_S, TRACK_FREQUENCIES_HZ, low, high, smoothness=0.0
    )

    assert path.tolist() == [5, 2, 8]
    assert not on_edge.any()


def test_smoothness_keeps_the_track_off_a_lone_bright_cell() -> None:
    image = np.zeros((3, 11))
    image[:, 5] = 0.6
    image[1, 9] = 1.0
    low, high = np.zeros(3, dtype=int), np.full(3, 10)

    free, _ = track(
        image, TRACK_VELOCITIES_M_PER_S, TRACK_FREQUENCIES_HZ, low, high, smoothness=0.0
    )
    smooth, _ = track(
        image, TRACK_VELOCITIES_M_PER_S, TRACK_FREQUENCIES_HZ, low, high, smoothness=10.0
    )

    assert free.tolist() == [5, 9, 5]
    assert smooth.tolist() == [5, 5, 5]


def test_track_stays_in_its_corridor_and_flags_its_edges() -> None:
    image = np.zeros((3, 11))
    image[0, 3] = image[1, 5] = image[2, 7] = 1.0
    image[1, 9] = 2.0  # brighter, but outside the corridor
    low, high = np.full(3, 3), np.full(3, 7)

    path, on_edge = track(
        image, TRACK_VELOCITIES_M_PER_S, TRACK_FREQUENCIES_HZ, low, high, smoothness=0.0
    )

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

    ridge = followed_ridge(
        image, TRACK_VELOCITIES_M_PER_S, start, stop, 0.35, jump=0.2, stretch=(0, 2)
    )

    assert ridge.tolist() == expected


def test_a_guide_centers_the_corridor_on_the_curve_given() -> None:
    """Two ridges of the same height; the lowest is mode 0 by default, the guide picks the one it
    follows (G4's re-pick on the neighbouring windows' median curve)."""
    grid_velocities_m_per_s = np.arange(1.0, 1_001.0)
    noise_floor = 1 / math.sqrt(len(ACQUISITION.receivers))

    def ridge(velocities_m_per_s: np.ndarray) -> np.ndarray:
        centers_m_per_s = velocities_m_per_s[:, None]
        return (
            2.0
            * noise_floor
            * np.exp(
                -0.5 * ((grid_velocities_m_per_s - centers_m_per_s) / (0.1 * centers_m_per_s)) ** 2
            )
        )

    lower, upper = mode_0(RIDGE_FREQUENCIES_HZ), 1.8 * mode_0(RIDGE_FREQUENCIES_HZ)
    image = DispersionImage(
        energies=np.maximum(ridge(lower), ridge(upper)),
        frequencies_hz=RIDGE_FREQUENCIES_HZ,
        velocities_m_per_s=grid_velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )
    guide = tuple(
        (float(curve_frequencies_hz), float(curve_velocities_m_per_s))
        for curve_frequencies_hz, curve_velocities_m_per_s in zip(
            RIDGE_FREQUENCIES_HZ[::5], upper[::5], strict=True
        )
    )

    (default,) = _curves(image, Picking())
    (guided,) = _curves(image, Picking(guide_points=guide))
    (short,) = _curves(image, Picking(guide_points=guide[2:6]))

    assert default.velocities_m_per_s == pytest.approx(mode_0(default.frequencies_hz), rel=0.05)
    assert guided.velocities_m_per_s == pytest.approx(1.8 * mode_0(guided.frequencies_hz), rel=0.05)
    # A guide steers within its band: beyond its ends it says nothing, and nothing is kept.
    assert short.frequencies_hz.min() >= guide[2][0] and short.frequencies_hz.max() <= guide[5][0]


def test_a_picking_named_as_before_is_refused_by_name() -> None:
    old = {"fmin": 5.0, "max_gap_hz": 2.0, "max_modes": 2, "min_frequencies": 5, "lasso": None}

    with pytest.raises(ValidationError) as caught:
        Picking.model_validate(old)

    assert {error["loc"][0] for error in caught.value.errors()} == set(old)
