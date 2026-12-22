import json

import numpy as np
import pytest
from data_folder import DATA
from pydantic import ValidationError

from sigpipe.algorithms.dispersion.picking.box import pick_box
from sigpipe.algorithms.dispersion.picking.corridor import pick_corridor
from sigpipe.algorithms.dispersion.picking.lasso import pick_lasso
from sigpipe.algorithms.dispersion.picking.peaks import resample_runs, resample_wavelength
from sigpipe.algorithms.dispersion.picking.tracking.modes import pick_modes
from sigpipe.algorithms.dispersion.resolution import (
    longest_reached_wavelength,
    max_resolvable_wavelength,
    min_resolvable_wavelength,
    shortest_picked_wavelength,
)
from sigpipe.algorithms.measures.curve import measure_curve, slide_of
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    DispersionCurves,
    DispersionImage,
    VelocityType,
)
from sigpipe.objects.dispersion.picking import FINEST_STEP_FRACTION, Box, Picking
from sigpipe.objects.measures.limits import CurveLimits

FREQUENCIES_HZ = np.linspace(5.0, 50.0, 46, dtype=np.float32)
VELOCITIES_M_PER_S = np.linspace(50.0, 800.0, 751, dtype=np.float32)
TRUE_VELOCITIES_M_PER_S = 150.0 + 450.0 * np.exp(-(FREQUENCIES_HZ - 5.0) / 10.0)
# How far, as a fraction, a resampled wavelength may lie off its grid's and be on it.
GRID_MARGIN = 1e-9


@pytest.fixture
def image() -> DispersionImage:
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=float(i), y_m=0.0, z_m=0.0) for i in range(1, 25)),
    )
    fv_map = np.exp(
        -(((VELOCITIES_M_PER_S[None, :] - TRUE_VELOCITIES_M_PER_S[:, None]) / 20.0) ** 2)
    )
    return DispersionImage(
        energies=fv_map.astype(np.float32),
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=VELOCITIES_M_PER_S,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=acquisition,
        position=acquisition.mid_position_m,
    )


def _around_the_ridge() -> list[tuple[float, float]]:
    """A lasso around the ridge from 10 to 40 Hz, 60 m/s on either side."""
    upper = [
        (float(frequency_hz), float(velocity_m_per_s) + 60.0)
        for frequency_hz, velocity_m_per_s in zip(
            FREQUENCIES_HZ[5:36], TRUE_VELOCITIES_M_PER_S[5:36], strict=True
        )
    ]
    lower = [
        (float(frequency_hz), float(velocity_m_per_s) - 60.0)
        for frequency_hz, velocity_m_per_s in zip(
            FREQUENCIES_HZ[5:36], TRUE_VELOCITIES_M_PER_S[5:36], strict=True
        )
    ]
    return [*lower, *reversed(upper)]


def test_the_pickers_give_the_curves_they_pick(image: DispersionImage) -> None:
    box = pick_box(image, [Box(mode=0, max_frequency_hz=30.0), Box(mode=1)])
    lasso = pick_lasso(image, _around_the_ridge(), 0)

    assert isinstance(box, DispersionCurves)
    assert [curve.mode for curve in box.curves] == [0, 1]
    assert float(box.curves[0].frequencies_hz.max()) == 30.0
    assert isinstance(lasso, DispersionCurve) and lasso.mode == 0


def test_a_box_around_a_modeled_curve_picks_within_its_margin_and_band(
    image: DispersionImage,
) -> None:
    # A model 5 % faster than the ridge from 10 to 30 Hz, 40 m/s each side: the ridge within it.
    band = (FREQUENCIES_HZ >= 10.0) & (FREQUENCIES_HZ <= 30.0)
    modeled = DispersionCurve(
        frequencies_hz=FREQUENCIES_HZ[band],
        velocities_m_per_s=1.05 * TRUE_VELOCITIES_M_PER_S[band],
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=image.acquisition,
        position=image.position,
    )

    picked = pick_box(
        image, [Box(mode=0, modeled_curve=modeled, modeled_velocity_margin_m_per_s=40.0)]
    )

    (curve,) = _curves(picked)
    assert curve.frequencies_hz.min() >= 10.0 and curve.frequencies_hz.max() <= 30.0
    np.testing.assert_allclose(
        curve.velocities_m_per_s,
        np.interp(curve.frequencies_hz, FREQUENCIES_HZ, TRUE_VELOCITIES_M_PER_S),
        atol=5.0,
    )


def test_a_box_holds_a_modeled_curve_and_its_margin_or_neither(image: DispersionImage) -> None:
    modeled = DispersionCurve(
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=TRUE_VELOCITIES_M_PER_S,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=image.acquisition,
        position=image.position,
    )

    with pytest.raises(ValidationError, match="its velocity margin, or neither"):
        Box(mode=0, modeled_curve=modeled)
    with pytest.raises(ValidationError, match="its velocity margin, or neither"):
        Box(mode=0, modeled_velocity_margin_m_per_s=40.0)
    with pytest.raises(ValidationError, match="greater than 0"):
        Box(mode=0, modeled_curve=modeled, modeled_velocity_margin_m_per_s=0.0)


def test_a_pick_takes_its_images_wave_and_velocity_type(image: DispersionImage) -> None:
    love = image.replace(wave_type="love")

    curve = pick_lasso(love, _around_the_ridge(), 1)

    assert (curve.wave_type, curve.velocity_type, curve.mode) == ("love", "phase", 1)


@pytest.mark.parametrize("velocity_type", ["phase", "group"])
def test_picks_are_of_their_images_velocity_type_their_spread_a_phase_velocitys(
    image: DispersionImage, velocity_type: VelocityType
) -> None:
    # The Lorentzian uncertainty is a phase velocity's: none is known for a group velocity.
    on = image.replace(velocity_type=velocity_type)

    box = pick_box(on, [Box(mode=0)])
    lasso = pick_lasso(on, _around_the_ridge(), 0)

    assert box is not None and lasso is not None
    for curve in (*box.curves, lasso):
        assert curve.velocity_type == velocity_type
        assert (curve.velocity_stds_m_per_s is not None) == (velocity_type == "phase")


@pytest.mark.parametrize("point_count", [2, 3, 4, 5])
def test_short_curves_are_picked(image: DispersionImage, point_count: int) -> None:
    picked = pick_box(
        image, [Box(mode=0, min_frequency_hz=5.0, max_frequency_hz=5.0 + point_count - 1)]
    )
    assert picked is not None
    (curve,) = picked.curves
    assert len(curve.frequencies_hz) == point_count
    np.testing.assert_allclose(
        curve.velocities_m_per_s, TRUE_VELOCITIES_M_PER_S[:point_count], atol=20.0
    )


def test_the_curve_ends_are_not_flattened(image: DispersionImage) -> None:
    picked = pick_box(image, [Box(mode=0)])
    assert picked is not None
    (curve,) = picked.curves
    # Zero-padded, the median filter would take the two lowest frequencies for outliers.
    assert abs(float(curve.velocities_m_per_s[0]) - TRUE_VELOCITIES_M_PER_S[0]) < 20.0


# A steep branch and its knee, as a soft layer over a stiff one gives: 225 m/s at 4.7 Hz, 105 at
# 6, flat at 82 above 9. Each column a broad ridge (a short spread's), peaking at the curve.
KNEE_FREQUENCIES_HZ = np.arange(3.0, 20.05, 0.1, dtype=np.float32)
KNEE_VELOCITIES_M_PER_S = np.arange(40.0, 400.0, 1.0, dtype=np.float32)


def knee(frequencies_hz: np.ndarray | float | np.floating) -> np.ndarray:
    return 82.0 + 143.0 * np.exp(-(np.asarray(frequencies_hz, dtype=float) - 4.7) / 0.85)


@pytest.fixture
def steep() -> DispersionImage:
    center = knee(KNEE_FREQUENCIES_HZ)[:, None]
    fv_map = 0.05 + 0.9 * np.exp(
        -0.5 * ((KNEE_VELOCITIES_M_PER_S[None, :] - center) / (0.15 * center)) ** 2
    )
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=5.0 + 5.0 * k, y_m=0.0, z_m=0.0) for k in range(6)),
    )
    return DispersionImage(
        energies=fv_map.astype(np.float32),
        frequencies_hz=KNEE_FREQUENCIES_HZ,
        velocities_m_per_s=KNEE_VELOCITIES_M_PER_S,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=acquisition,
        position=acquisition.mid_position_m,
    )


def _band(lower: float, upper: float, f_lo: float, f_hi: float) -> list[tuple[float, float]]:
    """A lasso around the knee: from its low-frequency top along `upper` times the curve, back
    along `lower` times it."""
    frequencies_hz = np.linspace(f_lo, f_hi, 60)
    top = [
        (float(frequency_hz), float(upper * knee(frequency_hz))) for frequency_hz in frequencies_hz
    ]
    bottom_depth_m = [
        (float(frequency_hz), float(lower * knee(frequency_hz)))
        for frequency_hz in frequencies_hz[::-1]
    ]
    return top + bottom_depth_m


def _mode_0(picked: DispersionCurve | DispersionCurves | None) -> tuple[np.ndarray, np.ndarray]:
    assert picked is not None
    (curve,) = picked.curves if isinstance(picked, DispersionCurves) else (picked,)
    return curve.frequencies_hz.astype(float), curve.velocities_m_per_s.astype(float)


@pytest.mark.parametrize("start", [0, 25, 60, 100])
def test_a_lasso_follows_a_steep_branch_and_its_knee_wherever_it_starts(
    steep: DispersionImage, start: int
) -> None:
    # Drawn from any of its points: the lasso is closed as drawn, never moved.
    lasso_vertices = _band(0.8, 1.25, 4.8, 16.0)
    lasso_vertices = lasso_vertices[start:] + lasso_vertices[:start]

    frequencies_hz, velocities_m_per_s = _mode_0(pick_lasso(steep, lasso_vertices, 0))

    # From where the lasso holds the ridge's peak, along its steepest stretch and its knee, to
    # its last whole metre of wavelength (6 m, 13.7 Hz).
    assert frequencies_hz.min() < 5.0 and frequencies_hz.max() > 13.5
    np.testing.assert_allclose(velocities_m_per_s, knee(frequencies_hz), rtol=0.01)


def test_where_a_lasso_cuts_the_ridge_its_columns_give_no_pick(steep: DispersionImage) -> None:
    # Its upper edge 5 % under the ridge between 5 and 6 Hz: there the brightest cell inside is
    # the edge, on the ridge's flank, not a peak.
    upper = [
        (
            float(frequency_hz),
            float(knee(frequency_hz)) * (0.95 if 5.0 <= frequency_hz <= 6.0 else 1.25),
        )
        for frequency_hz in KNEE_FREQUENCIES_HZ
        if 4.8 <= frequency_hz <= 16.0
    ]
    lower = [(frequency_hz, 0.8 * float(knee(frequency_hz))) for frequency_hz, _ in upper[::-1]]

    frequencies_hz, velocities_m_per_s = _mode_0(pick_lasso(steep, upper + lower, 0))

    assert not ((frequencies_hz > 5.05) & (frequencies_hz < 5.95)).any()
    np.testing.assert_allclose(velocities_m_per_s, knee(frequencies_hz), rtol=0.01)


def _cut_lasso() -> list[tuple[float, float]]:
    """A lasso around the knee from 4.8 to 16 Hz, its upper edge 5 % under the ridge between 5
    and 6 Hz."""
    upper = [
        (
            float(frequency_hz),
            float(knee(frequency_hz)) * (0.95 if 5.0 <= frequency_hz <= 6.0 else 1.25),
        )
        for frequency_hz in KNEE_FREQUENCIES_HZ
        if 4.8 <= frequency_hz <= 16.0
    ]
    return upper + [
        (frequency_hz, 0.8 * float(knee(frequency_hz))) for frequency_hz, _ in upper[::-1]
    ]


def test_the_trackers_lasso_picks_as_the_lasso_picker_none_where_its_edge_cuts_the_ridge(
    steep: DispersionImage,
) -> None:
    # Given to the tracker (as a caller gives one), the lasso picks the curve the lasso picker
    # picks, so that the checks judge it and a replay makes it again; where its edge cuts the
    # ridge, the edge decided: no point there.
    lasso_vertices = _cut_lasso()

    picked = pick_modes(steep, Picking(lasso_vertices=tuple(lasso_vertices)))
    finer = pick_modes(
        steep, Picking(lasso_vertices=tuple(lasso_vertices), wavelength_step_fraction=0.05)
    )
    frequencies_hz, velocities_m_per_s = _mode_0(pick_lasso(steep, lasso_vertices, 0))

    assert picked is not None and finer is not None
    (curve,), (finer_curve,) = picked.curves, finer.curves
    np.testing.assert_array_equal(curve.frequencies_hz.astype(float), frequencies_hz)
    np.testing.assert_array_equal(curve.velocities_m_per_s.astype(float), velocities_m_per_s)
    assert not ((curve.frequencies_hz > 5.05) & (curve.frequencies_hz < 5.95)).any()
    # Resampled finer as the picking asks (G3's fix for too few points), on the same picks.
    assert finer_curve.frequencies_hz.size > 1.5 * curve.frequencies_hz.size
    np.testing.assert_allclose(
        np.interp(curve.frequencies_hz, finer_curve.frequencies_hz, finer_curve.velocities_m_per_s),
        curve.velocities_m_per_s,
        rtol=0.01,
    )


def _track(
    frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray, mode: int
) -> DispersionCurve:
    """A curve as a picker gives it, its points its picks."""
    return DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=mode,
        acquisition=None,
        position=None,
        picked_frequencies_hz=frequencies_hz,
        picked_velocities_m_per_s=velocities_m_per_s,
    )


# The knee's columns from 4.8 to 16 Hz, the lasso's band above.
KNEE_BAND_HZ = KNEE_FREQUENCIES_HZ[
    (KNEE_FREQUENCIES_HZ > 4.75) & (KNEE_FREQUENCIES_HZ < 16.05)
].astype(float)


def test_a_corridor_picks_the_image_s_peaks_along_a_curve_off_their_crest(
    steep: DispersionImage,
) -> None:
    # A track 8 % above the knee's crest, as a smoothed curve runs off it: within 20 % of the
    # track, each column's peak, the crest, as a lasso drawn along it picks; its mode the track's.
    track = _track(KNEE_BAND_HZ, 1.08 * knee(KNEE_BAND_HZ), mode=1)

    picked = pick_corridor(steep, track, 0.2)

    assert picked.mode == 1
    frequencies_hz, velocities_m_per_s = _mode_0(picked)
    assert frequencies_hz.min() < 5.0 and frequencies_hz.max() > 13.5
    np.testing.assert_allclose(velocities_m_per_s, knee(frequencies_hz), rtol=0.01)


def test_a_corridor_holds_the_peaks_within_its_half_width_alone(steep: DispersionImage) -> None:
    # The track 30 % above the crest: 20 % of it stays above the crest, where each column only
    # falls, and holds no peak; 35 % reaches it.
    track = _track(KNEE_BAND_HZ, 1.3 * knee(KNEE_BAND_HZ), mode=0)

    with pytest.raises(ValueError, match="peaks inside"):
        pick_corridor(steep, track, 0.2)
    _, velocities_m_per_s = _mode_0(pick_corridor(steep, track, 0.35))
    assert velocities_m_per_s.size > 0


def test_a_lasso_or_a_guide_not_both() -> None:
    with pytest.raises(ValueError, match="not both"):
        Picking(lasso_vertices=((5, 100), (10, 100), (10, 200)), guide_points=((5, 150), (10, 150)))
    with pytest.raises(ValueError, match="at least 3"):
        Picking(lasso_vertices=((5, 100), (10, 200)))


def test_a_box_whose_bound_cuts_the_ridge_picks_nothing_there(steep: DispersionImage) -> None:
    # Under 200 m/s: below 5 Hz the ridge lies above it, and the box holds only its flank.
    frequencies_hz, velocities_m_per_s = _mode_0(
        pick_box(
            steep,
            [Box(mode=0, min_frequency_hz=4.0, max_frequency_hz=16.0, max_velocity_m_per_s=200.0)],
        )
    )

    assert frequencies_hz.min() > 4.85
    np.testing.assert_allclose(velocities_m_per_s, knee(frequencies_hz), rtol=0.01)


def test_a_resampled_box_makes_nothing_up_across_a_gap(steep: DispersionImage) -> None:
    # From 6 to 7.5 Hz the columns only rise to the top of the image: no peak, no pick, and the
    # resampling over wavelength draws no chord across.
    gap = (KNEE_FREQUENCIES_HZ >= 6.0) & (KNEE_FREQUENCIES_HZ <= 7.5)
    fv_map = steep.energies.copy()
    fv_map[gap] = np.linspace(0.1, 0.9, KNEE_VELOCITIES_M_PER_S.size, dtype=np.float32)
    image = DispersionImage(
        energies=fv_map,
        frequencies_hz=steep.frequencies_hz,
        velocities_m_per_s=steep.velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=steep.acquisition,
        position=steep.position,
    )

    frequencies_hz, velocities_m_per_s = _mode_0(
        pick_box(
            image,
            [Box(mode=0, min_frequency_hz=4.0, max_frequency_hz=16.0)],
            resample_over_wavelength=True,
        )
    )

    assert not ((frequencies_hz > 6.05) & (frequencies_hz < 7.45)).any()
    assert frequencies_hz.min() < 6.0 and frequencies_hz.max() > 7.5
    np.testing.assert_allclose(velocities_m_per_s, knee(frequencies_hz), rtol=0.01)


def test_a_curve_whose_wavelength_turns_back_is_resampled_along_it() -> None:
    # Flat at 200 m/s to 15 Hz, then rising as f^1.5 to 20 Hz, its wavelength rising again from
    # 13.3 to 15.4 m, then flat: each wavelength met on its way, no point between two stretches.
    def course(frequencies_hz: np.ndarray) -> np.ndarray:
        return 200.0 * (np.clip(frequencies_hz, 15.0, 20.0) / 15.0) ** 1.5

    frequencies_hz = np.arange(10.0, 30.01, 0.25)
    curve = DispersionCurve(
        frequencies_hz=frequencies_hz.astype(np.float32),
        velocities_m_per_s=course(frequencies_hz).astype(np.float32),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=LinearAcquisition(
            source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
            receivers=tuple(Coordinate(x_m=float(k), y_m=0.0, z_m=0.0) for k in range(1, 25)),
        ),
        position=None,
    )

    resampled = resample_wavelength(curve, step_fraction=0.05)

    np.testing.assert_allclose(
        resampled.velocities_m_per_s, course(resampled.frequencies_hz.astype(float)), rtol=0.01
    )
    # 1.05^54 m (13.95 m) met on the flat stretch under 15 Hz, on the rise, and above 20 Hz.
    wavelengths_m = resampled.velocities_m_per_s / resampled.frequencies_hz
    assert np.count_nonzero(np.isclose(wavelengths_m, 1.05**54, atol=1e-3)) == 3


# Two wavelengths of the 10 % grid, the next a step longer.
GRID_12_M, GRID_13_M = 1.1**26, 1.1**27


@pytest.mark.parametrize(
    "turn_m_per_s",
    # 1.1^27 m at 3.3 Hz a hair long, at 3.7 Hz a hair short: as float32 keeps its velocities.
    [(3.3, float(np.float32(GRID_13_M * 3.3))), (3.7, float(np.float32(GRID_13_M * 3.7)))],
    ids=["a hair long", "a hair short"],
)
def test_a_curve_turning_back_on_a_wavelength_to_float_noise_meets_it_once(
    turn_m_per_s: tuple[float, float],
) -> None:
    # 1.1^26 m, 1.1^27 m to float noise, 1.1^26 m again: each wavelength met on its way, 1.1^27 m
    # once at the turn.
    turn_hz, turn_velocity_m_per_s = turn_m_per_s
    frequencies_hz = np.array([3.0, turn_hz, turn_hz + 0.3])
    curve = DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=np.array(
            [GRID_12_M * 3.0, turn_velocity_m_per_s, GRID_12_M * (turn_hz + 0.3)]
        ),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=LinearAcquisition(
            source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
            receivers=tuple(Coordinate(x_m=float(k), y_m=0.0, z_m=0.0) for k in range(1, 25)),
        ),
        position=None,
    )

    resampled = resample_wavelength(curve, step_fraction=0.1)

    np.testing.assert_allclose(
        resampled.wavelengths_m, [GRID_12_M, GRID_13_M, GRID_12_M], rtol=1e-6
    )


def test_a_wavelength_held_at_the_curve_s_end_is_met_once_with_its_uncertainty() -> None:
    # 1.1^14 m at 16 Hz and held to 32 Hz, the curve's shortest wavelength, on the 10 % grid
    # (frequencies by powers of 2: each point's wavelength exactly its grid's).
    frequencies_hz = np.array([4.0, 8.0, 16.0, 32.0])
    curve = DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=1.1 ** np.array([20.0, 16.0, 14.0, 14.0]) * frequencies_hz,
        velocity_stds_m_per_s=np.array([20.0, 12.0, 8.0, 6.0]),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=None,
        position=None,
    )

    resampled = resample_wavelength(curve, step_fraction=0.1)

    # Met once, where the curve reaches it (16 Hz), its velocity and uncertainty that point's;
    # between the points, linear in wavelength.
    grid_m = 1.1 ** np.arange(20.0, 13.0, -1.0)
    np.testing.assert_allclose(resampled.wavelengths_m, grid_m)
    assert resampled.velocity_stds_m_per_s is not None
    np.testing.assert_allclose(
        resampled.velocity_stds_m_per_s,
        np.interp(grid_m, [1.1**14, 1.1**16, 1.1**20], [8.0, 12.0, 20.0]),
    )
    assert resampled.frequencies_hz[-1] == pytest.approx(16.0)


def _flat(min_wavelength_m: float, max_wavelength_m: float) -> DispersionCurve:
    """A curve at 200 m/s from `min_wavelength_m` to `max_wavelength_m`, densely picked."""
    frequencies_hz = np.linspace(200.0 / max_wavelength_m, 200.0 / min_wavelength_m, 400)
    return DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=np.full(frequencies_hz.size, 200.0),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=None,
        position=None,
    )


def test_a_curve_is_resampled_at_a_fixed_ratio_of_wavelength() -> None:
    resampled = resample_wavelength(_flat(2.0, 34.0), step_fraction=0.1)

    # Each a whole power of 1.1 m, the next 1.1 times longer: every such power from 2 to 34 m.
    wavelengths_m = np.sort(resampled.wavelengths_m)
    np.testing.assert_allclose(wavelengths_m[1:] / wavelengths_m[:-1], 1.1, rtol=GRID_MARGIN)
    powers_m = [1.1**k for k in range(60) if 2.0 <= 1.1**k <= 34.0]
    np.testing.assert_allclose(wavelengths_m, powers_m, rtol=GRID_MARGIN)


def test_every_window_s_points_share_the_wavelength_grid() -> None:
    near, far = resample_wavelength(_flat(2.0, 34.0)), resample_wavelength(_flat(5.0, 50.0))

    shared_m = [one for one in near.wavelengths_m if 5.0 <= one <= 34.0]
    assert shared_m
    for wavelength_m in shared_m:
        assert np.min(np.abs(far.wavelengths_m - wavelength_m)) <= GRID_MARGIN * wavelength_m


def test_a_narrow_curve_s_finer_grid_holds_the_wavelength_grid_s_own() -> None:
    # 10 to 12.5 m holds two wavelengths of the 10 % grid, too few: resampled finer, its points
    # are those two and others between, never beside them.
    narrow = resample_wavelength(_flat(10.0, 12.5), min_point_count=5)
    grid_m = [one for one in 1.1 ** np.arange(20, 30) if 10.0 <= one <= 12.5]

    assert narrow.wavelengths_m.size >= 5 and len(grid_m) == 2
    for wavelength_m in grid_m:
        assert np.min(np.abs(narrow.wavelengths_m - wavelength_m)) <= GRID_MARGIN * wavelength_m


def test_a_box_keeping_fewer_than_the_fewest_points_is_refused() -> None:
    # A ridge at 200 m/s picked from 30 to 30.5 Hz: two columns, under 2 % of wavelength apart,
    # fewer points than a mode needs even at the finest step.
    frequencies_hz = np.arange(5.0, 50.5, 0.5)
    velocities_m_per_s = np.arange(50.0, 801.0, 1.0)
    image = DispersionImage(
        energies=np.exp(-(((velocities_m_per_s[None, :] - 200.0) / 15.0) ** 2)).repeat(
            frequencies_hz.size, axis=0
        ),
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=None,
        position=None,
    )
    box = Box(mode=0, min_frequency_hz=30.0, max_frequency_hz=30.5)

    with pytest.raises(ValueError, match="too few"):
        pick_box(image, [box], resample_over_wavelength=True)


def test_a_narrow_curve_keeps_the_picking_s_fewest_points() -> None:
    # 20 to 28 m holds 3 wavelengths 10 % apart: resampled finer, 5 points at least.
    assert resample_wavelength(_flat(20.0, 28.0), step_fraction=0.1).frequencies_hz.size == 3

    narrow = resample_wavelength(_flat(20.0, 28.0), step_fraction=0.1, min_point_count=5)

    wavelengths_m = np.sort(narrow.wavelengths_m)
    ratios = wavelengths_m[1:] / wavelengths_m[:-1]
    assert wavelengths_m.size >= 5
    np.testing.assert_allclose(ratios, ratios[0], rtol=GRID_MARGIN)
    assert ratios[0] - 1 >= FINEST_STEP_FRACTION - GRID_MARGIN


# How far a resampled velocity may rise, m/s, and still never rise: float noise.
VELOCITY_MARGIN_M_PER_S = 1e-9


def _picked(frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray) -> DispersionCurve:
    return DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=None,
        position=None,
    )


def test_a_steep_step_between_two_picks_is_resampled_one_way() -> None:
    # Picks on 1 Hz columns: 400 down to 390 m/s to 20 Hz, then 229 down to 210 m/s from 21 Hz,
    # one step down, the velocity never rising. Resampled along it, as a box's or a lasso's, its
    # velocity never rises either, and no slide is made up.
    frequencies_hz = np.arange(10.0, 40.5, 1.0)
    velocities_m_per_s = np.where(
        frequencies_hz <= 20.0,
        np.interp(frequencies_hz, [10.0, 20.0], [400.0, 390.0]),
        np.interp(frequencies_hz, [21.0, 40.0], [229.0, 210.0]),
    )
    curve = _picked(frequencies_hz, velocities_m_per_s)

    for resampled in (
        resample_wavelength(curve, min_point_count=5),
        resample_runs(curve, np.arange(frequencies_hz.size), min_point_count=5),
    ):
        by_frequency = np.argsort(resampled.frequencies_hz)
        velocities = resampled.velocities_m_per_s[by_frequency]
        assert np.all(np.diff(velocities) <= VELOCITY_MARGIN_M_PER_S)
        assert slide_of(resampled.frequencies_hz, resampled.velocities_m_per_s) is None


def test_a_pick_in_short_pieces_keeps_the_fewest_points_on_the_grid() -> None:
    # Two pieces of two picks, far apart (rows 10, 11 and 30, 31 of a 0.5 Hz image): wavelengths
    # 40.0, 36.18 m and 8.667, 8.355 m, which the 10 % grid meets once between them. Resampled
    # finer, 5 points at least, every one on a grid holding the 10 % grid's (its steps divided
    # evenly).
    curve = _picked(np.array([5.0, 5.5, 15.0, 15.5]), np.array([200.0, 199.0, 130.0, 129.5]))

    resampled = resample_runs(
        curve, np.array([10, 11, 30, 31]), step_fraction=0.1, min_point_count=5
    )

    assert resampled.frequencies_hz.size >= 5
    on_a_grid = [
        fraction
        for fraction in np.expm1(np.log1p(0.1) / np.arange(1, 10))
        if np.allclose(
            np.log(resampled.wavelengths_m) / np.log1p(fraction),
            np.round(np.log(resampled.wavelengths_m) / np.log1p(fraction)),
            atol=1e-6,
        )
    ]
    assert on_a_grid


def test_a_wavelength_held_a_hair_past_the_grids_is_met_once() -> None:
    # In frequency order, points at 25.5, 24.9991, 24.9982 and 24.5 steps of the 10 % grid: the
    # curve meets its wavelength of 25 steps at the second point, then holds a hair past it.
    wavelengths_m = np.exp(np.array([25.5, 24.9991, 24.9982, 24.5]) * np.log1p(0.1))
    curve = _picked(200.0 / wavelengths_m, np.full(4, 200.0))

    resampled = resample_wavelength(curve, step_fraction=0.1)

    np.testing.assert_allclose(resampled.wavelengths_m, [1.1**25])


def test_picks_standing_alone_are_resampled_into_no_point() -> None:
    # Picks every tenth column of a 0.5 Hz image (5 Hz apart): each a run of its own, dropped.
    # Nothing is made up between them, where resampling them as one curve would draw chords.
    frequencies_hz = np.arange(10.0, 56.0, 5.0)
    curve = _picked(frequencies_hz, 150.0 + 250.0 * np.exp(-frequencies_hz / 15.0))

    resampled = resample_runs(curve, np.arange(frequencies_hz.size) * 10, min_point_count=5)

    assert resampled.frequencies_hz.size == 0


def test_resolvable_wavelengths_follow_the_ground() -> None:
    # Receivers 2 m apart, then 1 m, the last one 1 m higher: lengths along the ground.
    receivers = (
        Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        Coordinate(x_m=2.0, y_m=0.0, z_m=0.0),
        Coordinate(x_m=3.0, y_m=0.0, z_m=0.0),
        Coordinate(x_m=4.0, y_m=0.0, z_m=1.0),
    )
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=-1.0, y_m=0.0, z_m=0.0), receivers=receivers[::-1]
    )
    assert min_resolvable_wavelength(acquisition) == pytest.approx(2.0)
    assert max_resolvable_wavelength(acquisition) == pytest.approx(3.0 + np.sqrt(2.0))
    # The picker's floor, one spacing; the window's reach, three window lengths.
    assert shortest_picked_wavelength(acquisition) == pytest.approx(1.0)
    assert longest_reached_wavelength(acquisition) == pytest.approx(3 * (3.0 + np.sqrt(2.0)))


# The reports of the curves a person picks on the steep image, as every saved curve was measured
# before the tracker's own picks went: on its image's rows within its band.
HAND_CURVE_REPORTS = DATA / "hand_curve_reports.json"
# A report measured again is the saved one up to its numbers' rounding: a relative margin far under
# any measure's precision.
REPORT_MARGIN_FRACTION = 1e-9


def _assert_same(found: object, saved: object, where: str) -> None:
    """`found` (a report read back as JSON) is `saved`, each number within REPORT_MARGIN_FRACTION
    of its own (a measure of none, NaN, as one)."""
    if isinstance(saved, dict):
        assert isinstance(found, dict) and found.keys() == saved.keys(), where
        for key, value in saved.items():
            _assert_same(found[key], value, f"{where}.{key}")
    elif isinstance(saved, list):
        assert isinstance(found, list) and len(found) == len(saved), where
        for index, (one, other) in enumerate(zip(found, saved, strict=True)):
            _assert_same(one, other, f"{where}[{index}]")
    elif isinstance(saved, float):
        assert found == pytest.approx(saved, rel=REPORT_MARGIN_FRACTION, nan_ok=True), where
    else:
        assert found == saved, where


def test_a_hand_curve_is_measured_on_its_image_as_before(steep: DispersionImage) -> None:
    (box,) = _curves(
        pick_box(
            steep,
            [Box(mode=0, min_frequency_hz=4.0, max_frequency_hz=16.0)],
            resample_over_wavelength=True,
        )
    )
    curves = {
        "box": box,
        "lasso": pick_lasso(steep, _band(0.8, 1.25, 4.8, 16.0), 0),
        "cut_lasso": pick_lasso(steep, _cut_lasso(), 0),
    }
    saved = json.loads(HAND_CURVE_REPORTS.read_text())

    for name, curve in curves.items():
        report = measure_curve(steep, curve, CurveLimits(), nearest_offset_m=5.0)
        _assert_same(json.loads(report.model_dump_json()), saved[name], name)


def _curves(picked: DispersionCurves | None) -> tuple[DispersionCurve, ...]:
    assert picked is not None
    return picked.curves


def test_a_pick_stands_where_its_image_does_under_its_receivers(image: DispersionImage) -> None:
    placed = image.replace(position=Coordinate(x_m=12.5, y_m=0.0, z_m=3.0))
    unplaced = image.replace(acquisition=None, position=None)

    for picked in (pick_box(placed, [Box(mode=0)]), pick_modes(placed, Picking())):
        assert picked is not None
        assert {(curve.position, curve.acquisition) for curve in picked.curves} == {
            (placed.position, placed.acquisition)
        }
    picked = pick_box(unplaced, [Box(mode=0)])
    assert picked is not None
    assert (picked.curves[0].position, picked.curves[0].acquisition) == (None, None)


def test_a_step_fraction_is_bounded_and_one_under_the_finest_kept() -> None:
    # A point at most twice the one before; a code user's grid finer than the finest is theirs,
    # never made coarser where it holds too few points.
    with pytest.raises(ValidationError, match="wavelength_step_fraction"):
        Picking(wavelength_step_fraction=5.0)
    curve = _picked(np.array([20.0, 20.4]), np.array([200.0, 210.0]))

    resampled = resample_wavelength(curve, step_fraction=0.005, min_point_count=10_000)

    steps = np.diff(np.log(np.sort(resampled.wavelengths_m)))
    assert steps == pytest.approx(np.log(1.005))


def test_a_flat_top_is_one_peak_at_its_middle_for_every_reader() -> None:
    # A column rising to three level cells and falling: one peak, the middle one (column_peaks),
    # for the tracker's peaks, the search for a slower ridge under a pick and a pick's crest
    # alike; a level column has none.
    from sigpipe.algorithms.dispersion.picking.peaks import column_peaks
    from sigpipe.algorithms.dispersion.picking.tracking import chains, modes
    from sigpipe.algorithms.measures import pick

    values = np.array([[0.0, 1.0, 3.0, 3.0, 3.0, 1.0], [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]])
    velocities_m_per_s = np.arange(100.0, 700.0, 100.0)
    assert np.flatnonzero(column_peaks(values)[0]).tolist() == [3]
    assert not column_peaks(values)[1].any()

    found = chains.peaks(
        values,
        velocities_m_per_s,
        np.array([10.0, 11.0]),
        np.zeros(2, int),
        np.full(2, 5),
        0.0,
        0.0,
    )
    on_crest = pick._on_ridge_fraction(  # pyright: ignore[reportPrivateUsage]
        values[:1], velocities_m_per_s, np.array([400.0]), np.zeros(1)
    )
    slower = modes._slower_below(  # pyright: ignore[reportPrivateUsage]
        values, velocities_m_per_s, np.array([5, 5]), 0.5
    )

    assert found.cells.tolist() == [3] and found.velocities_m_per_s.tolist() == [400.0]
    assert on_crest == 1.0
    assert slower.tolist() == [True, False]
