import numpy as np
import pytest

from sigpipe.algorithms.picking.dispersion.curve import (
    brightest_peaks,
    longest_reached_wavelength,
    max_resolvable_wavelength,
    min_resolvable_wavelength,
    pick_curves,
    resample_wavelength,
    shortest_picked_wavelength,
)
from sigpipe.algorithms.picking.dispersion.lasso import lasso_cells, pick_lasso
from sigpipe.algorithms.picking.dispersion.tracking import PickingParameters, pick_modes
from sigpipe.algorithms.picking.dispersion.tracking.modes import pick_tracking
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion import (
    DispersionCurve,
    DispersionCurves,
    DispersionImage,
    VelocityType,
)

FS = np.linspace(5.0, 50.0, 46, dtype=np.float32)
VS = np.linspace(50.0, 800.0, 751, dtype=np.float32)
TRUE_VS = 150.0 + 450.0 * np.exp(-(FS - 5.0) / 10.0)


@pytest.fixture
def image() -> DispersionImage:
    acquisition = LinearAcquisition(
        source=Coordinate(x=0.0, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=float(i), y=0.0, z=0.0) for i in range(1, 25)),
    )
    fv_map = np.exp(-(((VS[None, :] - TRUE_VS[:, None]) / 20.0) ** 2))
    return DispersionImage(
        energies=fv_map.astype(np.float32),
        frequencies=FS,
        velocities=VS,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=acquisition,
    )


def _around_the_ridge() -> list[tuple[float, float]]:
    """A lasso around the ridge from 10 to 40 Hz, 60 m/s on either side."""
    upper = [(float(f), float(v) + 60.0) for f, v in zip(FS[5:36], TRUE_VS[5:36], strict=True)]
    lower = [(float(f), float(v) - 60.0) for f, v in zip(FS[5:36], TRUE_VS[5:36], strict=True)]
    return [*lower, *reversed(upper)]


def test_the_pickers_give_the_curves_they_pick(image: DispersionImage) -> None:
    box = pick_curves(image, fmaxs=[30.0, None], modes=[0, 1])
    lasso = pick_lasso(image, _around_the_ridge(), 0)

    assert isinstance(box, DispersionCurves)
    assert [curve.mode for curve in box.curves] == [0, 1]
    assert float(box.curves[0].frequencies.max()) == 30.0
    assert isinstance(lasso, DispersionCurve) and lasso.mode == 0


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

    box = pick_curves(on, modes=[0])
    lasso = pick_lasso(on, _around_the_ridge(), 0)
    tracked = pick_tracking(on)

    assert box is not None and lasso is not None and tracked is not None
    for curve in (*box.curves, lasso, *tracked.curves):
        assert curve.velocity_type == velocity_type
        assert (curve.velocity_stds is not None) == (velocity_type == "phase")


@pytest.mark.parametrize("n_points", [2, 3, 4, 5])
def test_short_curves_are_picked(image: DispersionImage, n_points: int) -> None:
    picked = pick_curves(image, modes=[0], fmins=[5.0], fmaxs=[5.0 + n_points - 1])
    assert picked is not None
    (curve,) = picked.curves
    assert len(curve.frequencies) == n_points
    np.testing.assert_allclose(curve.velocities, TRUE_VS[:n_points], atol=20.0)


def test_the_curve_ends_are_not_flattened(image: DispersionImage) -> None:
    picked = pick_curves(image, modes=[0])
    assert picked is not None
    (curve,) = picked.curves
    # Zero-padded, the median filter would take the two lowest frequencies for outliers.
    assert abs(float(curve.velocities[0]) - TRUE_VS[0]) < 20.0


# A steep branch and its knee, as a soft layer over a stiff one gives: 225 m/s at 4.7 Hz, 105 at
# 6, flat at 82 above 9. Each column a broad ridge (a short spread's), peaking at the curve.
KNEE_FS = np.arange(3.0, 20.05, 0.1, dtype=np.float32)
KNEE_VS = np.arange(40.0, 400.0, 1.0, dtype=np.float32)


def knee(frequencies: np.ndarray | float | np.floating) -> np.ndarray:
    return 82.0 + 143.0 * np.exp(-(np.asarray(frequencies, dtype=float) - 4.7) / 0.85)


@pytest.fixture
def steep() -> DispersionImage:
    centre = knee(KNEE_FS)[:, None]
    fv_map = 0.05 + 0.9 * np.exp(-0.5 * ((KNEE_VS[None, :] - centre) / (0.15 * centre)) ** 2)
    acquisition = LinearAcquisition(
        source=Coordinate(x=0.0, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=5.0 + 5.0 * k, y=0.0, z=0.0) for k in range(6)),
    )
    return DispersionImage(
        energies=fv_map.astype(np.float32),
        frequencies=KNEE_FS,
        velocities=KNEE_VS,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=acquisition,
    )


def _band(lower: float, upper: float, f_lo: float, f_hi: float) -> list[tuple[float, float]]:
    """A lasso around the knee: from its low-frequency top along `upper` times the curve, back
    along `lower` times it."""
    fs = np.linspace(f_lo, f_hi, 60)
    top = [(float(f), float(upper * knee(f))) for f in fs]
    bottom = [(float(f), float(lower * knee(f))) for f in fs[::-1]]
    return top + bottom


def _mode_0(picked: DispersionCurve | DispersionCurves | None) -> tuple[np.ndarray, np.ndarray]:
    assert picked is not None
    (curve,) = picked.curves if isinstance(picked, DispersionCurves) else (picked,)
    return curve.frequencies.astype(float), curve.velocities.astype(float)


@pytest.mark.parametrize("start", [0, 25, 60, 100])
def test_a_lasso_follows_a_steep_branch_and_its_knee_wherever_it_starts(
    steep: DispersionImage, start: int
) -> None:
    # Drawn from any of its points: the lasso is closed as drawn, never moved.
    polygon = _band(0.8, 1.25, 4.8, 16.0)
    polygon = polygon[start:] + polygon[:start]

    fs, vs = _mode_0(pick_lasso(steep, polygon, 0))

    # From where the lasso holds the ridge's peak, along its steepest stretch and its knee, to
    # its last whole metre of wavelength (6 m, 13.7 Hz).
    assert fs.min() < 5.0 and fs.max() > 13.5
    np.testing.assert_allclose(vs, knee(fs), rtol=0.01)


def test_where_a_lasso_cuts_the_ridge_its_columns_give_no_pick(steep: DispersionImage) -> None:
    # Its upper edge 5 % under the ridge between 5 and 6 Hz: there the brightest cell inside is
    # the edge, on the ridge's flank, not a peak.
    upper = [
        (float(f), float(knee(f)) * (0.95 if 5.0 <= f <= 6.0 else 1.25))
        for f in KNEE_FS
        if 4.8 <= f <= 16.0
    ]
    lower = [(f, 0.8 * float(knee(f))) for f, _ in upper[::-1]]

    fs, vs = _mode_0(pick_lasso(steep, upper + lower, 0))

    assert not ((fs > 5.05) & (fs < 5.95)).any()
    np.testing.assert_allclose(vs, knee(fs), rtol=0.01)


def _cut_lasso() -> list[tuple[float, float]]:
    """A lasso around the knee from 4.8 to 16 Hz, its upper edge 5 % under the ridge between 5
    and 6 Hz."""
    upper = [
        (float(f), float(knee(f)) * (0.95 if 5.0 <= f <= 6.0 else 1.25))
        for f in KNEE_FS
        if 4.8 <= f <= 16.0
    ]
    return upper + [(f, 0.8 * float(knee(f))) for f, _ in upper[::-1]]


def test_the_pickers_lasso_is_pacs_and_pins_where_its_edge_cuts_the_ridge(
    steep: DispersionImage,
) -> None:
    # Given to the picker (as a caller gives one), the lasso picks the curve PAC's lasso
    # picks, so that the checks judge it and a replay makes it again; where its edge cuts the
    # ridge, the edge decided: pinned, not kept.
    polygon = _cut_lasso()

    (mode,) = pick_modes(steep, PickingParameters(lasso=tuple(polygon)))
    fs, vs = _mode_0(pick_lasso(steep, polygon, 0))

    assert mode.curve is not None
    np.testing.assert_array_equal(mode.curve.frequencies.astype(float), fs)
    np.testing.assert_array_equal(mode.curve.velocities.astype(float), vs)
    rows, _ = brightest_peaks(steep.energies, steep.velocities, lasso_cells(steep, polygon))
    np.testing.assert_array_equal(mode.kept, np.isin(mode.frequencies, steep.frequencies[rows]))
    np.testing.assert_array_equal(mode.pinned, ~mode.kept)
    assert mode.pinned[(mode.frequencies > 5.05) & (mode.frequencies < 5.95)].all()
    # Resampled finer as the picking asks (G3's fix for too few points), on the same picks.
    (finer,) = pick_modes(steep, PickingParameters(lasso=tuple(polygon), wavelength_step=0.5))
    assert finer.curve is not None
    assert finer.curve.frequencies.size > 1.5 * mode.curve.frequencies.size
    np.testing.assert_array_equal(finer.velocities, mode.velocities)


def test_a_lasso_or_a_guide_not_both() -> None:
    with pytest.raises(ValueError, match="not both"):
        PickingParameters(lasso=((5, 100), (10, 100), (10, 200)), guide=((5, 150), (10, 150)))
    with pytest.raises(ValueError, match="at least 3"):
        PickingParameters(lasso=((5, 100), (10, 200)))


def test_a_pick_gives_back_the_lasso_it_was_made_in(steep: DispersionImage) -> None:
    # The tracker's corridor over its kept points is its lasso: given back to the picker (a
    # caller editing it), it holds the same cells, and picks each kept point again.
    (auto,) = pick_modes(steep)
    assert auto.lasso is not None

    (again,) = pick_modes(steep, PickingParameters(lasso=auto.lasso))

    common = np.isin(again.frequencies, auto.frequencies[auto.kept]) & again.kept
    assert np.count_nonzero(common) == np.count_nonzero(auto.kept)
    np.testing.assert_allclose(again.velocities[common], auto.velocities[auto.kept], rtol=0.01)


def test_a_box_whose_bound_cuts_the_ridge_picks_nothing_there(steep: DispersionImage) -> None:
    # Under 200 m/s: below 5 Hz the ridge lies above it, and the box holds only its flank.
    fs, vs = _mode_0(pick_curves(steep, modes=[0], fmins=[4.0], fmaxs=[16.0], vmaxs=[200.0]))

    assert fs.min() > 4.85
    np.testing.assert_allclose(vs, knee(fs), rtol=0.01)


def test_a_resampled_box_makes_nothing_up_across_a_gap(steep: DispersionImage) -> None:
    # From 6 to 7.5 Hz the columns only rise to the top of the image: no peak, no pick, and the
    # resampling over wavelength draws no chord across.
    gap = (KNEE_FS >= 6.0) & (KNEE_FS <= 7.5)
    fv_map = steep.energies.copy()
    fv_map[gap] = np.linspace(0.1, 0.9, KNEE_VS.size, dtype=np.float32)
    image = DispersionImage(
        energies=fv_map,
        frequencies=steep.frequencies,
        velocities=steep.velocities,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=steep.acquisition,
    )

    fs, vs = _mode_0(
        pick_curves(image, modes=[0], fmins=[4.0], fmaxs=[16.0], resample_over_wavelength=True)
    )

    assert not ((fs > 6.05) & (fs < 7.45)).any()
    assert fs.min() < 6.0 and fs.max() > 7.5
    np.testing.assert_allclose(vs, knee(fs), rtol=0.01)


def test_a_curve_whose_wavelength_turns_back_is_resampled_along_it() -> None:
    # Flat at 200 m/s to 15 Hz, then rising as f^1.5 to 20 Hz, its wavelength rising again from
    # 13.3 to 15.4 m, then flat: each wavelength met on its way, no point between two stretches.
    def course(frequencies: np.ndarray) -> np.ndarray:
        return 200.0 * (np.clip(frequencies, 15.0, 20.0) / 15.0) ** 1.5

    fs = np.arange(10.0, 30.01, 0.25)
    curve = DispersionCurve(
        frequencies=fs.astype(np.float32),
        velocities=course(fs).astype(np.float32),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=LinearAcquisition(
            source=Coordinate(x=0.0, y=0.0, z=0.0),
            receivers=tuple(Coordinate(x=float(k), y=0.0, z=0.0) for k in range(1, 25)),
        ),
    )

    resampled = resample_wavelength(curve, step=0.5, along=True)

    np.testing.assert_allclose(
        resampled.velocities, course(resampled.frequencies.astype(float)), rtol=0.01
    )
    # 13.5 to 15 m met on the flat stretch under 15 Hz, on the rise, and above 20 Hz.
    wavelengths = resampled.velocities / resampled.frequencies
    assert np.count_nonzero(np.isclose(wavelengths, 14.0, atol=1e-3)) == 3
    # Not along it (the tracker's resampling): one point a
    # wavelength, as before.
    sorted_once = resample_wavelength(curve, step=0.5)
    assert (
        np.unique(np.round(sorted_once.velocities / sorted_once.frequencies, 6)).size
        == sorted_once.frequencies.size
    )


def test_resolvable_wavelengths_follow_the_ground() -> None:
    # Receivers 2 m apart, then 1 m, the last one 1 m higher: lengths along the ground.
    receivers = (
        Coordinate(x=0.0, y=0.0, z=0.0),
        Coordinate(x=2.0, y=0.0, z=0.0),
        Coordinate(x=3.0, y=0.0, z=0.0),
        Coordinate(x=4.0, y=0.0, z=1.0),
    )
    acquisition = LinearAcquisition(
        source=Coordinate(x=-1.0, y=0.0, z=0.0), receivers=receivers[::-1]
    )
    assert min_resolvable_wavelength(acquisition) == pytest.approx(2.0)
    assert max_resolvable_wavelength(acquisition) == pytest.approx(3.0 + np.sqrt(2.0))
    # The picker's floor, one spacing; the checks' reach, three window lengths.
    assert shortest_picked_wavelength(acquisition) == pytest.approx(1.0)
    assert longest_reached_wavelength(acquisition) == pytest.approx(3 * (3.0 + np.sqrt(2.0)))
