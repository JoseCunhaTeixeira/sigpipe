"""A shot's waves over the section (wavefields): a run's dumps read onto a regular grid (gridded:
linear between its points, exact at them, NaN above the surface and outside them) from its shot, a
folded run's side joined to its mirror as the source's waves mirror (run_wavefield), and a shot's
placed at its position and time (shot_waves)."""

import numpy as np
import pytest

from sigpipe.algorithms.forward.waveform.fullwave.wavefields import (
    gridded,
    run_wavefield,
    shot_waves,
)
from sigpipe.objects.forward.modeling import SourceType
from sigpipe.objects.forward.wavelet import Ricker

# A side's points, 1 m apart from r = 0 to 4 m and from z = 0 down to -3 m, under a flat surface.
POSITIONS_M = np.arange(5.0)
ELEVATIONS_M = -np.arange(4.0)
POINTS_M = np.array([[r_m, z_m] for z_m in ELEVATIONS_M for r_m in POSITIONS_M])
SURFACE_M = np.column_stack((POSITIONS_M, np.zeros(5)))
TIMES_S = np.array([0.1, 0.2])


def _frames(points_m: np.ndarray) -> np.ndarray:
    """Two frames of a motion linear in r and z, its second twice its first: along r 2r - 3z + 1,
    along z (up) r + z + 5."""
    r_m, z_m = points_m.T
    motion = np.column_stack((2 * r_m - 3 * z_m + 1, r_m + z_m + 5))
    return np.stack((motion, 2 * motion)).astype(np.float32)


def test_a_runs_dumps_are_gridded_linearly_between_its_points_and_exactly_at_them() -> None:
    # Jittered points, a value of their own at each: read at the points exactly, a motion linear
    # in r and z read as it is anywhere between them.
    generator = np.random.default_rng(3)
    points_m = POINTS_M + np.where(
        (POINTS_M[:, :1] % 4 == 0) | (POINTS_M[:, 1:] % 3 == 0),
        0.0,
        generator.uniform(-0.2, 0.2, (20, 2)),
    )
    values = generator.normal(size=(2, 20, 1)).astype(np.float32)

    at_points = gridded(points_m, values, points_m[3:4, 0], points_m[3:4, 1], SURFACE_M)
    between = gridded(
        points_m, _frames(points_m), np.linspace(0.0, 4.0, 9), np.linspace(0.0, -3.0, 7), SURFACE_M
    )

    np.testing.assert_allclose(at_points[:, 0, 0, 0], values[:, 3, 0], rtol=1e-6)
    columns_m, rows_m = np.meshgrid(np.linspace(0.0, 4.0, 9), np.linspace(0.0, -3.0, 7))
    expected = _frames(np.column_stack((columns_m.ravel(), rows_m.ravel()))).reshape(2, 7, 9, 2)
    np.testing.assert_allclose(between, expected, rtol=1e-5, atol=1e-5)


def test_a_grid_point_above_the_surface_or_outside_the_points_is_nan() -> None:
    # A surface falling from 0 at r = 0 to -1 m at 4 m, the points under it: the grid over the
    # points' box holds NaN above it, and past the points' last column.
    falling_m = np.column_stack((POSITIONS_M, -POSITIONS_M / 4))
    points_m = POINTS_M.copy()
    points_m[:5, 1] = falling_m[:, 1]
    values = gridded(
        points_m, _frames(points_m), np.array([1.0, 3.0, 5.0]), np.array([-0.5, -2.0]), falling_m
    )

    assert np.isnan(values[:, 0, 1:]).all()  # above the surface at 3 m, and past the points
    assert np.isnan(values[:, :, 2]).all()
    assert np.isfinite(values[:, 0, 0]).all() and np.isfinite(values[:, 1, :2]).all()


def _evenly_spaced(values: np.ndarray, first: float, last: float) -> None:
    """`values` from `first` to `last`, evenly spaced."""
    assert (values[0], values[-1]) == pytest.approx((first, last))
    np.testing.assert_allclose(np.diff(values), np.diff(values).mean())


@pytest.mark.parametrize(
    ("source_type", "turned"), [("vertical", "horizontal"), ("horizontal", "vertical")]
)
def test_a_folded_runs_side_is_joined_to_its_mirror(source_type: SourceType, turned: str) -> None:
    # A vertical force's (or an explosion's) waves mirror with their horizontal motion turned, a
    # horizontal force's with their vertical one; the mirror on the left of the shot, from which
    # the grid's positions are. The grid as many points as the dumps over the box they span, as
    # far apart along as down.
    wavefield = run_wavefield(
        POINTS_M, _frames(POINTS_M), SURFACE_M, TIMES_S, folded=True, source_type=source_type,
        quantity="velocity",
    )  # fmt: skip

    assert wavefield.quantity == "velocity"

    positions_m, elevations_m = wavefield.positions_m, wavefield.elevations_m
    _evenly_spaced(positions_m, -4.0, 4.0)
    _evenly_spaced(elevations_m, 0.0, -3.0)  # from the top down
    assert 0.0 in positions_m and np.allclose(positions_m, -positions_m[::-1])
    spacing_m = np.sqrt(4.0 * 3.0 / len(POINTS_M))
    assert np.diff(positions_m)[0] == pytest.approx(-np.diff(elevations_m)[0], rel=0.1)
    assert np.diff(positions_m)[0] == pytest.approx(spacing_m, rel=0.1)
    np.testing.assert_array_equal(wavefield.times_s, TIMES_S)
    r_m = np.abs(positions_m)[None, None, :]
    z_m = elevations_m[None, :, None]
    sides = np.where(positions_m < 0.0, -1.0, 1.0)
    twice = np.array([1.0, 2.0])[:, None, None]
    vertical = -(r_m + z_m + 5) * twice  # downward positive, as the records
    horizontal = (2 * r_m - 3 * z_m + 1) * twice
    if turned == "horizontal":
        horizontal = horizontal * sides
    else:
        vertical = vertical * sides
    np.testing.assert_allclose(wavefield.vertical_amplitudes, vertical, rtol=1e-5)
    np.testing.assert_allclose(wavefield.horizontal_amplitudes, horizontal, rtol=1e-5)


def test_a_sections_run_is_gridded_as_it_lies_from_its_shot() -> None:
    # A section around the shot, from 2 m before it to 2 m after it: not mirrored.
    points_m = POINTS_M - [2.0, 0.0]

    wavefield = run_wavefield(
        points_m, _frames(points_m), SURFACE_M - [2.0, 0.0], TIMES_S, folded=False,
        source_type="vertical", quantity="displacement",
    )  # fmt: skip

    _evenly_spaced(wavefield.positions_m, -2.0, 2.0)
    columns_m, rows_m = np.meshgrid(wavefield.positions_m, wavefield.elevations_m)
    expected = _frames(np.column_stack((columns_m.ravel(), rows_m.ravel()))).reshape(
        2, *columns_m.shape, 2
    )
    np.testing.assert_allclose(wavefield.vertical_amplitudes, -expected[..., 1], rtol=1e-5)
    np.testing.assert_allclose(wavefield.horizontal_amplitudes, expected[..., 0], rtol=1e-5)


def test_a_shots_waves_are_its_runs_at_its_position_and_time_in_its_record() -> None:
    # The shot at 10 m, 50 ms into its record: its run's waves from it, at their times from the
    # run's start (the wavelet's onset, its lead before its time zero), moved along the profile and
    # in time; their motion its run's.
    run_waves = run_wavefield(
        POINTS_M, _frames(POINTS_M), SURFACE_M, TIMES_S, folded=True, source_type="vertical",
        quantity="velocity",
    )  # fmt: skip
    wavelet = Ricker(peak_frequency_hz=20.0)

    waves = shot_waves(run_waves, 10.0, 0.05, wavelet)

    np.testing.assert_allclose(waves.positions_m, run_waves.positions_m + 10.0)
    np.testing.assert_allclose(waves.times_s, TIMES_S + 0.05 - wavelet.lead_time_s)
    np.testing.assert_array_equal(waves.elevations_m, run_waves.elevations_m)
    assert waves.vertical_amplitudes is run_waves.vertical_amplitudes
    assert waves.horizontal_amplitudes is run_waves.horizontal_amplitudes
    assert waves.quantity == "velocity"
