"""The shear velocity section on a grid, as PAC shows it: each window's column from its own ground
down, smoothed along the line over a share of a window's length or not."""

import numpy as np
from layered_grounds import SOFT_ON_GRID, STIFF_ON_GRID, layers_of

from sigpipe.algorithms.grounds.sections.velocity import (
    ground_grid,
    informed_elevations,
    interface_share_grid,
    shear_velocity_uncertainty_grid,
    velocity_grid,
)
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.ground import LateralChange, LineGround
from sigpipe.objects.grounds.velocity_model import VelocityModel, VelocitySection
from sigpipe.objects.inversion.inversion import ShearVelocitySpread

WINDOW_POSITIONS = np.arange(6) * 1.5  # the windows' middles


def _ground_elevation(position: float) -> float:
    """The ground steps down 4 m from the third window on."""
    return 10.0 if position < 3.0 else 6.0


def _model(
    position: float,
    shear_velocity: float | None = None,
    ground_elevation: float | None = None,
) -> VelocityModel:
    """Two layers, 5 m then 15 m thick, under the ground at `position`."""
    top = 200.0 + 10.0 * position if shear_velocity is None else shear_velocity
    elevation = _ground_elevation(position) if ground_elevation is None else ground_elevation
    return VelocityModel(
        thicknesses=np.array([5.0, 15.0]),
        shear_velocities=np.array([top, 2 * top]),
        compressional_velocities=np.array([1.8 * top, 3.6 * top]),
        densities=np.array([1_800.0, 1_900.0]),
        shear_velocity_stds=np.array([10.0, 20.0]),
        position=Coordinate(x=float(position), y=0.0, z=elevation),
    )


def test_each_column_runs_from_its_ground_to_its_models_depth_smoothed_or_not() -> None:
    section = VelocitySection(models=tuple(_model(x) for x in WINDOW_POSITIONS))
    ground_elevations = [_ground_elevation(float(x)) for x in WINDOW_POSITIONS]
    # The models built to 12 to 22 m: each column ends there, the half-space carried no deeper
    # (smoothed, where the depths smoothed as the shear velocities put it).
    max_depths = [12.0, 22.0, 15.0, 20.0, 12.0, 18.0]
    for smoothing in (False, True):
        grid = velocity_grid(section, smoothing, window_length=3.0, max_depths=max_depths)
        assert grid.shear_velocity_stds is not None
        for position, shear_velocities, stds, floor_elevation in zip(
            grid.positions,
            grid.shear_velocities,
            grid.shear_velocity_stds,
            grid.floor_elevations,
            strict=True,
        ):
            # Smoothed, the ground runs straight from a window's middle to the next.
            ground_elevation = float(np.interp(position, WINDOW_POSITIONS, ground_elevations))
            above = grid.elevations > ground_elevation + 0.2
            under = grid.elevations < floor_elevation - 0.2
            inside = (grid.elevations < ground_elevation - 0.2) & (
                grid.elevations > floor_elevation + 0.2
            )
            assert np.isnan(shear_velocities[above | under]).all()
            assert np.isnan(stds[above | under]).all()
            assert not np.isnan(shear_velocities[inside]).any(), (smoothing, position)
        plain_floor_elevations = [
            _ground_elevation(float(x)) - depth
            for x, depth in zip(WINDOW_POSITIONS, max_depths, strict=True)
        ]
        if not smoothing:
            np.testing.assert_allclose(grid.floor_elevations, plain_floor_elevations)
        else:  # within the windows' own floors
            assert grid.floor_elevations.min() >= min(plain_floor_elevations) - 0.01
            assert grid.floor_elevations.max() <= max(plain_floor_elevations) + 0.01
        # Down to the depths with data alone: its last row holds some (smoothed, shallower).
        assert not np.isnan(grid.shear_velocities[:, -1]).all(), smoothing


def _line(top_shear_velocities: np.ndarray) -> VelocitySection:
    """Windows 1.5 m apart on flat ground, their top layer's shear velocities
    `top_shear_velocities`."""
    positions = np.arange(top_shear_velocities.size) * 1.5
    return VelocitySection(
        models=tuple(
            _model(position, shear_velocity, 0.0)
            for position, shear_velocity in zip(positions, top_shear_velocities, strict=True)
        )
    )


def test_an_alternation_from_window_to_window_evens_out() -> None:
    # Alternately 200 and 400 m/s from a window to the next.
    section = _line(np.where(np.arange(40) % 2, 400.0, 200.0))

    plain = velocity_grid(section)
    grid = velocity_grid(section, lateral_smoothing=True, window_length=12.0)

    assert np.ptp(plain.shear_velocities[:, 0]) == 200.0
    # Smoothed over a third of 12 m windows: their mean (away from the line's ends).
    inner = (grid.positions > 9.0) & (grid.positions < 49.5)
    np.testing.assert_allclose(grid.shear_velocities[inner, 0], 300.0, atol=10.0)


def test_one_odd_model_does_not_spread() -> None:
    section = _line(np.where(np.arange(40) == 20, 2_000.0, 300.0))

    grid = velocity_grid(section, lateral_smoothing=True, window_length=12.0)

    np.testing.assert_allclose(grid.shear_velocities[:, 0], 300.0)


def test_the_depth_informed_is_smoothed_as_the_section() -> None:
    section = VelocitySection(models=tuple(_model(x) for x in WINDOW_POSITIONS))
    # Informed 5 m deep, but 12 m at the third window; the fifth's depth not known.
    informed_depths = (5.0, 5.0, 12.0, 5.0, None, 5.0)
    windows = [
        (float(x), _ground_elevation(x), depth)
        for x, depth in zip(WINDOW_POSITIONS, informed_depths, strict=True)
    ]

    plain = informed_elevations(velocity_grid(section), windows)
    grid = velocity_grid(section, lateral_smoothing=True, window_length=3.0)
    smoothed = informed_elevations(grid, windows, lateral_smoothing=True, window_length=3.0)

    np.testing.assert_allclose(plain, [5.0, 5.0, -6.0, 1.0, np.nan, 1.0])
    nearest = np.abs(grid.positions[:, None] - WINDOW_POSITIONS[None, :]).argmin(axis=1)
    unknown = nearest == 4
    assert np.isnan(smoothed[unknown]).all() and not np.isnan(smoothed[~unknown]).any()
    ground_elevations = np.interp(
        grid.positions, WINDOW_POSITIONS, [_ground_elevation(float(x)) for x in WINDOW_POSITIONS]
    )
    informed = (ground_elevations - smoothed)[~unknown]
    # The deep window softened along the line, as the section's shear velocities; never above
    # the ground.
    assert informed.min() >= 5.0 and 5.5 < informed.max() < 12.0


def test_the_interfaces_are_drawn_from_each_ground() -> None:
    section = VelocitySection(models=tuple(_model(x) for x in WINDOW_POSITIONS))
    # Every model an interface 2 to 2.5 m deep; the fifth window's shares not known.
    shares = tuple(1.0 if i == 4 else 0.0 for i in range(40))
    windows = [
        (float(x), _ground_elevation(x), () if i == 4 else shares)
        for i, x in enumerate(WINDOW_POSITIONS)
    ]

    plain_grid = velocity_grid(section)
    plain = interface_share_grid(plain_grid, windows)
    grid = velocity_grid(section, lateral_smoothing=True, window_length=3.0)
    smoothed = interface_share_grid(grid, windows, lateral_smoothing=True, window_length=3.0)

    for column, x in zip(plain, WINDOW_POSITIONS, strict=True):
        depth = _ground_elevation(float(x)) - plain_grid.elevations
        if x == WINDOW_POSITIONS[4]:
            assert np.isnan(column).all()
            continue
        assert (column[(depth >= 2.0) & (depth < 2.5)] == 1.0).all()
        # Down to the shares' reach (40 of 0.5 m); nothing above the ground, nor below.
        reached = (depth >= 0.0) & (depth < 20.0)
        assert (column[reached & ((depth < 2.0) | (depth >= 2.5))] == 0.0).all()
        assert np.isnan(column[(depth < 0.0) | (depth >= 20.0)]).all()
    nearest = np.abs(grid.positions[:, None] - WINDOW_POSITIONS[None, :]).argmin(axis=1)
    assert np.isnan(smoothed[nearest == 4]).all()
    ground_elevations = np.interp(
        grid.positions, WINDOW_POSITIONS, [_ground_elevation(float(x)) for x in WINDOW_POSITIONS]
    )
    above = grid.elevations[None, :] > ground_elevations[:, None] + 1e-3
    assert np.isnan(smoothed[above]).all() and np.nanmax(smoothed) <= 1.0


def _spread(narrow_to: float, bottom: float = 20.0) -> ShearVelocitySpread:
    """An uncertainty U of 10 % down to `narrow_to` m, 75 % below it."""
    depths = (np.arange(int(bottom / 0.05)) + 0.5) * 0.05
    median = np.full(depths.size, 300.0)
    half = np.where(depths < narrow_to, 30.0, 225.0)
    return ShearVelocitySpread(
        depths=depths,
        low_shear_velocities=median - half,
        median_shear_velocities=median,
        high_shear_velocities=median + half,
    )


def test_the_uncertainty_is_drawn_from_each_ground_and_smoothed_as_the_shear_velocities() -> None:
    section = VelocitySection(models=tuple(_model(x) for x in WINDOW_POSITIONS))
    ground_elevations = [_ground_elevation(float(x)) for x in WINDOW_POSITIONS]
    spreads = [_spread(4.0 + i) for i in range(len(WINDOW_POSITIONS))]
    windows: list[tuple[float, float, ShearVelocitySpread | None]] = [
        (float(x), elevation, spread)
        for x, elevation, spread in zip(WINDOW_POSITIONS, ground_elevations, spreads, strict=True)
    ]
    # The fourth window's spread not known: its column left without.
    windows[3] = (windows[3][0], windows[3][1], None)

    max_depths = [20.0] * len(WINDOW_POSITIONS)
    grid = velocity_grid(section, max_depths=max_depths)
    plain = shear_velocity_uncertainty_grid(grid, windows)
    for i, ground_elevation in enumerate(ground_elevations):
        column = plain[i]
        depth = ground_elevation - grid.elevations
        if i == 3:
            assert np.isnan(column).all()
            continue
        inside = ~np.isnan(column)
        # U of 10 % above the window's depth informed, 75 % below, from its ground.
        np.testing.assert_allclose(column[inside & (depth < 3.9 + i)], 0.1)
        np.testing.assert_allclose(column[inside & (depth > 4.1 + i)], 0.75)
        assert np.isnan(column[depth < 0]).all()

    smooth_grid = velocity_grid(section, True, window_length=3.0, max_depths=max_depths)
    smooth = shear_velocity_uncertainty_grid(smooth_grid, windows, True, window_length=3.0)
    assert np.isnan(smooth[smooth_grid.outside()]).all()
    held = smooth[~smooth_grid.outside()]
    assert np.nanmin(held) >= 0.1 - 1e-6 and np.nanmax(held) <= 0.75 + 1e-6


# A fault at 7 m: the soft ground on its left, the stiff one on its right.
FAULT = LineGround(
    change=LateralChange.FAULT,
    left=SOFT_ON_GRID,
    right=STIFF_ON_GRID,
    change_start=7.0,
    change_end=7.0,
)


def test_a_ground_on_a_grid_samples_its_columns() -> None:
    fault = FAULT
    positions = np.array([0.0, 5.0, 10.0, 15.0])

    grid = ground_grid(fault, positions, depth_step=0.5, max_depth=12.0)

    np.testing.assert_array_equal(grid.positions, positions)
    np.testing.assert_array_equal(grid.elevations, -0.5 * np.arange(24))
    assert grid.compressional_velocities is not None and grid.densities is not None
    for i, position in enumerate(positions.tolist()):
        expected = fault.column(position)
        np.testing.assert_array_equal(
            grid.shear_velocities[i], expected.sample_shear_velocities(grid.elevations)
        )
        np.testing.assert_array_equal(
            grid.compressional_velocities[i],
            expected.sample_compressional_velocities(grid.elevations),
        )
        np.testing.assert_array_equal(grid.densities[i], expected.sample_densities(grid.elevations))
    np.testing.assert_array_equal(grid.ground_elevations, 0.0)
    np.testing.assert_array_equal(grid.floor_elevations, grid.elevations[-1])
    assert not grid.outside().any()


def test_a_grid_gives_back_the_columns_whose_interfaces_lie_on_its_cells() -> None:
    grid = ground_grid(SOFT_ON_GRID, np.array([0.0, 1.0]), depth_step=0.5, max_depth=10.0)

    assert layers_of(grid.column(0.3)) == layers_of(SOFT_ON_GRID)


def test_a_ground_without_densities_is_gridded_without_them() -> None:
    grid = ground_grid(
        SOFT_ON_GRID.replace(densities=None), np.array([0.0, 1.0]), depth_step=0.5, max_depth=10.0
    )

    assert grid.densities is None


def test_a_ground_on_a_grid_keeps_its_surfaces_elevations() -> None:
    fault = FAULT
    sloping = ground_grid(fault, np.array([0.0, 10.0]), depth_step=0.5, max_depth=12.0)
    shear_velocities = np.where(
        sloping.elevations[None, :] > np.array([[-1.0], [-2.0]]), np.nan, sloping.shear_velocities
    )
    ground = sloping.replace(
        shear_velocities=shear_velocities, ground_elevations=np.array([-1.0, -2.0])
    )

    grid = ground_grid(ground, np.array([0.0, 5.0, 10.0]), depth_step=0.5, max_depth=12.0)

    np.testing.assert_allclose(grid.ground_elevations, [-1.0, -1.5, -2.0])
    for i, position in enumerate(grid.positions.tolist()):
        np.testing.assert_array_equal(
            grid.shear_velocities[i],
            ground.column(position).sample_shear_velocities(grid.elevations),
        )
    assert (
        np.isnan(grid.shear_velocities[1, :3]).all()
        and not np.isnan(grid.shear_velocities[1, 3:]).any()
    )
