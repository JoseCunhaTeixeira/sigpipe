"""The shear velocity section on a grid, as PAC shows it: each window's column from its own ground
down, smoothed along the profile over a fraction of a window's length or not."""

import numpy as np
import pytest
from layered_grounds import SOFT_ON_GRID, STIFF_ON_GRID, layers_of

from sigpipe.algorithms.grounds.sections.velocity import (
    ground_corners,
    ground_grid,
    informed_elevations,
    interface_fraction_grid,
    shear_velocity_uncertainty_grid,
    uniform_density,
    velocity_grid,
)
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.ground import LateralChange, ProfileGround
from sigpipe.objects.grounds.velocity_model import (
    BOUNDARY_TOLERANCE_M,
    VelocityModel,
    VelocitySection,
)
from sigpipe.objects.inversion.inversion import ShearVelocitySpread

WINDOW_POSITIONS_M = np.arange(6) * 1.5  # the windows' middles


def _ground_elevation(position_m: float) -> float:
    """The ground steps down 4 m from the third window on."""
    return 10.0 if position_m < 3.0 else 6.0


def _model(
    position_m: float,
    shear_velocity_m_per_s: float | None = None,
    ground_elevation_m: float | None = None,
) -> VelocityModel:
    """Two layers, 5 m then 15 m thick, under the ground at `position_m`."""
    top = 200.0 + 10.0 * position_m if shear_velocity_m_per_s is None else shear_velocity_m_per_s
    elevation_m = (
        _ground_elevation(position_m) if ground_elevation_m is None else ground_elevation_m
    )
    return VelocityModel(
        thicknesses_m=np.array([5.0, 15.0]),
        shear_velocities_m_per_s=np.array([top, 2 * top]),
        compressional_velocities_m_per_s=np.array([1.8 * top, 3.6 * top]),
        densities_kg_per_m3=np.array([1_800.0, 1_900.0]),
        shear_velocity_stds_m_per_s=np.array([10.0, 20.0]),
        position=Coordinate(x_m=float(position_m), y_m=0.0, z_m=elevation_m),
    )


def test_each_column_runs_from_its_ground_to_its_models_depth_smoothed_or_not() -> None:
    section = VelocitySection(models=tuple(_model(x) for x in WINDOW_POSITIONS_M))
    ground_elevations_m = [_ground_elevation(float(x)) for x in WINDOW_POSITIONS_M]
    # The models built to 12 to 22 m: each column ends there, the half-space carried no deeper
    # (smoothed, where the depths smoothed as the shear velocities put it).
    max_depths_m = [12.0, 22.0, 15.0, 20.0, 12.0, 18.0]
    for smoothing in (False, True):
        grid = velocity_grid(section, smoothing, window_length_m=3.0, max_depths_m=max_depths_m)
        assert grid.shear_velocity_stds_m_per_s is not None
        for position_m, shear_velocities_m_per_s, stds_m_per_s, floor_elevation_m in zip(
            grid.positions_m,
            grid.shear_velocities_m_per_s,
            grid.shear_velocity_stds_m_per_s,
            grid.floor_elevations_m,
            strict=True,
        ):
            # Smoothed, the ground runs straight from a window's middle to the next.
            ground_elevation_m = float(
                np.interp(position_m, WINDOW_POSITIONS_M, ground_elevations_m)
            )
            above = grid.elevations_m > ground_elevation_m + 0.2
            under = grid.elevations_m < floor_elevation_m - 0.2
            inside = (grid.elevations_m < ground_elevation_m - 0.2) & (
                grid.elevations_m > floor_elevation_m + 0.2
            )
            assert np.isnan(shear_velocities_m_per_s[above | under]).all()
            assert np.isnan(stds_m_per_s[above | under]).all()
            assert not np.isnan(shear_velocities_m_per_s[inside]).any(), (smoothing, position_m)
        plain_floor_elevations_m = [
            _ground_elevation(float(x)) - depth_m
            for x, depth_m in zip(WINDOW_POSITIONS_M, max_depths_m, strict=True)
        ]
        if not smoothing:
            np.testing.assert_allclose(grid.floor_elevations_m, plain_floor_elevations_m)
        else:  # within the windows' own floors
            assert grid.floor_elevations_m.min() >= min(plain_floor_elevations_m) - 0.01
            assert grid.floor_elevations_m.max() <= max(plain_floor_elevations_m) + 0.01
        # Down to the depths with data alone: its last row holds some (smoothed, shallower).
        assert not np.isnan(grid.shear_velocities_m_per_s[:, -1]).all(), smoothing


def _profile(top_shear_velocities_m_per_s: np.ndarray) -> VelocitySection:
    """Windows 1.5 m apart on flat ground, their top layer's shear velocities
    `top_shear_velocities_m_per_s`."""
    positions_m = np.arange(top_shear_velocities_m_per_s.size) * 1.5
    return VelocitySection(
        models=tuple(
            _model(position, shear_velocity_m_per_s, 0.0)
            for position, shear_velocity_m_per_s in zip(
                positions_m, top_shear_velocities_m_per_s, strict=True
            )
        )
    )


def test_an_alternation_from_window_to_window_evens_out() -> None:
    # Alternately 200 and 400 m/s from a window to the next.
    section = _profile(np.where(np.arange(40) % 2, 400.0, 200.0))

    plain = velocity_grid(section)
    grid = velocity_grid(section, lateral_smoothing=True, window_length_m=12.0)

    assert np.ptp(plain.shear_velocities_m_per_s[:, 0]) == 200.0
    # Smoothed over a third of 12 m windows: their mean (away from the profile's ends).
    inner = (grid.positions_m > 9.0) & (grid.positions_m < 49.5)
    np.testing.assert_allclose(grid.shear_velocities_m_per_s[inner, 0], 300.0, atol=10.0)


def test_one_odd_model_does_not_spread() -> None:
    section = _profile(np.where(np.arange(40) == 20, 2_000.0, 300.0))

    grid = velocity_grid(section, lateral_smoothing=True, window_length_m=12.0)

    np.testing.assert_allclose(grid.shear_velocities_m_per_s[:, 0], 300.0)


def test_the_depth_informed_is_smoothed_as_the_section() -> None:
    section = VelocitySection(models=tuple(_model(x) for x in WINDOW_POSITIONS_M))
    # Informed 5 m deep, but 12 m at the third window; the fifth's depth not known.
    informed_depths_m = (5.0, 5.0, 12.0, 5.0, None, 5.0)
    windows = [
        (float(x), _ground_elevation(x), depth_m)
        for x, depth_m in zip(WINDOW_POSITIONS_M, informed_depths_m, strict=True)
    ]

    plain = informed_elevations(velocity_grid(section), windows)
    grid = velocity_grid(section, lateral_smoothing=True, window_length_m=3.0)
    smoothed = informed_elevations(grid, windows, lateral_smoothing=True, window_length_m=3.0)

    np.testing.assert_allclose(plain, [5.0, 5.0, -6.0, 1.0, np.nan, 1.0])
    nearest = np.abs(grid.positions_m[:, None] - WINDOW_POSITIONS_M[None, :]).argmin(axis=1)
    unknown = nearest == 4
    assert np.isnan(smoothed[unknown]).all() and not np.isnan(smoothed[~unknown]).any()
    ground_elevations_m = np.interp(
        grid.positions_m,
        WINDOW_POSITIONS_M,
        [_ground_elevation(float(x)) for x in WINDOW_POSITIONS_M],
    )
    informed = (ground_elevations_m - smoothed)[~unknown]
    # The deep window softened along the profile, as the section's shear velocities; never above
    # the ground.
    assert informed.min() >= 5.0 and 5.5 < informed.max() < 12.0


def test_the_interfaces_are_drawn_from_each_ground() -> None:
    section = VelocitySection(models=tuple(_model(x) for x in WINDOW_POSITIONS_M))
    # Every model an interface 2 to 2.5 m deep; the fifth window's fractions not known (None).
    fractions = tuple(1.0 if i == 4 else 0.0 for i in range(40))
    windows = [
        (float(x), _ground_elevation(x), None if i == 4 else fractions)
        for i, x in enumerate(WINDOW_POSITIONS_M)
    ]

    plain_grid = velocity_grid(section)
    plain = interface_fraction_grid(plain_grid, windows)
    grid = velocity_grid(section, lateral_smoothing=True, window_length_m=3.0)
    smoothed = interface_fraction_grid(grid, windows, lateral_smoothing=True, window_length_m=3.0)

    for column, x in zip(plain, WINDOW_POSITIONS_M, strict=True):
        depth_m = _ground_elevation(float(x)) - plain_grid.elevations_m
        if x == WINDOW_POSITIONS_M[4]:
            assert np.isnan(column).all()
            continue
        assert (column[(depth_m >= 2.0) & (depth_m < 2.5)] == 1.0).all()
        # Down to the fractions' reach (40 of 0.5 m); nothing above the ground, nor below.
        reached = (depth_m >= 0.0) & (depth_m < 20.0)
        assert (column[reached & ((depth_m < 2.0) | (depth_m >= 2.5))] == 0.0).all()
        assert np.isnan(column[(depth_m < 0.0) | (depth_m >= 20.0)]).all()
    nearest = np.abs(grid.positions_m[:, None] - WINDOW_POSITIONS_M[None, :]).argmin(axis=1)
    assert np.isnan(smoothed[nearest == 4]).all()
    ground_elevations_m = np.interp(
        grid.positions_m,
        WINDOW_POSITIONS_M,
        [_ground_elevation(float(x)) for x in WINDOW_POSITIONS_M],
    )
    above = grid.elevations_m[None, :] > ground_elevations_m[:, None] + 1e-3
    assert np.isnan(smoothed[above]).all() and np.nanmax(smoothed) <= 1.0


def _spread(narrow_to: float, bottom_depth_m: float = 20.0) -> ShearVelocitySpread:
    """An uncertainty U of 10 % down to `narrow_to` m, 75 % below it."""
    depths_m = (np.arange(int(bottom_depth_m / 0.05)) + 0.5) * 0.05
    median = np.full(depths_m.size, 300.0)
    half = np.where(depths_m < narrow_to, 30.0, 225.0)
    return ShearVelocitySpread(
        depths_m=depths_m,
        low_shear_velocities_m_per_s=median - half,
        median_shear_velocities_m_per_s=median,
        high_shear_velocities_m_per_s=median + half,
    )


def test_the_uncertainty_is_drawn_from_each_ground_and_smoothed_as_the_shear_velocities() -> None:
    section = VelocitySection(models=tuple(_model(x) for x in WINDOW_POSITIONS_M))
    ground_elevations_m = [_ground_elevation(float(x)) for x in WINDOW_POSITIONS_M]
    spreads = [_spread(4.0 + i) for i in range(len(WINDOW_POSITIONS_M))]
    windows: list[tuple[float, float, ShearVelocitySpread | None]] = [
        (float(x), elevation_m, spread)
        for x, elevation_m, spread in zip(
            WINDOW_POSITIONS_M, ground_elevations_m, spreads, strict=True
        )
    ]
    # The fourth window's spread not known: its column left without.
    windows[3] = (windows[3][0], windows[3][1], None)

    max_depths_m = [20.0] * len(WINDOW_POSITIONS_M)
    grid = velocity_grid(section, max_depths_m=max_depths_m)
    plain = shear_velocity_uncertainty_grid(grid, windows)
    for i, ground_elevation_m in enumerate(ground_elevations_m):
        column = plain[i]
        depth_m = ground_elevation_m - grid.elevations_m
        if i == 3:
            assert np.isnan(column).all()
            continue
        inside = ~np.isnan(column)
        # U of 10 % above the window's depth informed, 75 % below, from its ground.
        np.testing.assert_allclose(column[inside & (depth_m < 3.9 + i)], 0.1)
        np.testing.assert_allclose(column[inside & (depth_m > 4.1 + i)], 0.75)
        assert np.isnan(column[depth_m < 0]).all()

    smooth_grid = velocity_grid(section, True, window_length_m=3.0, max_depths_m=max_depths_m)
    smooth = shear_velocity_uncertainty_grid(smooth_grid, windows, True, window_length_m=3.0)
    assert np.isnan(smooth[smooth_grid.outside()]).all()
    held = smooth[~smooth_grid.outside()]
    assert np.nanmin(held) >= 0.1 - 1e-6 and np.nanmax(held) <= 0.75 + 1e-6


# A fault at 7 m: the soft ground on its left, the stiff one on its right.
FAULT = ProfileGround(
    change=LateralChange.FAULT,
    left=SOFT_ON_GRID,
    right=STIFF_ON_GRID,
    change_start_m=7.0,
    change_end_m=7.0,
)


def test_a_ground_on_a_grid_samples_its_columns() -> None:
    fault = FAULT
    positions_m = np.array([0.0, 5.0, 10.0, 15.0])

    grid = ground_grid(fault, positions_m, depth_step_m=0.5, max_depth_m=12.0)

    np.testing.assert_array_equal(grid.positions_m, positions_m)
    np.testing.assert_array_equal(grid.elevations_m, -0.5 * np.arange(24))
    assert (
        grid.compressional_velocities_m_per_s is not None and grid.densities_kg_per_m3 is not None
    )
    for i, position_m in enumerate(positions_m.tolist()):
        expected = fault.column(position_m)
        np.testing.assert_array_equal(
            grid.shear_velocities_m_per_s[i], expected.sample_shear_velocities(grid.elevations_m)
        )
        np.testing.assert_array_equal(
            grid.compressional_velocities_m_per_s[i],
            expected.sample_compressional_velocities(grid.elevations_m),
        )
        np.testing.assert_array_equal(
            grid.densities_kg_per_m3[i], expected.sample_densities(grid.elevations_m)
        )
    np.testing.assert_array_equal(grid.ground_elevations_m, 0.0)
    np.testing.assert_array_equal(grid.floor_elevations_m, grid.elevations_m[-1])
    assert not grid.outside().any()


def test_a_grid_gives_back_the_columns_whose_interfaces_lie_on_its_cells() -> None:
    grid = ground_grid(SOFT_ON_GRID, np.array([0.0, 1.0]), depth_step_m=0.5, max_depth_m=10.0)

    assert layers_of(grid.column(0.3)) == layers_of(SOFT_ON_GRID)


def test_a_ground_without_densities_is_gridded_without_them() -> None:
    grid = ground_grid(
        SOFT_ON_GRID.replace(densities_kg_per_m3=None),
        np.array([0.0, 1.0]),
        depth_step_m=0.5,
        max_depth_m=10.0,
    )

    assert grid.densities_kg_per_m3 is None


def test_a_ground_is_gridded_with_its_columns_spread_or_none() -> None:
    # A truth has no spread: its grid none (None, never 0); columns that hold one, theirs.
    columns = np.array([0.0, 1.0])
    assert SOFT_ON_GRID.shear_velocity_stds_m_per_s is None
    assert ground_grid(SOFT_ON_GRID, columns, depth_step_m=0.5, max_depth_m=10.0).shear_velocity_stds_m_per_s is None  # fmt: skip
    spread = SOFT_ON_GRID.replace(
        shear_velocity_stds_m_per_s=np.arange(1.0, SOFT_ON_GRID.layer_count + 1)
    )
    grid = ground_grid(spread, columns, depth_step_m=0.5, max_depth_m=10.0)
    assert grid.shear_velocity_stds_m_per_s is not None
    np.testing.assert_array_equal(
        grid.shear_velocity_stds_m_per_s[0],
        spread.sample_shear_velocity_stds(grid.elevations_m),
    )


def test_a_ground_on_a_grid_keeps_its_surfaces_elevations() -> None:
    fault = FAULT
    sloping = ground_grid(fault, np.array([0.0, 10.0]), depth_step_m=0.5, max_depth_m=12.0)
    shear_velocities_m_per_s = np.where(
        sloping.elevations_m[None, :] > np.array([[-1.0], [-2.0]]),
        np.nan,
        sloping.shear_velocities_m_per_s,
    )
    ground = sloping.replace(
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        ground_elevations_m=np.array([-1.0, -2.0]),
    )

    grid = ground_grid(ground, np.array([0.0, 5.0, 10.0]), depth_step_m=0.5, max_depth_m=12.0)

    np.testing.assert_allclose(grid.ground_elevations_m, [-1.0, -1.5, -2.0])
    for i, position_m in enumerate(grid.positions_m.tolist()):
        np.testing.assert_array_equal(
            grid.shear_velocities_m_per_s[i],
            ground.column(position_m).sample_shear_velocities(grid.elevations_m),
        )
    assert (
        np.isnan(grid.shear_velocities_m_per_s[1, :3]).all()
        and not np.isnan(grid.shear_velocities_m_per_s[1, 3:]).any()
    )


def test_a_section_is_as_fine_as_its_models_unless_its_caller_asks_fewer_cells() -> None:
    # 40 windows 1.5 m apart, each model 1 cm a step down: every step, unless the caller (a
    # profile's products, a view) asks about so many elevations and so many columns at most.
    section = _profile(np.where(np.arange(40) % 2, 400.0, 200.0))
    depth_m = sum(section.models[0].thicknesses_m.tolist())

    whole = velocity_grid(section, lateral_smoothing=True, window_length_m=12.0)
    asked = velocity_grid(
        section,
        lateral_smoothing=True,
        window_length_m=12.0,
        elevation_count=50,
        max_position_count=30,
    )

    assert whole.elevations_m.size == round(depth_m / 0.01) + 1
    assert 50 <= asked.elevations_m.size < 100 and asked.positions_m.size == 30
    assert whole.positions_m.size == round(58.5 / 0.75) + 1  # every half of the windows' step


def test_a_grids_ground_keeps_its_bends_alone() -> None:
    # One slope to 3 m, a steeper one after: its ends and the bend, raw or smoothed (the smoothed
    # columns between two windows on the straight line between them); a bend of a micrometre kept.
    grounds_m = {0.0: 10.0, 1.5: 9.9, 3.0: 9.8, 4.5: 9.6, 6.0: 9.4, 7.5: 9.2}
    section = VelocitySection(
        models=tuple(_model(x, ground_elevation_m=z) for x, z in grounds_m.items())
    )
    for smoothing in (False, True):
        grid = velocity_grid(section, smoothing, window_length_m=3.0)
        np.testing.assert_allclose(
            ground_corners(grid), [(0.0, 10.0), (3.0, 9.8), (7.5, 9.2)], atol=BOUNDARY_TOLERANCE_M
        )
    bent_m = {**grounds_m, 1.5: 9.9 + 1e-6}
    bent = VelocitySection(models=tuple(_model(x, ground_elevation_m=z) for x, z in bent_m.items()))
    np.testing.assert_allclose(
        ground_corners(velocity_grid(bent)),
        [(0.0, 10.0), (1.5, 9.9 + 1e-6), (3.0, 9.8), (7.5, 9.2)],
        atol=BOUNDARY_TOLERANCE_M,
    )


def test_a_sections_grid_holds_no_vp_unless_asked() -> None:
    section = VelocitySection(models=tuple(_model(x) for x in WINDOW_POSITIONS_M))
    for smoothing in (False, True):
        assert (
            velocity_grid(section, smoothing, window_length_m=3.0).compressional_velocities_m_per_s
            is None
        )


def test_the_compressional_velocities_are_gridded_as_the_shear_velocities() -> None:
    # _model's Vp is 1.8 times its Vs: on the grid as well, raw or smoothed (the smoothing is
    # linear in its values, its medians too).
    section = VelocitySection(models=tuple(_model(x) for x in WINDOW_POSITIONS_M))
    for smoothing in (False, True):
        grid = velocity_grid(section, smoothing, window_length_m=3.0, compressional_velocities=True)
        assert grid.compressional_velocities_m_per_s is not None
        held = np.isfinite(grid.shear_velocities_m_per_s)
        np.testing.assert_array_equal(np.isfinite(grid.compressional_velocities_m_per_s), held)
        np.testing.assert_allclose(
            grid.compressional_velocities_m_per_s[held],
            1.8 * grid.shear_velocities_m_per_s[held],
            rtol=1e-6,
        )


def test_each_window_keeps_its_own_ratio_on_the_raw_grid() -> None:
    # Windows inverted with 1.8, then 2.0 from 3 m on: each raw column its own; smoothed, between.
    models = tuple(
        (one := _model(x)).replace(
            compressional_velocities_m_per_s=(1.8 if x < 3.0 else 2.0)
            * one.shear_velocities_m_per_s
        )
        for x in WINDOW_POSITIONS_M
    )
    section = VelocitySection(models=models)
    plain = velocity_grid(section, False, window_length_m=3.0, compressional_velocities=True)
    smoothed = velocity_grid(section, True, window_length_m=3.0, compressional_velocities=True)
    assert plain.compressional_velocities_m_per_s is not None
    for position_m, ratios in zip(
        plain.positions_m,
        plain.compressional_velocities_m_per_s / plain.shear_velocities_m_per_s,
        strict=True,
    ):
        held = np.isfinite(ratios)
        np.testing.assert_allclose(ratios[held], 1.8 if position_m < 3.0 else 2.0, rtol=1e-6)
    assert smoothed.compressional_velocities_m_per_s is not None
    ratios = smoothed.compressional_velocities_m_per_s / smoothed.shear_velocities_m_per_s
    held = np.isfinite(ratios)
    assert ratios[held].min() >= 1.8 - 1e-6
    assert ratios[held].max() <= 2.0 + 1e-6


def test_one_density_fills_the_cells_holding_a_shear_velocity() -> None:
    section = VelocitySection(models=tuple(_model(x) for x in WINDOW_POSITIONS_M))
    grid = uniform_density(
        velocity_grid(section, True, window_length_m=3.0, compressional_velocities=True), 1_900.0
    )
    assert grid.densities_kg_per_m3 is not None
    held = np.isfinite(grid.shear_velocities_m_per_s)
    np.testing.assert_array_equal(np.isfinite(grid.densities_kg_per_m3), held)
    assert (grid.densities_kg_per_m3[held] == np.float32(1_900.0)).all()
    # A ground a full-wave modeling takes: a column read from it holds the density.
    column = grid.column(4.0)
    assert column.densities_kg_per_m3 is not None
    np.testing.assert_allclose(column.densities_kg_per_m3, 1_900.0)


@pytest.mark.parametrize("density_kg_per_m3", [0.0, -1.0, float("nan"), float("inf")])
def test_a_density_not_positive_and_finite_is_refused(density_kg_per_m3: float) -> None:
    section = VelocitySection(models=tuple(_model(x) for x in WINDOW_POSITIONS_M))
    with pytest.raises(ValueError, match="density"):
        uniform_density(velocity_grid(section, compressional_velocities=True), density_kg_per_m3)


def test_a_grid_without_vp_takes_no_density() -> None:
    section = VelocitySection(models=tuple(_model(x) for x in WINDOW_POSITIONS_M))
    with pytest.raises(ValueError, match="Vp"):
        uniform_density(velocity_grid(section), 1_900.0)
