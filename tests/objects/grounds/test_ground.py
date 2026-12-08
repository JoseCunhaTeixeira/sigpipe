"""The kinds of ground the forward models read (objects.grounds.ground's Ground): one column everywhere
(VelocityModel), a section's nearest column (VelocitySection), a grid's (VelocityGrid) and a
line's two grounds and the change between them (LineGround); each one's column under a position,
the span beyond which it does not change and its slowest shear velocity; a ground on a grid and
back."""

import math

import numpy as np
import pytest
from layered_grounds import layered, layers_of

from sigpipe.objects.grounds.ground import (
    GARDNER_EXPONENT,
    LateralChange,
    LineGround,
    Variation,
    to_grid,
)
from sigpipe.objects.grounds.velocity_model import (
    HALF_SPACE_THICKNESS,
    VelocityGrid,
    VelocityModel,
    VelocitySection,
)

SOFT = layered((2.0, 4.0, 10.0), (150.0, 250.0, 600.0), (400.0, 600.0, 1_400.0), (1_700.0, 1_800.0, 2_000.0))  # fmt: skip
STIFF = layered((3.0, 5.0, 10.0), (300.0, 450.0, 900.0), (700.0, 1_000.0, 1_900.0), (1_800.0, 1_900.0, 2_100.0))  # fmt: skip
FOUR = layered((1.0, 2.0, 3.0, 10.0), (120.0, 200.0, 300.0, 700.0), (300.0, 500.0, 700.0, 1_500.0), (1_600.0, 1_700.0, 1_800.0, 2_000.0))  # fmt: skip
# The same grounds as a grid's columns give them back: their half-space HALF_SPACE_THICKNESS thick.
SOFT_ON_GRID = SOFT.replace(thicknesses=np.array([2.0, 4.0, HALF_SPACE_THICKNESS]))
STIFF_ON_GRID = STIFF.replace(thicknesses=np.array([3.0, 5.0, HALF_SPACE_THICKNESS]))
# A variation of three layers along 0 to 30 m: one term a curve.
VARIATION = Variation(
    span=(0.0, 30.0),
    thickness_curves=((0.1, ((20.0, 0.0, 1.0),)), (0.2, ((25.0, 1.0, 1.0),))),
    velocity_curves=(
        (0.2, ((40.0, 0.5, 1.0),)),
        (0.1, ((15.0, 2.0, 1.0),)),
        (0.05, ((35.0, 0.0, 1.0),)),
    ),
)


def _line(
    change: LateralChange,
    left: VelocityModel,
    right: VelocityModel,
    change_start: float,
    change_end: float,
    variation: Variation | None = None,
) -> LineGround:
    return LineGround(
        change=change,
        left=left,
        right=right,
        change_start=change_start,
        change_end=change_end,
        variation=variation,
    )


def test_a_velocity_model_is_one_column_everywhere_placed_under_the_position() -> None:
    spread = SOFT.replace(
        shear_velocity_stds=np.array([1.0, 2.0, 3.0]), position=SOFT.position.replace(z=-2.0)
    )

    for position in (-5.0, 0.0, 33.0):
        column = spread.column(position)
        assert layers_of(column) == layers_of(SOFT)
        assert (column.position.x, column.position.z) == (position, -2.0)
        assert column.shear_velocity_stds is not None
        assert column.shear_velocity_stds.tolist() == [1.0, 2.0, 3.0]


def test_a_fault_is_its_left_before_its_start_and_its_right_from_it() -> None:
    line = _line(LateralChange.FAULT, SOFT, STIFF, 10.0, 10.0)

    assert layers_of(line.column(9.9)) == layers_of(SOFT)
    assert layers_of(line.column(10.0)) == layers_of(STIFF)
    assert line.column(12.0).position.x == 12.0


def test_a_channel_is_its_right_between_its_start_and_its_end_only() -> None:
    line = _line(LateralChange.CHANNEL, SOFT, STIFF, 10.0, 20.0)

    inside = [layers_of(line.column(position)) == layers_of(STIFF) for position in (9.0, 10.0, 20.0, 21.0)]  # fmt: skip
    assert inside == [False, True, True, False]


def test_a_line_grounds_column_stands_at_its_position_with_no_spread() -> None:
    spread = SOFT.replace(shear_velocity_stds=np.array([1.0, 2.0, 3.0]))
    line = _line(LateralChange.NONE, spread, spread, 0.0, 0.0)

    column = line.column(7.5)

    assert (column.position.x, column.position.y, column.position.z) == (7.5, 0.0, 0.0)
    assert column.shear_velocity_stds is not None
    assert column.shear_velocity_stds.tolist() == [0.0, 0.0, 0.0]


def test_a_variation_scales_thickness_and_velocities_and_density_by_gardner() -> None:
    line = _line(LateralChange.VARYING, SOFT, SOFT, 0.0, 30.0, VARIATION)
    position = 7.0

    def factor(amplitude: float, wavelength: float, phase: float) -> float:
        return math.exp(amplitude * math.sin(2 * math.pi * position / wavelength + phase))

    thickness_factors = (factor(0.1, 20.0, 0.0), factor(0.2, 25.0, 1.0), 1.0)
    velocity_factors = (factor(0.2, 40.0, 0.5), factor(0.1, 15.0, 2.0), factor(0.05, 35.0, 0.0))
    varied = line.column(position)

    np.testing.assert_allclose(varied.thicknesses, SOFT.thicknesses * thickness_factors)
    np.testing.assert_allclose(varied.shear_velocities, SOFT.shear_velocities * velocity_factors)
    np.testing.assert_allclose(
        varied.compressional_velocities, SOFT.compressional_velocities * velocity_factors
    )
    np.testing.assert_allclose(
        varied.densities, SOFT.densities * np.power(velocity_factors, GARDNER_EXPONENT)
    )


def test_beyond_its_span_a_variation_is_its_ends() -> None:
    line = _line(LateralChange.VARYING, SOFT, SOFT, 0.0, 30.0, VARIATION)

    assert layers_of(line.column(-5.0)) == layers_of(line.column(0.0))
    assert layers_of(line.column(40.0)) == layers_of(line.column(30.0))


def test_the_water_table_comes_after_the_variation() -> None:
    dry = _line(LateralChange.VARYING, SOFT, SOFT, 0.0, 30.0, VARIATION)
    wet = dry.replace(water_table_depth=3.0)

    assert wet.column(7.0).model_dump_json() == dry.column(7.0).with_water_table(3.0).model_dump_json()  # fmt: skip


def test_a_variation_needs_the_grounds_layers_and_a_change_its_order() -> None:
    with pytest.raises(ValueError, match="layers"):
        _line(LateralChange.FAULT, SOFT, FOUR, 10.0, 10.0, VARIATION)
    with pytest.raises(ValueError, match="change_start <= change_end"):
        _line(LateralChange.CHANNEL, SOFT, SOFT, 20.0, 10.0)


def _grid(elastic: bool = True) -> VelocityGrid:
    # Two columns, at 0 and 10 m, of five 1 m cells: interfaces at 2 and 4 m, and at 1 m. Not
    # `elastic`: its shear velocities alone (an inverted section's).
    shear_velocities = np.array(
        [[100.0, 100.0, 200.0, 200.0, 300.0], [150.0, 250.0, 250.0, 250.0, 250.0]]
    )
    return VelocityGrid(
        positions=np.array([0.0, 10.0]),
        elevations=np.array([0.0, -1.0, -2.0, -3.0, -4.0]),
        shear_velocities=shear_velocities,
        shear_velocity_stds=np.zeros_like(shear_velocities),
        ground_elevations=np.zeros(2),
        floor_elevations=np.full(2, -4.0),
        compressional_velocities=3.0 * shear_velocities if elastic else None,
        densities=np.full_like(shear_velocities, 1_800.0) if elastic else None,
    )


def test_a_grids_column_is_its_nearest_columns_cells() -> None:
    near_first, near_second = _grid().column(4.0), _grid().column(6.0)

    assert layers_of(near_first) == (
        (2.0, 2.0, HALF_SPACE_THICKNESS),
        (100.0, 200.0, 300.0),
        (300.0, 600.0, 900.0),
        (1_800.0, 1_800.0, 1_800.0),
    )
    assert near_first.position.x == 4.0 and near_first.position.z == 0.0
    assert layers_of(near_second)[:2] == ((1.0, HALF_SPACE_THICKNESS), (150.0, 250.0))


def test_a_grids_column_stands_on_its_ground_its_first_layer_reaching_up_to_it() -> None:
    # The first column's ground 1.5 m down (its top two cells air), the second's 0.5 m (its top
    # one): a column at a position stands on the ground straight between them, its nearest
    # column's cells under it, the first reaching up to it.
    grid = _grid()
    shear_velocities = grid.shear_velocities.astype(float)
    shear_velocities[0, :2] = shear_velocities[1, 0] = np.nan
    ground = grid.replace(
        shear_velocities=shear_velocities,
        compressional_velocities=3.0 * shear_velocities,
        ground_elevations=np.array([-1.5, -0.5]),
    )

    at = {position: ground.column(position) for position in (-3.0, 0.0, 4.0, 6.0, 10.0, 12.0)}

    assert [column.position.z for column in at.values()] == pytest.approx(
        [-1.5, -1.5, -1.1, -0.9, -0.5, -0.5]
    )
    assert layers_of(at[0.0])[:2] == ((2.5, HALF_SPACE_THICKNESS), (200.0, 300.0))
    assert layers_of(at[4.0])[0] == pytest.approx((2.9, HALF_SPACE_THICKNESS))
    assert layers_of(at[6.0])[:2] == (pytest.approx((1.1, HALF_SPACE_THICKNESS)), (250.0, 250.0))
    assert layers_of(at[10.0])[0] == pytest.approx((1.5, HALF_SPACE_THICKNESS))


def test_a_uniform_grids_column_is_its_top_cell_over_its_half_space() -> None:
    grid = _grid()
    uniform = grid.replace(
        shear_velocities=np.full(grid.shear_velocities.shape, 200.0),
        compressional_velocities=np.full(grid.shear_velocities.shape, 600.0),
    )

    assert layers_of(uniform.column(0.0))[:2] == ((1.0, HALF_SPACE_THICKNESS), (200.0, 200.0))


def test_a_grid_without_compressional_velocities_or_densities_has_no_column() -> None:
    with pytest.raises(ValueError, match="compressional velocities and densities"):
        _grid(elastic=False).column(0.0)


def test_a_grid_whose_elevations_do_not_fall_by_one_step_has_no_column() -> None:
    uneven = _grid().replace(elevations=np.array([0.0, -1.0, -2.0, -3.5, -4.0]))

    with pytest.raises(ValueError, match="fall by one step"):
        uneven.column(0.0)


def test_a_sections_column_is_its_nearest_models_the_first_of_a_tie() -> None:
    section = VelocitySection(models=(layered(*layers_of(STIFF), position=10.0), SOFT))

    assert section.column(3.0).model_dump_json() == layered(*layers_of(SOFT), position=3.0).model_dump_json()  # fmt: skip
    assert section.column(8.0).model_dump_json() == layered(*layers_of(STIFF), position=8.0).model_dump_json()  # fmt: skip
    assert layers_of(section.column(5.0)) == layers_of(SOFT)


def test_each_kind_of_ground_says_the_span_beyond_which_it_does_not_change() -> None:
    fault = _line(LateralChange.FAULT, SOFT, STIFF, 10.0, 10.0)
    varying = _line(LateralChange.VARYING, SOFT, SOFT, 0.0, 30.0, VARIATION.replace(span=(-5.0, 40.0)))  # fmt: skip
    section = VelocitySection(models=(layered(*layers_of(STIFF), position=10.0), SOFT))

    assert SOFT.span is None
    assert fault.span == (10.0, 10.0)
    assert varying.span == (-5.0, 40.0)
    assert _grid().span == (0.0, 10.0)
    assert section.span == (0.0, 10.0)
    # Beyond it, on either side, one column (a fault's changes at its start itself).
    for ground, low, high in ((fault, 10.0, 10.0), (varying, -5.0, 40.0), (_grid(), 0.0, 10.0), (section, 0.0, 10.0)):  # fmt: skip
        assert layers_of(ground.column(low - 7.0)) == layers_of(ground.column(low - 0.5))
        assert layers_of(ground.column(high + 7.0)) == layers_of(ground.column(high + 0.5))


def test_each_kind_of_ground_says_the_slowest_shear_velocity_of_its_grounds() -> None:
    fault = _line(LateralChange.FAULT, STIFF, SOFT, 10.0, 10.0)
    # A line's two grounds, before its variation (which may slow them).
    varying = _line(LateralChange.VARYING, STIFF, STIFF, 0.0, 30.0, VARIATION)
    section = VelocitySection(models=(layered(*layers_of(STIFF), position=10.0), SOFT))

    assert (
        SOFT.slowest_shear_velocity
        == fault.slowest_shear_velocity
        == section.slowest_shear_velocity
        == 150.0
    )
    assert varying.slowest_shear_velocity == 300.0
    assert _grid().slowest_shear_velocity == 100.0


def test_a_ground_on_a_grid_samples_its_columns() -> None:
    fault = _line(LateralChange.FAULT, SOFT_ON_GRID, STIFF_ON_GRID, 7.0, 7.0)
    positions = np.array([0.0, 5.0, 10.0, 15.0])

    grid = to_grid(fault, positions, depth_step=0.5, max_depth=12.0)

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
    grid = to_grid(SOFT_ON_GRID, np.array([0.0, 1.0]), depth_step=0.5, max_depth=10.0)

    assert layers_of(grid.column(0.3)) == layers_of(SOFT_ON_GRID)


def test_a_ground_on_a_grid_keeps_its_surfaces_elevations() -> None:
    fault = _line(LateralChange.FAULT, SOFT_ON_GRID, STIFF_ON_GRID, 7.0, 7.0)
    sloping = to_grid(fault, np.array([0.0, 10.0]), depth_step=0.5, max_depth=12.0)
    shear_velocities = np.where(
        sloping.elevations[None, :] > np.array([[-1.0], [-2.0]]), np.nan, sloping.shear_velocities
    )
    ground = sloping.replace(
        shear_velocities=shear_velocities, ground_elevations=np.array([-1.0, -2.0])
    )

    grid = to_grid(ground, np.array([0.0, 5.0, 10.0]), depth_step=0.5, max_depth=12.0)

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
