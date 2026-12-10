"""The kinds of ground the forward models read (objects.grounds.ground's Ground): one column everywhere
(VelocityModel), a section's nearest column (VelocitySection), a grid's (VelocityGrid) and a
line's two grounds and the change between them (LineGround); each one's column under a position,
the span beyond which it does not change and its slowest shear velocity; a ground on a grid and
back."""

import math

import numpy as np
import pytest
from layered_grounds import SOFT, STIFF, layered, layers_of

from sigpipe.objects.grounds.ground import LateralChange, LineGround, Variation
from sigpipe.objects.grounds.velocity_model import (
    HALF_SPACE_THICKNESS_M,
    VelocityGrid,
    VelocityModel,
    VelocitySection,
)

FOUR = layered((1.0, 2.0, 3.0, 10.0), (120.0, 200.0, 300.0, 700.0), (300.0, 500.0, 700.0, 1_500.0), (1_600.0, 1_700.0, 1_800.0, 2_000.0))  # fmt: skip
# A variation of three layers along 0 to 30 m: one term a curve.
VARIATION = Variation(
    span_m=(0.0, 30.0),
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
    change_start_m: float,
    change_end_m: float,
    variation: Variation | None = None,
) -> LineGround:
    return LineGround(
        change=change,
        left=left,
        right=right,
        change_start_m=change_start_m,
        change_end_m=change_end_m,
        variation=variation,
    )


def test_a_velocity_model_is_one_column_everywhere_placed_under_the_position() -> None:
    spread = SOFT.replace(
        shear_velocity_stds_m_per_s=np.array([1.0, 2.0, 3.0]),
        position=SOFT.position.replace(z_m=-2.0),
    )

    for position in (-5.0, 0.0, 33.0):
        column = spread.column(position)
        assert layers_of(column) == layers_of(SOFT)
        assert (column.position.x_m, column.position.z_m) == (position, -2.0)
        assert column.shear_velocity_stds_m_per_s is not None
        assert column.shear_velocity_stds_m_per_s.tolist() == [1.0, 2.0, 3.0]


def test_a_fault_is_its_left_before_its_start_and_its_right_from_it() -> None:
    line = _line(LateralChange.FAULT, SOFT, STIFF, 10.0, 10.0)

    assert layers_of(line.column(9.9)) == layers_of(SOFT)
    assert layers_of(line.column(10.0)) == layers_of(STIFF)
    assert line.column(12.0).position.x_m == 12.0


def test_a_channel_is_its_right_between_its_start_and_its_end_only() -> None:
    line = _line(LateralChange.CHANNEL, SOFT, STIFF, 10.0, 20.0)

    inside = [layers_of(line.column(position)) == layers_of(STIFF) for position in (9.0, 10.0, 20.0, 21.0)]  # fmt: skip
    assert inside == [False, True, True, False]


def test_a_line_grounds_column_stands_at_its_position_with_no_spread() -> None:
    # A truth has no spread: not known (None), never 0.
    spread = SOFT.replace(shear_velocity_stds_m_per_s=np.array([1.0, 2.0, 3.0]))
    line = _line(LateralChange.NONE, spread, spread, 0.0, 0.0)

    column = line.column(7.5)

    assert (column.position.x_m, column.position.y_m, column.position.z_m) == (7.5, 0.0, 0.0)
    assert column.shear_velocity_stds_m_per_s is None


def test_a_line_grounds_column_keeps_its_grounds_elevation_as_every_ground_does() -> None:
    raised = SOFT.replace(position=SOFT.position.replace(z_m=3.0))
    line = _line(LateralChange.FAULT, raised, STIFF.replace(position=raised.position), 10.0, 10.0)
    grid = _grid().replace(ground_elevations_m=np.full(2, 3.0))

    columns = [ground.column(12.0) for ground in (raised, line, grid)]

    assert [column.position.z_m for column in columns] == [3.0, 3.0, 3.0]


def test_a_variation_scales_thickness_and_velocities_and_keeps_each_layers_density() -> None:
    line = _line(LateralChange.VARYING, SOFT, SOFT, 0.0, 30.0, VARIATION)
    position = 7.0

    def factor(amplitude: float, wavelength_m: float, phase: float) -> float:
        return math.exp(amplitude * math.sin(2 * math.pi * position / wavelength_m + phase))

    thickness_factors = (factor(0.1, 20.0, 0.0), factor(0.2, 25.0, 1.0), 1.0)
    velocity_factors = (factor(0.2, 40.0, 0.5), factor(0.1, 15.0, 2.0), factor(0.05, 35.0, 0.0))
    varied = line.column(position)

    np.testing.assert_allclose(varied.thicknesses_m, SOFT.thicknesses_m * thickness_factors)
    np.testing.assert_allclose(
        varied.shear_velocities_m_per_s, SOFT.shear_velocities_m_per_s * velocity_factors
    )
    np.testing.assert_allclose(
        varied.compressional_velocities_m_per_s,
        SOFT.compressional_velocities_m_per_s * velocity_factors,
    )
    # No relation ties a density to the velocities: each layer's stays its own.
    assert varied.densities_kg_per_m3 is not None and SOFT.densities_kg_per_m3 is not None
    np.testing.assert_array_equal(varied.densities_kg_per_m3, SOFT.densities_kg_per_m3)
    assert (
        line.replace(
            left=SOFT.replace(densities_kg_per_m3=None),
            right=SOFT.replace(densities_kg_per_m3=None),
        )
        .column(position)
        .densities_kg_per_m3
        is None
    )


def test_a_variations_factors_at_many_positions_are_those_at_each() -> None:
    # Thickness factors for every layer (the half-space's 1), velocity factors the same, a column
    # a position.
    positions_m = np.array([-5.0, 0.0, 7.0, 12.5, 30.0, 41.0])
    thickness_factors, velocity_factors = VARIATION.factors_at(positions_m)
    assert thickness_factors.shape == (3, 6) and velocity_factors.shape == (3, 6)
    np.testing.assert_array_equal(thickness_factors[2], 1.0)
    for i, position_m in enumerate(positions_m):
        thickness, velocity = VARIATION.factors(float(position_m))
        np.testing.assert_allclose(thickness_factors[:, i], thickness, rtol=1e-12)
        np.testing.assert_allclose(velocity_factors[:, i], velocity, rtol=1e-12)
    np.testing.assert_array_equal(thickness_factors[:, 0], thickness_factors[:, 1])  # its ends
    np.testing.assert_array_equal(velocity_factors[:, 4], velocity_factors[:, 5])


def test_beyond_its_span_a_variation_is_its_ends() -> None:
    line = _line(LateralChange.VARYING, SOFT, SOFT, 0.0, 30.0, VARIATION)

    assert layers_of(line.column(-5.0)) == layers_of(line.column(0.0))
    assert layers_of(line.column(40.0)) == layers_of(line.column(30.0))


def test_a_variation_needs_the_grounds_layers_and_a_change_its_order() -> None:
    with pytest.raises(ValueError, match="layers"):
        _line(LateralChange.FAULT, SOFT, FOUR, 10.0, 10.0, VARIATION)
    with pytest.raises(ValueError, match="change_start_m <= change_end_m"):
        _line(LateralChange.CHANNEL, SOFT, SOFT, 20.0, 10.0)


def _grid(elastic: bool = True) -> VelocityGrid:
    # Two columns, at 0 and 10 m, of five 1 m cells: interfaces at 2 and 4 m, and at 1 m. Not
    # `elastic`: its shear velocities alone (an inverted section's).
    shear_velocities_m_per_s = np.array(
        [[100.0, 100.0, 200.0, 200.0, 300.0], [150.0, 250.0, 250.0, 250.0, 250.0]]
    )
    return VelocityGrid(
        positions_m=np.array([0.0, 10.0]),
        elevations_m=np.array([0.0, -1.0, -2.0, -3.0, -4.0]),
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        shear_velocity_stds_m_per_s=np.zeros_like(shear_velocities_m_per_s),
        ground_elevations_m=np.zeros(2),
        floor_elevations_m=np.full(2, -4.0),
        compressional_velocities_m_per_s=3.0 * shear_velocities_m_per_s if elastic else None,
        densities_kg_per_m3=np.full_like(shear_velocities_m_per_s, 1_800.0) if elastic else None,
    )


def test_a_grids_column_is_its_nearest_columns_cells() -> None:
    near_first, near_second = _grid().column(4.0), _grid().column(6.0)

    assert layers_of(near_first) == (
        (2.0, 2.0, HALF_SPACE_THICKNESS_M),
        (100.0, 200.0, 300.0),
        (300.0, 600.0, 900.0),
        (1_800.0, 1_800.0, 1_800.0),
    )
    assert near_first.position.x_m == 4.0 and near_first.position.z_m == 0.0
    assert layers_of(near_second)[:2] == ((1.0, HALF_SPACE_THICKNESS_M), (150.0, 250.0))


def test_a_grids_column_holds_the_grids_spread_or_none() -> None:
    # A grid without a spread (a drawn or given ground's) gives columns without one (None, never
    # 0); one with its own gives each layer its top cell's, as its velocities.
    assert _grid().replace(shear_velocity_stds_m_per_s=None).column(4.0).shear_velocity_stds_m_per_s is None  # fmt: skip
    spreads = np.array([[5.0, 5.0, 7.0, 7.0, 9.0], [1.0, 2.0, 2.0, 2.0, 2.0]])
    column = _grid().replace(shear_velocity_stds_m_per_s=spreads).column(4.0)
    assert column.shear_velocity_stds_m_per_s is not None
    assert column.shear_velocity_stds_m_per_s.tolist() == [5.0, 7.0, 9.0]


def test_a_grids_column_stands_on_its_ground_its_first_layer_reaching_up_to_it() -> None:
    # The first column's ground 1.5 m down (its top two cells air), the second's 0.5 m (its top
    # one): a column at a position stands on the ground straight between them, its nearest
    # column's cells under it, the first reaching up to it.
    grid = _grid()
    shear_velocities_m_per_s = grid.shear_velocities_m_per_s.astype(float)
    shear_velocities_m_per_s[0, :2] = shear_velocities_m_per_s[1, 0] = np.nan
    ground = grid.replace(
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        compressional_velocities_m_per_s=3.0 * shear_velocities_m_per_s,
        ground_elevations_m=np.array([-1.5, -0.5]),
    )

    at = {position: ground.column(position) for position in (-3.0, 0.0, 4.0, 6.0, 10.0, 12.0)}

    assert [column.position.z_m for column in at.values()] == pytest.approx(
        [-1.5, -1.5, -1.1, -0.9, -0.5, -0.5]
    )
    assert layers_of(at[0.0])[:2] == ((2.5, HALF_SPACE_THICKNESS_M), (200.0, 300.0))
    assert layers_of(at[4.0])[0] == pytest.approx((2.9, HALF_SPACE_THICKNESS_M))
    assert layers_of(at[6.0])[:2] == (pytest.approx((1.1, HALF_SPACE_THICKNESS_M)), (250.0, 250.0))
    assert layers_of(at[10.0])[0] == pytest.approx((1.5, HALF_SPACE_THICKNESS_M))


def test_a_uniform_grids_column_is_its_top_cell_over_its_half_space() -> None:
    grid = _grid()
    uniform = grid.replace(
        shear_velocities_m_per_s=np.full(grid.shear_velocities_m_per_s.shape, 200.0),
        compressional_velocities_m_per_s=np.full(grid.shear_velocities_m_per_s.shape, 600.0),
    )

    assert layers_of(uniform.column(0.0))[:2] == ((1.0, HALF_SPACE_THICKNESS_M), (200.0, 200.0))


def test_a_grid_without_compressional_velocities_has_no_column() -> None:
    with pytest.raises(ValueError, match="needs compressional velocities"):
        _grid(elastic=False).column(0.0)


def test_a_grid_whose_elevations_do_not_fall_by_one_step_has_no_column() -> None:
    uneven = _grid().replace(elevations_m=np.array([0.0, -1.0, -2.0, -3.5, -4.0]))

    with pytest.raises(ValueError, match="fall by one step"):
        uneven.column(0.0)


def test_a_sections_column_is_its_nearest_models_the_first_of_a_tie() -> None:
    section = VelocitySection(models=(layered(*layers_of(STIFF), position_m=10.0), SOFT))

    soft_column = layered(*layers_of(SOFT), position_m=3.0)
    stiff_column = layered(*layers_of(STIFF), position_m=8.0)
    assert section.column(3.0).model_dump_json() == soft_column.model_dump_json()
    assert section.column(8.0).model_dump_json() == stiff_column.model_dump_json()
    assert layers_of(section.column(5.0)) == layers_of(SOFT)


def test_each_kind_of_ground_says_the_span_beyond_which_it_does_not_change() -> None:
    fault = _line(LateralChange.FAULT, SOFT, STIFF, 10.0, 10.0)
    variation = VARIATION.replace(span_m=(-5.0, 40.0))
    varying = _line(LateralChange.VARYING, SOFT, SOFT, 0.0, 30.0, variation)
    section = VelocitySection(models=(layered(*layers_of(STIFF), position_m=10.0), SOFT))

    assert SOFT.span_m is None
    assert fault.span_m == (10.0, 10.0)
    assert varying.span_m == (-5.0, 40.0)
    assert _grid().span_m == (0.0, 10.0)
    assert section.span_m == (0.0, 10.0)
    # Beyond it, on either side, one column (a fault's changes at its start itself).
    for ground, low, high in ((fault, 10.0, 10.0), (varying, -5.0, 40.0), (_grid(), 0.0, 10.0), (section, 0.0, 10.0)):  # fmt: skip
        assert layers_of(ground.column(low - 7.0)) == layers_of(ground.column(low - 0.5))
        assert layers_of(ground.column(high + 7.0)) == layers_of(ground.column(high + 0.5))


def test_each_kind_of_ground_says_the_slowest_shear_velocity_of_its_grounds() -> None:
    fault = _line(LateralChange.FAULT, STIFF, SOFT, 10.0, 10.0)
    # A line's two grounds, before its variation (which may slow them).
    varying = _line(LateralChange.VARYING, STIFF, STIFF, 0.0, 30.0, VARIATION)
    section = VelocitySection(models=(layered(*layers_of(STIFF), position_m=10.0), SOFT))

    assert (
        SOFT.slowest_shear_velocity_m_per_s
        == fault.slowest_shear_velocity_m_per_s
        == section.slowest_shear_velocity_m_per_s
        == 150.0
    )
    assert varying.slowest_shear_velocity_m_per_s == 300.0
    assert _grid().slowest_shear_velocity_m_per_s == 100.0
