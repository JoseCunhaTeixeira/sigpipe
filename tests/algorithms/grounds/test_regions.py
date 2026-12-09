"""A ground as a full-wave mesh follows it (algorithms.grounds.regions and rasters): its
boundaries as curves over a span of a line and the top of its half-space there, the region each
point lies in and the material a region holds there, for a column, a line's ground (a fault, a
channel, a variation), a section (its cliffs), a grid (a raster: its surface alone) and a
drawing."""

import json

import numpy as np
import pytest
from data_folder import DATA
from layered_grounds import layered

from sigpipe.algorithms.grounds.rasters import cell_properties, deepest_change, filled_cells
from sigpipe.algorithms.grounds.regions import (
    boundaries,
    half_space_top,
    region_indices,
    region_properties,
)
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.boundaries import Boundaries, Curve
from sigpipe.objects.grounds.ground import LateralChange, LineGround
from sigpipe.objects.grounds.velocity_model import VelocitySection

THIN = layered(
    thicknesses_m=(2.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
THICKER = layered(
    thicknesses_m=(5.0, 1_000.0),
    shear_velocities_m_per_s=(170.0, 450.0),
    compressional_velocities_m_per_s=(340.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
THREE = layered(
    thicknesses_m=(2.0, 3.0, 1_000.0),
    shear_velocities_m_per_s=(300.0, 120.0, 500.0),
    compressional_velocities_m_per_s=(600.0, 300.0, 1_000.0),
    densities_kg_per_m3=(1_900.0, 1_700.0, 2_000.0),
)
NO_DENSITIES = THIN.replace(densities_kg_per_m3=None)
NO_CENTRES = np.zeros((1, 2))


def _fault(change: LateralChange = LateralChange.FAULT, end_m: float = 12.3) -> LineGround:
    return LineGround(
        change=change,
        left=THIN.column(0.0),
        right=THICKER.column(0.0),
        change_start_m=12.3,
        change_end_m=end_m,
    )


def _points(*points_m: tuple[float, float]) -> np.ndarray:
    return np.array(points_m)


def test_a_columns_boundaries_are_its_interfaces_under_its_surface() -> None:
    column = THREE.replace(position=Coordinate(x_m=0.0, y_m=0.0, z_m=1.5))
    found = boundaries(column, -10.0, 30.0)
    np.testing.assert_array_equal(found.surface.points_m, [[-10.0, 1.5], [30.0, 1.5]])
    assert [curve.points_m[:, 1].tolist() for curve in found.curves] == [[-0.5, -0.5], [-3.5, -3.5]]
    assert all(curve.points_m[[0, -1], 0].tolist() == [-10.0, 30.0] for curve in found.curves)
    assert not any(curve.smooth or curve.closed for curve in found.curves)
    assert found.verticals_m.shape == (0, 2)
    assert found.deepest_elevation_m == -3.5


def test_a_fault_is_a_vertical_line_each_side_its_own_interfaces() -> None:
    found = boundaries(_fault(), 0.0, 40.0)
    sides = sorted(
        (curve.points_m[0, 0], curve.points_m[-1, 0], curve.points_m[0, 1])
        for curve in found.curves
    )
    assert sides == [(0.0, 12.3, -2.0), (12.3, 40.0, -5.0)]
    np.testing.assert_array_equal(found.verticals_m, [[12.3, 0.0]])
    assert found.deepest_elevation_m == -5.0
    only_right = boundaries(_fault(), 13.0, 40.0)  # a span the fault is not in
    assert [curve.points_m[:, 1].tolist() for curve in only_right.curves] == [[-5.0, -5.0]]
    assert only_right.verticals_m.shape == (0, 2)


def test_a_channel_is_two_vertical_lines_and_three_stretches() -> None:
    found = boundaries(_fault(LateralChange.CHANNEL, 18.3), 0.0, 40.0)
    stretches = sorted(
        (curve.points_m[0, 0], curve.points_m[-1, 0], curve.points_m[0, 1])
        for curve in found.curves
    )
    assert stretches == [(0.0, 12.3, -2.0), (12.3, 18.3, -5.0), (18.3, 40.0, -2.0)]
    np.testing.assert_array_equal(found.verticals_m, [[12.3, 0.0], [18.3, 0.0]])


def test_a_varied_grounds_interfaces_are_smooth_and_follow_its_variation() -> None:
    ground = LineGround.model_validate(
        json.loads((DATA / "drawn_line_grounds.json").read_text(encoding="utf-8"))["varying"]
    )
    found = boundaries(ground, 0.0, 45.0)
    assert found.curves and all(curve.smooth for curve in found.curves)
    for layer, curve in enumerate(found.curves):
        for x, z in curve.points_m[::17]:
            column = ground.column(float(x))
            assert z == pytest.approx(-np.cumsum(column.thicknesses_m)[layer], abs=1e-9)


def test_a_sections_surface_steps_between_its_columns_at_their_middle() -> None:
    section = VelocitySection(
        models=tuple(
            THIN.replace(position=Coordinate(x_m=x_m, y_m=0.0, z_m=z_m))
            for x_m, z_m in ((0.0, 0.0), (20.0, 3.0))
        )
    )
    found = boundaries(section, -5.0, 30.0)
    np.testing.assert_array_equal(
        found.surface.points_m, [[-5.0, 0.0], [10.0, 0.0], [10.0, 3.0], [30.0, 3.0]]
    )
    np.testing.assert_array_equal(found.verticals_m, [[10.0, 0.0]])  # from the lower top down
    stretches = sorted(
        (curve.points_m[0, 0], curve.points_m[-1, 0], curve.points_m[0, 1])
        for curve in found.curves
    )
    assert stretches == [(-5.0, 10.0, -2.0), (10.0, 30.0, 1.0)]
    assert found.deepest_elevation_m == -2.0


def test_neighbouring_columns_that_are_equal_are_one_ground_with_no_boundary_between_them() -> None:
    # Three columns alike (the second a micrometre up, within the vertices' tolerance) and a
    # fourth 3 m up: the only boundary between columns is the surface's step half way to the last
    # one, and a point lies in the same region of the first three.
    section = VelocitySection(
        models=tuple(
            THIN.replace(position=Coordinate(x_m=x_m, y_m=0.0, z_m=z_m))
            for x_m, z_m in ((0.0, 0.0), (10.0, 1e-7), (20.0, 0.0), (30.0, 3.0))
        )
    )
    found = boundaries(section, 0.0, 40.0)
    np.testing.assert_array_equal(found.verticals_m, [[25.0, 0.0]])
    assert sorted(
        (curve.points_m[0, 0], curve.points_m[-1, 0], curve.points_m[0, 1])
        for curve in found.curves
    ) == [(0.0, 25.0, -2.0), (25.0, 40.0, 1.0)]
    regions = region_indices(
        section, _points((3.0, -1.0), (12.0, -1.0), (22.0, -1.0), (27.0, -1.0))
    )
    assert regions[0] == regions[1] == regions[2] != regions[3]


def test_a_grid_is_a_raster_its_surface_the_only_boundary() -> None:
    grid = ground_grid(THIN, np.arange(0.0, 21.0), 0.25, 8.0)
    found = boundaries(grid, 0.0, 20.0)
    assert found.curves == () and found.verticals_m.shape == (0, 2)
    np.testing.assert_array_equal(found.surface.points_m, [[0.0, 0.0], [20.0, 0.0]])
    assert found.deepest_elevation_m == pytest.approx(-2.0, abs=0.25)  # where its cells change


def test_the_half_spaces_top_is_the_deepest_boundary_at_each_x() -> None:
    # A column's deepest interface; each side of a fault its own, a step at the fault; a section's
    # deepest under each column, a step between them; a grid's deepest change (no boundary inside
    # it).
    column = THREE.replace(position=Coordinate(x_m=0.0, y_m=0.0, z_m=1.5))
    np.testing.assert_array_equal(
        half_space_top(boundaries(column, -10.0, 30.0)), [[-10.0, -3.5], [30.0, -3.5]]
    )
    np.testing.assert_array_equal(
        half_space_top(boundaries(_fault(), 0.0, 40.0)),
        [[0.0, -2.0], [12.3, -2.0], [12.3, -5.0], [40.0, -5.0]],
    )
    section = VelocitySection(
        models=tuple(
            model.replace(position=Coordinate(x_m=x_m, y_m=0.0, z_m=z_m))
            for model, x_m, z_m in ((THREE, 0.0, 0.0), (THIN, 20.0, 3.0))
        )
    )
    np.testing.assert_array_equal(
        half_space_top(boundaries(section, -5.0, 30.0)),
        [[-5.0, -5.0], [10.0, -5.0], [10.0, 1.0], [30.0, 1.0]],
    )
    # A grid's cells, which its mesh reads by the point, change down to 2 m: its half-space's top
    # is there, below which nothing changes.
    grid = ground_grid(THIN, np.arange(0.0, 21.0), 0.25, 8.0)
    np.testing.assert_array_equal(
        half_space_top(boundaries(grid, 0.0, 20.0)), [[0.0, -2.0], [20.0, -2.0]]
    )


def test_a_closed_body_is_no_top_of_the_half_space_and_a_bent_boundary_is_followed() -> None:
    # A body under a boundary bending down from -2 m to -4 m between x = 5 and 15 m, then a short
    # one deeper from 15 to 20 m: the deepest open one at each x, the surface past them.
    bounds = Boundaries(
        surface=Curve(points_m=np.array([[0.0, 0.0], [25.0, 0.0]])),
        curves=(
            Curve(points_m=np.array([[0.0, -2.0], [5.0, -2.0], [15.0, -4.0], [20.0, -4.0]])),
            Curve(points_m=np.array([[15.0, -6.0], [20.0, -6.0]])),
            Curve(points_m=np.array([[8.0, -9.0], [9.0, -10.0], [8.0, -11.0]]), closed=True),
        ),
        verticals_m=np.zeros((0, 2)),
        deepest_elevation_m=-11.0,
    )
    np.testing.assert_array_equal(
        half_space_top(bounds),
        [[0.0, -2.0], [5.0, -2.0], [15.0, -4.0], [15.0, -6.0], [20.0, -6.0], [20.0, 0.0],
         [25.0, 0.0]],
    )  # fmt: skip


@pytest.mark.parametrize("ground", [NO_DENSITIES, _fault().replace(left=NO_DENSITIES)])
def test_a_ground_without_densities_has_no_boundaries(ground: object) -> None:
    with pytest.raises(ValueError, match="no densities"):
        boundaries(ground, 0.0, 10.0)  # pyright: ignore[reportArgumentType]


def test_the_region_of_a_point_is_the_layer_of_its_column_holding_it() -> None:
    points = _points((3.0, -1.0), (3.0, -3.0), (3.0, -10.0), (3.0, 0.5))
    np.testing.assert_array_equal(region_indices(THREE, points), [0, 1, 2, 0])
    fault = region_indices(_fault(), _points((5.0, -1.0), (5.0, -3.0), (20.0, -1.0), (20.0, -6.0)))
    np.testing.assert_array_equal(fault, [0, 1, 2, 3])  # a side's layers after the other's
    channel = _fault(LateralChange.CHANNEL, 18.3)
    np.testing.assert_array_equal(
        region_indices(channel, _points((5.0, -1.0), (15.0, -1.0), (25.0, -1.0))), [0, 2, 0]
    )


def test_the_region_of_a_point_of_a_section_is_a_layer_of_its_nearest_column() -> None:
    section = VelocitySection(
        models=(
            THIN.replace(position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0)),
            THICKER.replace(position=Coordinate(x_m=20.0, y_m=0.0, z_m=3.0)),
        )
    )
    found = region_indices(section, _points((2.0, -1.0), (2.0, -3.0), (15.0, 1.0), (15.0, -3.0)))
    np.testing.assert_array_equal(found, [0, 1, 2, 3])
    assert region_indices(section, _points((15.0, 3.0)))[0] == 2  # from the surface 3 m up


def test_a_regions_material_is_its_layers_and_a_variations_factor_there() -> None:
    found = region_properties(THREE, 1, _points((0.0, -3.0), (4.0, -3.0)), NO_CENTRES)
    np.testing.assert_array_equal(found, [[120.0, 120.0], [300.0, 300.0], [1_700.0, 1_700.0]])
    ground = LineGround.model_validate(
        json.loads((DATA / "drawn_line_grounds.json").read_text(encoding="utf-8"))["varying"]
    )
    x_m = np.array([3.0, 11.0, 29.0])
    for layer in range(ground.left.layer_count):
        found = region_properties(
            ground, layer, np.column_stack((x_m, np.full(3, -1.0))), NO_CENTRES
        )
        for i, x in enumerate(x_m):
            column = ground.column(float(x))
            np.testing.assert_allclose(
                found[:, i],
                [
                    column.shear_velocities_m_per_s[layer],
                    column.compressional_velocities_m_per_s[layer],
                    column.densities_kg_per_m3[layer],  # pyright: ignore[reportOptionalSubscript]
                ],
                rtol=1e-12,
            )


def test_a_grids_cell_is_the_nearest_columns_by_its_elevation() -> None:
    grid = ground_grid(THIN, np.arange(0.0, 21.0), 0.25, 8.0)
    found = cell_properties(grid, _points((3.2, -1.0), (3.2, -5.0), (7.9, -1.99), (7.9, -2.01)))
    np.testing.assert_array_equal(found[0], [150.0, 450.0, 150.0, 450.0])
    np.testing.assert_array_equal(found[2], [1_800.0, 2_000.0, 1_800.0, 2_000.0])
    above = cell_properties(grid, _points((3.2, 4.0)))  # above the ground: its first cell
    np.testing.assert_array_equal(above[:, 0], [150.0, 300.0, 1_800.0])
    assert np.isfinite(filled_cells(grid)).all()
    assert deepest_change(grid) == pytest.approx(-2.0, abs=0.25)


def test_a_grid_without_densities_is_no_raster() -> None:
    grid = ground_grid(THIN, np.arange(0.0, 5.0), 0.25, 4.0).replace(densities_kg_per_m3=None)
    with pytest.raises(ValueError, match="densities"):
        filled_cells(grid)
