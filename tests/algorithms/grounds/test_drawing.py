"""A drawn section read (algorithms.grounds.drawing): its interfaces as drawn (between layers, the
surface, the water table; outlines, circles, ellipses and rectangles), each column exact (the
interfaces' depths there, the shapes' crossings over them, a soil cut finely), its picture of cells,
and the drawing as a ground."""

import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from layered_grounds import layered

from sigpipe.algorithms.grounds.drawing.columns import (
    SOIL_COLUMNS_PER_CELL,
    column_positions_m,
    drawn_column,
    drawn_columns,
    soil_values,
    water_table_needed,
)
from sigpipe.algorithms.grounds.drawing.ground import drawn_ground
from sigpipe.algorithms.grounds.drawing.interfaces import (
    INTERFACE_SAMPLE_STEP_IN_CELLS,
    axes,
    axis_counts,
    drawn_depths_m,
    drawn_points_m,
    holds_points,
    interface_depths_m,
    sample_step_m,
    shape_intervals_m,
)
from sigpipe.algorithms.grounds.drawing.picture import (
    MAX_WATER_TABLE_SLOPE_RATIO,
    background_cells,
    background_ground,
    cell_owners,
    cells_grid,
    check_water_table,
    empty_cells,
    owners,
    painted,
)
from sigpipe.algorithms.grounds.rock_physics import rock_physics
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.objects.coordinate import POSITION_MARGIN_M, Coordinate
from sigpipe.objects.grounds.drawing import (
    AnyShape,
    Circle,
    Drawing,
    Ellipse,
    Interface,
    Layer,
    Outline,
    Rectangle,
    WaterTable,
)
from sigpipe.objects.grounds.ground import GridFile
from sigpipe.objects.grounds.petro_model import SOILS, PetroModel, Soil, SoilProperties, SoilType
from sigpipe.objects.grounds.velocity_model import Elastic

LAYERS = layered(
    thicknesses_m=(2.0, 3.5, 1_000.0),
    shear_velocities_m_per_s=(150.0, 250.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 500.0, 900.0),
    densities_kg_per_m3=(1_800.0, 1_900.0, 2_000.0),
)
VALUES: dict[str, Any] = {
    "material": Elastic(
        shear_velocity_m_per_s=100.0,
        compressional_velocity_m_per_s=200.0,
        density_kg_per_m3=1_700.0,
    )
}
# A soil of its own: a sand of more silt and pores than sigpipe's.
OWN = SoilProperties(sand_fraction=0.7, clay_fraction=0.05, porosity=0.45, van_genuchten_alpha_per_m=9.0,
                     van_genuchten_n=2.1, residual_water_content=0.05)  # fmt: skip


def _elastic(shear_velocity_m_per_s: float) -> Elastic:
    return Elastic(
        shear_velocity_m_per_s=shear_velocity_m_per_s,
        compressional_velocity_m_per_s=2 * shear_velocity_m_per_s,
        density_kg_per_m3=1_800.0,
    )


def _layer(name: str, shear_velocity_m_per_s: float) -> Layer:
    return Layer(name=name, material=_elastic(shear_velocity_m_per_s))


def _flat(*depths_m: float) -> tuple[Interface, ...]:
    return tuple(Interface(points_m=((0.0, depth_m),)) for depth_m in depths_m)


ROCK = _layer("rock", 450.0)
SQUARE = Outline(name="lens", points_m=((2.0, 1.0), (6.0, 1.0), (6.0, 3.0), (2.0, 3.0)), **VALUES)
SECTION = Drawing(span_m=(0.0, 10.0), depth_m=5.0, cell_m=(0.5, 0.25), layers=(ROCK,))
# Two layers over the rock: 150 m/s down to 2 m, 250 m/s down to 3.5 m.
LAYERED = SECTION.replace(
    interfaces=_flat(2.0, 3.5), layers=(_layer("top", 150.0), _layer("middle", 250.0), ROCK)
)


def _held(shape: AnyShape, x_m: float, depth_m: float) -> bool:
    return bool(holds_points(shape, SECTION, np.array([x_m]), np.array([depth_m]))[0])


def _area(polygon: np.ndarray) -> float:
    x, z = polygon.T
    return 0.5 * abs(float(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))))


# The interfaces as drawn.


def test_an_interface_is_flat_past_its_points() -> None:
    interface = Interface(points_m=((2.0, 2.0), (8.0, 4.0)))
    np.testing.assert_allclose(
        drawn_depths_m(interface, np.array([-5.0, 2.0, 5.0, 8.0, 20.0])), [2.0, 2.0, 3.0, 4.0, 4.0]
    )


def test_a_straight_interface_is_its_polyline_across_the_section() -> None:
    interface = Interface(points_m=((2.0, 2.0), (4.0, 4.5), (8.0, 1.0)))
    assert drawn_points_m(interface, SECTION).tolist() == [
        [0.0, 2.0], [2.0, 2.0], [4.0, 4.5], [8.0, 1.0], [10.0, 1.0]
    ]  # fmt: skip


def test_a_smooth_interface_passes_through_its_points_without_overshoot() -> None:
    points_m = ((0.0, 2.0), (4.0, 4.5), (8.0, 4.5), (10.0, 1.0))
    drawn = drawn_points_m(Interface(points_m=points_m, smooth=True), SECTION)
    for x_m, depth_m in points_m:
        assert depth_m in drawn[drawn[:, 0] == x_m, 1]
    between = drawn[(drawn[:, 0] >= 4.0) & (drawn[:, 0] <= 8.0), 1]
    np.testing.assert_allclose(between, 4.5)  # flat between equal points: no bulge
    falling = drawn[drawn[:, 0] >= 8.0, 1]
    assert (np.diff(falling) <= 0).all() and falling.min() >= 1.0  # monotone, within its points
    assert np.diff(drawn[:, 0]).max() <= sample_step_m(SECTION) + 1e-12
    assert sample_step_m(SECTION) == INTERFACE_SAMPLE_STEP_IN_CELLS * min(SECTION.cell_m)


def test_an_outline_holds_its_inside() -> None:
    assert _held(SQUARE, 4.0, 2.0)
    assert not _held(SQUARE, 1.0, 2.0) and not _held(SQUARE, 7.0, 2.0)
    assert not _held(SQUARE, 4.0, 0.5) and not _held(SQUARE, 4.0, 3.5)
    assert _held(SQUARE, 2.0, 1.0) and not _held(SQUARE, 6.0, 3.0)  # top-left in, bottom-right out


def test_a_smooth_outline_closes_through_its_points() -> None:
    diamond = ((5.0, 1.0), (7.0, 2.5), (5.0, 4.0), (3.0, 2.5))
    smooth = Outline(name="lens", points_m=diamond, smooth=True, **VALUES)
    drawn = drawn_points_m(smooth, SECTION)
    for point in diamond:
        assert np.hypot(*(drawn - point).T).min() < 1e-12
    steps = np.hypot(*np.diff(np.vstack((drawn, drawn[:1])), axis=0).T)
    step = sample_step_m(SECTION)
    assert step * 0.4 < steps.min() and steps.max() <= step + 1e-12  # closed, a step apart
    straight = Outline(name="lens", points_m=diamond, **VALUES)
    assert _area(drawn) > _area(drawn_points_m(straight, SECTION))  # rounded out, past its corners
    assert _held(smooth, 5.0, 2.5) and _held(smooth, 6.2, 1.7) and not _held(straight, 6.2, 1.7)


def test_a_circle_holds_its_inside() -> None:
    circle = Circle(name="cavity", center_m=(5.0, 2.5), radius_m=1.5, **VALUES)
    assert _held(circle, 5.0, 2.5) and _held(circle, 6.4, 2.5) and _held(circle, 5.0, 1.1)
    assert not _held(circle, 6.6, 2.5) and not _held(circle, 6.1, 3.6)
    drawn = drawn_points_m(circle, SECTION)
    np.testing.assert_allclose(np.hypot(*(drawn - (5.0, 2.5)).T), 1.5)


def test_a_turned_ellipse_holds_its_inside() -> None:
    ellipse = Ellipse(
        name="lens", center_m=(5.0, 2.5), radii_m=(3.0, 1.0), angle_degrees=30.0, **VALUES
    )
    turn = math.radians(30.0)
    along = (5.0 + 2.5 * math.cos(turn), 2.5 + 2.5 * math.sin(turn))  # down its long axis, turned
    assert _held(ellipse, *along) and _held(ellipse, 5.0, 2.5)
    assert not _held(ellipse, 5.0 + 2.5 * math.cos(turn), 2.5 - 2.5 * math.sin(turn))


def test_a_turned_rectangle_holds_its_inside() -> None:
    upright = Rectangle(
        name="wall", center_m=(5.0, 2.5), size_m=(4.0, 1.0), angle_degrees=90.0, **VALUES
    )
    assert _held(upright, 5.0, 4.2) and _held(upright, 5.4, 2.5)
    assert not _held(upright, 6.8, 2.5) and not _held(upright, 5.0, 4.6)
    flat = upright.replace(angle_degrees=0.0)
    assert drawn_points_m(flat, SECTION).tolist() == [
        [3.0, 2.0],
        [7.0, 2.0],
        [7.0, 3.0],
        [3.0, 3.0],
    ]


def test_a_shape_holds_a_vertical_between_its_crossings() -> None:
    cup = Outline(
        name="cup", points_m=((2.0, 1.0), (3.0, 1.0), (3.0, 3.0), (7.0, 3.0), (7.0, 1.0),
                              (8.0, 1.0), (8.0, 4.0), (2.0, 4.0)), **VALUES
    )  # fmt: skip
    np.testing.assert_allclose(shape_intervals_m(cup, SECTION, 2.5), [[1.0, 4.0]])
    np.testing.assert_allclose(shape_intervals_m(cup, SECTION, 5.0), [[3.0, 4.0]])
    assert shape_intervals_m(cup, SECTION, 9.0).shape == (0, 2)
    depths_m = np.arange(0.0, 5.0, 0.1)
    for x_m in (2.0, 2.5, 5.0, 7.5):
        intervals = shape_intervals_m(cup, SECTION, x_m)
        inside = (depths_m[:, None] >= intervals[:, 0]) & (depths_m[:, None] < intervals[:, 1])
        np.testing.assert_array_equal(
            inside.any(axis=1), holds_points(cup, SECTION, np.full(depths_m.size, x_m), depths_m)
        )


def test_an_interface_lies_on_the_one_over_it_where_it_is_drawn_higher() -> None:
    hill = Interface(points_m=((0.0, 2.0), (5.0, 1.0), (10.0, 2.0)))
    crossing = (Interface(points_m=((0.0, 1.5),)),
                Interface(points_m=((0.0, 3.0), (10.0, 1.0))))  # fmt: skip
    drawing = SECTION.replace(surface=hill, interfaces=crossing,
                              layers=(_layer("a", 150.0), _layer("b", 250.0), ROCK))  # fmt: skip
    found = interface_depths_m(drawing, np.array([1.0, 5.0, 8.0]))
    np.testing.assert_allclose(found, [[1.8, 1.5, 1.6], [2.8, 2.0, 1.6]])  # on the surface, on 1


# The picture: each cell its centre's material (the first shape holding it, else its layer).


def test_a_drawing_s_axes_are_counted_without_building_them() -> None:
    # As many as its axes hold; a drawing too big to build them counted all the same.
    for drawing in (LAYERED, SECTION, SECTION.replace(span_m=(0.0, 10.3), depth_m=4.7)):
        positions_m, elevations_m = axes(drawing)
        assert axis_counts(drawing) == (positions_m.size, elevations_m.size)
    assert axis_counts(SECTION.replace(depth_m=1e12)) == (21, 4_000_000_000_000)


def test_the_layers_lie_between_the_interfaces_and_the_first_shape_on_top() -> None:
    positions_m, elevations_m = axes(LAYERED)
    shear_velocities_m_per_s = painted(LAYERED, None)[0]
    centers_m = -elevations_m + LAYERED.cell_m[1] / 2
    np.testing.assert_array_equal(shear_velocities_m_per_s[:, centers_m < 2.0], 150.0)
    np.testing.assert_array_equal(
        shear_velocities_m_per_s[:, (centers_m >= 2.0) & (centers_m < 3.5)], 250.0
    )
    np.testing.assert_array_equal(shear_velocities_m_per_s[:, centers_m >= 3.5], 450.0)
    assert positions_m[0] == 0.0 and positions_m[-1] == 10.0 and elevations_m[-1] == -4.75
    lower = SQUARE.replace(name="lower", points_m=((4.0, 2.0), (8.0, 2.0), (8.0, 4.0), (4.0, 4.0)),
                           material=_elastic(600.0))  # fmt: skip
    found = owners(
        LAYERED.replace(shapes=(SQUARE, lower)),
        np.array([[5.0], [7.0], [9.0]]),
        np.array([2.5, 1.0]),
    )
    np.testing.assert_array_equal(found, [[0, 0], [1, 2], [3, 2]])  # the shapes, then the layers


def test_shapes_cover_the_background(tmp_path: Path) -> None:
    positions_m, elevations_m = axes(SECTION)
    ground_grid(LAYERS, positions_m[::2], 0.25, 5.0).save(tmp_path / "under.hdf5")
    drawing = SECTION.replace(
        layers=(), background=GridFile(path=Path("under.hdf5")), shapes=(SQUARE,)
    )
    under = background_cells(drawing, background_ground(drawing, tmp_path))
    assert under is not None
    cells = painted(drawing, under)
    centers_m = -elevations_m + drawing.cell_m[1] / 2
    x_m, depths_m = np.meshgrid(positions_m, centers_m, indexing="ij")
    inside = holds_points(SQUARE, drawing, x_m.ravel(), depths_m.ravel()).reshape(x_m.shape)
    held = cells[:, inside]
    np.testing.assert_array_equal(held, np.broadcast_to([[100.0], [200.0], [1_700.0]], held.shape))
    np.testing.assert_array_equal(cells[:, ~inside], under[:, ~inside])
    np.testing.assert_array_equal(
        under[0, 0], LAYERS.column(0.0).sample_shear_velocities(elevations_m)
    )
    np.testing.assert_array_equal(owners(drawing, np.array([4.0]), np.array([0.5])), [-1])


def test_a_background_without_densities_is_refused(tmp_path: Path) -> None:
    positions_m, _ = axes(SECTION)
    ground_grid(LAYERS.replace(densities_kg_per_m3=None), positions_m[::2], 0.25, 5.0).save(
        tmp_path / "under.hdf5"
    )
    drawing = SECTION.replace(layers=(), background=GridFile(path=Path("under.hdf5")))

    with pytest.raises(ValueError, match="no densities"):
        background_cells(drawing, background_ground(drawing, tmp_path))


def test_an_empty_cell_is_refused_by_the_grid(tmp_path: Path) -> None:
    # A background whose ground lies 2 m under the drawing's top leaves the cells above it empty.
    positions_m, elevations_m = axes(SECTION)
    sunken = LAYERS.replace(position=Coordinate(x_m=0.0, y_m=0.0, z_m=-2.0))
    ground_grid(sunken, positions_m, 0.25, 5.0).save(tmp_path / "under.hdf5")
    drawing = SECTION.replace(layers=(), background=GridFile(path=Path("under.hdf5")))
    cells = painted(drawing, background_cells(drawing, background_ground(drawing, tmp_path)))
    assert np.isnan(cells[0][:, -elevations_m < 2.0]).all()
    with pytest.raises(
        ValueError,
        match=r"^168 grid cells have no ground \(x 0 to 10 m, depth 0 to 1\.75 m\)\. Cover them with a shape\.$",
    ):
        cells_grid(drawing, cells)
    with pytest.raises(ValueError, match="have no ground"):
        drawn_ground(drawing, tmp_path)


# A hill: its feet 2 m down the section's top, its top 1 m down, straight between.
HILL = Interface(points_m=((0.0, 2.0), (5.0, 1.0), (10.0, 2.0)))


def test_the_cells_above_the_surface_are_air_not_empty() -> None:
    drawing = SECTION.replace(surface=HILL)
    positions_m, elevations_m = axes(drawing)
    surface_m = np.interp(positions_m, [0.0, 5.0, 10.0], [2.0, 1.0, 2.0])
    air = -elevations_m[None, :] < surface_m[:, None]  # a sample on the surface holds ground
    cells = painted(drawing, None)
    assert np.isnan(cells[:, air]).all() and not np.isnan(cells[:, ~air]).any()
    assert empty_cells(drawing, cells) is None
    grid = cells_grid(drawing, cells)
    np.testing.assert_allclose(grid.ground_elevations_m, -surface_m)  # each column's ground
    assert grid.column(5.0).position.z_m == pytest.approx(-1.0)
    np.testing.assert_allclose(drawn_points_m(HILL, drawing), [(0.0, 2.0), (5.0, 1.0), (10.0, 2.0)])


# Soils, by sigpipe's rock physics of a soil column (rock_physics).
# Sand of 9 contacts a grain, 30 % of them non-slipping.
SAND = Soil(soil=SoilType.SAND, coordination_number=9.0, non_slipping_fraction=0.3)
SANDY = SECTION.replace(
    layers=(Layer(name="sand", material=SAND),), water_table=WaterTable(points_m=((0.0, 2.0),))
)


def _rock_physics(
    thickness_m: float,
    water_table_depth_m: float,
    soil: SoilProperties = SOILS[SoilType.SAND],
    coordination_number: float = 9,
    non_slipping_fraction: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """The rock physics of a column of `soil` (sand by default) `thickness_m` deep under
    its surface: its depths (m) and its Vs, Vp and density there."""
    column = PetroModel(
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        thicknesses_m=np.array([thickness_m]),
        soils=(soil,),
        coordination_numbers=np.array([coordination_number]),
        non_slipping_fractions=np.array([non_slipping_fraction]),
        water_table_depth_m=water_table_depth_m,
    )
    found = rock_physics(column)
    return found.depths_m, np.stack(
        (
            found.shear_velocities_m_per_s,
            found.compressional_velocities_m_per_s,
            found.bulk_densities_kg_per_m3,
        )
    )


def _at(depths_m: np.ndarray, physics: np.ndarray, under_m: np.ndarray) -> np.ndarray:
    """`physics` (3, depths) at the depths `under_m` (m)."""
    return np.stack([np.interp(under_m, depths_m, values) for values in physics])


def test_a_soil_takes_its_rock_physics_under_the_water_table() -> None:
    _, elevations_m = axes(SANDY)
    centers_m = -elevations_m + SANDY.cell_m[1] / 2  # each cell's middle
    cells = painted(SANDY, None)

    expected = _at(*_rock_physics(5.0, 2.0), centers_m)
    np.testing.assert_allclose(cells, np.broadcast_to(expected[:, None, :], cells.shape))
    wet = centers_m > 2.0
    assert (cells[1][:, wet] > 1_400.0).all() and (cells[1][:, ~wet] < 700.0).all()
    assert empty_cells(SANDY, cells) is None


@pytest.mark.parametrize(
    ("soil", "coordination_number", "non_slipping_fraction"),
    [(OWN, 9, 0.3), (SOILS[SoilType.LOAMY_SAND], 7, 0.3), (SOILS[SoilType.SAND], 9, 0.5)],
    ids=["its own properties", "one of the ten types", "its own non-slipping fraction"],
)
def test_a_soil_is_painted_as_the_rock_physics_gives_its_properties(
    soil: SoilProperties, coordination_number: int, non_slipping_fraction: float
) -> None:
    kind = next((name for name, preset in SOILS.items() if preset == soil), soil)
    material = Soil(
        soil=kind,
        coordination_number=coordination_number,
        non_slipping_fraction=non_slipping_fraction,
    )
    drawing = SANDY.replace(layers=(Layer(name="sand", material=material),))
    _, elevations_m = axes(drawing)
    cells = painted(drawing, None)
    expected = _at(
        *_rock_physics(5.0, 2.0, soil, coordination_number, non_slipping_fraction),
        -elevations_m + drawing.cell_m[1] / 2,
    )
    np.testing.assert_allclose(cells, np.broadcast_to(expected[:, None, :], cells.shape))
    assert not np.allclose(cells, painted(SANDY, None))  # not sigpipe's sand


def test_a_soil_of_its_types_own_properties_is_the_type() -> None:
    sand = Soil(soil=SOILS[SoilType.SAND], coordination_number=9.0, non_slipping_fraction=0.3)
    own = SANDY.replace(layers=(Layer(name="sand", material=sand),))
    np.testing.assert_array_equal(painted(own, None), painted(SANDY, None))
    assert (
        Soil.model_validate(
            {"soil": "sandyclayloam", "coordination_number": 9.0, "non_slipping_fraction": 0.3}
        ).properties
        == SOILS[SoilType.SANDY_CLAY_LOAM]
    )


def test_each_soil_column_stands_under_its_own_surface_and_water_table() -> None:
    drawing = SANDY.replace(surface=Interface(points_m=((0.0, 0.5), (10.0, 1.0))),
                            water_table=WaterTable(points_m=((0.0, 1.5), (10.0, 2.5))))  # fmt: skip
    positions_m, elevations_m = axes(drawing)
    cells = painted(drawing, None)
    for i in (0, positions_m.size // 2, positions_m.size - 1):
        top_m = float(np.interp(positions_m[i], [0.0, 10.0], [0.5, 1.0]))
        table_m = float(np.interp(positions_m[i], [0.0, 10.0], [1.5, 2.5]))
        ground = -elevations_m >= top_m
        under_m = -elevations_m[ground] + drawing.cell_m[1] / 2 - top_m
        expected = _at(*_rock_physics(5.0 - top_m, table_m - top_m), under_m)
        np.testing.assert_allclose(cells[:, i, ground], expected)


def test_a_water_table_under_the_soils_leaves_them_dry_down_to_their_bottom() -> None:
    rock = Layer(
        name="rock",
        material=Elastic(
            shear_velocity_m_per_s=500.0,
            compressional_velocity_m_per_s=1_200.0,
            density_kg_per_m3=2_100.0,
        ),
    )
    drawing = SANDY.replace(interfaces=_flat(3.0), layers=(Layer(name="sand", material=SAND), rock),
                            water_table=WaterTable(points_m=((0.0, 4.0),)))  # fmt: skip
    _, elevations_m = axes(drawing)
    centers_m = -elevations_m + drawing.cell_m[1] / 2
    cells = painted(drawing, None)
    sand = centers_m < 3.0
    expected = _at(*_rock_physics(5.0, 4.0), centers_m[sand])
    np.testing.assert_allclose(
        cells[:, :, sand], np.broadcast_to(expected[:, None, :], cells[:, :, sand].shape)
    )
    # The rock, wet or dry, keeps the values drawn: an elastic material is dry whatever its depth.
    np.testing.assert_array_equal(cells[1][:, ~sand], 1_200.0)
    np.testing.assert_array_equal(cells[0][:, ~sand], 500.0)
    np.testing.assert_array_equal(cells[2][:, ~sand], 2_100.0)


STONE = Rectangle(
    name="stone",
    center_m=(5.0, 3.0),
    size_m=(2.0, 1.0),
    material=Elastic(
        shear_velocity_m_per_s=800.0,
        compressional_velocity_m_per_s=1_600.0,
        density_kg_per_m3=2_300.0,
    ),
)
# The sand down to 3 m, over the rock.
SAND_ON_ROCK = SANDY.replace(
    interfaces=_flat(3.0), layers=(Layer(name="sand", material=SAND), ROCK)
)


def test_an_elastic_shape_on_the_rock_keeps_its_values_and_the_soil_round_it_its_own() -> None:
    # The stone rests on the rock, half in the sand: no soil under it, the sand over it and round
    # it weighed by the sand over it alone, as without the stone.
    positions_m, elevations_m = axes(SAND_ON_ROCK)
    x_m, depths_m = np.meshgrid(positions_m, -elevations_m + SANDY.cell_m[1] / 2, indexing="ij")
    inside = holds_points(STONE, SAND_ON_ROCK, x_m.ravel(), depths_m.ravel()).reshape(x_m.shape)
    alone = painted(SAND_ON_ROCK, None)
    with_stone = painted(SAND_ON_ROCK.replace(shapes=(STONE,)), None)
    assert inside.any()
    np.testing.assert_array_equal(
        with_stone[:, inside].T, [[800.0, 1_600.0, 2_300.0]] * int(inside.sum())
    )
    np.testing.assert_allclose(with_stone[:, ~inside], alone[:, ~inside], rtol=1e-12)


@pytest.mark.parametrize(
    ("changes", "over", "soil"),
    [
        pytest.param({"interfaces": _flat(2.0), "layers": (ROCK, Layer(name="sand", material=SAND))},
                     "'rock'", "'sand'", id="an elastic layer over a soil's"),
        pytest.param({"shapes": (STONE,)}, "'stone'", "'sand'", id="an elastic shape in a soil"),
        pytest.param({"interfaces": _flat(2.0), "layers": (Layer(name="sand", material=SAND), ROCK),
                      "shapes": (Circle(name="lens", center_m=(5.0, 3.5), radius_m=0.8,
                                        material=SAND),)},
                     "'rock'", "'lens'", id="a soil shape in the rock"),
    ],
)  # fmt: skip
def test_anything_elastic_over_a_soil_is_refused(
    changes: dict[str, Any], over: str, soil: str
) -> None:
    # The soils' rock physics weighs a soil by the soils over it alone: soils lie on top, elastic
    # below, down every column.
    drawing = SANDY.replace(**changes)
    said = rf"At x = [\d.]+ m, {over} lies over the soil {soil}\. Soils must lie on top"
    with pytest.raises(ValueError, match=said):
        painted(drawing, None)
    with pytest.raises(ValueError, match=said):
        drawn_column(drawing, 5.0, None)


def test_a_soil_shape_under_the_background_is_refused(tmp_path: Path) -> None:
    positions_m, _ = axes(SECTION)
    ground_grid(LAYERS, positions_m[::2], 0.25, 5.0).save(tmp_path / "under.hdf5")
    lens = Circle(name="lens", center_m=(5.0, 2.5), radius_m=0.8, material=SAND)
    drawing = SANDY.replace(layers=(), background=GridFile(path=Path("under.hdf5")), shapes=(lens,))
    under = background_cells(drawing, background_ground(drawing, tmp_path))
    with pytest.raises(
        ValueError,
        match=r"At x = [\d.]+ m, the background lies over the soil 'lens'\. Soils must lie on top",
    ):
        painted(drawing, under)


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        pytest.param({"surface": Interface(points_m=((0.0, 1.0),)),
                      "water_table": WaterTable(points_m=((0.0, 2.0), (10.0, 0.8)))},
                     "under the surface", id="a table above the surface"),
        pytest.param({"water_table": WaterTable(points_m=((0.0, 1.0), (2.0, 1.6)))}, "1 in 4",
                     id="a table steeper than 1 in 4"),
        pytest.param({"water_table": WaterTable(points_m=((0.0, 1.0), (4.0, 2.0), (8.0, 1.0)),
                                                smooth=True)}, "1 in 4",
                     id="a smooth table steeper between its points"),
    ],
)  # fmt: skip
def test_a_water_table_that_is_not_physical_is_refused(changes: dict[str, Any], said: str) -> None:
    drawing = SANDY.replace(**changes)

    with pytest.raises(ValueError, match=said):
        check_water_table(drawing)
    with pytest.raises(ValueError, match=said):
        painted(drawing, None)


def test_a_water_table_of_1_in_4_is_drawn() -> None:
    assert MAX_WATER_TABLE_SLOPE_RATIO == 0.25


WAITING = r"The drawing has no water table, but soils \({}\) get their velocities from it\. Draw a water table\."


def test_each_cell_is_held_by_what_holds_its_centre() -> None:
    # The sand (layer 0) over 3 m, the rock (layer 1) under; a stone (shape 0) on the rock, half in
    # the sand, holds its own cells, the layers counted after it.
    _, elevations_m = axes(SAND_ON_ROCK)
    centers_m = -elevations_m + SAND_ON_ROCK.cell_m[1] / 2
    held = cell_owners(SAND_ON_ROCK)
    assert (held[:, centers_m < 3.0] == 0).all() and (held[:, centers_m > 3.0] == 1).all()
    stoned = SAND_ON_ROCK.replace(shapes=(STONE,))
    positions_m, _ = axes(stoned)
    x_m, depths_m = np.meshgrid(positions_m, centers_m, indexing="ij")
    inside = holds_points(STONE, stoned, x_m.ravel(), depths_m.ravel()).reshape(x_m.shape)
    held = cell_owners(stoned)
    assert inside.any() and (held[inside] == 0).all()
    assert set(np.unique(held[~inside]).tolist()) == {1, 2}


def test_soils_without_a_water_table_hold_no_velocities_until_it_is_drawn(tmp_path: Path) -> None:
    # A drawing still being drawn: its soils' cells empty (not known yet), the rock's its own;
    # what needs the soils' velocities refused, saying what to draw.
    drawing = SAND_ON_ROCK.replace(water_table=None)
    _, elevations_m = axes(drawing)
    sand = -elevations_m + drawing.cell_m[1] / 2 < 3.0
    cells = painted(drawing, None)
    assert np.isnan(cells[:, :, sand]).all()
    np.testing.assert_array_equal(cells[0][:, ~sand], 450.0)
    said = WAITING.format("sand")
    assert water_table_needed(drawing) == empty_cells(drawing, cells)
    assert re.fullmatch(said, empty_cells(drawing, cells) or "")
    with pytest.raises(ValueError, match=said):
        drawn_ground(drawing, tmp_path)
    with pytest.raises(ValueError, match=said):
        drawn_column(drawing, 5.0, None)
    assert water_table_needed(SAND_ON_ROCK) is None and water_table_needed(SECTION) is None
    lens = Circle(name="lens", center_m=(5.0, 0.0), radius_m=1.0, material=SAND)
    both = drawing.replace(shapes=(lens,))
    assert re.fullmatch(WAITING.format("sand, lens"), water_table_needed(both) or "")


def test_a_soil_shape_over_the_background_waits_for_the_water_table(tmp_path: Path) -> None:
    # Its cells its own, not known yet: empty, the background's values not kept under it.
    positions_m, elevations_m = axes(SECTION)
    ground_grid(LAYERS, positions_m[::2], 0.25, 5.0).save(tmp_path / "under.hdf5")
    lens = Circle(name="lens", center_m=(5.0, 0.0), radius_m=1.0, material=SAND)
    drawing = SECTION.replace(
        layers=(), background=GridFile(path=Path("under.hdf5")), shapes=(lens,)
    )
    under = background_cells(drawing, background_ground(drawing, tmp_path))
    assert under is not None
    cells = painted(drawing, under)
    centers_m = -elevations_m + drawing.cell_m[1] / 2
    x_m, depths_m = np.meshgrid(positions_m, centers_m, indexing="ij")
    inside = holds_points(lens, drawing, x_m.ravel(), depths_m.ravel()).reshape(x_m.shape)
    assert inside.any() and np.isnan(cells[:, inside]).all()
    np.testing.assert_array_equal(cells[:, ~inside], under[:, ~inside])
    assert re.fullmatch(WAITING.format("lens"), empty_cells(drawing, cells) or "")
    drawing = SANDY.replace(water_table=WaterTable(points_m=((0.0, 1.0), (4.0, 2.0))))
    check_water_table(drawing)
    assert not np.isnan(painted(drawing, None)).any()
    check_water_table(SECTION)  # none, nothing to check


# Each column exact: the interfaces' depths there, the shapes' crossings over the layers.


def test_a_drawings_columns_read_at_once_are_each_read_alone() -> None:
    lens = Circle(name="lens", center_m=(5.0, 2.0), radius_m=1.2, material=SAND)
    drawing = SANDY.replace(
        surface=Interface(points_m=((0.0, 0.5), (10.0, 0.0)), smooth=True), shapes=(lens,)
    )
    positions_m = np.array([-1.0, 0.0, 3.3, 4.2, 5.0, 6.1, 10.0, 11.0])
    together = drawn_columns(drawing, positions_m, [None] * positions_m.size)
    assert together == tuple(drawn_column(drawing, x_m, None) for x_m in positions_m.tolist())


def test_an_exact_column_holds_the_interfaces_depths() -> None:
    sloping = (Interface(points_m=((0.0, 1.0), (10.0, 3.0))),
               Interface(points_m=((0.0, 2.5), (10.0, 4.5))))  # fmt: skip
    drawing = LAYERED.replace(interfaces=sloping)
    column = drawn_column(drawing, 4.0, None)
    np.testing.assert_allclose(column.depths_m[:2], [1.8, 3.3], atol=POSITION_MARGIN_M)
    np.testing.assert_array_equal(column.shear_velocities_m_per_s, [150.0, 250.0, 450.0])
    assert column.thicknesses_m[-1] == pytest.approx(5.0 - 3.3)  # the half-space down the model
    assert column.position == Coordinate(x_m=4.0, y_m=0.0, z_m=0.0)
    assert column.densities_kg_per_m3 is not None and column.shear_velocity_stds_m_per_s is None


def test_a_circle_in_a_column_is_its_crossings() -> None:
    lens = Circle(name="lens", center_m=(10.0, 5.0), radius_m=2.0, material=_elastic(900.0))
    drawing = Drawing(span_m=(0.0, 20.0), depth_m=10.0, cell_m=(0.5, 0.25),
                      layers=(_layer("half", 400.0),), shapes=(lens,))  # fmt: skip
    column = drawn_column(drawing, 10.0, None)
    np.testing.assert_array_equal(column.shear_velocities_m_per_s, [400.0, 900.0, 400.0])
    # the circle as drawn: its outline sampled every step, within its sagitta of the circle
    np.testing.assert_allclose(column.depths_m[:2], [3.0, 7.0], atol=1e-4)
    np.testing.assert_allclose(column.depths_m[:2], shape_intervals_m(lens, drawing, 10.0)[0])
    assert column.thicknesses_m[-1] == pytest.approx(3.0, abs=1e-4)  # down the model's bottom


def test_an_interface_drawn_above_the_one_over_it_pinches_its_layer() -> None:
    crossing = (Interface(points_m=((0.0, 2.0),)),
                Interface(points_m=((0.0, 3.0), (10.0, 1.0))))  # fmt: skip
    drawing = LAYERED.replace(interfaces=crossing)
    column = drawn_column(drawing, 8.0, None)
    assert (column.thicknesses_m[:-1] > 0).all()
    np.testing.assert_array_equal(column.shear_velocities_m_per_s, [150.0, 450.0])
    np.testing.assert_allclose(column.depths_m[:1], [2.0])
    on_a_hill = LAYERED.replace(surface=HILL, interfaces=_flat(1.5, 3.5))
    hill_column = drawn_column(on_a_hill, 1.0, None)  # the surface 1.8 m down: the top pinched out
    np.testing.assert_array_equal(hill_column.shear_velocities_m_per_s, [250.0, 450.0])
    assert hill_column.position.z_m == pytest.approx(-1.8)
    np.testing.assert_allclose(hill_column.depths_m[:1], [3.5 - 1.8])


def test_a_shape_past_the_frame_counts_inside_it_only() -> None:
    lens = Circle(name="lens", center_m=(5.0, 5.0), radius_m=1.5, **VALUES)
    column = drawn_column(SECTION.replace(shapes=(lens,)), 5.0, None)
    np.testing.assert_array_equal(column.shear_velocities_m_per_s, [450.0, 100.0, 450.0])
    np.testing.assert_allclose(column.depths_m, [3.5, 5.0, 5.0], atol=1e-4)  # the half-space below
    side = SECTION.replace(shapes=(lens.replace(center_m=(0.5, 2.0), radius_m=1.0),))
    assert drawn_column(side, -5.0, None) == drawn_column(side, 0.0, None).replace(
        position=Coordinate(x_m=-5.0, y_m=0.0, z_m=0.0)
    )
    to_the_end = SQUARE.replace(points_m=((8.0, 1.0), (10.0, 1.0), (10.0, 3.0), (8.0, 3.0)))
    np.testing.assert_array_equal(
        drawn_column(SECTION.replace(shapes=(to_the_end,)), 12.0, None).shear_velocities_m_per_s,
        [450.0, 100.0, 450.0],
    )  # a shape to the model's end side runs on past it


def test_a_soil_column_is_cut_every_sample_step() -> None:
    drawing = LAYERED.replace(interfaces=_flat(2.0), layers=(Layer(name="sand", material=SAND), ROCK),
                              water_table=WaterTable(points_m=((0.0, 1.0),)))  # fmt: skip
    column = drawn_column(drawing, 5.0, None)
    assert column.layer_count == 81
    np.testing.assert_allclose(column.thicknesses_m[:80], 0.025)
    middles_m = 0.025 * np.arange(80) + 0.0125
    expected = _at(*_rock_physics(2.0, 1.0), middles_m)
    np.testing.assert_allclose(column.shear_velocities_m_per_s[:80], expected[0])
    np.testing.assert_allclose(column.compressional_velocities_m_per_s[:80], expected[1])
    assert column.densities_kg_per_m3 is not None
    np.testing.assert_allclose(column.densities_kg_per_m3[:80], expected[2])
    assert column.shear_velocities_m_per_s[-1] == 450.0


def test_a_soil_half_space_is_its_rock_physics_at_the_models_bottom() -> None:
    column = drawn_column(SANDY, 5.0, None)
    assert column.layer_count == 201 and column.thicknesses_m[-1] == 0.0
    np.testing.assert_allclose(
        column.shear_velocities_m_per_s[-1], _at(*_rock_physics(5.0, 2.0), np.array([5.0]))[0]
    )


def test_the_picture_and_the_columns_read_one_soil() -> None:
    drawing = SANDY.replace(water_table=WaterTable(points_m=((0.0, 1.5), (10.0, 2.5))))
    positions_m, elevations_m = axes(drawing)
    cells = painted(drawing, None)
    centers_m = -elevations_m + drawing.cell_m[1] / 2
    for i in (0, 7, positions_m.size - 1):
        x_m = float(positions_m[i])
        np.testing.assert_allclose(
            cells[:, i, :], soil_values(drawing, np.full(centers_m.size, x_m), centers_m)
        )
        column = drawn_column(drawing, x_m, None)
        middles_m = column.depths_m[:-1] - column.thicknesses_m[:-1] / 2
        np.testing.assert_allclose(
            column.shear_velocities_m_per_s[:-1],
            soil_values(drawing, np.full(middles_m.size, x_m), middles_m)[0],
        )


def test_a_soil_is_read_in_columns_every_quarter_of_a_cell_across() -> None:
    # Its table sloping 1 in 10 (2 m down at x = 0, 2.0125 m 0.125 m on): 6 mm under the table
    # of the column at x = 0 (wet), 6 mm over the next's (its capillary fringe: far drier).
    assert SOIL_COLUMNS_PER_CELL == 4
    np.testing.assert_allclose(column_positions_m(SANDY), np.arange(0.0, 10.01, 0.125))
    sloping = SANDY.replace(water_table=WaterTable(points_m=((0.0, 2.0), (10.0, 3.0))))
    found = soil_values(sloping, np.array([0.05, 0.07]), np.array([2.006, 2.006]))
    assert found[1, 0] > 1_400.0 and found[1, 1] < 1_000.0
    nearest = soil_values(sloping, np.array([0.0, 0.125]), np.array([2.006, 2.006]))
    np.testing.assert_array_equal(found, nearest)


def test_a_background_column_is_the_backgrounds_under_the_shapes(tmp_path: Path) -> None:
    positions_m, elevations_m = axes(SECTION)
    ground_grid(LAYERS, positions_m, 0.25, 5.0).save(tmp_path / "under.hdf5")
    drawing = SECTION.replace(
        layers=(), background=GridFile(path=Path("under.hdf5")), shapes=(SQUARE,)
    )
    found = drawn_ground(drawing, tmp_path).column(4.0).sample_shear_velocities(elevations_m)
    inside = (-elevations_m >= 1.0) & (-elevations_m < 3.0)
    np.testing.assert_array_equal(found[inside], 100.0)
    np.testing.assert_array_equal(
        found[~inside], LAYERS.column(4.0).sample_shear_velocities(elevations_m)[~inside]
    )


# The drawing as a ground: its exact columns and its picture.


def test_a_drawing_is_a_ground_by_its_columns(tmp_path: Path) -> None:
    drawing = LAYERED.replace(surface=HILL, shapes=(SQUARE,))
    ground = drawn_ground(drawing, tmp_path)
    assert ground.drawing == drawing and ground.span_m == (0.0, 10.0)
    np.testing.assert_allclose(ground.columns.positions_m, column_positions_m(drawing))
    assert ground.column(3.0) == drawn_column(drawing, 3.0, None)
    assert ground.column(5.0).position.z_m == pytest.approx(-1.0)  # under the hill's top
    np.testing.assert_array_equal(
        ground.grid.shear_velocities_m_per_s,
        cells_grid(drawing, painted(drawing, None)).shear_velocities_m_per_s,
    )
    # A truth: no spread (None), never 0.
    assert ground.grid.shear_velocity_stds_m_per_s is None
    assert ground.column(5.0).shear_velocity_stds_m_per_s is None


def test_a_soil_drawing_is_a_ground_in_under_two_seconds(tmp_path: Path) -> None:
    clay = Soil(soil=SoilType.CLAY, coordination_number=8, non_slipping_fraction=0.3)
    drawing = Drawing(span_m=(0.0, 50.0), depth_m=20.0, cell_m=(0.5, 0.25),
                      interfaces=(Interface(points_m=((0.0, 4.0), (50.0, 6.0))),),
                      layers=(Layer(name="sand", material=SAND), Layer(name="clay", material=clay)),
                      shapes=(Circle(name="lens", center_m=(25.0, 8.0), radius_m=2.0, material=SAND),),
                      water_table=WaterTable(points_m=((0.0, 2.0), (50.0, 5.0))))  # fmt: skip
    start = time.perf_counter()
    ground = drawn_ground(drawing, tmp_path)
    assert time.perf_counter() - start < 2.0
    assert not np.isnan(ground.grid.shear_velocities_m_per_s).any()
    assert ground.columns.positions_m.size == 401
