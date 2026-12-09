"""A drawn section painted on a grid (algorithms.grounds.drawing): regions (layers and outlines,
straight or smooth; circles, ellipses and rectangles) in their order over a background, their
curves as drawn, the soils' rock physics under the water table, and the drawings a line begins
from."""

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from layered_grounds import layered

from sigpipe.algorithms.grounds.drawing import (
    CURVE_SAMPLE_STEP_IN_CELLS,
    MAX_WATER_TABLE_SLOPE_RATIO,
    axes,
    background_cells,
    blank,
    boundaries,
    cells_grid,
    check_water_table,
    drawn_curve,
    drawn_ground,
    empty_cells,
    from_drawing,
    from_layers,
    holds,
    holds_points,
    over_ground,
    painted,
    region_indices,
    region_properties,
    shapes_grid,
    soil_values,
)
from sigpipe.algorithms.grounds.rasters import cell_properties
from sigpipe.algorithms.grounds.rock_physics import rock_physics
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.drawing import (
    AnyRegion,
    Body,
    Circle,
    DrawingFile,
    DrawnGround,
    Ellipse,
    Layer,
    Rectangle,
    SectionCurve,
    Shapes,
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
RECEIVERS_M = tuple(float(x) for x in range(24))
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


def _layer(
    name: str,
    points_m: tuple[tuple[float, float], ...],
    shear_velocity_m_per_s: float,
    **more: Any,  # noqa: ANN401
) -> Layer:
    material = Elastic(
        shear_velocity_m_per_s=shear_velocity_m_per_s,
        compressional_velocity_m_per_s=2 * shear_velocity_m_per_s,
        density_kg_per_m3=1_800.0,
    )
    return Layer(name=name, points_m=points_m, material=material, **more)


SQUARE = Body(name="lens", points_m=((2.0, 1.0), (6.0, 1.0), (6.0, 3.0), (2.0, 3.0)), **VALUES)
SECTION = Shapes(span_m=(0.0, 10.0), depth_m=5.0, cell_m=(0.5, 0.25))


def _held(region: AnyRegion, x_m: float, depth_m: float) -> bool:
    return bool(holds(region, SECTION, np.array([x_m]), np.array([depth_m]))[0, 0])


def _area(polygon: np.ndarray) -> float:
    x, z = polygon.T
    return 0.5 * abs(float(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))))


def test_a_layer_holds_the_samples_above_its_base() -> None:
    layer = _layer("top", ((0.0, 2.0), (10.0, 4.0)), 150.0)
    assert _held(layer, 0.0, 1.9) and not _held(layer, 0.0, 2.0)  # on its base: below it
    assert _held(layer, 5.0, 2.9) and not _held(layer, 5.0, 3.0)
    assert _held(layer, 20.0, 3.9) and not _held(layer, 20.0, 4.0)  # flat past its ends
    assert _held(layer, -5.0, 1.9) and not _held(layer, -5.0, 2.1)


def test_a_straight_layer_is_its_polyline_across_the_section() -> None:
    layer = _layer("top", ((2.0, 2.0), (4.0, 5.0), (8.0, 1.0)), 150.0)
    drawn = drawn_curve(layer, SECTION)
    assert drawn.tolist() == [[0.0, 2.0], [2.0, 2.0], [4.0, 5.0], [8.0, 1.0], [10.0, 1.0]]
    assert _held(layer, 3.0, 3.4) and not _held(layer, 3.0, 3.5)


def test_a_smooth_layer_passes_through_its_points_without_overshoot() -> None:
    points_m = ((0.0, 2.0), (4.0, 5.0), (8.0, 5.0), (10.0, 1.0))
    drawn = drawn_curve(_layer("top", points_m, 150.0, smooth=True), SECTION)
    for x_m, depth_m in points_m:
        assert depth_m in drawn[drawn[:, 0] == x_m, 1]
    between = drawn[(drawn[:, 0] >= 4.0) & (drawn[:, 0] <= 8.0), 1]
    np.testing.assert_allclose(between, 5.0)  # flat between equal points: no bulge
    falling = drawn[drawn[:, 0] >= 8.0, 1]
    assert (np.diff(falling) <= 0).all() and falling.min() >= 1.0  # monotone, within its points
    assert np.diff(drawn[:, 0]).max() <= CURVE_SAMPLE_STEP_IN_CELLS * min(SECTION.cell_m) + 1e-12


def test_a_body_holds_its_inside() -> None:
    assert _held(SQUARE, 4.0, 2.0)
    assert not _held(SQUARE, 1.0, 2.0) and not _held(SQUARE, 7.0, 2.0)
    assert not _held(SQUARE, 4.0, 0.5) and not _held(SQUARE, 4.0, 3.5)
    assert _held(SQUARE, 2.0, 1.0) and not _held(SQUARE, 6.0, 3.0)  # top-left in, bottom-right out


def test_a_smooth_body_closes_through_its_points() -> None:
    diamond = ((5.0, 1.0), (7.0, 2.5), (5.0, 4.0), (3.0, 2.5))
    smooth = Body(name="lens", points_m=diamond, smooth=True, **VALUES)
    drawn = drawn_curve(smooth, SECTION)
    for point in diamond:
        assert np.hypot(*(drawn - point).T).min() < 1e-12
    steps = np.hypot(*np.diff(np.vstack((drawn, drawn[:1])), axis=0).T)
    step = CURVE_SAMPLE_STEP_IN_CELLS * min(SECTION.cell_m)
    assert step * 0.4 < steps.min() and steps.max() <= step + 1e-12  # closed, a step apart
    straight = Body(name="lens", points_m=diamond, **VALUES)
    assert _area(drawn) > _area(drawn_curve(straight, SECTION))  # rounded out, past its corners
    assert _held(smooth, 5.0, 2.5) and _held(smooth, 6.2, 1.7) and not _held(straight, 6.2, 1.7)


def test_a_circle_holds_its_inside() -> None:
    circle = Circle(name="cavity", center_m=(5.0, 2.5), radius_m=1.5, **VALUES)
    assert _held(circle, 5.0, 2.5) and _held(circle, 6.4, 2.5) and _held(circle, 5.0, 1.1)
    assert not _held(circle, 6.6, 2.5) and not _held(circle, 6.1, 3.6)
    drawn = drawn_curve(circle, SECTION)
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
    assert drawn_curve(flat, SECTION).tolist() == [[3.0, 2.0], [7.0, 2.0], [7.0, 3.0], [3.0, 3.0]]


def test_the_first_region_is_on_top() -> None:
    top, bottom = _layer("top", ((0.0, 2.0),), 150.0), _layer("bottom", ((0.0, 5.0),), 300.0)
    positions_m, elevations_m = axes(SECTION)
    shear_velocities_m_per_s = painted(SECTION.replace(regions=(top, bottom)), None)[0]
    np.testing.assert_array_equal(shear_velocities_m_per_s[:, -elevations_m < 2.0], 150.0)
    np.testing.assert_array_equal(shear_velocities_m_per_s[:, -elevations_m >= 2.0], 300.0)
    assert positions_m[0] == 0.0 and positions_m[-1] == 10.0 and elevations_m[-1] == -4.75
    hidden = painted(SECTION.replace(regions=(bottom, top)), None)[0]
    np.testing.assert_array_equal(hidden, 300.0)


def test_regions_cover_the_background(tmp_path: Path) -> None:
    positions_m, elevations_m = axes(SECTION)
    ground_grid(LAYERS, positions_m[::2], 0.25, 5.0).save(tmp_path / "under.hdf5")
    shapes = SECTION.replace(background=GridFile(path=Path("under.hdf5")), regions=(SQUARE,))
    under = background_cells(shapes, tmp_path)
    assert under is not None
    cells = painted(shapes, under)
    inside = holds(SQUARE, shapes, positions_m, -elevations_m)
    held = cells[:, inside]
    np.testing.assert_array_equal(held, np.broadcast_to([[100.0], [200.0], [1_700.0]], held.shape))
    np.testing.assert_array_equal(cells[:, ~inside], under[:, ~inside])
    np.testing.assert_array_equal(
        under[0, 0], LAYERS.column(0.0).sample_shear_velocities(elevations_m)
    )
    assert not np.isnan(shapes_grid(shapes, tmp_path).shear_velocities_m_per_s).any()


def test_a_background_without_densities_is_refused(tmp_path: Path) -> None:
    positions_m, _ = axes(SECTION)
    ground_grid(LAYERS.replace(densities_kg_per_m3=None), positions_m[::2], 0.25, 5.0).save(
        tmp_path / "under.hdf5"
    )
    shapes = SECTION.replace(background=GridFile(path=Path("under.hdf5")), regions=(SQUARE,))

    with pytest.raises(ValueError, match="no densities"):
        background_cells(shapes, tmp_path)


def test_an_empty_cell_is_refused_by_the_grid(tmp_path: Path) -> None:
    shallow = SECTION.replace(regions=(_layer("top", ((0.0, 2.0),), 150.0),))
    assert np.isnan(painted(shallow, None)[0][:, -axes(shallow)[1] >= 2.0]).all()
    with pytest.raises(
        ValueError, match=r"252 cells hold no region \(x 0 to 10 m, depth 2 to 4\.75"
    ):
        shapes_grid(shallow, tmp_path)


# A hill: its feet 2 m down the section's top, its top 1 m down, straight between.
HILL = SectionCurve(points_m=((0.0, 2.0), (5.0, 1.0), (10.0, 2.0)))


def test_the_cells_above_the_surface_are_air_not_empty(tmp_path: Path) -> None:
    shapes = SECTION.replace(surface=HILL, regions=(_layer("ground", ((0.0, 5.0),), 150.0),))
    positions_m, elevations_m = axes(shapes)
    surface_m = np.interp(positions_m, [0.0, 5.0, 10.0], [2.0, 1.0, 2.0])
    air = -elevations_m[None, :] < surface_m[:, None]  # a sample on the surface holds ground
    cells = painted(shapes, None)
    assert np.isnan(cells[:, air]).all() and not np.isnan(cells[:, ~air]).any()
    assert empty_cells(shapes, cells) is None
    grid = shapes_grid(shapes, tmp_path)
    np.testing.assert_allclose(
        grid.ground_elevations_m, -surface_m
    )  # each column's ground its elevation
    assert grid.column(5.0).position.z_m == pytest.approx(-1.0)
    np.testing.assert_allclose(drawn_curve(HILL, shapes), [(0.0, 2.0), (5.0, 1.0), (10.0, 2.0)])
    deep = SECTION.replace(regions=(_layer("top", ((0.0, 3.0),), 150.0),), surface=HILL)
    assert "3 to 4.75" in str(empty_cells(deep, painted(deep, None)))  # under the surface only


def test_a_blank_drawing_fills_every_cell(tmp_path: Path) -> None:
    shot_positions_m = (-6.0, 5.0, 12.0, 29.0)
    shapes = blank(RECEIVERS_M, 1.0, shot_positions_m)
    grid = shapes_grid(shapes, tmp_path)
    assert not np.isnan(grid.shear_velocities_m_per_s).any() and len(shapes.regions) == 1
    start_m, end_m = shapes.span_m
    assert start_m < min(shot_positions_m) and end_m > max(shot_positions_m)
    assert shapes.cell_m == (0.5, 0.25) and shapes.depth_m == pytest.approx(11.5)


def test_layers_drawn_give_their_columns(tmp_path: Path) -> None:
    shapes = from_layers(LAYERS, RECEIVERS_M, 1.0, (-5.0, 28.0))
    assert [region.name for region in shapes.regions] == ["layer 1", "layer 2", "half-space"]
    positions_m, _ = axes(shapes)
    grid = shapes_grid(shapes, tmp_path)
    truth = ground_grid(LAYERS, positions_m, shapes.cell_m[1], shapes.depth_m)
    for name in (
        "elevations_m",
        "shear_velocities_m_per_s",
        "compressional_velocities_m_per_s",
        "densities_kg_per_m3",
    ):
        np.testing.assert_array_equal(getattr(grid, name), getattr(truth, name))


def test_layers_without_densities_are_not_drawn() -> None:
    with pytest.raises(ValueError, match="no densities"):
        from_layers(LAYERS.replace(densities_kg_per_m3=None), RECEIVERS_M, 1.0, (-5.0, 28.0))


def test_a_drawing_over_a_ground_file_holds_its_span_and_depth(tmp_path: Path) -> None:
    grid = ground_grid(LAYERS, np.arange(-10.0, 41.0), 0.25, 8.0)
    grid.save(tmp_path / "ground.hdf5")
    start = blank(RECEIVERS_M, 1.0, (-5.0, 28.0))

    over = over_ground(start, GridFile(path=tmp_path / "ground.hdf5"), tmp_path)

    assert over.background == GridFile(path=Path("ground.hdf5")) and over.regions == ()
    assert over.span_m[0] <= -10.0 and over.span_m[1] >= 40.0 and over.depth_m >= 8.0
    cells = painted(over, background_cells(over, tmp_path))
    assert not np.isnan(cells).any()


def test_a_drawing_begun_from_a_drawings_file_names_its_background_from_its_own_folder(
    tmp_path: Path,
) -> None:
    # The drawing in a/ lies over a grid beside a/, the copy drawn in in/b/: its background named
    # from in/b/, the rest as drawn; a drawing without a background as it is.
    ground_grid(LAYERS, np.arange(-10.0, 41.0), 0.25, 8.0).save(tmp_path / "ground.hdf5")
    (tmp_path / "a").mkdir()
    start = blank(RECEIVERS_M, 1.0, (-5.0, 28.0))
    drawing = over_ground(start, GridFile(path=tmp_path / "ground.hdf5"), tmp_path / "a")
    drawing.save(tmp_path / "a" / "drawing.json")
    folder = tmp_path / "in" / "b"
    folder.mkdir(parents=True)

    copied = from_drawing(DrawingFile(path=tmp_path / "a" / "drawing.json"), folder)

    assert drawing.background == GridFile(path=Path("../ground.hdf5"))
    assert copied.background == GridFile(path=Path("../../ground.hdf5"))
    assert copied.replace(background=None) == drawing.replace(background=None)
    assert not np.isnan(painted(copied, background_cells(copied, folder))).any()
    start.save(tmp_path / "a" / "blank.json")
    assert from_drawing(DrawingFile(path=tmp_path / "a" / "blank.json"), folder) == start


# Soils, by sigpipe's rock physics of a soil column (rock_physics).
# Sand of 9 contacts a grain, 30 % of them non-slipping.
SAND = Soil(soil=SoilType.SAND, coordination_number=9.0, non_slipping_fraction=0.3)
SANDY = SECTION.replace(
    regions=(Layer(name="sand", points_m=((0.0, 5.0),), material=SAND),),
    water_table=WaterTable(points_m=((0.0, 2.0),)),
)


def _profile(
    thickness_m: float,
    water_table_depth_m: float,
    soil: SoilProperties = SOILS[SoilType.SAND],
    coordination_number: float = 9,
    non_slipping_fraction: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """The rock physics' profile of a column of `soil` (sand by default) `thickness_m` deep under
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


def _at(depths_m: np.ndarray, profile: np.ndarray, under_m: np.ndarray) -> np.ndarray:
    """`profile` (3, depths) at the depths `under_m` (m)."""
    return np.stack([np.interp(under_m, depths_m, values) for values in profile])


def test_a_soil_takes_its_rock_physics_profile_under_the_water_table() -> None:
    _, elevations_m = axes(SANDY)
    centres_m = -elevations_m + SANDY.cell_m[1] / 2  # each cell's middle
    cells = painted(SANDY, None)

    expected = _at(*_profile(5.0, 2.0), centres_m)
    np.testing.assert_allclose(cells, np.broadcast_to(expected[:, None, :], cells.shape))
    wet = centres_m > 2.0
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
    shapes = SANDY.replace(
        regions=(
            Layer(
                name="sand",
                points_m=((0.0, 5.0),),
                material=Soil(
                    soil=kind,
                    coordination_number=coordination_number,
                    non_slipping_fraction=non_slipping_fraction,
                ),
            ),
        )
    )
    _, elevations_m = axes(shapes)
    cells = painted(shapes, None)
    expected = _at(
        *_profile(5.0, 2.0, soil, coordination_number, non_slipping_fraction),
        -elevations_m + shapes.cell_m[1] / 2,
    )
    np.testing.assert_allclose(cells, np.broadcast_to(expected[:, None, :], cells.shape))
    assert not np.allclose(cells, painted(SANDY, None))  # not sigpipe's sand


def test_a_soil_of_its_types_own_properties_is_the_type() -> None:
    sand = Soil(soil=SOILS[SoilType.SAND], coordination_number=9.0, non_slipping_fraction=0.3)
    own = SANDY.replace(regions=(Layer(name="sand", points_m=((0.0, 5.0),), material=sand),))
    np.testing.assert_array_equal(painted(own, None), painted(SANDY, None))
    assert (
        Soil.model_validate(
            {"soil": "sandyclayloam", "coordination_number": 9.0, "non_slipping_fraction": 0.3}
        ).properties
        == SOILS[SoilType.SANDY_CLAY_LOAM]
    )


def test_each_soil_column_stands_under_its_own_surface_and_water_table() -> None:
    shapes = SANDY.replace(surface=SectionCurve(points_m=((0.0, 0.5), (10.0, 1.0))),
                           water_table=WaterTable(points_m=((0.0, 1.5), (10.0, 2.5))))  # fmt: skip
    positions_m, elevations_m = axes(shapes)
    cells = painted(shapes, None)
    for i in (0, positions_m.size // 2, positions_m.size - 1):
        top_m = float(np.interp(positions_m[i], [0.0, 10.0], [0.5, 1.0]))
        table_m = float(np.interp(positions_m[i], [0.0, 10.0], [1.5, 2.5]))
        ground = -elevations_m >= top_m
        under_m = -elevations_m[ground] + shapes.cell_m[1] / 2 - top_m
        expected = _at(*_profile(5.0 - top_m, table_m - top_m), under_m)
        np.testing.assert_allclose(cells[:, i, ground], expected)


def test_a_water_table_under_the_soils_leaves_them_dry_down_to_their_bottom() -> None:
    rock = Layer(
        name="rock",
        points_m=((0.0, 5.0),),
        material=Elastic(
            shear_velocity_m_per_s=500.0,
            compressional_velocity_m_per_s=1_200.0,
            density_kg_per_m3=2_100.0,
        ),
    )
    shapes = SANDY.replace(regions=(Layer(name="sand", points_m=((0.0, 3.0),), material=SAND), rock),
                           water_table=WaterTable(points_m=((0.0, 4.0),)))  # fmt: skip
    _, elevations_m = axes(shapes)
    cells = painted(shapes, None)
    sand = -elevations_m < 3.0
    expected = _at(*_profile(5.0, 4.0), -elevations_m[sand] + shapes.cell_m[1] / 2)
    np.testing.assert_allclose(
        cells[:, :, sand], np.broadcast_to(expected[:, None, :], cells[:, :, sand].shape)
    )
    # The rock, wet or dry, keeps the values drawn: an elastic material is dry whatever its depth.
    np.testing.assert_array_equal(cells[1][:, -elevations_m >= 3.0], 1_200.0)
    np.testing.assert_array_equal(cells[0][:, -elevations_m >= 3.0], 500.0)
    np.testing.assert_array_equal(cells[2][:, -elevations_m >= 3.0], 2_100.0)


def test_an_elastic_body_in_a_soil_keeps_its_values_and_the_soil_round_it_its_own() -> None:
    stone = Rectangle(
        name="stone",
        center_m=(5.0, 1.25),
        size_m=(2.0, 0.5),
        material=Elastic(
            shear_velocity_m_per_s=800.0,
            compressional_velocity_m_per_s=1_600.0,
            density_kg_per_m3=2_300.0,
        ),
    )
    positions_m, elevations_m = axes(SANDY)
    inside = holds(stone, SANDY, positions_m, -elevations_m)
    alone, with_stone = (
        painted(SANDY, None),
        painted(SANDY.replace(regions=(stone, *SANDY.regions)), None),
    )
    assert inside.any()
    np.testing.assert_array_equal(
        with_stone[:, inside].T, [[800.0, 1_600.0, 2_300.0]] * int(inside.sum())
    )
    np.testing.assert_array_equal(with_stone[:, ~inside], alone[:, ~inside])


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        pytest.param({"surface": SectionCurve(points_m=((0.0, 1.0),)),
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
    shapes = SANDY.replace(**changes)

    with pytest.raises(ValueError, match=said):
        check_water_table(shapes)
    with pytest.raises(ValueError, match=said):
        painted(shapes, None)


def test_a_water_table_of_1_in_4_is_drawn() -> None:
    assert MAX_WATER_TABLE_SLOPE_RATIO == 0.25
    shapes = SANDY.replace(water_table=WaterTable(points_m=((0.0, 1.0), (4.0, 2.0))))
    check_water_table(shapes)
    assert not np.isnan(painted(shapes, None)).any()
    check_water_table(SECTION)  # none, nothing to check


def test_a_hundred_soil_columns_are_painted_in_under_two_seconds() -> None:
    shapes = Shapes(span_m=(0.0, 50.0), depth_m=20.0, cell_m=(0.5, 0.25),
                    regions=(Layer(name="sand", points_m=((0.0, 4.0), (50.0, 6.0)), material=SAND),
                             Layer(name="clay", points_m=((0.0, 20.0),),
                                   material=Soil(soil=SoilType.CLAY, coordination_number=8,
                                                 non_slipping_fraction=0.3))),
                    water_table=WaterTable(points_m=((0.0, 2.0), (50.0, 5.0))))  # fmt: skip
    start = time.perf_counter()
    cells = painted(shapes, None)
    assert time.perf_counter() - start < 2.0 and not np.isnan(cells).any()


# A drawing as a ground a full-wave mesh follows (a DrawnGround): its points, boundaries, regions
# and materials.
LENS = Circle(
    name="lens",
    center_m=(4.0, 2.0),
    radius_m=1.0,
    material=Elastic(
        shear_velocity_m_per_s=100.0,
        compressional_velocity_m_per_s=250.0,
        density_kg_per_m3=1_700.0,
    ),
)
POCKET = Body(
    name="pocket",
    points_m=((6.0, 3.0), (8.0, 3.0), (7.0, 4.0)),
    smooth=True,
    material=LENS.material,
)
BUMP = SectionCurve(points_m=((0.0, 1.0), (5.0, 0.0), (10.0, 1.0)))
DRAWN_LAYERS = SECTION.replace(
    regions=(
        LENS,
        POCKET,
        _layer("top", ((0.0, 3.5),), 150.0),
        _layer("rock", ((0.0, 5.0),), 450.0),
    ),
    surface=BUMP,
)


def _ground(shapes: Shapes) -> DrawnGround:
    return DrawnGround(shapes=shapes, grid=cells_grid(shapes, painted(shapes, None)))


def test_a_point_is_held_as_the_samples_of_a_region_are() -> None:
    across_m, down_m = np.arange(0.0, 10.01, 0.37), np.arange(0.0, 5.01, 0.23)
    positions_m, depths_m = np.meshgrid(across_m, down_m, indexing="ij")
    for region in (LENS, SQUARE, POCKET, DRAWN_LAYERS.regions[3]):
        samples = holds(region, SECTION, across_m, down_m)
        points = holds_points(region, SECTION, positions_m.ravel(), depths_m.ravel())
        np.testing.assert_array_equal(points.reshape(samples.shape), samples)


def test_the_boundaries_of_a_drawing_are_its_regions_outlines_its_surface_and_water_table() -> None:
    sandy_bump = SANDY.replace(
        surface=BUMP, water_table=WaterTable(points_m=((0.0, 2.0), (10.0, 3.0)))
    )
    found = boundaries(_ground(sandy_bump), 1.0, 9.0)
    assert len(found.curves) == 2  # the layer's base and the table, across the span asked
    for curve, expected_depths in zip(found.curves, ([5.0, 5.0], [2.1, 2.9]), strict=True):
        np.testing.assert_allclose(curve.points_m[[0, -1], 0], [1.0, 9.0])
        np.testing.assert_allclose(-curve.points_m[[0, -1], 1], expected_depths)
    np.testing.assert_allclose(found.surface.points_m[[0, -1], 1], [-0.8, -0.8])
    assert found.verticals_m.shape == (0, 2)
    found = boundaries(_ground(DRAWN_LAYERS), -2.0, 12.0)
    assert [(curve.smooth, curve.closed) for curve in found.curves] == [
        (True, True), (True, True), (False, False), (False, False)
    ]  # fmt: skip
    assert len(found.surface.points_m) >= 3  # the bump's corners kept
    np.testing.assert_allclose(found.surface.points_m[[0, -1], 1], [-1.0, -1.0])  # flat past it
    assert found.deepest_elevation_m <= -4.5


def test_a_drawing_without_a_surface_has_it_at_elevation_0() -> None:
    found = boundaries(_ground(SANDY), -2.0, 12.0)
    np.testing.assert_array_equal(found.surface.points_m, [[-2.0, 0.0], [12.0, 0.0]])


def test_a_drawings_region_is_the_first_holding_the_point_else_its_grids() -> None:
    ground = _ground(DRAWN_LAYERS)
    points = np.array([(4.0, -2.0), (7.0, -3.2), (2.0, -1.5), (2.0, -4.2), (2.0, -5.5)])
    # the circle, the body, the top layer, the rock layer, and none (the grid's: under the layers)
    np.testing.assert_array_equal(region_indices(ground, points), [0, 1, 2, 3, 4])


def test_a_regions_material_is_its_own_or_the_grids_cell_where_none_holds() -> None:
    ground = _ground(DRAWN_LAYERS)
    here = np.array([(4.0, -2.0), (5.0, -2.5)])
    np.testing.assert_array_equal(
        region_properties(ground, 0, here, here),
        [[100.0, 100.0], [250.0, 250.0], [1_700.0, 1_700.0]],
    )
    np.testing.assert_array_equal(
        region_properties(ground, 4, here, here), cell_properties(ground.grid, here)
    )


def test_a_soil_at_a_cells_middle_is_the_painted_cell() -> None:
    positions_m, elevations_m = axes(SANDY)
    cells = painted(SANDY, None)
    middles_m = -elevations_m + SANDY.cell_m[1] / 2
    x_m, depths_m = np.meshgrid(positions_m, middles_m, indexing="ij")
    found = soil_values(SANDY, x_m.ravel(), depths_m.ravel())
    np.testing.assert_allclose(found.reshape(cells.shape), cells, rtol=1e-12)


def test_a_soil_is_read_in_columns_every_quarter_of_a_cell_across() -> None:
    # Its table sloping 1 in 10 (2 m down at x = 0, 2.0125 m 0.125 m on): 6 mm under the table
    # of the column at x = 0 (wet), 6 mm over the next's (its capillary fringe: far drier).
    sloping = SANDY.replace(water_table=WaterTable(points_m=((0.0, 2.0), (10.0, 3.0))))
    found = soil_values(sloping, np.array([0.05, 0.07]), np.array([2.006, 2.006]))
    assert found[1, 0] > 1_400.0 and found[1, 1] < 1_000.0
    nearest = soil_values(sloping, np.array([0.0, 0.125]), np.array([2.006, 2.006]))
    np.testing.assert_array_equal(found, nearest)


def test_a_soil_reads_each_element_from_the_side_of_the_water_table_it_lies_on() -> None:
    # SANDY's table is 2 m down: a point on it takes the dry value under an element above it, the
    # wet one under an element below it.
    ground = _ground(SANDY)
    on_the_table = np.array([(5.0, -2.0), (5.0, -2.0)])
    centres = np.array([(5.0, -1.0), (5.0, -3.0)])
    found = region_properties(ground, 0, on_the_table, centres)
    assert found[1, 0] < 700.0 and found[1, 1] > 1_400.0
    # far from the table, either side's the profile's value there
    deep = np.array([(5.0, -4.0), (5.0, -4.0)])
    both = region_properties(ground, 0, deep, centres)
    np.testing.assert_allclose(both[:, 0], both[:, 1], rtol=1e-2)


def test_a_drawing_is_a_ground_by_its_painted_grid(tmp_path: Path) -> None:
    ground = drawn_ground(DRAWN_LAYERS, tmp_path)
    assert ground.shapes == DRAWN_LAYERS
    assert ground.grid.positions_m.size > 0 and ground.span_m[0] <= 0.0
    assert ground.column(5.0).position.z_m == pytest.approx(0.0, abs=0.5)  # under the bump
    assert ground.slowest_shear_velocity_m_per_s == pytest.approx(100.0)
    with pytest.raises(ValueError, match="hold no region"):
        drawn_ground(SECTION.replace(regions=(_layer("top", ((0.0, 2.0),), 150.0),)), tmp_path)
