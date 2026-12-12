"""A drawing's interfaces as one sees them (algorithms.grounds.drawing.pieces): each interface where
no shape covers it and not pinched onto the one above, each shape's outline where no shape before it
covers it, under the surface and in the model's frame, a piece stopped by an interface ending on it
(the point in both); and the ground a mesh follows (algorithms.grounds.drawing.regions): those
pieces carried flat past the model's sides, the bottom's stretches under a shape, each point's
region and material."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sigpipe.algorithms.grounds.drawing.columns import drawn_column
from sigpipe.algorithms.grounds.drawing.ground import drawn_ground
from sigpipe.algorithms.grounds.drawing.interfaces import axes, sample_step_m
from sigpipe.algorithms.grounds.drawing.pieces import visible_pieces
from sigpipe.algorithms.grounds.drawing.regions import (
    boundaries,
    region_indices,
    region_properties,
)
from sigpipe.algorithms.grounds.rasters import cell_properties
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.objects.coordinate import POSITION_MARGIN_M
from sigpipe.objects.grounds.boundaries import Boundary
from sigpipe.objects.grounds.drawing import (
    Circle,
    Drawing,
    Interface,
    Layer,
    Outline,
    Rectangle,
    WaterTable,
)
from sigpipe.objects.grounds.ground import GridFile
from sigpipe.objects.grounds.petro_model import Soil, SoilType
from sigpipe.objects.grounds.velocity_model import Elastic


def _elastic(shear_velocity_m_per_s: float) -> Elastic:
    return Elastic(
        shear_velocity_m_per_s=shear_velocity_m_per_s,
        compressional_velocity_m_per_s=2 * shear_velocity_m_per_s,
        density_kg_per_m3=1_800.0,
    )


def _layer(name: str, shear_velocity_m_per_s: float) -> Layer:
    return Layer(name=name, material=_elastic(shear_velocity_m_per_s))


def _circle(name: str, center_m: tuple[float, float], radius_m: float, **more: Any) -> Circle:  # noqa: ANN401
    return Circle(name=name, center_m=center_m, radius_m=radius_m, material=_elastic(900.0), **more)


def _holds(boundary: Boundary, point_m: np.ndarray) -> bool:
    """Whether `point_m` (x, elevation) is one of `boundary`'s points, exactly."""
    return bool(np.all(boundary.points_m == point_m, axis=1).any())


def _ends(boundary: Boundary) -> np.ndarray:
    """`boundary`'s first and last points (x, elevation), by x, then by elevation."""
    ends_m = boundary.points_m[[0, -1]]
    return ends_m[np.lexsort((ends_m[:, 1], ends_m[:, 0]))]


# A layer over a half-space, the interface between them flat 5 m down a section 20 m long.
TWO = Drawing(
    span_m=(0.0, 20.0), depth_m=10.0, cell_m=(0.5, 0.25),
    interfaces=(Interface(points_m=((0.0, 5.0),)),), layers=(_layer("top", 200.0), _layer("half", 400.0)),
)  # fmt: skip


def test_a_circle_hides_the_interface_it_covers() -> None:
    pieces = visible_pieces(TWO.replace(shapes=(_circle("lens", (10.0, 5.0), 2.0),)), *TWO.span_m)
    (left, right), ((circle,),) = pieces.interfaces[0], pieces.shapes
    assert circle.closed and circle.smooth and not left.closed and not right.closed
    np.testing.assert_allclose(left.points_m[0], [0.0, -5.0])
    np.testing.assert_allclose(right.points_m[-1], [20.0, -5.0])
    step_m = sample_step_m(TWO)
    for end_m, x_m in ((left.points_m[-1], 8.0), (right.points_m[0], 12.0)):
        assert abs(end_m[0] - x_m) <= step_m and end_m[1] == pytest.approx(-5.0, abs=1e-4)
        assert _holds(circle, end_m)  # the end a point of the circle's own: no sliver between


def test_an_uncovered_outline_begins_where_a_piece_ends_on_it() -> None:
    # The interface dips: it meets the circle a few centimetres under its rightmost point, where
    # its samples begin. A mesh makes the closed outline one spline from its first point: that
    # point one the interface ends on, no point of its own beside it.
    dipping = TWO.replace(
        interfaces=(Interface(points_m=((0.0, 5.0), (20.0, 5.1))),),
        shapes=(_circle("lens", (10.0, 5.0), 2.0),),
    )
    pieces = visible_pieces(dipping, *dipping.span_m)
    (left, right), ((circle,),) = pieces.interfaces[0], pieces.shapes
    assert circle.closed
    assert any(
        np.array_equal(circle.points_m[0], end_m)
        for end_m in (left.points_m[-1], right.points_m[0])
    )


def test_an_upper_shape_hides_the_lower_ones_outline() -> None:
    upper = _circle("upper", (8.0, 5.0), 2.0)
    lower = _circle("lower", (11.0, 5.0), 2.0).replace(material=_elastic(700.0))
    pieces = visible_pieces(TWO.replace(interfaces=(), layers=(_layer("half", 400.0),),
                                        shapes=(upper, lower)), *TWO.span_m)  # fmt: skip
    ((whole,), (piece,)) = pieces.shapes
    assert whole.closed and not piece.closed
    inside_m = np.hypot(piece.points_m[:, 0] - 8.0, piece.points_m[:, 1] + 5.0)
    assert (inside_m >= 2.0 - 1e-4).all()  # none of it inside the upper one
    assert _holds(whole, piece.points_m[0]) and _holds(whole, piece.points_m[-1])


def test_a_pinched_interface_ends_on_the_one_above() -> None:
    crossing = (Interface(points_m=((0.0, 4.0), (20.0, 6.0))),
                Interface(points_m=((0.0, 6.0), (20.0, 4.0))))  # fmt: skip
    drawing = TWO.replace(interfaces=crossing, layers=(*TWO.layers, _layer("rock", 600.0)))
    (upper,), (lower,) = visible_pieces(drawing, *drawing.span_m).interfaces
    np.testing.assert_allclose(lower.points_m, [[0.0, -6.0], [10.0, -5.0]], atol=POSITION_MARGIN_M)
    assert _holds(upper, lower.points_m[-1])
    np.testing.assert_allclose(upper.points_m[[0, -1]], [[0.0, -4.0], [20.0, -6.0]])
    assert len(upper.points_m) == 3  # straight: its ends and the point the lower one ends on


def test_an_uncovered_outline_is_whole_and_closed() -> None:
    square = Outline(name="lens", points_m=((2.0, 1.0), (6.0, 1.0), (6.0, 3.0), (2.0, 3.0)),
                     material=_elastic(100.0))  # fmt: skip
    drawing = Drawing(span_m=(0.0, 10.0), depth_m=5.0, cell_m=(0.5, 0.25),
                      interfaces=(Interface(points_m=((0.0, 2.0),)), Interface(points_m=((0.0, 3.5),))),
                      layers=(_layer("top", 150.0), _layer("middle", 250.0), _layer("rock", 450.0)),
                      shapes=(square,))  # fmt: skip
    pieces = visible_pieces(drawing, *drawing.span_m)
    ((outline,),) = pieces.shapes
    assert outline.closed and not outline.smooth
    assert len(outline.points_m) == 6  # its corners and the two points the interface ends on
    (left, right), (whole,) = pieces.interfaces
    np.testing.assert_allclose(left.points_m, [[0.0, -2.0], [2.0, -2.0]], atol=POSITION_MARGIN_M)
    np.testing.assert_allclose(right.points_m, [[6.0, -2.0], [10.0, -2.0]], atol=POSITION_MARGIN_M)
    assert _holds(outline, left.points_m[-1]) and _holds(outline, right.points_m[0])
    np.testing.assert_array_equal(whole.points_m, [[0.0, -3.5], [10.0, -3.5]])


def test_a_shape_above_the_surface_ends_on_it() -> None:
    hill = Interface(points_m=((0.0, 2.0), (10.0, 1.0), (20.0, 2.0)))
    drawing = TWO.replace(surface=hill, shapes=(_circle("boulder", (10.0, 1.0), 1.5),))
    pieces = visible_pieces(drawing, *drawing.span_m)
    ((boulder,),) = pieces.shapes
    assert not boulder.closed and (boulder.points_m[:, 1] <= -1.0 + 1e-9).all()
    assert _holds(pieces.surface, boulder.points_m[0]) and _holds(
        pieces.surface, boulder.points_m[-1]
    )


# A boundary between two parts of one material is not seen.


@pytest.mark.parametrize(
    ("shear_velocity_m_per_s", "piece_count"),
    [(200.0, 0), (200.0 * (1 + 1e-9), 0), (200.0 * 1.001, 1), (400.0, 1)],
    ids=["one", "one within float noise", "two a thousandth apart", "two"],
)
def test_an_interface_between_two_layers_of_one_material_is_not_seen(
    shear_velocity_m_per_s: float, piece_count: int
) -> None:
    drawing = TWO.replace(layers=(TWO.layers[0], _layer("half", shear_velocity_m_per_s)))
    pieces = visible_pieces(drawing, *drawing.span_m)
    (interface,) = pieces.interfaces
    assert len(interface) == piece_count
    for piece in interface:  # of two materials, as drawn
        np.testing.assert_array_equal(piece.points_m, [[0.0, -5.0], [20.0, -5.0]])
    assert pieces.start_elevations_m == pieces.end_elevations_m == (-5.0,) * piece_count


@pytest.mark.parametrize(
    ("layer", "side"), [(1, 1.0), (0, -1.0)], ids=["the half-space's", "the top layer's"]
)
def test_a_shape_across_an_interface_is_seen_against_the_layer_of_another_material_alone(
    layer: int, side: float
) -> None:
    # A round across the interface, of one layer's material, is one with that layer: its arc in
    # that layer is not seen, its arc in the other is, from where one of the interface's pieces
    # ends on it to where the other does. The interface inside it is hidden as ever.
    lens = Circle(name="lens", center_m=(10.0, 5.0), radius_m=2.0,
                  material=TWO.layers[layer].material)  # fmt: skip
    pieces = visible_pieces(TWO.replace(shapes=(lens,)), *TWO.span_m)
    (left, right), ((arc,),) = pieces.interfaces[0], pieces.shapes
    assert not arc.closed and arc.smooth
    assert (side * (arc.points_m[:, 1] + 5.0) >= -POSITION_MARGIN_M).all()  # in the other layer
    assert np.ptp(arc.points_m[:, 1]) > 1.9  # all of it there
    np.testing.assert_array_equal(_ends(arc), [left.points_m[-1], right.points_m[0]])


def test_the_stretches_of_an_outline_seen_round_its_first_point_are_one_piece() -> None:
    # A round across two interfaces, of the top layer's material: its cap in the top layer is not
    # seen; the rest of it, from one point the upper interface ends on round under its first point
    # (its right) to the other, is one piece, the lower interface's pieces ending on it.
    three = TWO.replace(
        interfaces=(Interface(points_m=((0.0, 4.0),)), Interface(points_m=((0.0, 6.0),))),
        layers=(_layer("top", 200.0), _layer("middle", 300.0), _layer("half", 400.0)),
    )
    lens = Circle(name="lens", center_m=(10.0, 5.0), radius_m=2.0, material=_elastic(200.0))
    pieces = visible_pieces(three.replace(shapes=(lens,)), *three.span_m)
    ((arc,),) = pieces.shapes
    assert not arc.closed and (arc.points_m[:, 1] <= -4.0 + POSITION_MARGIN_M).all()
    (upper_left, upper_right), (lower_left, lower_right) = pieces.interfaces
    np.testing.assert_array_equal(_ends(arc), [upper_left.points_m[-1], upper_right.points_m[0]])
    assert _holds(arc, lower_left.points_m[-1]) and _holds(arc, lower_right.points_m[0])


@pytest.mark.parametrize(
    ("under", "piece_count"),
    [
        (Soil(soil=SoilType.SAND, coordination_number=9.0, non_slipping_fraction=0.3), 0),
        (Soil(soil=SoilType.SAND, coordination_number=6.0, non_slipping_fraction=0.3), 1),
        (Soil(soil=SoilType.CLAY, coordination_number=9.0, non_slipping_fraction=0.3), 1),
    ],
    ids=["the same soil", "its grains' contacts fewer", "clay"],
)
def test_two_layers_of_one_soil_are_one(under: Soil, piece_count: int) -> None:
    sand = Soil(soil=SoilType.SAND, coordination_number=9.0, non_slipping_fraction=0.3)
    drawing = TWO.replace(
        layers=(Layer(name="top", material=sand), Layer(name="half", material=under)),
        water_table=WaterTable(points_m=((0.0, 2.0),)),
    )
    assert len(visible_pieces(drawing, *drawing.span_m).interfaces[0]) == piece_count


def test_a_shape_inside_a_layer_of_its_material_is_not_seen() -> None:
    lens = Circle(name="lens", center_m=(10.0, 2.0), radius_m=1.0, material=_elastic(200.0))
    assert visible_pieces(TWO.replace(shapes=(lens,)), *TWO.span_m).shapes == ((),)


def test_overlapping_shapes_of_one_material_are_one_and_the_background_no_materials() -> None:
    # Over a background, two rounds of one material: the lower one's outline inside the upper one
    # hidden as ever, the upper one's inside the lower one not seen, the rest of both seen (the
    # background is no material's), the two pieces ending on each other.
    upper = _circle("upper", (8.0, 5.0), 2.0)
    lower = _circle("lower", (11.0, 5.0), 2.0)
    drawing = TWO.replace(interfaces=(), layers=(), background=GridFile(path=Path("under.hdf5")),
                          shapes=(upper, lower))  # fmt: skip
    ((upper_arc,), (lower_arc,)) = visible_pieces(drawing, *drawing.span_m).shapes
    assert not upper_arc.closed and not lower_arc.closed
    for arc, (x_m, depth_m) in ((upper_arc, lower.center_m), (lower_arc, upper.center_m)):
        assert (np.hypot(arc.points_m[:, 0] - x_m, arc.points_m[:, 1] + depth_m) >= 2.0 - 1e-4).all()  # fmt: skip
    np.testing.assert_array_equal(_ends(upper_arc), _ends(lower_arc))


# A drawing as a ground a mesh follows.

SECTION = Drawing(
    span_m=(0.0, 10.0), depth_m=5.0, cell_m=(0.5, 0.25), layers=(_layer("rock", 450.0),)
)


def test_the_boundaries_extend_past_the_sides_and_close_the_bottom(tmp_path: Path) -> None:
    corner = Rectangle(
        name="block", center_m=(0.0, 4.5), size_m=(4.0, 2.0), material=_elastic(100.0)
    )
    drawing = SECTION.replace(shapes=(corner,))
    pieces = visible_pieces(drawing, *drawing.span_m)
    ((block,),) = pieces.shapes
    np.testing.assert_array_equal(block.points_m, [[0.0, -3.5], [2.0, -3.5], [2.0, -5.0]])
    (bottom,) = pieces.bottom
    np.testing.assert_array_equal(bottom.points_m, [[0.0, -5.0], [2.0, -5.0]])
    assert pieces.start_elevations_m == (-3.5, -5.0) and pieces.end_elevations_m == ()
    found = boundaries(drawn_ground(drawing, tmp_path), -6.0, 16.0)
    lines = {tuple(map(tuple, boundary.points_m.tolist())) for boundary in found.interfaces}
    assert {((-6.0, -3.5), (0.0, -3.5)), ((-6.0, -5.0), (0.0, -5.0))} <= lines  # flat past
    assert ((0.0, -5.0), (2.0, -5.0)) in lines
    assert found.deepest_elevation_m == -5.0
    np.testing.assert_array_equal(found.surface.points_m, [[-6.0, 0.0], [16.0, 0.0]])


def test_the_bottom_under_a_shape_of_the_half_spaces_material_is_not_seen() -> None:
    # The block above, of the rock's material: one with the rock, the half-space under the bottom
    # too, nothing of it seen, nothing going on past the sides.
    block = Rectangle(
        name="block", center_m=(0.0, 4.5), size_m=(4.0, 2.0), material=_elastic(450.0)
    )
    pieces = visible_pieces(SECTION.replace(shapes=(block,)), *SECTION.span_m)
    assert pieces.shapes == ((),) and pieces.bottom == ()
    assert pieces.start_elevations_m == pieces.end_elevations_m == ()


def test_the_boundaries_lie_in_the_span_asked_a_smooth_one_as_fine_there(tmp_path: Path) -> None:
    # A wavy interface 400 m long under a lens across x = 100 m: what a mesh of 20 m of it follows
    # lies in those 20 m, cut where it leaves them, the interface's spline through samples of
    # those 20 m (not MAX_SPLINE_POINT_COUNT of the whole length's, 1 m apart).
    x_m = np.arange(0.0, 401.0, 10.0)
    wavy = Interface(points_m=tuple(zip(x_m.tolist(), (5.0 + np.sin(x_m / 7.0)).tolist(),
                                           strict=True)), smooth=True)  # fmt: skip
    long = Drawing(span_m=(0.0, 400.0), depth_m=10.0, cell_m=(0.5, 0.25), interfaces=(wavy,),
                   layers=(_layer("top", 200.0), _layer("half", 400.0)),
                   shapes=(_circle("lens", (100.0, 2.0), 1.5),))  # fmt: skip
    found = boundaries(drawn_ground(long, tmp_path), 100.0, 120.0)
    for boundary in (found.surface, *found.interfaces):
        assert not boundary.closed
        assert boundary.points_m[:, 0].min() >= 100.0 and boundary.points_m[:, 0].max() <= 120.0
    interface, lens = found.interfaces
    np.testing.assert_allclose(interface.points_m[[0, -1], 0], [100.0, 120.0])
    assert np.diff(interface.points_m[:, 0]).max() < 4 * sample_step_m(long)
    np.testing.assert_allclose(lens.points_m[[0, -1]], [[100.0, -0.5], [100.0, -3.5]], atol=1e-4)
    np.testing.assert_array_equal(lens.points_m[[0, -1], 0], [100.0, 100.0])  # on the side exactly


def test_the_boundaries_are_the_pieces_the_surface_and_the_water_table(tmp_path: Path) -> None:
    bump = Interface(points_m=((0.0, 1.0), (5.0, 0.0), (10.0, 1.0)))
    sand = Soil(soil=SoilType.SAND, coordination_number=9.0, non_slipping_fraction=0.3)
    sandy = SECTION.replace(
        surface=bump,
        layers=(Layer(name="sand", material=sand),),
        water_table=WaterTable(points_m=((0.0, 2.0), (10.0, 3.0))),
    )
    found = boundaries(drawn_ground(sandy, tmp_path), 1.0, 9.0)
    (table,) = found.interfaces  # the table alone, across the span asked
    np.testing.assert_allclose(table.points_m[[0, -1], 0], [1.0, 9.0])
    np.testing.assert_allclose(-table.points_m[[0, -1], 1], [2.1, 2.9])
    np.testing.assert_allclose(found.surface.points_m[[0, -1], 1], [-0.8, -0.8])
    assert found.verticals_m.shape == (0, 2)
    assert found.deepest_elevation_m == -5.0  # a soil half-space changes down the model's bottom


def test_a_drawing_without_a_surface_has_it_at_elevation_0(tmp_path: Path) -> None:
    found = boundaries(drawn_ground(SECTION, tmp_path), -2.0, 12.0)
    np.testing.assert_array_equal(found.surface.points_m, [[-2.0, 0.0], [12.0, 0.0]])
    assert found.interfaces == ()


LENS = _circle("lens", (4.0, 2.0), 1.0)
POCKET = Outline(name="pocket", points_m=((6.0, 3.0), (8.0, 3.0), (7.0, 4.0)), smooth=True,
                 material=_elastic(120.0))  # fmt: skip
DRAWN = SECTION.replace(
    surface=Interface(points_m=((0.0, 1.0), (5.0, 0.0), (10.0, 1.0))),
    interfaces=(Interface(points_m=((0.0, 3.5),)),),
    layers=(_layer("top", 150.0), _layer("rock", 450.0)),
    shapes=(LENS, POCKET),
)


def test_a_drawings_region_is_the_first_shape_holding_the_point_else_its_layer(
    tmp_path: Path,
) -> None:
    ground = drawn_ground(DRAWN, tmp_path)
    points = np.array(
        [(4.0, -2.0), (7.0, -3.2), (2.0, -1.5), (2.0, -4.2), (2.0, -9.0), (-30.0, -2.0)]
    )
    # the circle, the outline, the top layer, the rock, the rock under the model, past its start
    np.testing.assert_array_equal(region_indices(ground, points), [0, 1, 2, 3, 3, 2])


def test_every_region_lookup_agrees_with_the_columns(tmp_path: Path) -> None:
    ground = drawn_ground(DRAWN, tmp_path)
    x_m, depths_m = np.meshgrid(np.arange(-1.03, 11.0, 0.37), np.arange(0.01, 6.0, 0.23))
    points = np.column_stack((x_m.ravel(), -depths_m.ravel()))
    regions = region_indices(ground, points)
    for point, region in zip(points, regions.tolist(), strict=True):
        column = drawn_column(DRAWN, float(point[0]), None)
        if -point[1] < -column.position.z_m:
            continue  # above the surface: no region's
        found = region_properties(ground, region, point[None], point[None])[0, 0]
        assert found == column.sample_shear_velocities(np.array([point[1]]))[0], point


def test_a_regions_material_is_its_own_or_the_grids_cell_for_the_background(
    tmp_path: Path,
) -> None:
    positions_m, _ = axes(SECTION)
    under = drawn_column(SECTION, 0.0, None)
    ground_grid(under, positions_m, 0.25, 5.0).save(tmp_path / "under.hdf5")
    drawing = SECTION.replace(
        layers=(), background=GridFile(path=Path("under.hdf5")), shapes=(LENS,)
    )
    ground = drawn_ground(drawing, tmp_path)
    here = np.array([(4.0, -2.0), (5.0, -2.5)])
    np.testing.assert_array_equal(
        region_indices(ground, np.array([(4.0, -2.0), (8.0, -4.0)])), [0, 1]
    )
    np.testing.assert_array_equal(region_properties(ground, 0, here, here)[0], [900.0, 900.0])
    np.testing.assert_array_equal(
        region_properties(ground, 1, here, here), cell_properties(ground.grid, here)
    )


def test_a_soil_reads_each_element_from_the_side_of_the_water_table_it_lies_on(
    tmp_path: Path,
) -> None:
    # The table 2 m down: a point on it takes the dry value under an element above it, the wet
    # one under an element below it.
    sand = Soil(soil=SoilType.SAND, coordination_number=9.0, non_slipping_fraction=0.3)
    sandy = SECTION.replace(
        layers=(Layer(name="sand", material=sand),), water_table=WaterTable(points_m=((0.0, 2.0),))
    )
    ground = drawn_ground(sandy, tmp_path)
    on_the_table = np.array([(5.0, -2.0), (5.0, -2.0)])
    centers = np.array([(5.0, -1.0), (5.0, -3.0)])
    found = region_properties(ground, 0, on_the_table, centers)
    assert found[1, 0] < 700.0 and found[1, 1] > 1_400.0
    # far from the table, either side's the profile's value there
    deep = np.array([(5.0, -4.0), (5.0, -4.0)])
    both = region_properties(ground, 0, deep, centers)
    np.testing.assert_allclose(both[:, 0], both[:, 1], rtol=1e-2)
