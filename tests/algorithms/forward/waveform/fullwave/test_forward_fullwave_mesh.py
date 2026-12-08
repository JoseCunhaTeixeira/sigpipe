"""The meshes of a shot's ground (mesh), axisymmetric of a side of it or plane strain
of the section around it: conforming, following the layers (those every column shares where
they change along it), resolving each layer's S wave at the wavelet's top frequency, the axis,
the source element and the absorbing layers as SPECFEM2D needs them."""

import hashlib
import json
from collections import Counter
from functools import cache

import numpy as np
import pytest
from data_folder import DATA
from layered_grounds import layered

from sigpipe.algorithms.forward.waveform.fullwave.mesh import (
    GLL_POINT_COUNT,
    MAX_ELEMENT_SIZE_M,
    MIN_JUMP_M,
    Mesh,
    gll_points,
    section_mesh,
    side_mesh,
)
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.objects.grounds.ground import LateralChange, LineGround
from sigpipe.objects.grounds.velocity_model import VelocityGrid, VelocityModel
from sigpipe.objects.model import Model

MAX_FREQUENCY_HZ, MIN_FREQUENCY_HZ = 90.0, 5.0
LAYER = layered(
    thicknesses_m=(5.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
INVERSION = layered(
    thicknesses_m=(2.0, 3.0, 1_000.0),
    shear_velocities_m_per_s=(300.0, 120.0, 500.0),
    compressional_velocities_m_per_s=(600.0, 300.0, 1_000.0),
    densities_kg_per_m3=(1_900.0, 1_700.0, 2_000.0),
)
THICKER = layered(
    thicknesses_m=(5.0, 1_000.0),
    shear_velocities_m_per_s=(170.0, 450.0),
    compressional_velocities_m_per_s=(340.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
THIN = layered(
    thicknesses_m=(2.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
# Two grounds alike but for their first boundary's contrast: a jump in SHARP (Vs up 13 %), none in
# BLUNT (Vs up 7 %).
SHARP = layered(
    thicknesses_m=(3.0, 3.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 170.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 340.0, 900.0),
    densities_kg_per_m3=(1_800.0, 1_800.0, 2_000.0),
)
BLUNT = layered(
    thicknesses_m=(4.0, 4.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 160.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 320.0, 900.0),
    densities_kg_per_m3=(1_800.0, 1_800.0, 2_000.0),
)
STATION_POSITIONS_M = np.arange(1.0, 41.0)
SECTION_STATION_POSITIONS_M = np.array([-14.0, -9.0, -3.0, -1.0, 1.0, 2.0, 5.0, 17.0, 30.0])
FAULT_POSITION_M = 12.3
SHOT_POSITION_M = 5.0  # the drawn lines' shot, its side to the right


class Side(Model):
    """A ground to the right of a shot at `shot_position_m` (m along it), as a side's column_at."""

    ground: LineGround | VelocityGrid
    shot_position_m: float = 0.0

    def at(self, r: float) -> VelocityModel:
        return self.ground.column(self.shot_position_m + r)


class Surface(Model):
    """LAYER under a surface at z = level + slope·r (m), stepping up by `step_m` (m) past r = 20 m:
    each column's layers from its own surface, so they follow it."""

    level: float = 0.0
    slope: float = 0.0
    step_m: float = 0.0

    def at(self, r: float) -> VelocityModel:
        column = LAYER.column(r)
        z = self.level + self.slope * r + (self.step_m if r > 20.0 else 0.0)
        return column.replace(position=column.position.replace(z_m=z))


def _none(ground: VelocityModel, water_table_depth_m: float | None = None) -> Side:
    column = ground.column(0.0)
    return Side(ground=LineGround(change=LateralChange.NONE, left=column, right=column,
                                  change_start_m=0.0, change_end_m=0.0,
                                  water_table_depth_m=water_table_depth_m))  # fmt: skip


def _fault(
    water_table_depth_m: float | None = None,
    left: VelocityModel = THIN,
    right: VelocityModel = THICKER,
) -> Side:
    line = LineGround(change=LateralChange.FAULT, left=left.column(0.0), right=right.column(0.0),
                      change_start_m=FAULT_POSITION_M, change_end_m=FAULT_POSITION_M,
                      water_table_depth_m=water_table_depth_m)  # fmt: skip
    return Side(ground=line)


def _lens() -> Side:
    """LAYER on a grid, every metre out to 60 m and every 0.25 m down to 12 m, with a softer lens
    from 10 to 16 m along it and from 1 to 2.5 m down: its columns there hold two more layers."""
    grid = ground_grid(LAYER, np.arange(61.0), 0.25, 12.0)
    assert (
        grid.compressional_velocities_m_per_s is not None and grid.densities_kg_per_m3 is not None
    )  # ground_grid gives both
    x, depths_m = np.meshgrid(grid.positions_m, -grid.elevations_m, indexing="ij")
    inside = (x >= 10.0) & (x <= 16.0) & (depths_m >= 1.0) & (depths_m < 2.5)
    lens = grid.replace(
        shear_velocities_m_per_s=np.where(inside, 100.0, grid.shear_velocities_m_per_s),
        compressional_velocities_m_per_s=np.where(
            inside, 250.0, grid.compressional_velocities_m_per_s
        ),
        densities_kg_per_m3=np.where(inside, 1_700.0, grid.densities_kg_per_m3),
    )
    return Side(ground=lens)


def _graded() -> Side:
    """A grid's ground graded down to 8 m (Vs from 150 m/s up by 2 % a cell of 0.25 m, Vp twice
    it, its density up by 0.5 %), over a jump to a stiffer half-space: each step a boundary of
    its columns, the jump alone beyond MIN_JUMP_M."""
    grid = ground_grid(LAYER, np.arange(61.0), 0.25, 12.0)
    cell_indices = np.arange(grid.elevations_m.size)
    graded = cell_indices < 32  # down to 8 m
    shear_velocities_m_per_s = np.where(graded, 150.0 * 1.02**cell_indices, 600.0)
    densities_kg_per_m3 = np.where(graded, 1_800.0 * 1.005**cell_indices, 2_100.0)
    shape = grid.shear_velocities_m_per_s.shape
    return Side(
        ground=grid.replace(
            shear_velocities_m_per_s=np.broadcast_to(shear_velocities_m_per_s, shape).copy(),
            compressional_velocities_m_per_s=np.broadcast_to(
                2 * shear_velocities_m_per_s, shape
            ).copy(),
            densities_kg_per_m3=np.broadcast_to(densities_kg_per_m3, shape).copy(),
        )
    )


# Lines drawn by the ground families (a deep bedrock varying, steps with a fault, a stiff crust
# with a channel, a deep bedrock with a fault, another varying), 45 m long, kept as they were
# drawn; a fast half-space under bent boundaries (deep_fault): its transitions' cells once folded
# there.
DRAWN = {
    name: LineGround.model_validate(ground)
    for name, ground in json.loads(
        (DATA / "drawn_line_grounds.json").read_text(encoding="utf-8")
    ).items()
}
# Grounds whose columns' jumps differ in number, not their boundaries: those that are jumps in
# every column followed.
CONTRASTS = ["contrast", "deep_fault"]
# Each column's jumps followed (a water table, a change of Vp alone, inside the elements).
NAMES = [
    "layer",
    "inversion",
    "fault",
    "wet",
    "graded",
    *(name for name in DRAWN if name not in CONTRASTS),
]
# Grounds whose columns' layers change in number along the side: a water table crossing a
# boundary, a lens.
SHARED = ["crossing", "lens"]
SECTIONS = ["section", "section_fault"]  # plane strain, around a shot at x = 0


@cache
def meshes() -> dict[str, tuple[Mesh, Side]]:
    sides = {"layer": _none(LAYER), "inversion": _none(INVERSION), "fault": _fault(),
             "wet": _none(LAYER, 3.0), "graded": _graded(), "crossing": _fault(3.0),
             "contrast": _fault(left=SHARP, right=BLUNT), "lens": _lens()}  # fmt: skip
    for name, drawn in DRAWN.items():
        sides[name] = Side(ground=drawn, shot_position_m=SHOT_POSITION_M)
    named_meshes = {
        name: (side_mesh(side.at, STATION_POSITIONS_M, MAX_FREQUENCY_HZ, MIN_FREQUENCY_HZ), side)
        for name, side in sides.items()
    }
    for name, side in (("section", _none(LAYER)), ("section_fault", _fault())):
        named_meshes[name] = (
            section_mesh(side.at, SECTION_STATION_POSITIONS_M, MAX_FREQUENCY_HZ, MIN_FREQUENCY_HZ),
            side,
        )
    return named_meshes


@cache
def _slopes(name: str) -> tuple[np.ndarray, np.ndarray]:
    """The steepest slope of the boundaries of the ground `name` meshes every 5 cm from -100 m to
    300 m."""
    _, side = meshes()[name]
    r = np.arange(-100.0, 300.0, 0.05)
    depths_m = np.array([np.cumsum(side.at(float(x)).thicknesses_m[:-1]) for x in r])
    return r[1:], (np.abs(np.diff(depths_m, axis=0)) / 0.05).max(axis=1)


def _steepest(name: str, start: float, end: float) -> float:
    """The steepest slope of the boundaries of the ground `name` meshes within 5 m of start to
    end (m)."""
    r, slopes = _slopes(name)
    return float(slopes[(r >= start - 5.0) & (r <= end + 5.0)].max(initial=0.0))


def _ramp(side: Side) -> tuple[float, float] | None:
    """Where a fault's step lies on the side (r, m) and its ramp's half-width (m), or None."""
    ground = side.ground
    if not isinstance(ground, LineGround) or ground.change is not LateralChange.FAULT:
        return None
    r_m = ground.change_start_m - side.shot_position_m
    before, after = side.at(r_m - 1e-7), side.at(r_m + 1e-7)
    steps_m = np.abs(np.cumsum(after.thicknesses_m[:-1]) - np.cumsum(before.thicknesses_m[:-1]))
    return r_m, float(steps_m.max()) / 2


def _corners(mesh: Mesh) -> np.ndarray:
    return mesh.node_positions_m[mesh.element_nodes]  # (elements, 4, 2)


def _edges(mesh: Mesh) -> Counter[tuple[int, int]]:
    pairs = np.stack([mesh.element_nodes, np.roll(mesh.element_nodes, -1, axis=1)], axis=2).reshape(
        -1, 2
    )
    return Counter((int(min(a, b)), int(max(a, b))) for a, b in pairs)


def _layer_at(side: Side, r: float, depth_m: float) -> set[int]:
    """The layers (0 the top, the half-space last) holding `depth_m` (m) at `r`: two on a
    boundary."""
    return _holding(side.at(r), depth_m)


def _holding(column: VelocityModel, depth_m: float, followed: np.ndarray | None = None) -> set[int]:
    """The layers of `column` holding `depth_m` (m): two on a boundary; of its layers between the
    boundaries `followed` alone (one for each) where given."""
    layer_bottoms = np.cumsum(column.thicknesses_m[:-1])
    if followed is not None:
        layer_bottoms = layer_bottoms[followed]
    layer_tops = np.concatenate(([0.0], layer_bottoms))
    near = 1e-6
    return {i for i, top in enumerate(layer_tops) if top - near <= depth_m} & {
        i
        for i, bottom_depth_m in enumerate([*layer_bottoms, np.inf])
        if depth_m <= bottom_depth_m + near
    }


def _in_its_column(mesh: Mesh, side: Side | Surface, keep: np.ndarray | None = None) -> None:
    """Every point's values (density, Vp, Vs) are its column's there: a layer's holding its depth
    under its surface (either one on a boundary; the top one above the surface), or one across a
    jump of its column (a boundary the mesh follows) within an eighth of its element's lesser side
    (an edge straight across a bent boundary); of the elements `keep` only."""
    corners = _corners(mesh)
    reach = np.minimum(np.ptp(corners[..., 0], axis=1), np.ptp(corners[..., 1], axis=1)) / 8
    points = gll_points(mesh).reshape(-1, GLL_POINT_COUNT * GLL_POINT_COUNT, 2)
    point_properties = (
        np.stack(
            (
                mesh.densities_kg_per_m3,
                mesh.compressional_velocities_m_per_s,
                mesh.shear_velocities_m_per_s,
            )
        )
        .reshape(3, -1, GLL_POINT_COUNT * GLL_POINT_COUNT)
        .transpose(1, 2, 0)
    )
    reach = np.broadcast_to(reach[:, None], points.shape[:2])
    if keep is not None:
        points, point_properties, reach = points[keep], point_properties[keep], reach[keep]
    points, point_properties, reach = (
        points.reshape(-1, 2),
        point_properties.reshape(-1, 3),
        reach.ravel(),
    )
    for r in np.unique(points[:, 0]).tolist():
        at = points[:, 0] == r
        column = side.at(r)
        layer_bottoms_m = np.cumsum(column.thicknesses_m[:-1])
        depths_m = np.maximum(column.position.z_m - points[at, 1], 0.0)
        found_properties = point_properties[at]
        held = _held(found_properties, column, depths_m - 1e-6) | _held(
            found_properties, column, depths_m + 1e-6
        )
        for jump_m in layer_bottoms_m[_jumps_of(column)].tolist():
            across = _held(found_properties, column, jump_m - 1e-6) | _held(
                found_properties, column, jump_m + 1e-6
            )
            held |= (np.abs(depths_m - jump_m) <= reach[at]) & across
        assert held.all(), f"r = {r}: {found_properties[~held][:3]} at depths {depths_m[~held][:3]}"


def _jumps_of(column: VelocityModel) -> np.ndarray:
    """Whether each boundary of `column` is a jump: Vs or density changes across it by more than
    MIN_JUMP_M of its lesser side."""
    shares = [
        np.abs(np.diff(values)) / np.minimum(values[:-1], values[1:])
        for values in (
            np.asarray(column.shear_velocities_m_per_s),
            np.asarray(column.densities_kg_per_m3),
        )
    ]
    return np.maximum(*shares) > MIN_JUMP_M


def _away(name: str) -> np.ndarray:
    """The elements of the mesh of the ground `name` away from a fault's ramp (its own test) and
    from a boundary steeper than 45° (meshed at 45°)."""
    mesh, side = meshes()[name]
    corners = _corners(mesh)
    ramp = _ramp(side)
    near = np.zeros(len(corners), dtype=bool)
    if ramp is not None:
        near = np.abs(corners[:, :, 0] - ramp[0]).min(axis=1) <= ramp[1] + 3.0
    steep = [
        _steepest(name, float(quad[:, 0].min()), float(quad[:, 0].max())) > 1 for quad in corners
    ]
    return ~near & ~np.array(steep)


def _held(
    found_properties: np.ndarray, column: VelocityModel, depth_m: np.ndarray | float
) -> np.ndarray:
    """Whether the values `found_properties` (points, 3: density, Vp, Vs) are those of the layer of
    `column` holding `depth_m` (m, under its surface; one for every point, or theirs)."""
    assert column.densities_kg_per_m3 is not None  # a mesh's grounds hold theirs
    properties = np.column_stack(
        (
            column.densities_kg_per_m3,
            column.compressional_velocities_m_per_s,
            column.shear_velocities_m_per_s,
        )
    )
    held = properties[np.searchsorted(np.cumsum(column.thicknesses_m[:-1]), depth_m)]
    return np.isclose(found_properties, held, rtol=1e-6).all(axis=1)  # pyright: ignore[reportReturnType]


@pytest.mark.parametrize("name", NAMES + CONTRASTS + SHARED + SECTIONS)
def test_the_mesh_is_conforming_and_counterclockwise(name: str) -> None:
    mesh, _ = meshes()[name]
    corners = _corners(mesh)
    for i in range(4):  # the cross product at every corner: a convex, counterclockwise quad
        previous_corners, these_corners, next_corners = (
            corners[:, i - 1],
            corners[:, i],
            corners[:, (i + 1) % 4],
        )
        cross_products = (these_corners[:, 0] - previous_corners[:, 0]) * (
            next_corners[:, 1] - these_corners[:, 1]
        ) - (these_corners[:, 1] - previous_corners[:, 1]) * (
            next_corners[:, 0] - these_corners[:, 0]
        )
        assert (cross_products > 0).all()
    min_r_m, max_r_m, depth_m = (
        mesh.node_positions_m[:, 0].min(),
        mesh.node_positions_m[:, 0].max(),
        -mesh.node_positions_m[:, 1].min(),
    )
    for (a, b), count in _edges(mesh).items():
        assert count in (1, 2)
        if count == 1:  # a boundary edge lies on one of the domain's four sides
            (ra, za), (rb, zb) = mesh.node_positions_m[a], mesh.node_positions_m[b]
            on = [ra == rb == min_r_m, np.isclose(ra, max_r_m) and np.isclose(rb, max_r_m),
                  za == zb == 0, np.isclose(-za, depth_m) and np.isclose(-zb, depth_m)]  # fmt: skip
            assert any(on)
    assert len(np.unique(mesh.element_nodes)) == len(mesh.node_positions_m)


@pytest.mark.parametrize("name", NAMES + CONTRASTS + SECTIONS)
def test_each_point_holds_its_columns_values(name: str) -> None:
    mesh, side = meshes()[name]
    _in_its_column(mesh, side, _away(name))


@pytest.mark.parametrize("name", NAMES + SECTIONS)
def test_every_element_lies_between_two_of_its_columns_jumps(name: str) -> None:
    # The others inside it (a water table, a graded column's steps).
    mesh, side = meshes()[name]
    for quad in _corners(mesh)[_away(name)]:
        columns = [side.at(float(r)) for r, _ in quad]
        assert set.intersection(*(_holding(column, float(-z), _jumps_of(column))
                                  for column, (_, z) in zip(columns, quad, strict=True)))  # fmt: skip


def test_a_jump_not_in_every_column_lies_inside_the_elements() -> None:
    # SHARP's first boundary (3 m) is a jump, BLUNT's (4 m) none: the mesh follows the boundaries
    # that are jumps on both sides of the fault, each element between two of them, and SHARP's
    # first lies across its elements.
    mesh, side = meshes()["contrast"]
    ramp = _ramp(side)
    assert ramp is not None
    common = _jumps_of(SHARP.column(0.0)) & _jumps_of(BLUNT.column(0.0))
    np.testing.assert_array_equal(common, [False, True])
    corners = _corners(mesh)
    away = _away("contrast")
    for quad in corners[away]:
        assert set.intersection(*(_holding(side.at(float(r)), float(-z), common) for r, z in quad))
    tops_m, bottoms_m = -corners[:, :, 1].max(axis=1), -corners[:, :, 1].min(axis=1)
    left = corners[:, :, 0].max(axis=1) < ramp[0]
    assert (away & left & (tops_m < 3.0) & (bottoms_m > 3.0)).any()


@pytest.mark.parametrize("name", NAMES + CONTRASTS + SECTIONS)
def test_every_element_resolves_its_s_wave(name: str) -> None:
    mesh, _ = meshes()[name]
    corners = _corners(mesh)
    # Its slowest S wave probed every PROBE_STEP_M: a varying ground's a little slower between them.
    max_sizes = (
        MAX_ELEMENT_SIZE_M
        * mesh.shear_velocities_m_per_s.min(axis=(1, 2))
        / MAX_FREQUENCY_HZ
        * 1.01
    )
    assert (np.ptp(corners[:, :, 0], axis=1) <= max_sizes).all()  # wide
    sides = corners - np.roll(corners, -1, axis=1)
    upright = np.abs(sides[:, :, 0]) < 1e-9
    assert (np.where(upright, np.abs(sides[:, :, 1]), 0.0).max(axis=1) <= max_sizes).all()  # high


@pytest.mark.parametrize("name", NAMES + CONTRASTS + SHARED)
def test_no_element_touches_the_axis_at_a_corner_only(name: str) -> None:
    mesh, _ = meshes()[name]
    on_axis = mesh.node_positions_m[mesh.element_nodes][:, :, 0] == 0
    touching = np.flatnonzero(on_axis.any(axis=1))
    assert (on_axis[touching].sum(axis=1) == 2).all()  # a whole edge on the axis
    assert sorted(mesh.axial_edges[:, 0].tolist()) == touching.tolist()
    assert (mesh.node_positions_m[mesh.axial_edges[:, 1:], 0] == 0).all()


def test_the_source_element_is_no_wider_than_the_nearest_station() -> None:
    near_positions_m = np.array([0.25, 0.5, 1.0, 3.0])
    mesh = side_mesh(_none(LAYER).at, near_positions_m, MAX_FREQUENCY_HZ, MIN_FREQUENCY_HZ)
    corners = _corners(mesh)
    source_elements = np.flatnonzero(
        ((corners[:, :, 0] == 0) & (corners[:, :, 1] == 0)).any(axis=1)
    )
    assert source_elements.size == 1
    assert (
        np.ptp(corners[source_elements[0], :, 0]) <= 0.25
        and np.ptp(corners[source_elements[0], :, 1]) <= 0.25
    )


def test_a_softer_layer_below_keeps_the_layers_above_fine() -> None:
    mesh, _ = meshes()["inversion"]
    corners = _corners(mesh)
    crust = corners[(mesh.shear_velocities_m_per_s == 300.0).all(axis=(1, 2))]
    widths = np.ptp(crust[:, :, 0], axis=1)
    assert widths.max() <= MAX_ELEMENT_SIZE_M * 120.0 / MAX_FREQUENCY_HZ * (1 + 1e-9)


def test_more_points_per_wavelength_make_smaller_elements() -> None:
    mesh = side_mesh(
        _none(LAYER).at,
        STATION_POSITIONS_M,
        MAX_FREQUENCY_HZ,
        MIN_FREQUENCY_HZ,
        points_per_wavelength=10.0,
    )
    corners = _corners(mesh)
    max_sizes_m = (
        (GLL_POINT_COUNT - 1)
        / 10.0
        * mesh.shear_velocities_m_per_s.min(axis=(1, 2))
        / MAX_FREQUENCY_HZ
        * (1 + 1e-9)
    )
    assert (np.ptp(corners[:, :, 0], axis=1) <= max_sizes_m).all()
    assert np.ptp(corners[:, :, 0], axis=1).max() > max_sizes_m.max() / 2  # not finer than asked


def test_a_fault_is_a_ramp_of_45_degrees_centred_on_it() -> None:
    mesh, _ = meshes()["fault"]
    shear_velocities_m_per_s = mesh.shear_velocities_m_per_s
    top_nodes = set(
        mesh.element_nodes[(shear_velocities_m_per_s < 450.0).all(axis=(1, 2))].ravel().tolist()
    )
    under_nodes = set(
        mesh.element_nodes[(shear_velocities_m_per_s == 450.0).all(axis=(1, 2))].ravel().tolist()
    )
    shared_nodes = np.array(sorted(top_nodes & under_nodes))
    r_m, depths_m = mesh.node_positions_m[shared_nodes, 0], -mesh.node_positions_m[shared_nodes, 1]
    expected_m = np.clip(
        2.0 + (r_m - (FAULT_POSITION_M - 1.5)), 2.0, 5.0
    )  # 2 m down to 5 m over 3 m
    assert (
        np.abs(depths_m - expected_m).max() <= 0.25 * MAX_ELEMENT_SIZE_M * 150.0 / MAX_FREQUENCY_HZ
    )
    assert np.allclose(depths_m[r_m <= FAULT_POSITION_M - 1.5 - 1.4], 2.0)
    assert np.allclose(depths_m[r_m >= FAULT_POSITION_M + 1.5 + 1.4], 5.0)


def test_the_pml_is_right_and_bottom_with_its_corner() -> None:
    mesh, _ = meshes()["layer"]
    centres = _corners(mesh).mean(axis=1)
    region = dict.fromkeys(range(len(mesh.element_nodes)), 0)
    region.update(
        dict(zip(mesh.pml_regions[:, 0].tolist(), mesh.pml_regions[:, 1].tolist(), strict=True))
    )
    inner_r = min(centres[element, 0] for element, code in region.items() if code in (1, 3))
    inner_z = max(centres[element, 1] for element, code in region.items() if code in (2, 3))
    assert inner_r > STATION_POSITIONS_M.max() and inner_z < -5.0
    for element, code in region.items():
        right, below = centres[element, 0] >= inner_r, centres[element, 1] <= inner_z
        assert code == (1 if right and not below else 2 if below and not right else
                        3 if right and below else 0)  # fmt: skip
    max_r_m, depth_m = mesh.node_positions_m[:, 0].max(), -mesh.node_positions_m[:, 1].min()
    sides = {1: 0.0, 2: 0.0}
    for element, a, b, side in mesh.absorbing_edges.tolist():
        assert a in mesh.element_nodes[element] and b in mesh.element_nodes[element]
        (ra, za), (rb, zb) = mesh.node_positions_m[a], mesh.node_positions_m[b]
        sides[side] += abs(rb - ra) if side == 1 else abs(zb - za)
        assert (np.isclose(-za, depth_m) and np.isclose(-zb, depth_m)) if side == 1 else (
            np.isclose(ra, max_r_m) and np.isclose(rb, max_r_m))  # fmt: skip
    assert np.isclose(sides[1], max_r_m) and np.isclose(sides[2], depth_m)


def test_the_section_mesh_absorbs_on_three_sides() -> None:
    mesh, _ = meshes()["section"]
    assert not mesh.axisymmetric and mesh.axial_edges.size == 0
    corners = _corners(mesh)
    centres = corners.mean(axis=1)
    codes = np.zeros(len(mesh.element_nodes), dtype=np.int64)
    codes[mesh.pml_regions[:, 0]] = mesh.pml_regions[:, 1]
    across = np.isin(codes, (1, 3))
    left, right = across & (centres[:, 0] < 0), across & (centres[:, 0] > 0)
    inner_left, inner_right = centres[left, 0].max(), centres[right, 0].min()
    inner_z = centres[np.isin(codes, (2, 3)), 1].max()
    assert (
        inner_left < SECTION_STATION_POSITIONS_M.min()
        and inner_right > SECTION_STATION_POSITIONS_M.max()
    )
    assert inner_z < -5.0
    beyond = (centres[:, 0] <= inner_left) | (centres[:, 0] >= inner_right)
    below = centres[:, 1] <= inner_z
    expected = np.where(beyond & below, 3, np.where(below, 2, np.where(beyond, 1, 0)))
    np.testing.assert_array_equal(codes, expected)
    min_x_m, max_x_m = mesh.node_positions_m[:, 0].min(), mesh.node_positions_m[:, 0].max()
    assert np.isclose(max_x_m - corners[right, :, 0].min(), corners[left, :, 0].max() - min_x_m)
    depth_m = -mesh.node_positions_m[:, 1].min()
    lengths = dict.fromkeys((1, 2, 4), 0.0)
    for element, a, b, side in mesh.absorbing_edges.tolist():
        assert a in mesh.element_nodes[element] and b in mesh.element_nodes[element]
        (xa, za), (xb, zb) = mesh.node_positions_m[a], mesh.node_positions_m[b]
        on = {1: [-za, -zb], 2: [xa, xb], 4: [xa, xb]}[side]
        assert np.allclose(on, {1: depth_m, 2: max_x_m, 4: min_x_m}[side])
        lengths[side] += abs(xb - xa) if side == 1 else abs(zb - za)
    assert np.allclose([lengths[1], lengths[2], lengths[4]], [max_x_m - min_x_m, depth_m, depth_m])
    # The shot's elements, on either side of it, no wider nor taller than the nearest station's
    # distance.
    source_elements = np.flatnonzero(
        ((corners[:, :, 0] == 0) & (corners[:, :, 1] == 0)).any(axis=1)
    )
    assert source_elements.size == 2
    assert (np.ptp(corners[source_elements], axis=1) <= 1.0).all()


def test_the_pml_is_as_many_coarsest_elements_thick_as_asked() -> None:
    def thickness(mesh: Mesh) -> tuple[float, float]:
        """The PML's thickness (m) along r and down."""
        corners = _corners(mesh)
        codes = np.zeros(len(mesh.element_nodes), dtype=np.int64)
        codes[mesh.pml_regions[:, 0]] = mesh.pml_regions[:, 1]
        max_r_m, depth_m = mesh.node_positions_m[:, 0].max(), -mesh.node_positions_m[:, 1].min()
        inner_r = corners[np.isin(codes, (1, 3)), :, 0].min()
        inner_z = -corners[np.isin(codes, (2, 3)), :, 1].max()
        return float(max_r_m - inner_r), float(depth_m - inner_z)

    four = thickness(
        side_mesh(_none(LAYER).at, STATION_POSITIONS_M, MAX_FREQUENCY_HZ, MIN_FREQUENCY_HZ)
    )
    six = thickness(
        side_mesh(
            _none(LAYER).at,
            STATION_POSITIONS_M,
            MAX_FREQUENCY_HZ,
            MIN_FREQUENCY_HZ,
            pml_element_count=6,
        )
    )
    assert np.allclose(np.array(six) / np.array(four), 1.5)


def test_a_water_table_crossing_a_boundary_keeps_the_dry_boundaries_as_mesh_lines() -> None:
    # The table, 3 m down, lies under the fault's boundary on its left (2 m) and over it on its
    # right (5 m): the mesh follows the boundaries without it, and below it every element's Vp
    # is the water's.
    mesh, side = meshes()["crossing"]
    dry = _fault()
    ramp = _ramp(dry)
    assert ramp is not None
    corners = _corners(mesh)
    away = np.abs(corners[:, :, 0] - ramp[0]).min(axis=1) > ramp[1] + 3.0
    _in_its_column(mesh, side, away)
    for element in np.flatnonzero(away).tolist():
        r, z = corners[element].mean(axis=0)
        (layer,) = _layer_at(dry, float(r), float(-z))
        assert all(layer in _layer_at(dry, float(x), float(-y)) for x, y in corners[element])
    under = gll_points(mesh)[..., 1] < -3.0 - 1e-6
    assert (mesh.compressional_velocities_m_per_s[away[:, None, None] & under] >= 1_500.0).all()


def test_a_lens_is_meshed_its_points_the_grounds() -> None:
    mesh, side = meshes()["lens"]
    _in_its_column(mesh, side)
    corners = _corners(mesh)
    assert (mesh.shear_velocities_m_per_s == 100.0).any()  # the lens is in it
    # The boundary every column shares (5 m) is a line of the mesh; above it, every element
    # resolves the lens's S wave, the slowest there anywhere.
    depths_m = -corners[:, :, 1]
    above = (depths_m <= 5.0 + 1e-9).all(axis=1)
    assert (above | (depths_m >= 5.0 - 1e-9).all(axis=1)).all()
    max_sizes = (
        np.where(above, MAX_ELEMENT_SIZE_M * 100.0, MAX_ELEMENT_SIZE_M * 450.0)
        / MAX_FREQUENCY_HZ
        * (1 + 1e-9)
    )
    assert (np.ptp(corners[:, :, 0], axis=1) <= max_sizes).all()
    sides = corners - np.roll(corners, -1, axis=1)
    upright = np.abs(sides[:, :, 0]) < 1e-9
    assert (np.where(upright, np.abs(sides[:, :, 1]), 0.0).max(axis=1) <= max_sizes).all()


def test_the_time_step_keeps_every_element_stable() -> None:
    mesh, _ = meshes()["layer"]
    corners = _corners(mesh)
    shortest_sides = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2).min(axis=1)
    max_compressional_velocities_m_per_s = mesh.compressional_velocities_m_per_s.max(axis=(1, 2))
    assert (
        0
        < mesh.max_time_step_s
        <= 0.5 * float((0.17 * shortest_sides / max_compressional_velocities_m_per_s).min())
    )


# The meshes of the grounds above, each level at z = 0 (their node_positions_m, element_nodes,
# axial_edges, pml_regions and absorbing_edges), as they were before the surface and before their
# values went by the point; since then a water table lies inside the elements (wet), and a jump on
# one side of a fault only (deep_fault).
FLAT = {"channel": "0c6bbd291cdc4ed5", "crossing": "bf128f15f531b7e1",
        "deep_varying": "daf00dec00398797",
        "fault": "bf128f15f531b7e1", "inversion": "ccb4c9ac22f1a4ad", "layer": "e1ab37416874f1c9",
        "lens": "3e034847ca922f61", "section": "0a22fec5bb5edecd",
        "section_fault": "2cc73e9d9687d171", "steps_fault": "9a5f1fc7cb49cd80",
        "varying": "38ea2dca94544c31"}  # fmt: skip


def test_a_level_ground_is_meshed_node_for_node_as_before() -> None:
    digests = {}
    for name, (mesh, _) in sorted(meshes().items()):
        np.testing.assert_array_equal(mesh.surface_points_m[:, 1], 0.0)
        digest = hashlib.sha256()
        for field in (
            "node_positions_m",
            "element_nodes",
            "axial_edges",
            "pml_regions",
            "absorbing_edges",
        ):
            digest.update(np.ascontiguousarray(getattr(mesh, field)).tobytes())
        digests[name] = digest.hexdigest()[:16]
    assert {name: digests[name] for name in FLAT} == FLAT


def test_a_level_ground_lower_down_is_its_mesh_at_0_lowered() -> None:
    level, _ = meshes()["layer"]
    lower = side_mesh(
        Surface(level=-2.0).at, STATION_POSITIONS_M, MAX_FREQUENCY_HZ, MIN_FREQUENCY_HZ
    )
    np.testing.assert_allclose(
        lower.node_positions_m, level.node_positions_m - (0.0, 2.0), rtol=0, atol=1e-9
    )
    for field in (
        "element_nodes",
        "densities_kg_per_m3",
        "compressional_velocities_m_per_s",
        "shear_velocities_m_per_s",
        "axial_edges",
        "pml_regions",
        "absorbing_edges",
    ):
        np.testing.assert_array_equal(getattr(lower, field), getattr(level, field))
    np.testing.assert_array_equal(lower.surface_points_m[:, 1], -2.0)


@pytest.mark.parametrize("meshed", ["side", "section"])
def test_the_top_is_the_surface_at_45_degrees_at_most_level_beside_the_absorbing_layers(
    meshed: str,
) -> None:
    surface = Surface(slope=0.1, step_m=2.0)
    mesh = (
        side_mesh(surface.at, STATION_POSITIONS_M, MAX_FREQUENCY_HZ, MIN_FREQUENCY_HZ)
        if meshed == "side"
        else section_mesh(
            surface.at, SECTION_STATION_POSITIONS_M, MAX_FREQUENCY_HZ, MIN_FREQUENCY_HZ
        )
    )
    r, z = mesh.surface_points_m.T
    assert (np.diff(r) > 0).all()
    corners = _corners(mesh)
    codes = np.zeros(len(mesh.element_nodes), dtype=np.int64)
    codes[mesh.pml_regions[:, 0]] = mesh.pml_regions[:, 1]
    across = np.isin(codes, (1, 3))
    centres = corners.mean(axis=1)
    inner_right = corners[across & (centres[:, 0] > 0), :, 0].min()
    left = across & (centres[:, 0] < 0)
    inner_left = corners[left, :, 0].max() if left.any() else -np.inf
    inside = (r >= inner_left) & (r <= inner_right)
    true = np.array([surface.at(float(x)).position.z_m for x in r])
    # On the surface away from its step, at 45° at most, level from the absorbing layers out.
    away = inside & (np.abs(r - 20.0) > 2.0)
    np.testing.assert_allclose(z[away], true[away], rtol=0, atol=1e-9)
    assert (np.abs(np.diff(z)) <= np.diff(r) * (1 + 1e-9)).all()
    np.testing.assert_array_equal(z[r >= inner_right], z[r == inner_right][0])
    np.testing.assert_array_equal(z[r <= inner_left], z[r == inner_left][0] if left.any() else [])
    # The top's nodes are the mesh's highest at their r, its elements convex, each its column's
    # away from the step's ramp (its half-width 1 m; see the fault's test).
    on_top = {tuple(node) for node in mesh.surface_points_m.tolist()}
    for node in mesh.node_positions_m.tolist():
        here_m = mesh.surface_points_m[mesh.surface_points_m[:, 0] == node[0]]
        assert tuple(node) in on_top or not here_m.size or node[1] < here_m[0, 1]
    for i in range(4):
        previous_corners, these_corners, next_corners = (
            corners[:, i - 1],
            corners[:, i],
            corners[:, (i + 1) % 4],
        )
        cross_products = (these_corners[:, 0] - previous_corners[:, 0]) * (
            next_corners[:, 1] - these_corners[:, 1]
        ) - (these_corners[:, 1] - previous_corners[:, 1]) * (
            next_corners[:, 0] - these_corners[:, 0]
        )
        assert (cross_products > 0).all()
    away = np.abs(corners[:, :, 0] - 20.0).min(axis=1) > 1.0 + 3.0
    _in_its_column(mesh, surface, away)


def test_a_graded_ground_is_meshed_by_its_jumps_its_steps_inside_the_elements() -> None:
    # Its 32 steps down to 8 m are no lines of the mesh: its elements there as large as its
    # slowest S wave allows, not a cell high; its jump at 8 m is one.
    mesh, _ = meshes()["graded"]
    depths_m = -_corners(mesh)[:, :, 1]
    above = (depths_m <= 8.0 + 1e-9).all(axis=1)
    assert (above | (depths_m >= 8.0 - 1e-9).all(axis=1)).all()
    heights_m = np.ptp(depths_m[above], axis=1)
    assert heights_m.min() >= 4 * 0.25
    assert len(np.unique(np.round(depths_m[above], 6))) <= 8 + 1  # its lines down to 8 m


def test_a_water_table_lies_inside_the_elements_each_point_wet_under_it() -> None:
    mesh, _ = meshes()["wet"]
    depths_m = -gll_points(mesh)[..., 1]
    across = (depths_m.min(axis=(1, 2)) < 3.0 - 1e-6) & (depths_m.max(axis=(1, 2)) > 3.0 + 1e-6)
    across &= depths_m.max(axis=(1, 2)) < 5.0  # in LAYER's top layer
    assert across.any()  # the table, a change of Vp alone, is no line of the mesh
    compressional_velocities_m_per_s = mesh.compressional_velocities_m_per_s[across]
    np.testing.assert_array_equal(
        compressional_velocities_m_per_s[depths_m[across] > 3.0 + 1e-6], 1_500.0
    )
    np.testing.assert_array_equal(
        compressional_velocities_m_per_s[depths_m[across] < 3.0 - 1e-6], 300.0
    )


def test_an_elements_points_are_its_corners_mapped_gll_and_gly_along_r_on_the_axis() -> None:
    # SPECFEM2D's, as it saves them (SAVE_MODEL = gll): [eta][xi], xi from the element's first
    # node to its second, the axis at its first and fourth on the axis.
    mesh, _ = meshes()["layer"]
    points, corners = gll_points(mesh), _corners(mesh)
    for (j, i), corner in (((0, 0), 0), ((0, -1), 1), ((-1, -1), 2), ((-1, 0), 3)):
        np.testing.assert_allclose(points[:, j, i], corners[:, corner], rtol=0, atol=1e-12)
    on_axis = np.isin(np.arange(len(corners)), mesh.axial_edges[:, 0])
    np.testing.assert_array_equal(corners[on_axis][:, [0, 3], 0], 0.0)
    for held, expected_shares in ((on_axis, [0.0, 0.2461, 0.5662, 0.8544, 1.0]),
                                  (~on_axis, [0.0, 0.1727, 0.5, 0.8273, 1.0])):  # fmt: skip
        r = points[held][:, 0, :, 0]
        shares = (r - r[:, :1]) / (r[:, -1:] - r[:, :1])
        np.testing.assert_allclose(
            shares, np.broadcast_to(expected_shares, shares.shape), atol=1e-4
        )


def test_a_mesh_needs_its_grounds_densities() -> None:
    # A wave's amplitudes follow the densities themselves: a ground whose densities are not known
    # has no mesh.
    unknown = _none(LAYER.replace(densities_kg_per_m3=None))

    with pytest.raises(ValueError, match="no densities"):
        side_mesh(unknown.at, STATION_POSITIONS_M, MAX_FREQUENCY_HZ, MIN_FREQUENCY_HZ)
