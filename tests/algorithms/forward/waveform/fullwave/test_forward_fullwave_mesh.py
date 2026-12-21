"""The meshes of a shot's ground (mesh), axisymmetric of a side of it or plane strain of the
section around it, on the ground's own boundaries, free-form (Gmsh's) or in rows (straight
columns, rows along the boundaries): conforming, each element inside one region of the ground with
the boundaries it meets as its edges (whatever the jump across them), the top the ground's surface
(a cliff included), each element's points its region's material, resolving each region's S wave at
the wavelet's top frequency, the axis, the source element and the absorbing layers as SPECFEM2D
needs them."""

import json
import sys
from collections import Counter
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import scipy.linalg
from data_folder import DATA
from layered_grounds import layered
from scipy.spatial import KDTree

from sigpipe.algorithms.forward.waveform.fullwave.mesh import (
    ABSORBING_VIEW,
    DENSITY_VIEW,
    GLL_POINT_COUNT,
    MIN_ELEMENT_QUALITY,
    STABLE_FRACTION,
    VP_VIEW,
    VS_VIEW,
    critical_time_step_s,
    element_qualities,
    gll_points,
    mesh_layout,
    section_mesh,
    side_mesh,
    write_msh,
)
from sigpipe.algorithms.forward.waveform.fullwave.runs import mesh_files, run_places
from sigpipe.algorithms.grounds.drawing.ground import drawn_ground
from sigpipe.algorithms.grounds.rasters import cell_properties
from sigpipe.algorithms.grounds.regions import boundaries, region_indices, region_properties
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.objects.coordinate import POSITION_MARGIN_M, Coordinate
from sigpipe.objects.forward.mesh import Mesh, MeshedRun
from sigpipe.objects.forward.modeling import PML_ELEMENT_COUNT, POINTS_PER_WAVELENGTH, Meshing
from sigpipe.objects.grounds.drawing import (
    Circle,
    Drawing,
    DrawnGround,
    Ellipse,
    Interface,
    Layer,
    ModeledGround,
    WaterTable,
)
from sigpipe.objects.grounds.ground import LateralChange, ProfileGround
from sigpipe.objects.grounds.petro_model import Soil, SoilType
from sigpipe.objects.grounds.velocity_model import (
    Elastic,
    VelocityGrid,
    VelocityModel,
    VelocitySection,
)
from sigpipe.objects.model import Model

MAX_FREQUENCY_HZ, MIN_FREQUENCY_HZ = 60.0, 5.0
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
# Two grounds alike but for their first boundary's contrast: a jump in SHARP (Vs up 13 %), a small
# one in BLUNT (Vs up 7 %): both are lines of the mesh.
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
# LAYER's top layer split at 3 m into two alike but for their Vp: no jump of Vs or of density,
# a line of the mesh all the same.
VP_JUMP = layered(
    thicknesses_m=(3.0, 2.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 150.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 1_500.0, 1_500.0),
    densities_kg_per_m3=(1_800.0, 1_800.0, 2_000.0),
)
STATION_POSITIONS_M = np.arange(1.0, 31.0)
SECTION_STATION_POSITIONS_M = np.array([-14.0, -9.0, -3.0, -1.0, 1.0, 2.0, 5.0, 17.0, 30.0])
FAULT_POSITION_M = 12.3
SHOT_POSITION_M = 5.0  # the profiles' shot, its side to the right


def _profile(
    change: LateralChange, left: VelocityModel, right: VelocityModel, end_m: float
) -> ProfileGround:
    return ProfileGround(
        change=change,
        left=left.column(0.0),
        right=right.column(0.0),
        change_start_m=FAULT_POSITION_M,
        change_end_m=end_m,
    )


def _fault(left: VelocityModel = THIN, right: VelocityModel = THICKER) -> ProfileGround:
    return _profile(LateralChange.FAULT, left, right, FAULT_POSITION_M)


def _channel() -> ProfileGround:
    """THIN's ground with a channel of THICKER's from 12.3 to 18.3 m."""
    return _profile(LateralChange.CHANNEL, THIN, THICKER, FAULT_POSITION_M + 6.0)


def _raster(lens: bool) -> VelocityGrid:
    """LAYER on a grid, every metre out to 60 m and every 0.25 m down to 12 m: with `lens`, a
    softer lens from 10 to 16 m along it and from 1 to 2.5 m down; without, graded down to 8 m
    (Vs from 150 m/s up by 2 % a cell, Vp twice it) over a jump to a stiffer half-space."""
    grid = ground_grid(LAYER, np.arange(61.0), 0.25, 12.0)
    assert (
        grid.compressional_velocities_m_per_s is not None and grid.densities_kg_per_m3 is not None
    )  # ground_grid gives both
    if lens:
        x, depths_m = np.meshgrid(grid.positions_m, -grid.elevations_m, indexing="ij")
        inside = (x >= 10.0) & (x <= 16.0) & (depths_m >= 1.0) & (depths_m < 2.5)
        return grid.replace(
            shear_velocities_m_per_s=np.where(inside, 100.0, grid.shear_velocities_m_per_s),
            compressional_velocities_m_per_s=np.where(
                inside, 250.0, grid.compressional_velocities_m_per_s
            ),
            densities_kg_per_m3=np.where(inside, 1_700.0, grid.densities_kg_per_m3),
        )
    cell_indices = np.arange(grid.elevations_m.size)
    graded = cell_indices < 32  # down to 8 m
    shear_velocities_m_per_s = np.where(graded, 150.0 * 1.02**cell_indices, 600.0)
    densities_kg_per_m3 = np.where(graded, 1_800.0 * 1.005**cell_indices, 2_100.0)
    shape = grid.shear_velocities_m_per_s.shape
    return grid.replace(
        shear_velocities_m_per_s=np.broadcast_to(shear_velocities_m_per_s, shape).copy(),
        compressional_velocities_m_per_s=np.broadcast_to(
            2 * shear_velocities_m_per_s, shape
        ).copy(),
        densities_kg_per_m3=np.broadcast_to(densities_kg_per_m3, shape).copy(),
    )


def _cliff() -> VelocitySection:
    """LAYER at x = -20, 0 and 20 m, the last 3 m up: the surface steps up by 3 m half way between
    the last two, at x = 10 m, a cliff."""
    return VelocitySection(
        models=tuple(
            LAYER.replace(position=Coordinate(x_m=x_m, y_m=0.0, z_m=z_m))
            for x_m, z_m in ((-20.0, 0.0), (0.0, 0.0), (20.0, 3.0))
        )
    )


OPAQUE = Elastic(
    shear_velocity_m_per_s=100.0, compressional_velocity_m_per_s=250.0, density_kg_per_m3=1_700.0
)


def _drawing(lens: bool = True) -> DrawnGround:
    """LAYER drawn, with a `lens`, a circle of a softer material 1.5 m in radius in its top layer
    around x = 14 m, 2.5 m down, under a surface of straight lines rising 1.5 m to x = 10 m and
    falling back to x = 20 m."""
    top = Elastic(
        shear_velocity_m_per_s=150.0,
        compressional_velocity_m_per_s=300.0,
        density_kg_per_m3=1_800.0,
    )
    rock = Elastic(
        shear_velocity_m_per_s=450.0,
        compressional_velocity_m_per_s=900.0,
        density_kg_per_m3=2_000.0,
    )
    drawing = Drawing(
        span_m=(-10.0, 50.0),
        depth_m=30.0,
        cell_m=(0.5, 0.25),
        interfaces=(Interface(points_m=((0.0, 6.5),)),),
        layers=(Layer(name="top", material=top), Layer(name="rock", material=rock)),
        shapes=(Circle(name="lens", center_m=(14.0, 4.0), radius_m=1.5, material=OPAQUE),) * lens,
        surface=Interface(points_m=((-10.0, 1.5), (10.0, 0.0), (20.0, 1.5), (50.0, 1.5))),
    )
    return drawn_ground(drawing, Path())


class Case(Model):
    """A ground meshed around a shot at `shot_position_m` (m along it), its `mesh`."""

    mesh: Mesh
    ground: ModeledGround
    shot_position_m: float


# Lines drawn by the ground families (a deep bedrock varying, steps with a fault, a stiff crust
# with a channel, a deep bedrock with a fault, another varying), 45 m long, kept as they were
# drawn; a fast half-space under bent boundaries (deep_fault).
DRAWN = {
    name: ProfileGround.model_validate(ground)
    for name, ground in json.loads(
        (DATA / "drawn_profile_grounds.json").read_text(encoding="utf-8")
    ).items()
}
# The side meshes of grounds followed boundary by boundary, then those read as rasters.
FOLLOWED = [
    "layer",
    "inversion",
    "fault",
    "channel",
    "vp_jump",
    "contrast",
    "drawing",
    *DRAWN,
]
RASTERS = ["lens", "graded"]
SECTIONS = ["section", "section_fault", "cliff"]  # plane strain, around a shot at x = 0
# The same grounds meshed in rows (meshing "rows", plane strain's alone: each a section around its
# shot, its stations those of the side meshes), the drawing without its circle (a closed boundary,
# the free-form mesh's): named "rows:" and the ground's name.
ROWS = [f"rows:{name}" for name in [*FOLLOWED, *RASTERS, *SECTIONS]]


def _rows(*names: str) -> list[str]:
    """`names` and the rows meshes of their grounds."""
    return [*names, *(f"rows:{name}" for name in names if f"rows:{name}" in ROWS)]


@cache
def cases() -> dict[str, Case]:
    grounds: dict[str, tuple[ModeledGround, float]] = {
        "layer": (LAYER, 0.0),
        "inversion": (INVERSION, 0.0),
        "fault": (_fault(), SHOT_POSITION_M),
        "channel": (_channel(), SHOT_POSITION_M),
        "vp_jump": (VP_JUMP, 0.0),
        "contrast": (_fault(left=SHARP, right=BLUNT), SHOT_POSITION_M),
        "drawing": (_drawing(), SHOT_POSITION_M),
        "lens": (_raster(lens=True), 0.0),
        "graded": (_raster(lens=False), 0.0),
        **{name: (drawn, SHOT_POSITION_M) for name, drawn in DRAWN.items()},
    }
    found: dict[str, Case] = {}
    meshings: tuple[tuple[Meshing, str], ...] = (("free", ""), ("rows", "rows:"))
    for name, (ground, shot_m) in grounds.items():
        for meshing, prefix in meshings:
            meshed_ground = _drawing(lens=False) if prefix and name == "drawing" else ground
            found[f"{prefix}{name}"] = Case(
                mesh=_meshed(
                    meshing,
                    meshed_ground,
                    shot_m,
                    0.0,
                    STATION_POSITIONS_M,
                    np.zeros(len(STATION_POSITIONS_M)),
                ),
                ground=meshed_ground,
                shot_position_m=shot_m,
            )
    for meshing, prefix in meshings:
        for name, section_ground in (
            ("section", LAYER),
            ("section_fault", _fault()),
            ("cliff", _cliff()),
        ):
            found[f"{prefix}{name}"] = Case(
                mesh=section_mesh(
                    section_ground,
                    0.0,
                    0.0,
                    SECTION_STATION_POSITIONS_M,
                    np.zeros(len(SECTION_STATION_POSITIONS_M)),
                    MAX_FREQUENCY_HZ,
                    MIN_FREQUENCY_HZ,
                    meshing=meshing,
                ),
                ground=section_ground,
                shot_position_m=0.0,
            )
    return found


def _meshed(
    meshing: Meshing,
    ground: ModeledGround,
    shot_position_m: float,
    source_depth_m: float,
    station_positions_m: np.ndarray,
    station_depths_m: np.ndarray,
    *,
    points_per_wavelength: float = POINTS_PER_WAVELENGTH,
    pml_element_count: int = PML_ELEMENT_COUNT,
) -> Mesh:
    """The side mesh of these places, free-form; in rows (plane strain's alone), the section around
    the shot with the same stations, on its right."""
    places = (
        ground,
        shot_position_m,
        source_depth_m,
        station_positions_m,
        station_depths_m,
        MAX_FREQUENCY_HZ,
        MIN_FREQUENCY_HZ,
    )
    if meshing == "free":
        return side_mesh(
            *places,
            points_per_wavelength=points_per_wavelength,
            pml_element_count=pml_element_count,
        )
    return section_mesh(
        *places,
        points_per_wavelength=points_per_wavelength,
        pml_element_count=pml_element_count,
        meshing="rows",
    )


def _corners(mesh: Mesh) -> np.ndarray:
    return mesh.node_positions_m[mesh.element_nodes]  # (elements, 4, 2)


def _inside(mesh: Mesh, fractions: tuple[float, ...] = (0.25, 0.4, 0.5, 0.6, 0.75)) -> np.ndarray:
    """Points inside each element (elements, points, 2: r, z in m): its bilinear map at the
    `fractions` of each of its directions."""
    u, v = np.meshgrid(fractions, fractions, indexing="ij")
    weights = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], axis=-1).reshape(-1, 4)
    return np.einsum("pc,ecd->epd", weights, _corners(mesh))


def _edges(mesh: Mesh) -> Counter[tuple[int, int]]:
    pairs = np.stack([mesh.element_nodes, np.roll(mesh.element_nodes, -1, axis=1)], axis=2).reshape(
        -1, 2
    )
    return Counter((int(min(a, b)), int(max(a, b))) for a, b in pairs)


def _pml_codes(mesh: Mesh) -> np.ndarray:
    codes = np.zeros(len(mesh.element_nodes), dtype=np.int64)
    codes[mesh.pml_regions[:, 0]] = mesh.pml_regions[:, 1]
    return codes


@pytest.mark.parametrize("name", [*FOLLOWED, *RASTERS, *SECTIONS, *ROWS])
def test_the_mesh_is_conforming_and_counterclockwise(name: str) -> None:
    mesh = cases()[name].mesh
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
    min_r_m, max_r_m, bottom_m = (
        mesh.node_positions_m[:, 0].min(),
        mesh.node_positions_m[:, 0].max(),
        mesh.node_positions_m[:, 1].min(),
    )
    top = {tuple(point) for point in mesh.surface_points_m.tolist()}
    for (a, b), count in _edges(mesh).items():
        assert count in (1, 2)
        if count == 1:  # a boundary edge lies on the top or on one of the domain's three sides
            (ra, za), (rb, zb) = mesh.node_positions_m[a], mesh.node_positions_m[b]
            on = [
                (ra, za) in top and (rb, zb) in top,
                np.isclose(ra, min_r_m) and np.isclose(rb, min_r_m),
                np.isclose(ra, max_r_m) and np.isclose(rb, max_r_m),
                np.isclose(za, bottom_m) and np.isclose(zb, bottom_m),
            ]
            assert any(on)
    assert len(np.unique(mesh.element_nodes)) == len(mesh.node_positions_m)


# The grounds whose boundaries are straight, or a circle (an edge between two nodes on it leaves it
# by a few millimetres): their elements' inner points lie in one region.
STRAIGHT = ["layer", "inversion", "fault", "channel", "vp_jump", "contrast", "drawing"]


@pytest.mark.parametrize("name", _rows(*STRAIGHT, *SECTIONS))
def test_every_element_lies_in_one_region(name: str) -> None:
    # The points inside each element, a quarter of its size from its edges at least, lie in one
    # region of the ground (a layer of a side of a fault, a channel's, a drawing's circle, a
    # section's column), whatever the jump across the boundary that separates it from the next.
    case = cases()[name]
    points_m = _inside(case.mesh) + np.array([case.shot_position_m, 0.0])
    regions = region_indices(case.ground, points_m.reshape(-1, 2)).reshape(points_m.shape[:2])
    assert (regions == regions[:, :1]).all(), np.flatnonzero(
        (regions != regions[:, :1]).any(axis=1)
    )
    assert len(np.unique(regions)) > 1  # not one region alone


@pytest.mark.parametrize("name", _rows(*RASTERS))
def test_a_raster_is_meshed_by_its_surface_alone_and_read_by_the_point(name: str) -> None:
    case = cases()[name]
    assert isinstance(case.ground, VelocityGrid)
    mesh = case.mesh
    points_m = gll_points(mesh)
    expected = cell_properties(
        case.ground, points_m.reshape(-1, 2) + np.array([case.shot_position_m, 0.0])
    )
    for found, wanted in zip(
        (
            mesh.shear_velocities_m_per_s,
            mesh.compressional_velocities_m_per_s,
            mesh.densities_kg_per_m3,
        ),
        expected,
        strict=True,
    ):
        np.testing.assert_array_equal(found.reshape(-1), wanted)
    # A cell's edge is no line of the mesh: the elements are as large as the slowest S wave of
    # their points allows (a quarter metre of cells would be eight of them across 2 m).
    corners = _corners(mesh)
    heights_m = np.ptp(corners[:, :, 1], axis=1)
    depths_m = -corners[:, :, 1]
    assert heights_m[(depths_m < 12.0).all(axis=1)].max() > 4 * 0.25
    if name.removeprefix("rows:") == "lens":
        assert (mesh.shear_velocities_m_per_s == 100.0).any()  # the lens is in it
        across = (depths_m.min(axis=1) < 1.0 - 1e-6) & (depths_m.max(axis=1) > 1.0 + 1e-6)
        assert across.any()  # its top (1 m down) a cell's edge inside the elements


@pytest.mark.parametrize("name", _rows(*STRAIGHT, *SECTIONS))
def test_each_element_takes_its_regions_material_at_its_points(name: str) -> None:
    case = cases()[name]
    mesh = case.mesh
    points_m = gll_points(mesh)
    centers_m = _inside(mesh, (0.5,))[:, 0]
    regions = region_indices(case.ground, centers_m + np.array([case.shot_position_m, 0.0]))
    found = np.stack(
        (
            mesh.shear_velocities_m_per_s,
            mesh.compressional_velocities_m_per_s,
            mesh.densities_kg_per_m3,
        )
    )
    for region in np.unique(regions).tolist():
        held = np.flatnonzero(regions == region)
        wanted = region_properties(
            case.ground,
            region,
            points_m[held].reshape(-1, 2) + np.array([case.shot_position_m, 0.0]),
            np.repeat(centers_m[held] + np.array([case.shot_position_m, 0.0]), 25, axis=0),
        )
        np.testing.assert_allclose(
            found[:, held].reshape(3, -1), wanted, rtol=1e-9, err_msg=f"region {region}"
        )


def _layer_values(column: VelocityModel, depths_m: np.ndarray) -> np.ndarray:
    """The shear and compressional velocities and the density (3, depths) of the layer of
    `column` holding each of `depths_m` (m under its surface), either one on a boundary."""
    assert column.densities_kg_per_m3 is not None
    properties = np.column_stack(
        (
            column.shear_velocities_m_per_s,
            column.compressional_velocities_m_per_s,
            column.densities_kg_per_m3,
        )
    )
    bottoms_m = np.cumsum(column.thicknesses_m[:-1])
    return properties[np.searchsorted(bottoms_m, depths_m)].T


@pytest.mark.parametrize("name", _rows("fault"))
def test_a_fault_is_a_line_of_the_mesh_each_side_following_its_own_layers(name: str) -> None:
    # THIN (its interface 2 m down) left of x = 12.3 m, THICKER (5 m) right of it: no ramp, no
    # element across the fault or either interface, each point its own side's layer's.
    case = cases()[name]
    mesh = case.mesh
    corners = _corners(mesh)
    x_m = corners[:, :, 0] + case.shot_position_m
    left, right = (
        (x_m <= FAULT_POSITION_M + 1e-9).all(axis=1),
        (x_m >= FAULT_POSITION_M - 1e-9).all(axis=1),
    )
    assert (left | right).all() and left.any() and right.any()
    depths_m = -corners[:, :, 1]
    for side, interface_m in ((left, 2.0), (right, 5.0)):
        above = (depths_m <= interface_m + 1e-9).all(axis=1)
        below = (depths_m >= interface_m - 1e-9).all(axis=1)
        assert ((above | below) | ~side).all()
    points_m = gll_points(mesh)
    for side, model in ((left, THIN), (right, THICKER)):
        held = np.flatnonzero(side)
        depths_m = -points_m[held, :, :, 1]
        found = np.stack(
            (
                mesh.shear_velocities_m_per_s[held],
                mesh.compressional_velocities_m_per_s[held],
                mesh.densities_kg_per_m3[held],
            )
        )
        wanted = _layer_values(model.column(0.0), depths_m.ravel()).reshape(found.shape)
        edge = np.isclose(depths_m, 2.0 if model is THIN else 5.0, atol=1e-9)
        np.testing.assert_allclose(found[:, ~edge], wanted[:, ~edge], rtol=1e-9)


@pytest.mark.parametrize("name", _rows("vp_jump", "contrast"))
def test_a_jump_of_vp_alone_and_a_small_one_are_followed_too(name: str) -> None:
    # VP_JUMP's boundary at 3 m changes Vp alone, BLUNT's (4 m, on the fault's right) Vs by 7 %:
    # lines of the mesh as much as a jump of 100 %.
    case = cases()[name]
    corners = _corners(case.mesh)
    depths_m = -corners[:, :, 1]
    x_m = corners[:, :, 0] + case.shot_position_m
    for held, boundaries_m in (
        (np.ones(len(corners), dtype=bool), (3.0,))
        if name.removeprefix("rows:") == "vp_jump"
        else ((x_m >= FAULT_POSITION_M - 1e-9).all(axis=1), (4.0, 8.0)),
        *(
            ()
            if name.removeprefix("rows:") == "vp_jump"
            else (((x_m <= FAULT_POSITION_M + 1e-9).all(axis=1), (3.0, 6.0)),)
        ),
    ):
        for boundary_m in boundaries_m:
            above = (depths_m <= boundary_m + 1e-9).all(axis=1)
            below = (depths_m >= boundary_m - 1e-9).all(axis=1)
            assert ((above | below) | ~held).all(), boundary_m
            assert (above & held).any() and (below & held).any()
    if name.removeprefix("rows:") == "vp_jump":
        points_m = gll_points(case.mesh)
        depths = -points_m[..., 1]
        top = (depths <= 3.0 + 1e-9).all(axis=(1, 2))
        under = (depths >= 3.0 - 1e-9).all(axis=(1, 2)) & (depths <= 5.0 + 1e-9).all(axis=(1, 2))
        np.testing.assert_array_equal(case.mesh.compressional_velocities_m_per_s[top], 300.0)
        np.testing.assert_array_equal(case.mesh.compressional_velocities_m_per_s[under], 1_500.0)


@pytest.mark.parametrize("name", _rows("layer", "cliff", "fault", "drawing", "section_fault"))
def test_the_mesh_s_top_is_the_ground_s_surface(name: str) -> None:
    # Every top node lies on the surface (1e-6 m), on a cliff's wall between its two elevations,
    # and none above it; the top between two nodes is a line of the mesh at the surface's elevation
    # (a straight line or a cliff's wall).
    case = cases()[name]
    mesh = case.mesh
    r, z = mesh.surface_points_m.T
    x_m = r + case.shot_position_m
    if isinstance(case.ground, DrawnGround):
        surface = case.ground.drawing.surface
        assert surface is not None
        xs, depths = np.array(surface.points_m).T

        def elevations(positions_m: np.ndarray) -> np.ndarray:
            return np.repeat(-np.interp(positions_m, xs, depths)[:, None], 2, axis=1)

        # its straight lines' corners are nodes
        for corner_x, corner_depth in surface.points_m:
            if x_m.min() < corner_x < x_m.max():
                assert np.isclose(z[np.isclose(x_m, corner_x)], -corner_depth, atol=1e-6).any()
    else:

        def elevations(positions_m: np.ndarray) -> np.ndarray:
            return np.array(
                [
                    [
                        case.ground.column(float(x) - 1e-9).position.z_m,
                        case.ground.column(float(x) + 1e-9).position.z_m,
                    ]
                    for x in positions_m
                ]
            )

    on_top = elevations(x_m)
    assert (z >= on_top.min(axis=1) - 1e-6).all() and (z <= on_top.max(axis=1) + 1e-6).all()
    nodes_m = mesh.node_positions_m
    highest = elevations(nodes_m[:, 0] + case.shot_position_m).max(axis=1)
    assert (nodes_m[:, 1] <= highest + 1e-6).all()
    if name.removeprefix("rows:") == "cliff":
        wall = np.isclose(x_m, 10.0)
        assert wall.sum() >= 2
        np.testing.assert_allclose([z[wall].min(), z[wall].max()], [0.0, 3.0], atol=1e-6)
    for (r0, z0), (r1, z1) in zip(
        mesh.surface_points_m[:-1], mesh.surface_points_m[1:], strict=True
    ):
        if np.isclose(r0, r1):
            continue  # a wall
        middle_elevations = elevations(np.array([(r0 + r1) / 2 + case.shot_position_m]))[0]
        assert np.isclose(z0, z1, atol=1e-6) or isinstance(case.ground, DrawnGround)
        assert np.abs((z0 + z1) / 2 - middle_elevations).min() <= 1e-6


@pytest.mark.parametrize("name", [*FOLLOWED, *RASTERS, *SECTIONS, *ROWS])
def test_every_element_resolves_its_s_wave(name: str) -> None:
    mesh = cases()[name].mesh
    corners = _corners(mesh)
    longest_m = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2).max(axis=1)
    max_sizes_m = (
        (GLL_POINT_COUNT - 1)
        / POINTS_PER_WAVELENGTH
        * mesh.shear_velocities_m_per_s.min(axis=(1, 2))
        / MAX_FREQUENCY_HZ
    )
    assert (longest_m <= max_sizes_m * (1 + 1e-9)).all()


def _hill() -> DrawnGround:
    """LAYER's two materials drawn under a hill 2 m high 20 m along x from the shot, 8 m wide (its
    slopes 0.21 at most): its surface smooth, the soft layer's base 5 m under it."""
    x_m = np.arange(-120.0, 141.0, 2.0)
    depths_m = 2.0 - 2.0 * np.exp(-(((x_m - 20.0) / 8.0) ** 2))
    drawing = Drawing(
        span_m=(-120.0, 140.0),
        depth_m=200.0,
        cell_m=(1.0, 0.5),
        interfaces=(
            Interface(
                points_m=tuple(zip(x_m.tolist(), (depths_m + 5.0).tolist(), strict=True)),
                smooth=True,
            ),
        ),
        layers=(
            Layer(
                name="soft",
                material=Elastic(
                    shear_velocity_m_per_s=150.0,
                    compressional_velocity_m_per_s=300.0,
                    density_kg_per_m3=1_800.0,
                ),
            ),
            Layer(
                name="rock",
                material=Elastic(
                    shear_velocity_m_per_s=450.0,
                    compressional_velocity_m_per_s=900.0,
                    density_kg_per_m3=2_000.0,
                ),
            ),
        ),
        surface=Interface(
            points_m=tuple(zip(x_m.tolist(), depths_m.tolist(), strict=True)), smooth=True
        ),
    )
    return drawn_ground(drawing, Path())


@pytest.mark.parametrize("pml_element_count", [3, 4, 5, 6])
def test_the_elements_under_a_curved_surface_come_out_nearly_square(
    pml_element_count: int,
) -> None:
    # Skewed quadrilaterals (a corner of 14 degrees, quality 0.05) cost a time step three times
    # shorter: where an interface bends, the elements are square nearly. Gmsh leaves a corner flat
    # along the surface by chance (the PML's thickness decides the nodes there), the mesh is
    # made again then: none of these four comes out with one.
    stations_m = np.arange(5.0, 53.0)
    stations_m = np.concatenate((-stations_m[::-1], stations_m))
    mesh = section_mesh(
        _hill(),
        0.0,
        0.0,
        stations_m,
        np.zeros(len(stations_m)),
        90.0,
        MIN_FREQUENCY_HZ,
        pml_element_count=pml_element_count,
    )
    qualities = element_qualities(mesh)
    assert qualities.min() > 0.3
    assert np.median(qualities) > 0.9


def _one_point_lines(line: str, smooth: bool) -> DrawnGround:
    """Sand 2 m thick over LAYER's rock, under a surface 0.5 m down and a water table 1 m down,
    each line of one point; `line` (the sand's base, the surface or the water table) drawn
    `smooth`."""
    drawing = Drawing(
        span_m=(-8.0, 8.0),
        depth_m=6.0,
        cell_m=(0.5, 0.25),
        interfaces=(Interface(points_m=((0.0, 2.0),), smooth=smooth and line == "layer"),),
        layers=(
            Layer(
                name="sand",
                material=Soil(
                    soil=SoilType.SAND, coordination_number=9.0, non_slipping_fraction=0.3
                ),
            ),
            Layer(
                name="rock",
                material=Elastic(
                    shear_velocity_m_per_s=450.0,
                    compressional_velocity_m_per_s=900.0,
                    density_kg_per_m3=2_000.0,
                ),
            ),
        ),
        surface=Interface(points_m=((0.0, 0.5),), smooth=smooth and line == "surface"),
        water_table=WaterTable(points_m=((0.0, 1.0),), smooth=smooth and line == "water_table"),
    )
    return drawn_ground(drawing, Path())


@pytest.mark.parametrize("line", ["layer", "surface", "water_table"])
def test_a_line_of_one_point_drawn_smooth_is_meshed_as_drawn_straight(line: str) -> None:
    # A line of one point is flat, smooth or not: the mesh follows it by its point, not by its
    # samples (hundreds of points in a row, which Gmsh meets with elements a millimetre long and
    # flat corners).
    stations_m = np.array([-6.0, -3.0, 3.0, 6.0])
    smooth, straight = (
        section_mesh(
            _one_point_lines(line, drawn_smooth),
            0.0,
            0.0,
            stations_m,
            np.zeros(stations_m.size),
            MAX_FREQUENCY_HZ,
            MIN_FREQUENCY_HZ,
        )
        for drawn_smooth in (True, False)
    )
    assert mesh_files(smooth) == mesh_files(straight)
    assert element_qualities(smooth).min() >= MIN_ELEMENT_QUALITY


@pytest.mark.parametrize("name", [*FOLLOWED, *RASTERS, *SECTIONS, *ROWS])
def test_no_element_is_folded_or_degenerate(name: str) -> None:
    qualities = element_qualities(cases()[name].mesh)
    assert qualities.min() > 0
    if name in ROWS:  # rows of rectangles, long ones where the rows' layer is faster, none flat
        assert qualities.min() >= MIN_ELEMENT_QUALITY
    else:
        assert np.median(qualities) > 0.7  # most are nearly rectangles


@pytest.mark.parametrize("name", ROWS)
def test_a_rows_mesh_stands_in_straight_columns_its_rows_along_the_boundaries(name: str) -> None:
    # Each element's left and right sides are vertical (its first and fourth nodes at one r, its
    # second and third at another): the columns run straight down, the rows between them along the
    # ground's boundaries (test_every_element_lies_in_one_region, test_a_fault_is_a_line...).
    corners = _corners(cases()[name].mesh)
    np.testing.assert_allclose(corners[:, 0, 0], corners[:, 3, 0], rtol=0, atol=1e-9)
    np.testing.assert_allclose(corners[:, 1, 0], corners[:, 2, 0], rtol=0, atol=1e-9)
    assert (corners[:, 1, 0] > corners[:, 0, 0]).all()


@pytest.mark.parametrize("name", [*FOLLOWED, *RASTERS])
def test_no_element_touches_the_axis_at_a_corner_only(name: str) -> None:
    mesh = cases()[name].mesh
    on_axis = mesh.node_positions_m[mesh.element_nodes][:, :, 0] == 0
    touching = np.flatnonzero(on_axis.any(axis=1))
    assert (on_axis[touching].sum(axis=1) == 2).all()  # a whole edge on the axis
    assert sorted(mesh.axial_edges[:, 0].tolist()) == touching.tolist()
    assert (mesh.node_positions_m[mesh.axial_edges[:, 1:], 0] == 0).all()
    for element, lower, upper in mesh.axial_edges.tolist():  # its first node the lower one
        nodes = mesh.element_nodes[element].tolist()
        assert nodes[0] == lower and nodes[3] == upper
        assert mesh.node_positions_m[lower, 1] < mesh.node_positions_m[upper, 1]


@pytest.mark.parametrize("meshing", ["free", "rows"])
def test_the_source_element_is_no_wider_than_the_nearest_station(
    meshing: Literal["free", "rows"],
) -> None:
    near_positions_m = np.array([0.25, 0.5, 1.0, 3.0])
    mesh = _meshed(meshing, LAYER, 0.0, 0.0, near_positions_m, np.zeros(len(near_positions_m)))
    corners = _corners(mesh)
    holding = _holding(mesh, (0.0, 0.0))
    assert holding.size >= 1
    sides_m = np.linalg.norm(corners[holding] - np.roll(corners[holding], -1, axis=1), axis=2)
    assert sides_m.max() <= 0.25 * (1 + 1e-9)


@pytest.mark.parametrize("meshing", ["free", "rows"])
def test_a_buried_sources_elements_are_no_wider_than_the_nearest_stations_distance(
    meshing: Literal["free", "rows"],
) -> None:
    # The source 3 m down, the nearest station 0.5 m from it (at r = 0.3 m, 3.4 m down), the
    # others on the surface: the elements around the source are as small as near the surface.
    stations_m, depths_m = np.array([0.3, 1.0, 3.0, 6.0]), np.array([3.4, 0.0, 0.0, 0.0])
    mesh = _meshed(meshing, LAYER, 0.0, 3.0, stations_m, depths_m)
    corners = _corners(mesh)
    holding = _holding(mesh, (0.0, -3.0))
    assert holding.size >= 1
    sides_m = np.linalg.norm(corners[holding] - np.roll(corners[holding], -1, axis=1), axis=2)
    assert sides_m.max() <= 0.5 * (1 + 1e-9)
    # A source deeper than a wavelength needs: the PML begins two of its elements under it (the
    # half-space's Vs 450 m/s), where the layout says.
    layout = mesh_layout(
        LAYER, 0.0, 120.0, stations_m, depths_m, MAX_FREQUENCY_HZ, MIN_FREQUENCY_HZ,
        axisymmetric=True,
    )  # fmt: skip
    assert layout.pml_top_m == pytest.approx(-120.0 - 2 * layout.size_per_velocity_s * 450.0)
    assert layout.source_position_m.tolist() == [0.0, -120.0]
    assert layout.nearest_station_m == pytest.approx(np.hypot(0.3, 120.0 - 3.4))
    deep = _meshed(meshing, LAYER, 0.0, 120.0, stations_m, depths_m)
    deep_corners, codes = _corners(deep), _pml_codes(deep)
    assert deep_corners[np.isin(codes, (2, 3)), :, 1].max() == pytest.approx(layout.pml_top_m)


@pytest.mark.parametrize(
    ("source_depth_m", "station_depths_m", "said"),
    [
        (0.0, np.array([0.0, -0.5, 0.0, 0.0]), "stations' depths"),
        (0.0, np.array([0.0, 0.0, 0.0]), "stations' depths"),
        (0.0, np.array([0.0, np.nan, 0.0, 0.0]), "stations' depths"),
        (-1.0, np.zeros(4), "source's depth"),
        (np.inf, np.zeros(4), "source's depth"),
    ],
    ids=["above the surface", "one short", "NaN", "the source above", "the source nowhere"],
)
def test_a_mesh_refuses_depths_that_place_no_source_or_station(
    source_depth_m: float, station_depths_m: np.ndarray, said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        mesh_layout(
            LAYER,
            0.0,
            source_depth_m,
            np.array([0.5, 1.0, 3.0, 6.0]),
            station_depths_m,
            MAX_FREQUENCY_HZ,
            MIN_FREQUENCY_HZ,
            axisymmetric=True,
        )


@pytest.mark.parametrize("axisymmetric", [True, False], ids=["on the axis", "on the shot"])
def test_a_mesh_refuses_a_station_at_the_shot_up_to_rounding(axisymmetric: bool) -> None:
    # A station's distance from the shot summed from spacings, 0 up to rounding.
    at_the_shot_m = 0.1 + 0.2 - 0.3
    with pytest.raises(ValueError, match="The stations must lie"):
        mesh_layout(
            LAYER,
            0.0,
            0.0,
            np.array([at_the_shot_m, 1.0, 3.0, 6.0]),
            np.zeros(4),
            MAX_FREQUENCY_HZ,
            MIN_FREQUENCY_HZ,
            axisymmetric=axisymmetric,
        )


@pytest.mark.parametrize("meshing", ["free", "rows"])
def test_more_points_per_wavelength_make_smaller_elements(meshing: Literal["free", "rows"]) -> None:
    mesh = _meshed(
        meshing,
        LAYER,
        0.0,
        0.0,
        STATION_POSITIONS_M,
        np.zeros(len(STATION_POSITIONS_M)),
        points_per_wavelength=10.0,
    )
    corners = _corners(mesh)
    longest_m = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2).max(axis=1)
    max_sizes_m = (
        (GLL_POINT_COUNT - 1)
        / 10.0
        * mesh.shear_velocities_m_per_s.min(axis=(1, 2))
        / MAX_FREQUENCY_HZ
    )
    assert (longest_m <= max_sizes_m * (1 + 1e-9)).all()
    assert longest_m.max() > max_sizes_m.max() / 3  # not finer than asked, as far as it can be


@pytest.mark.parametrize("name", ["layer"])
def test_the_pml_is_right_and_bottom_with_its_corner(name: str) -> None:
    mesh = cases()[name].mesh
    corners = _corners(mesh)
    codes = _pml_codes(mesh)
    inner_r = corners[np.isin(codes, (1, 3)), :, 0].min()
    inner_z = corners[np.isin(codes, (2, 3)), :, 1].max()
    assert inner_r > STATION_POSITIONS_M.max() and inner_z < -5.0
    # where the PML begins is a straight line of the mesh: every element lies wholly in a region
    right, within = (
        (corners[..., 0] >= inner_r - 1e-6).all(axis=1),
        (corners[..., 0] <= inner_r + 1e-6).all(axis=1),
    )
    below, above = (
        (corners[..., 1] <= inner_z + 1e-6).all(axis=1),
        (corners[..., 1] >= inner_z - 1e-6).all(axis=1),
    )
    assert ((right | within) & (below | above)).all()
    np.testing.assert_array_equal(
        codes, np.where(right & below, 3, np.where(right, 1, np.where(below, 2, 0)))
    )
    max_r_m, depth_m = mesh.node_positions_m[:, 0].max(), -mesh.node_positions_m[:, 1].min()
    sides = {1: 0.0, 2: 0.0}
    for element, a, b, side in mesh.absorbing_edges.tolist():
        assert a in mesh.element_nodes[element] and b in mesh.element_nodes[element]
        (ra, za), (rb, zb) = mesh.node_positions_m[a], mesh.node_positions_m[b]
        sides[side] += abs(rb - ra) if side == 1 else abs(zb - za)
        assert (np.isclose(-za, depth_m) and np.isclose(-zb, depth_m)) if side == 1 else (
            np.isclose(ra, max_r_m) and np.isclose(rb, max_r_m))  # fmt: skip
    assert np.isclose(sides[1], max_r_m) and np.isclose(sides[2], depth_m)


def _holding(mesh: Mesh, point_m: tuple[float, float]) -> np.ndarray:
    """The elements of `mesh` whose closed quadrilateral holds `point_m` (r, z in m)."""
    corners = _corners(mesh)
    along = np.roll(corners, -1, axis=1) - corners
    to_point = np.asarray(point_m) - corners
    cross_products = along[..., 0] * to_point[..., 1] - along[..., 1] * to_point[..., 0]
    return np.flatnonzero((cross_products >= -1e-9).all(axis=1))


@pytest.mark.parametrize("name", _rows("section"))
def test_the_section_mesh_absorbs_on_three_sides(name: str) -> None:
    mesh = cases()[name].mesh
    assert not mesh.axisymmetric and mesh.axial_edges.size == 0
    corners = _corners(mesh)
    centers = corners.mean(axis=1)
    codes = _pml_codes(mesh)
    across = np.isin(codes, (1, 3))
    left, right = across & (centers[:, 0] < 0), across & (centers[:, 0] > 0)
    inner_left, inner_right = centers[left, 0].max(), centers[right, 0].min()
    inner_z = centers[np.isin(codes, (2, 3)), 1].max()
    assert (
        inner_left < SECTION_STATION_POSITIONS_M.min()
        and inner_right > SECTION_STATION_POSITIONS_M.max()
    )
    assert inner_z < -5.0
    beyond = (centers[:, 0] <= inner_left) | (centers[:, 0] >= inner_right)
    below = centers[:, 1] <= inner_z
    expected = np.where(beyond & below, 3, np.where(below, 2, np.where(beyond, 1, 0)))
    np.testing.assert_array_equal(codes, expected)
    min_x_m, max_x_m = mesh.node_positions_m[:, 0].min(), mesh.node_positions_m[:, 0].max()
    depth_m = -mesh.node_positions_m[:, 1].min()
    lengths = dict.fromkeys((1, 2, 4), 0.0)
    for element, a, b, side in mesh.absorbing_edges.tolist():
        assert a in mesh.element_nodes[element] and b in mesh.element_nodes[element]
        (xa, za), (xb, zb) = mesh.node_positions_m[a], mesh.node_positions_m[b]
        on = {1: [-za, -zb], 2: [xa, xb], 4: [xa, xb]}[side]
        assert np.allclose(on, {1: depth_m, 2: max_x_m, 4: min_x_m}[side])
        lengths[side] += abs(xb - xa) if side == 1 else abs(zb - za)
    assert np.isclose(lengths[1], max_x_m - min_x_m)
    assert np.isclose(lengths[2], depth_m) and np.isclose(lengths[4], depth_m)
    # The shot's elements, on either side of it, no longer than the nearest station's distance.
    source_elements = _holding(mesh, (0.0, 0.0))
    assert source_elements.size >= 1
    sides_m = np.linalg.norm(
        corners[source_elements] - np.roll(corners[source_elements], -1, axis=1), axis=2
    )
    assert sides_m.max() <= 1.0 * (1 + 1e-9)


def _column_heights(mesh: Mesh, x_m: float) -> np.ndarray:
    """The heights (m) of the bottom PML's elements that hold r = `x_m`, from the PML's top down."""
    corners, codes = _corners(mesh), _pml_codes(mesh)
    holding = (
        (codes == 2) & (corners[..., 0].min(axis=1) <= x_m) & (corners[..., 0].max(axis=1) >= x_m)
    )
    tops_m, bottoms_m = corners[holding][..., 1].max(axis=1), corners[holding][..., 1].min(axis=1)
    return (tops_m - bottoms_m)[np.argsort(-tops_m)]


def test_the_rows_of_an_axisymmetric_meshs_bottom_pml_grow_outward() -> None:
    # SPECFEM2D's C-PML grows, at a grid scale, in a column of equal elements beside the axis (an
    # elastic run over a layer, test_a_layer_over_a_half_space_images_its_true_mode_0): the rows
    # differ, taller outward. A section has no axis: its rows are alike, free-form or in rows.
    heights_m = _column_heights(cases()["layer"].mesh, 0.5)
    assert len(heights_m) >= 4 and (np.diff(heights_m) > 0).all()
    assert heights_m[-1] > 1.5 * heights_m[0]
    for name in ("section", "rows:section"):
        section_heights_m = _column_heights(cases()[name].mesh, 0.5)
        assert (
            len(section_heights_m) >= 4 and section_heights_m.max() < 1.15 * section_heights_m.min()
        )


@pytest.mark.parametrize("meshing", ["free", "rows"])
@pytest.mark.parametrize("pml_element_count", [4, 6])
def test_the_pml_is_as_many_elements_thick_as_asked_at_least(
    pml_element_count: int, meshing: Literal["free", "rows"]
) -> None:
    mesh = _meshed(
        meshing,
        LAYER,
        0.0,
        0.0,
        STATION_POSITIONS_M,
        np.zeros(len(STATION_POSITIONS_M)),
        pml_element_count=pml_element_count,
    )
    corners = _corners(mesh)
    codes = _pml_codes(mesh)
    # The right PML (a section's left one too, on its other side)
    right, bottom = (codes == 1) & (corners[..., 0].min(axis=1) >= 0), codes == 2
    z_top, z_bottom = corners[right][..., 1].max() - 1.0, corners[right][..., 1].min() + 1.0
    for z_m in np.linspace(z_top, z_bottom, 15):  # a horizontal line through the right PML
        crossed = (
            right & (corners[..., 1].min(axis=1) <= z_m) & (corners[..., 1].max(axis=1) >= z_m)
        )
        assert crossed.sum() >= pml_element_count
    x_left, x_right = corners[bottom][..., 0].min() + 0.3, corners[bottom][..., 0].max() - 0.3
    for x_m in np.linspace(x_left, x_right, 15):  # a vertical line through the bottom one
        crossed = (
            bottom & (corners[..., 0].min(axis=1) <= x_m) & (corners[..., 0].max(axis=1) >= x_m)
        )
        assert crossed.sum() >= pml_element_count


@pytest.mark.parametrize(
    ("axisymmetric", "meshing"),
    [(True, "free"), (False, "free"), (False, "rows")],
    ids=["side", "section, free-form", "section, rows"],
)
def test_without_an_absorbing_layer_the_mesh_ends_where_its_pml_would_begin(
    axisymmetric: bool, meshing: Meshing
) -> None:
    # Stacey's condition or free edges: no PML element, the mesh's sides and bottom where C-PML
    # would begin, each absorbing edge on one of them.
    stations_m = STATION_POSITIONS_M if axisymmetric else SECTION_STATION_POSITIONS_M
    places = (LAYER, 0.0, 0.0, stations_m, np.zeros(len(stations_m)), MAX_FREQUENCY_HZ,
              MIN_FREQUENCY_HZ)  # fmt: skip
    pml = mesh_layout(*places, axisymmetric=axisymmetric)
    layout = mesh_layout(*places, axisymmetric=axisymmetric, pml_element_count=0)
    mesh = (
        side_mesh(*places, pml_element_count=0)
        if axisymmetric
        else section_mesh(*places, pml_element_count=0, meshing=meshing)
    )

    assert (layout.right_m, layout.bottom_m) == pytest.approx((pml.right_pml_m, pml.pml_top_m))
    assert layout.left_m == pytest.approx(0.0 if axisymmetric else pml.left_pml_m)
    assert mesh.pml_regions.shape == (0, 2)
    assert element_qualities(mesh).min() > 0.0  # no row of no height where the PML would be
    r_m, z_m = mesh.node_positions_m[:, 0], mesh.node_positions_m[:, 1]
    assert (r_m.min(), r_m.max(), z_m.min()) == pytest.approx(
        (layout.left_m, layout.right_m, layout.bottom_m)
    )
    edge = {1: (1, layout.bottom_m), 2: (0, layout.right_m), 4: (0, layout.left_m)}
    for _, a, b, side in mesh.absorbing_edges.tolist():
        coordinate, at_m = edge[side]
        assert mesh.node_positions_m[[a, b], coordinate] == pytest.approx([at_m, at_m])


@pytest.mark.parametrize("name", _rows(*DRAWN))
def test_a_smooth_boundary_is_followed_within_its_chords(name: str) -> None:
    # An edge is straight between two nodes on an interface: it leaves the interface by L² / 8R at
    # most, a quarter of its length L where the interface's bend has a radius of curvature of L / 2.
    case = cases()[name]
    ground = case.ground
    assert isinstance(ground, ProfileGround)
    nodes = case.mesh.node_positions_m
    edges = np.array(sorted(_edges(case.mesh)))
    along = np.linspace(0.0, 1.0, 40)[:, None, None]
    edge_points = (nodes[edges[:, 0]] * (1 - along) + nodes[edges[:, 1]] * along).transpose(1, 0, 2)
    lengths = np.linalg.norm(nodes[edges[:, 0]] - nodes[edges[:, 1]], axis=1)
    tree = KDTree(edge_points.reshape(-1, 2))
    interfaces = boundaries(ground, case.shot_position_m, case.shot_position_m + 52.0).interfaces
    assert interfaces
    for interface in interfaces:
        positions = np.linspace(interface.points_m[0, 0], interface.points_m[-1, 0], 600)
        elevations = np.interp(positions, interface.points_m[:, 0], interface.points_m[:, 1])
        inside = positions < case.shot_position_m + 52.0
        points = np.column_stack((positions - case.shot_position_m, elevations))[inside]
        reached, nearest = tree.query(points)
        assert (reached <= 0.25 * lengths[nearest // 40]).all()


def _one_dimensional_largest_eigenvalue(element_count: int, size_m: float) -> float:
    """The largest eigenvalue of the wave operator (speed 1) on `element_count` elements of
    `size_m` in a line, free at its ends, 5 GLL points an element, the mass lumped: from the
    degree 4 GLL points (Legendre's) and the textbook derivative matrix, assembled densely."""
    nodes = np.array([-1.0, -np.sqrt(3 / 7), 0.0, np.sqrt(3 / 7), 1.0])
    weights = np.array([1 / 10, 49 / 90, 32 / 45, 49 / 90, 1 / 10])
    legendre = np.polynomial.legendre.Legendre.basis(4)(nodes)
    differences = nodes[:, None] - nodes[None, :] + np.eye(5)
    derivatives = legendre[:, None] / legendre[None, :] / differences
    derivatives[np.arange(5), np.arange(5)] = [-5.0, 0.0, 0.0, 0.0, 5.0]
    stiffness_of_one = (2 / size_m) * derivatives.T @ np.diag(weights) @ derivatives
    count = 4 * element_count + 1
    stiffness, masses = np.zeros((count, count)), np.zeros(count)
    for element in range(element_count):
        points = slice(4 * element, 4 * element + 5)
        stiffness[points, points] += stiffness_of_one
        masses[points] += size_m / 2 * weights
    return float(scipy.linalg.eigh(stiffness, np.diag(masses), eigvals_only=True)[-1])


def _grid(
    element_counts: tuple[int, int],
    sizes_m: tuple[float, float],
    turns: int = 0,
    angle: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """The nodes' positions (n, 2) and the elements' corner nodes (m, 4) of a grid of rectangles,
    turned by `angle`, its nodes in a random order, the corners of every second element
    started `turns` places on (the same element, its xi and eta the others')."""
    columns, rows = element_counts
    x, y = np.meshgrid(np.arange(columns + 1) * sizes_m[0], np.arange(rows + 1) * sizes_m[1])
    positions = np.column_stack((x.ravel(), y.ravel()))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    number = np.arange((columns + 1) * (rows + 1)).reshape(rows + 1, columns + 1)
    corners = np.stack(
        (number[:-1, :-1], number[:-1, 1:], number[1:, 1:], number[1:, :-1]), axis=-1
    ).reshape(-1, 4)
    turned = np.arange(len(corners)) % 2 == 1
    corners[turned] = np.roll(corners[turned], turns, axis=1)
    order = np.random.default_rng(seed).permutation(len(positions))
    return (positions @ rotation.T)[np.argsort(order)], order[corners]


@pytest.mark.parametrize(("turns", "angle"), [(0, 0.0), (2, 0.0), (1, 0.0), (3, 0.6)])
def test_the_critical_time_step_of_a_grid_of_rectangles_is_that_of_its_two_lines(
    turns: int, angle: float
) -> None:
    # A grid of rectangles with its mass lumped is separable: its operator's largest eigenvalue is
    # the sum of its two lines', the same however its nodes are numbered, however its elements'
    # corners are started or the grid turned.
    positions, corners = _grid((5, 4), (1.0, 0.6), turns=turns, angle=angle)
    speed = 1.7
    expected = 2 / (
        speed
        * np.sqrt(
            _one_dimensional_largest_eigenvalue(5, 1.0)
            + _one_dimensional_largest_eigenvalue(4, 0.6)
        )
    )
    speeds = np.full(len(corners), speed)
    found = critical_time_step_s(positions, corners, speeds, np.zeros(len(corners), dtype=bool))
    assert found == pytest.approx(expected, rel=2e-3)  # its eigenvalue found to a thousandth


def test_the_critical_time_step_is_less_with_a_faster_element_and_with_skewed_elements() -> None:
    positions, corners = _grid((6, 6), (1.0, 1.0))
    elements = np.zeros(len(corners), dtype=bool)
    speeds = np.full(len(corners), 2.0)
    found = critical_time_step_s(positions, corners, speeds, elements)
    faster = speeds.copy()
    faster[7] = 4.0  # one element twice as fast: the others hold its wave back, not all of it
    assert found / 2 < critical_time_step_s(positions, corners, faster, elements) < found * 0.8
    sheared = positions @ np.array([[1.0, 0.0], [1.5, 1.0]]).T  # its elements' corners 33.7 degrees
    assert critical_time_step_s(sheared, corners, speeds, elements) < found / 1.5


@pytest.mark.parametrize("shift", [(-1.5, -1.5), (-0.9, -0.1)], ids=["folded", "degenerate"])
def test_a_folded_or_degenerate_element_has_a_critical_time_step_too(
    shift: tuple[float, float],
) -> None:
    # The mesh's checks say it is not one to run: its step is a number all the same (the second
    # corner of the element left collinear with two others, its map singular at a point).
    positions, corners = _grid((4, 4), (1.0, 1.0))
    positions = positions.copy()
    positions[corners[5, 2]] += shift
    elements = np.zeros(len(corners), dtype=bool)
    found = critical_time_step_s(positions, corners, np.full(len(corners), 1.0), elements)
    straight = critical_time_step_s(
        *_grid((4, 4), (1.0, 1.0)), np.full(len(corners), 1.0), elements
    )
    assert 0 < found < straight


def test_the_time_step_is_the_stable_fraction_of_the_critical_one_of_each_mesh() -> None:
    for name in _rows("layer", "fault", "drawing"):
        mesh = cases()[name].mesh
        on_axis = np.isin(np.arange(len(mesh.element_nodes)), mesh.axial_edges[:, 0])
        critical_s = critical_time_step_s(
            mesh.node_positions_m,
            mesh.element_nodes,
            mesh.compressional_velocities_m_per_s.max(axis=(1, 2)),
            on_axis,
        )
        assert mesh.max_time_step_s == pytest.approx(STABLE_FRACTION * critical_s, rel=1e-9)
        # the distances between neighbouring GLL points never allow less than a fraction of it
        points_m = gll_points(mesh)
        along = np.linalg.norm(np.diff(points_m, axis=2), axis=-1).min(axis=(1, 2))
        across = np.linalg.norm(np.diff(points_m, axis=1), axis=-1).min(axis=(1, 2))
        distances_s = (
            np.minimum(along, across) / mesh.compressional_velocities_m_per_s.max(axis=(1, 2))
        ).min()
        assert critical_s < 3.5 * distances_s  # no longer than some multiples of the old estimate


def test_an_elements_points_are_its_corners_mapped_gll_and_gly_along_r_on_the_axis() -> None:
    # SPECFEM2D's, as it saves them (SAVE_MODEL = gll): [eta][xi], xi from the element's first
    # node to its second, the axis at its first and fourth on the axis.
    mesh = cases()["layer"].mesh
    points, corners = gll_points(mesh), _corners(mesh)
    for (j, i), corner in (((0, 0), 0), ((0, -1), 1), ((-1, -1), 2), ((-1, 0), 3)):
        np.testing.assert_allclose(points[:, j, i], corners[:, corner], rtol=0, atol=1e-12)
    on_axis = np.isin(np.arange(len(corners)), mesh.axial_edges[:, 0])
    np.testing.assert_array_equal(corners[on_axis][:, [0, 3], 0], 0.0)
    for held, expected_fractions in ((on_axis, [0.0, 0.2461, 0.5662, 0.8544, 1.0]),
                                  (~on_axis, [0.0, 0.1727, 0.5, 0.8273, 1.0])):  # fmt: skip
        first_edge = points[held][:, 0]  # along xi, the element's first edge
        distances = np.linalg.norm(first_edge - first_edge[:, :1], axis=-1)
        fractions = distances / distances[:, -1:]
        np.testing.assert_allclose(
            fractions, np.broadcast_to(expected_fractions, fractions.shape), atol=1e-4
        )


def test_a_mesh_needs_its_grounds_densities() -> None:
    # A wave's amplitudes follow the densities themselves: a ground whose densities are not known
    # has no mesh.
    with pytest.raises(ValueError, match="no densities"):
        side_mesh(
            LAYER.replace(densities_kg_per_m3=None),
            0.0,
            0.0,
            STATION_POSITIONS_M,
            np.zeros(len(STATION_POSITIONS_M)),
            MAX_FREQUENCY_HZ,
            MIN_FREQUENCY_HZ,
        )


@pytest.mark.parametrize(
    ("name", "absorbing_boundary"), [("fault", "c-pml"), ("section_fault", "stacey")]
)
def test_a_runs_mesh_file_reopens_in_gmsh_with_its_nodes_elements_and_views(
    name: str, absorbing_boundary: Literal["c-pml", "stacey"], tmp_path: Path
) -> None:
    # Gmsh's own file: the nodes in the profile's coordinates (the shot's position added; y the
    # elevation), the quadrilaterals as the mesh's, each element's values at its center GLL point.
    case = cases()[name]
    mesh = case.mesh
    source_m, stations_m = run_places(
        mesh, 0.0, STATION_POSITIONS_M, np.zeros(len(STATION_POSITIONS_M))
    )
    run = MeshedRun(
        mesh=mesh, shot_position_m=case.shot_position_m, source_position_m=source_m, station_positions_m=stations_m,
        shot_indices=(0,), folded=False, absorbing_boundary=absorbing_boundary,
    )  # fmt: skip
    path = tmp_path / "run.msh"

    write_msh(run, path)

    assert path.read_text().startswith("$MeshFormat\n4.1 ")
    absorbing_layers = np.zeros(len(mesh.element_nodes))
    if absorbing_boundary == "c-pml":  # C-PML's alone are a layer's
        absorbing_layers[mesh.pml_regions[:, 0]] = mesh.pml_regions[:, 1]
        assert set(absorbing_layers) == {0.0, 1.0, 2.0, 3.0}
    expected = {
        VS_VIEW: mesh.shear_velocities_m_per_s[:, 2, 2],
        VP_VIEW: mesh.compressional_velocities_m_per_s[:, 2, 2],
        DENSITY_VIEW: mesh.densities_kg_per_m3[:, 2, 2],
        ABSORBING_VIEW: absorbing_layers,
    }
    import gmsh  # the fullwave extra's

    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(path))
        node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
        element_types, element_tags, element_node_tags = gmsh.model.mesh.getElements(2)
        views = {
            gmsh.option.getString(f"View[{gmsh.view.getIndex(tag)}].Name"): tag
            for tag in gmsh.view.getTags()
        }
        read = {name: gmsh.view.getHomogeneousModelData(tag, 0) for name, tag in views.items()}
    finally:
        gmsh.finalize()
    order = np.argsort(node_tags)
    np.testing.assert_allclose(
        np.asarray(coordinates).reshape(-1, 3)[order],
        np.column_stack(
            (
                mesh.node_positions_m[:, 0] + case.shot_position_m,
                mesh.node_positions_m[:, 1],
                np.zeros(len(mesh.node_positions_m)),
            )
        ),
        rtol=0,
        atol=1e-9,
    )
    assert list(element_types) == [3] and len(element_tags[0]) == len(mesh.element_nodes)
    np.testing.assert_array_equal(
        np.asarray(element_node_tags[0]).reshape(-1, 4)[np.argsort(element_tags[0])],
        mesh.element_nodes + 1,
    )
    assert set(read) == set(expected)
    for name, values in expected.items():
        data_type, tags, data, _, component_count = read[name]
        assert data_type == "ElementData" and component_count == 1
        np.testing.assert_allclose(np.asarray(data)[np.argsort(tags)], values, rtol=1e-12)


def test_without_gmsh_the_mesh_names_the_extra_that_brings_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "gmsh", None)  # an import of it fails
    with pytest.raises(ImportError, match="fullwave"):
        side_mesh(
            LAYER,
            0.0,
            0.0,
            STATION_POSITIONS_M,
            np.zeros(len(STATION_POSITIONS_M)),
            MAX_FREQUENCY_HZ,
            MIN_FREQUENCY_HZ,
        )


def _crossing() -> DrawnGround:
    """LAYER's two materials drawn with a third layer whose base crosses the first's: two
    boundaries that meet."""
    materials = [
        Elastic(shear_velocity_m_per_s=vs, compressional_velocity_m_per_s=2 * vs,
                density_kg_per_m3=1_800.0)
        for vs in (150.0, 250.0, 450.0)
    ]  # fmt: skip
    drawing = Drawing(
        span_m=(-10.0, 50.0),
        depth_m=30.0,
        cell_m=(0.5, 0.25),
        interfaces=(
            Interface(points_m=((-10.0, 2.0), (50.0, 8.0))),
            Interface(points_m=((0.0, 5.0),)),
        ),
        layers=(
            Layer(name="top", material=materials[0]),
            Layer(name="middle", material=materials[1]),
            Layer(name="rock", material=materials[2]),
        ),
    )
    return drawn_ground(drawing, Path())


@pytest.mark.parametrize(
    ("ground", "said"),
    [(_drawing, "lies entirely inside the ground"), (_crossing, "meet")],
    ids=["a circle", "two bases crossing"],
)
def test_rows_refuse_a_ground_whose_boundaries_do_not_run_across_it(
    ground: Callable[[], DrawnGround], said: str
) -> None:
    # Rows follow boundaries that each run across the ground from side to side, one under the
    # other: a closed one (a drawn shape, a circle) or two that meet are the free-form mesh's.
    with pytest.raises(ValueError, match=said) as refused:
        section_mesh(
            ground(),
            SHOT_POSITION_M,
            0.0,
            STATION_POSITIONS_M,
            np.zeros(len(STATION_POSITIONS_M)),
            MAX_FREQUENCY_HZ,
            MIN_FREQUENCY_HZ,
            meshing="rows",
        )
    assert "free" in str(refused.value)


def test_a_rows_mesh_needs_no_gmsh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "gmsh", None)  # an import of it fails
    mesh = section_mesh(
        LAYER,
        0.0,
        0.0,
        STATION_POSITIONS_M,
        np.zeros(len(STATION_POSITIONS_M)),
        MAX_FREQUENCY_HZ,
        MIN_FREQUENCY_HZ,
        meshing="rows",
    )
    assert len(mesh.element_nodes) > 0


# A thin soft layer over fast rock (the PACo library's profile 26's kind): where the free-form
# mesh's few small elements under the boundary cut every step of a run.
SHALLOW_ROCK = layered(
    thicknesses_m=(5.5, 1_000.0),
    shear_velocities_m_per_s=(200.0, 1_300.0),
    compressional_velocities_m_per_s=(450.0, 2_500.0),
    densities_kg_per_m3=(1_900.0, 2_300.0),
)


def test_rows_cost_less_to_run_than_free_form_under_shallow_fast_rock() -> None:
    # A run costs its elements times its steps: the elements over the time step.
    stations_m = np.arange(1.0, 49.0) * 2.0
    free, rows = (
        section_mesh(
            SHALLOW_ROCK,
            0.0,
            0.0,
            stations_m,
            np.zeros(stations_m.size),
            45.0,
            6.0,
            meshing=meshing,
        )
        for meshing in ("free", "rows")
    )
    assert len(rows.element_nodes) / rows.max_time_step_s < 0.5 * (
        len(free.element_nodes) / free.max_time_step_s
    )


SOFT, ROCK, STIFF = (
    Elastic(
        shear_velocity_m_per_s=shear_m_per_s,
        compressional_velocity_m_per_s=2.0 * shear_m_per_s,
        density_kg_per_m3=2_000.0,
    )
    for shear_m_per_s in (200.0, 450.0, 900.0)
)


def _shaped(shape: Circle | Ellipse, interface: Interface, depth_m: float) -> Mesh:
    """The section mesh around a shot at x = 0, its stations from 1 m to 24 m, of SOFT over ROCK
    (the half-space) under `interface`, `shape` of STIFF over them, in a model `depth_m` deep."""
    drawing = Drawing(
        span_m=(-20.0, 40.0),
        depth_m=depth_m,
        cell_m=(0.5, 0.25),
        interfaces=(interface,),
        layers=(Layer(name="soft", material=SOFT), Layer(name="rock", material=ROCK)),
        shapes=(shape,),
    )
    stations_m = np.arange(1.0, 25.0)
    return section_mesh(
        drawn_ground(drawing, Path()),
        0.0,
        0.0,
        stations_m,
        np.zeros(stations_m.size),
        MAX_FREQUENCY_HZ,
        MIN_FREQUENCY_HZ,
    )


def _centers_m(mesh: Mesh) -> np.ndarray:
    """Each element's centre (m, 2: x, elevation), its corners' mean (a bilinear element's)."""
    return mesh.node_positions_m[mesh.element_nodes].mean(axis=1)


def test_a_shape_over_an_interface_leaves_no_boundary_inside_it() -> None:
    # The interface runs into the circle and out of it: hidden inside, the mesh follows its two
    # pieces up to the circle and nothing across it, no element squeezed where they meet.
    center_m, radius_m = np.array([10.0, -5.0]), 2.0
    mesh = _shaped(
        Circle(name="stiff", center_m=(10.0, 5.0), radius_m=radius_m, material=STIFF),
        Interface(points_m=((0.0, 5.0),)),
        12.0,
    )
    inside = np.hypot(*(_centers_m(mesh) - center_m).T) < radius_m
    assert inside.sum() > 4
    np.testing.assert_array_equal(mesh.shear_velocities_m_per_s[inside, 2, 2], 900.0)
    corners_m = mesh.node_positions_m[mesh.element_nodes]
    ends_m = np.stack((corners_m, np.roll(corners_m, -1, axis=1)), axis=2)  # (m, 4, 2, 2)
    middles_m = ends_m.mean(axis=2)
    within = np.hypot(*np.moveaxis(middles_m - center_m, -1, 0)) < radius_m - POSITION_MARGIN_M
    along = np.all(np.abs(ends_m[..., 1] + 5.0) <= POSITION_MARGIN_M, axis=2)
    assert not np.any(within & along)
    on_circle = np.any(
        np.abs(np.hypot(*np.moveaxis(corners_m - center_m, -1, 0)) - radius_m) <= 1e-3, axis=1
    )
    longest_m = np.hypot(*np.moveaxis(ends_m[:, :, 1] - ends_m[:, :, 0], -1, 0)).max(axis=1)
    ring_m = longest_m[inside & on_circle]
    assert ring_m.min() > 0.25 * ring_m.max()


def test_an_interface_meeting_a_shape_beside_its_outlines_first_point_leaves_no_sliver() -> None:
    # The interface dips: it meets the circle 6 cm under its rightmost point, where the circle's
    # samples begin. The circle followed from that meeting point, no edge along it a sliver's (a
    # few centimetres between it and the first sample).
    center_m, radius_m = np.array([10.0, -5.0]), 2.0
    mesh = _shaped(
        Circle(name="stiff", center_m=(10.0, 5.0), radius_m=radius_m, material=STIFF),
        Interface(points_m=((0.0, 5.0), (20.0, 5.1))),
        12.0,
    )
    corners_m = mesh.node_positions_m[mesh.element_nodes]
    ends_m = np.stack((corners_m, np.roll(corners_m, -1, axis=1)), axis=2)  # (m, 4, 2, 2)
    on_circle = np.all(
        np.abs(np.hypot(*np.moveaxis(ends_m - center_m, -1, 0)) - radius_m) <= 1e-3, axis=2
    )
    lengths_m = np.hypot(*np.moveaxis(ends_m[:, :, 1] - ends_m[:, :, 0], -1, 0))[on_circle]
    assert lengths_m.min() > 0.1 * np.median(lengths_m)


def test_a_shape_across_the_bottom_stops_at_it() -> None:
    # The model is 8 m deep: the ellipse below it is the half-space's ground, as the drawing's
    # columns are, and the mesh follows the bottom under the ellipse.
    mesh = _shaped(
        Ellipse(name="stiff", center_m=(10.0, 7.0), radii_m=(3.0, 2.0), material=STIFF),
        Interface(points_m=((0.0, 4.0),)),
        8.0,
    )
    centers_m = _centers_m(mesh)
    below = centers_m[:, 1] < -8.0
    assert below.sum() > 4
    np.testing.assert_array_equal(mesh.shear_velocities_m_per_s[below, 2, 2], 450.0)
    in_ellipse = ((centers_m[:, 0] - 10.0) / 3.0) ** 2 + ((-centers_m[:, 1] - 7.0) / 2.0) ** 2 < 1.0
    assert (in_ellipse & ~below).sum() > 4
    np.testing.assert_array_equal(mesh.shear_velocities_m_per_s[in_ellipse & ~below, 2, 2], 900.0)


def test_a_shape_of_the_rock_under_it_is_meshed_as_one_with_the_rock() -> None:
    # A round across the interface, of the rock under it: its arc in the rock is no line of the
    # mesh, no node on it; its arc over the interface is one, as the interface is, each element in
    # the soft layer or in the rock and the round, of its material.
    center_m, radius_m = np.array([10.0, -5.0]), 2.0
    mesh = _shaped(
        Circle(name="round", center_m=(10.0, 5.0), radius_m=radius_m, material=ROCK),
        Interface(points_m=((0.0, 5.0),)),
        12.0,
    )
    nodes_m = mesh.node_positions_m
    on_round = np.abs(np.hypot(*(nodes_m - center_m).T) - radius_m) <= 1e-4
    assert on_round[nodes_m[:, 1] > -5.0 + 1e-3].sum() > 2
    assert not on_round[nodes_m[:, 1] < -5.0 - 1e-3].any()
    points_m = _inside(mesh)
    rock = (np.hypot(*np.moveaxis(points_m - center_m, -1, 0)) < radius_m) | (
        points_m[..., 1] < -5.0
    )
    assert (rock == rock[:, :1]).all()
    np.testing.assert_array_equal(
        mesh.shear_velocities_m_per_s[:, 2, 2], np.where(rock[:, 0], 450.0, 200.0)
    )


@pytest.mark.parametrize("meshing", ["free", "rows"])
def test_layers_of_one_material_are_meshed_as_one(meshing: Meshing) -> None:
    # SOFT twice over ROCK, the two soft layers parted by a sloping line: no line of the mesh,
    # elements lying across it, each of its material.
    drawing = Drawing(
        span_m=(-20.0, 40.0),
        depth_m=12.0,
        cell_m=(0.5, 0.25),
        interfaces=(
            Interface(points_m=((-20.0, 2.0), (40.0, 4.0))),
            Interface(points_m=((0.0, 6.0),)),
        ),
        layers=(
            Layer(name="soft", material=SOFT),
            Layer(name="soft again", material=SOFT),
            Layer(name="rock", material=ROCK),
        ),
    )
    stations_m = np.arange(1.0, 25.0)
    mesh = section_mesh(
        drawn_ground(drawing, Path()),
        0.0,
        0.0,
        stations_m,
        np.zeros(stations_m.size),
        MAX_FREQUENCY_HZ,
        MIN_FREQUENCY_HZ,
        meshing=meshing,
    )
    corners_m = mesh.node_positions_m[mesh.element_nodes]
    over_m = corners_m[..., 1] + np.interp(corners_m[..., 0], [-20.0, 40.0], [2.0, 4.0])
    assert ((over_m > 0.01).any(axis=1) & (over_m < -0.01).any(axis=1)).any()
    np.testing.assert_array_equal(
        mesh.shear_velocities_m_per_s[:, 2, 2],
        np.where(_centers_m(mesh)[:, 1] < -6.0, 450.0, 200.0),
    )


def _ignored_by_the_kernel(number: int) -> bool:
    """Whether the kernel ignores signal `number` for this process (its SigIgn mask)."""
    status = Path("/proc/self/status").read_text().splitlines()
    mask = next(int(line.split()[1], 16) for line in status if line.startswith("SigIgn:"))
    return bool(mask >> (number - 1) & 1)


@pytest.mark.skipif(sys.platform != "linux", reason="reads the kernel's signal mask in /proc")
def test_a_mesh_leaves_sigpipe_ignored() -> None:
    # Gmsh's initialize sets SIGPIPE back to its default, which ends the process at a write to a
    # closed pipe or socket (a server whose client left), where Python ignores it.
    import signal

    assert signal.getsignal(signal.SIGPIPE) == signal.SIG_IGN
    _meshed("free", LAYER, 0.0, 0.0, STATION_POSITIONS_M, np.zeros(len(STATION_POSITIONS_M)))
    assert _ignored_by_the_kernel(signal.SIGPIPE)
