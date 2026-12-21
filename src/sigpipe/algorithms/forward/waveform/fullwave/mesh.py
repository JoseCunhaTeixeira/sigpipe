"""The meshes of a shot's ground for SPECFEM2D, z (m) the elevation: axisymmetric, of one side of
the shot (side_mesh: r (m) from the shot along that side, the shot on the axis r = 0, the ground at
r the side's there, taken as rings around the shot), or plane strain, of the section around it
(section_mesh: x (m) from the shot either way, the shot a line across the section). Below, r
stands for x too; the ground is read at the shot's position along the profile plus r. The source and
each station stand at their depths below the ground's surface where they are (0: on it). Where a
mesh lies is known before Gmsh makes it (mesh_layout). A profile's run's mesh, placed along the
profile, is written as Gmsh's file (write_msh).

The mesh is quadrilaterals of 4 nodes on the boundaries of the ground itself
(sigpipe.algorithms.grounds.regions.boundaries), made by Gmsh (the `fullwave` extra), free-form,
or a section's `meshing` "rows" by rows.row_elements, in straight columns, rows along the
boundaries (which must each run across the ground), most often several times cheaper to run. A
side is meshed free-form alone: in rows, the source's column, as narrow as its nearest station is
near, would run straight down the axis into the bottom C-PML, where SPECFEM2D's axisymmetric C-PML
grows (the more rows it crosses there, the faster):
- It follows every boundary the ground declares, whatever the jump across it: its surface (a
  cliff included), the interfaces of a column or of each side of a fault or a channel, the
  fault's and the channel's sides, the steps between a section's columns, a drawing's regions,
  surface and water table. Each boundary is a line of the mesh, its nodes on the boundary itself
  (its elements' edges straight between them): no element lies across one, whatever its slope,
  and nothing is ramped, levelled or gentled. A grid is a raster, read by the point: its surface
  is its one boundary, no cell's edge.
- Each element lies inside one region of the ground (the regions' module says what a region is)
  and takes that region's material at its GLL points (gll_points): its layer's density, Vp and
  Vs there, varied by the profile's variation there; the grid's cell there; a soil's rock physics at
  the point's depth. A ground graded inside a region varies inside its elements; a material is
  never looked up by position among the regions.
- Each element resolves the slowest S wave at its GLL points at the wavelet's top frequency,
  GLL_POINT_COUNT - 1 GLL intervals for every `points_per_wavelength` points per wavelength
  (POINTS_PER_WAVELENGTH by default): no edge of it longer than
  (GLL_POINT_COUNT - 1) / points_per_wavelength · Vs / max_frequency_hz. The sizes come from the
  ground's materials, the size map of each mesh that of the last (Gmsh's background mesh), graded by
  SIZE_GROWTH from a fine place to a coarse one; a mesh that leaves an element too long is made
  again finer there, and one that leaves a corner flat (obtuse, of a quality under
  MIN_ELEMENT_QUALITY: Gmsh's recombination does it by chance along a boundary, and one such
  element costs a time step several times shorter) a little finer, as often as _RETRY_COUNT
  times, the mesh a run of which costs least (its elements over its time step) kept. In rows,
  the sizes are read in each band of the ground, and a mesh made again finer where an element is
  too long, or of a quality under MIN_ELEMENT_QUALITY that a shorter one would mend (it is too
  long for its width; a slope's shear is not mended so, the free-form mesh's).
- The source's elements are no longer than the nearest station's distance (by its offset and its
  depth from the source's), wherever the source is: a receiver inside one reads its field wrong.
  They grow from there by SIZE_GROWTH.
- The right and bottom are C-PML, and the left across a section, as thick as `pml_element_count`
  (PML_ELEMENT_COUNT by default) of the longest elements the half-space's Vs allows, the sides
  each one such element past the farthest station on them; the bottom deep enough for a wave of
  the half-space's Vs at the lowest frequency to fit DEPTH_IN_WAVELENGTHS times above it, and for
  two such elements under the deepest boundary, source and station. A model with a frame (a
  drawing's) is covered whole, its PML around the frame's sides and bottom, never inside it; a
  ground along the whole profile is cut around the stations. Without a PML (`pml_element_count` 0:
  Stacey's condition, free edges), the mesh ends where it would begin. Where the PML begins is a
  straight line of the mesh, vertical or horizontal: its elements lie wholly in it. The top is
  the ground's own surface everywhere, the PML's too. The rows of an axisymmetric mesh's bottom
  PML grow outward (_PML_ROW_GRADING): SPECFEM2D's C-PML grows in a column of equal elements
  beside the axis.
- Beside the axis (a side's), an element touches it by a whole edge, never by a corner only
  (SPECFEM2D's axial elements need one): where the mesh Gmsh makes leaves a corner, a layer of
  elements is put along the axis, each by a whole edge of it, its nodes on the boundaries the
  axis meets.
- max_time_step_s: the time step the mesh allows, STABLE_FRACTION of its critical one: that at
  which the explicit scheme on the mesh's GLL points turns unstable, 2 over the square root of
  the largest eigenvalue of its wave operator (each element's P speed its fastest point's, the
  mass lumped at the points). The distances between neighbouring GLL points give it for rectangles
  and no more: a mesh with skewed elements, as one that follows every boundary has, has a critical
  step as much as a few times less (a run at the step those distances allowed blew up).
"""

import ctypes
import math
import signal
import threading
from collections.abc import Generator
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from types import ModuleType
from typing import Annotated

import numpy as np
from scipy.sparse import coo_array, diags_array
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import eigsh
from scipy.spatial import KDTree
from scipy.special import roots_jacobi

from sigpipe.algorithms.forward.waveform.fullwave.rows import row_elements
from sigpipe.algorithms.grounds.regions import boundaries, region_indices, region_properties
from sigpipe.objects.coordinate import POSITION_MARGIN_M
from sigpipe.objects.forward.mesh import Mesh, MeshedRun, MeshLayout, center_values
from sigpipe.objects.forward.modeling import PML_ELEMENT_COUNT, POINTS_PER_WAVELENGTH, Meshing
from sigpipe.objects.grounds.boundaries import VERTEX_TOLERANCE_M, Boundary
from sigpipe.objects.grounds.drawing import ModeledGround
from sigpipe.objects.model import Array, Model, array_schema

# GLL points a direction.
GLL_POINT_COUNT = 5
# The graded sizes from a fine place to a coarse one grow by this factor an element; the fraction
# of the critical time step the mesh allows (runs held at 0.8 to 0.9 of it, and blew up at 1.04 and
# more); how many of the longest waves the depth holds.
SIZE_GROWTH = 1.5
# The quality an element's corners come under (element_qualities) for the checks to name it.
MIN_ELEMENT_QUALITY = 0.1
STABLE_FRACTION = 0.8
DEPTH_IN_WAVELENGTHS = 1.0
_GLL_NODES = np.array([-1.0, -math.sqrt(3 / 7), 0.0, math.sqrt(3 / 7), 1.0])
# The GLJ nodes (alpha 0, beta 1) along r of an element on the axis, as SPECFEM2D places them.
_GLJ_NODES = np.concatenate(([-1.0], roots_jacobi(GLL_POINT_COUNT - 2, 1.0, 2.0)[0], [1.0]))
# The weights of the GLL quadrature, and how much closer an element on the axis has its first
# points than another (the least interval between its GLJ nodes over the GLL's).
_GLL_WEIGHTS = np.array([1 / 10, 49 / 90, 32 / 45, 49 / 90, 1 / 10])
_AXIS_CLOSENESS = np.diff(_GLJ_NODES).min() / np.diff(_GLL_NODES).min()
# How far (of its element's size) a map's Jacobian is shifted for the time step: a degenerate
# element's is singular.
_SINGULARITY = 1e-9
# The size asked of Gmsh is this fraction of the size an element is allowed: its quadrilaterals
# (a triangulation recombined, then each quadrilateral cut in four, so asked at twice their size)
# come out up to 1.5 times as long as the size asked, a few of them.
_SIZE_FRACTION = 0.7
# The triangulations that refine the size map before the quadrilaterals, the times the
# quadrilaterals are made again finer where an element is beyond its limit (as many as it takes,
# at most), how much finer than the limit those elements are asked, and by how much all the sizes
# asked shrink each time (the quadrilaterals' lengths vary by a third about the size asked, and a
# few lengthen where the size map is not what keeps them short).
_REFINEMENT_COUNT = 2
_REMAKE_COUNT = 10
_CORRECTION_FRACTION = 0.75
_SHRINK_FRACTION = 0.93
# An element this fraction longer than its limit is not too long: a rounding's worth (an element
# in rows is often placed exactly as long as allowed).
_SIZE_MARGIN = 1e-9
# A mesh that leaves a flat corner (obtuse, of a quality under MIN_ELEMENT_QUALITY) is made again
# at this fraction of the sizes, as many times (at most) as the retries allow.
_RETRY_FRACTION = 0.97
_RETRY_COUNT = 3
# The rows of an axisymmetric mesh's bottom PML differ from their mean height by up to this
# fraction of it: from (1 - this) of it at the PML's top to (1 + this) at its bottom (_graded_rows).
_PML_ROW_GRADING = 0.4
# Beside the axis, the layer of elements takes this fraction of the edge it is made along at
# first, then half of it again as often as it takes (at most this many times) for no element to
# fold or fall under the quality given (or half the mesh's worst, if lower).
_PILLOW_FRACTION = 0.5
_PILLOW_ATTEMPTS = 8
_PILLOW_QUALITY = 0.05
# Gmsh's full-quad recombination: 2 simple, 3 blossom.
_RECOMBINATION = 2
# Elements a full turn of a curve holds at least: free-form, before the quadrilaterals are cut in
# four; in rows, the columns along it.
_CURVATURE_ELEMENT_COUNT = 12
# The ground is probed this many times along the stations for its half-space's velocity.
_PROBE_COUNT = 33
# Gmsh keeps one model, and its signal handlers are the main thread's: a mesh at a time.
_GMSH_LOCK = threading.Lock()
# A run's mesh file (write_msh): Gmsh's format, the views of its elements' values (each at its
# center GLL point), Gmsh's type of a quadrilateral of 4 nodes.
MSH_VERSION = 4.1
VS_VIEW = "Vs (m/s)"
VP_VIEW = "Vp (m/s)"
DENSITY_VIEW = "density (kg/m3)"
ABSORBING_VIEW = "absorbing layer (0 none, 1 along x, 2 along z, 3 both)"
_QUADRANGLE = 3
# A node this close (m) to a side of the mesh is on it; how much bigger (m) than any element a
# size is when it is not one.
_TOLERANCE_M = 1e-7
_NO_LIMIT_M = 1e9


class _Elements(Model):
    """A mesh as Gmsh makes it: the `positions_m` (n, 2: r, z in m) of its nodes, its elements'
    `nodes` (m, 3 or 4: counterclockwise), the `faces` (m) of the geometry each lies in, and the
    `curve_edges` (e, 3: its two nodes, the curve of the geometry) that lie on a curve."""

    positions_m: Annotated[Array, array_schema(2)]
    nodes: Annotated[Array, array_schema(2)]
    faces: Array
    curve_edges: Annotated[Array, array_schema(2)]


class _Sizing(Model):
    """What limits the elements' sizes: the `ground` read at the shot's position plus r, the
    region of each face of the geometry, the size per unit of Vs (`size_per_velocity_s`, m per
    m/s), the source's position (r, z in m) and the nearest station's distance."""

    ground: ModeledGround
    shot_position_m: float
    regions: dict[int, int]
    size_per_velocity_s: float
    source_position_m: Array
    nearest_station_m: float


def side_mesh(
    ground: ModeledGround,
    shot_position_m: float,
    source_depth_m: float,
    station_positions_m: np.ndarray,
    station_depths_m: np.ndarray,
    max_frequency_hz: float,
    min_frequency_hz: float,
    *,
    points_per_wavelength: float = POINTS_PER_WAVELENGTH,
    pml_element_count: int = PML_ELEMENT_COUNT,
    frame_span_m: tuple[float, float] | None = None,
    frame_depth_m: float | None = None,
) -> Mesh:
    """The axisymmetric mesh of the side of the shot at `shot_position_m` (m along the profile),
    `source_depth_m` (m) below the surface there, whose ground at distance r (m) is `ground` at
    `shot_position_m` + r, recorded at the distances `station_positions_m` (m, > 0) and
    `station_depths_m` (m below the surface there), for waves up to `max_frequency_hz` and down to
    `min_frequency_hz` (Hz), `points_per_wavelength` points for each S wavelength at
    `max_frequency_hz`, its PML `pml_element_count` elements thick (0: none, its edges where the
    PML would begin), around the model's frame where given (`frame_span_m`, `frame_depth_m`:
    mesh_layout's), free-form. ValueError where
    the ground holds no density, or no material at some point, mesh_layout's; ImportError where
    Gmsh is not installed."""
    return _meshed(
        ground,
        shot_position_m,
        mesh_layout(
            ground,
            shot_position_m,
            source_depth_m,
            station_positions_m,
            station_depths_m,
            max_frequency_hz,
            min_frequency_hz,
            axisymmetric=True,
            points_per_wavelength=points_per_wavelength,
            pml_element_count=pml_element_count,
            frame_span_m=frame_span_m,
            frame_depth_m=frame_depth_m,
        ),
    )


def section_mesh(
    ground: ModeledGround,
    shot_position_m: float,
    source_depth_m: float,
    station_positions_m: np.ndarray,
    station_depths_m: np.ndarray,
    max_frequency_hz: float,
    min_frequency_hz: float,
    *,
    points_per_wavelength: float = POINTS_PER_WAVELENGTH,
    pml_element_count: int = PML_ELEMENT_COUNT,
    meshing: Meshing = "free",
    frame_span_m: tuple[float, float] | None = None,
    frame_depth_m: float | None = None,
) -> Mesh:
    """The plane-strain mesh of the section around the shot at `shot_position_m` (m along the
    profile) whose ground at x (m from the shot, either way) is `ground` at `shot_position_m` + x,
    recorded at `station_positions_m` (m from the shot, either way, none at the source's point:
    at_source_point), as side_mesh's, free-form or in rows (`meshing`); ValueError too in rows
    where its boundaries do not each run across it (rows.row_elements), and ImportError free-form
    alone."""
    return (_meshed if meshing == "free" else _rows_meshed)(
        ground,
        shot_position_m,
        mesh_layout(
            ground,
            shot_position_m,
            source_depth_m,
            station_positions_m,
            station_depths_m,
            max_frequency_hz,
            min_frequency_hz,
            axisymmetric=False,
            points_per_wavelength=points_per_wavelength,
            pml_element_count=pml_element_count,
            frame_span_m=frame_span_m,
            frame_depth_m=frame_depth_m,
        ),
    )


def write_msh(run: MeshedRun, path: Path) -> None:
    """`run`'s mesh written at `path` as Gmsh's .msh (format MSH_VERSION, by Gmsh's own writer:
    `gmsh <path>` opens it): its nodes in the profile's coordinates (x along the profile, the mesh's
    r or x plus its shot's position; y the elevation), its quadrilaterals, and views of each
    element's value at its center GLL point (center_values): its Vs, Vp and density (VS_VIEW,
    VP_VIEW, DENSITY_VIEW) and the absorbing layer it lies in (ABSORBING_VIEW: 0 none, 1 along x, 2
    along z, 3 both; C-PML's alone: Stacey's condition and free edges have no layer)."""
    gmsh = _gmsh()
    mesh = run.mesh
    node_count, element_count = len(mesh.node_positions_m), len(mesh.element_nodes)
    coordinates_m = np.column_stack(
        (
            mesh.node_positions_m[:, 0] + run.shot_position_m,
            mesh.node_positions_m[:, 1],
            np.zeros(node_count),
        )
    )
    absorbing_layers = np.zeros(element_count)
    if run.absorbing_boundary == "c-pml":
        absorbing_layers[mesh.pml_regions[:, 0]] = mesh.pml_regions[:, 1]
    views = {
        VS_VIEW: center_values(mesh.shear_velocities_m_per_s),
        VP_VIEW: center_values(mesh.compressional_velocities_m_per_s),
        DENSITY_VIEW: center_values(mesh.densities_kg_per_m3),
        ABSORBING_VIEW: absorbing_layers,
    }
    element_tags = np.arange(1, element_count + 1)
    with _session(gmsh):
        face = gmsh.model.addDiscreteEntity(2)
        gmsh.model.mesh.addNodes(2, face, np.arange(1, node_count + 1), coordinates_m.ravel())
        gmsh.model.mesh.addElementsByType(
            face, _QUADRANGLE, element_tags, (mesh.element_nodes + 1).ravel()
        )
        gmsh.option.setNumber("Mesh.MshFileVersion", MSH_VERSION)
        gmsh.write(str(path))
        gmsh.option.setNumber("PostProcessing.SaveMesh", 0)  # each view's data alone after it
        for name, values in views.items():
            view = gmsh.view.add(name)
            gmsh.view.addHomogeneousModelData(
                view, 0, gmsh.model.getCurrent(), "ElementData", element_tags, values
            )
            gmsh.view.write(view, str(path), append=True)


def at_source_point(
    source_position_m: float,
    source_depth_m: float,
    positions_m: np.ndarray,
    depths_m: np.ndarray,
) -> np.ndarray:
    """Which of the points at `positions_m` (m along the profile, or from the shot) and `depths_m`
    (m below the surface) are at the source's point, at `source_position_m` and `source_depth_m`:
    its place and its depth, each within POSITION_MARGIN_M, where the waves are singular (a
    receiver there records nothing, no mesh takes a station there)."""
    return (
        np.abs(np.asarray(positions_m, dtype=float) - source_position_m) <= POSITION_MARGIN_M
    ) & (np.abs(np.asarray(depths_m, dtype=float) - source_depth_m) <= POSITION_MARGIN_M)


def mesh_layout(
    ground: ModeledGround,
    shot_position_m: float,
    source_depth_m: float,
    station_positions_m: np.ndarray,
    station_depths_m: np.ndarray,
    max_frequency_hz: float,
    min_frequency_hz: float,
    *,
    axisymmetric: bool,
    points_per_wavelength: float = POINTS_PER_WAVELENGTH,
    pml_element_count: int = PML_ELEMENT_COUNT,
    frame_span_m: tuple[float, float] | None = None,
    frame_depth_m: float | None = None,
) -> MeshLayout:
    """Where the mesh of side_mesh (`axisymmetric`) or of section_mesh lies, from the same
    arguments, without Gmsh (the module says how): around the model's frame where given (a
    drawing's), its span from the shot (`frame_span_m`, m, signed) and its depth (`frame_depth_m`,
    m down from elevation 0). ValueError for stations on the axis (at the source's point across a
    section: at_source_point), a depth below 0 or not one a station, a band that is not
    0 < min_frequency_hz < max_frequency_hz, points_per_wavelength not above 0 or
    pml_element_count under 0 (0: no PML, the domain's edges where it would begin)."""
    station_positions_m = np.asarray(station_positions_m, dtype=float)
    station_depths_m = np.asarray(station_depths_m, dtype=float)
    where = (
        "off the axis (r > 0)"
        if axisymmetric
        else f"off the source's point (x = 0 and {source_depth_m} m deep, within "
        f"{POSITION_MARGIN_M} m)"
    )
    if not (station_positions_m.size and np.isfinite(station_positions_m).all()):
        raise ValueError(f"The stations must lie {where}, got {station_positions_m}")
    if not (
        station_depths_m.shape == station_positions_m.shape
        and np.isfinite(station_depths_m).all()
        and (station_depths_m >= 0).all()
    ):
        raise ValueError(
            "The stations' depths must give each station its depth, 0 or more (m below the "
            f"surface), got {station_depths_m} for {station_positions_m.size} stations"
        )
    # On the axis by rounding (POSITION_MARGIN_M); across a section, at the source's point only (a
    # station above or below it records).
    on = (
        station_positions_m <= POSITION_MARGIN_M
        if axisymmetric
        else at_source_point(0.0, source_depth_m, station_positions_m, station_depths_m)
    )
    if on.any():
        raise ValueError(
            f"The stations must lie {where}, got {station_positions_m} m from the shot, "
            f"{station_depths_m} m deep"
        )
    if not (math.isfinite(source_depth_m) and source_depth_m >= 0):
        raise ValueError(
            f"The source's depth must be 0 or more (m below the surface), got {source_depth_m}"
        )
    if not 0 < min_frequency_hz < max_frequency_hz:
        raise ValueError(
            "The band must be 0 < min_frequency_hz < max_frequency_hz, got "
            f"{min_frequency_hz} and {max_frequency_hz}"
        )
    if not (math.isfinite(points_per_wavelength) and points_per_wavelength > 0):
        raise ValueError(f"points_per_wavelength must be > 0, got {points_per_wavelength}")
    if pml_element_count < 0:
        raise ValueError(f"pml_element_count must be 0 at least, got {pml_element_count}")
    size_per_velocity_s = (GLL_POINT_COUNT - 1) / (points_per_wavelength * max_frequency_hz)
    reach_left_m = 0.0 if axisymmetric else max(-float(station_positions_m.min()), 0.0)
    reach_right_m = max(float(station_positions_m.max()), 0.0)
    # What the domain covers before its PML on each side: the stations, and the frame where given.
    covered_left_m = (
        reach_left_m
        if axisymmetric or frame_span_m is None
        else max(reach_left_m, -frame_span_m[0])
    )
    covered_right_m = reach_right_m if frame_span_m is None else max(reach_right_m, frame_span_m[1])
    margin_m = 0.25 * (covered_left_m + covered_right_m)
    half_space_velocity_m_per_s = _half_space_velocity(
        ground,
        shot_position_m - covered_left_m - margin_m,
        shot_position_m + covered_right_m + margin_m,
    )
    pml_element_m = size_per_velocity_s * half_space_velocity_m_per_s
    thickness_m = pml_element_count * pml_element_m
    left_pml_m = -math.inf if axisymmetric else -max(reach_left_m + pml_element_m, covered_left_m)
    right_pml_m = max(reach_right_m + pml_element_m, covered_right_m)
    left_m = 0.0 if axisymmetric else left_pml_m - thickness_m
    right_m = right_pml_m + thickness_m
    bounds = boundaries(ground, shot_position_m + left_m, shot_position_m + right_m)
    surface_positions_m, surface_elevations_m = _sorted(bounds.surface)
    source_elevation_m = (
        float(np.interp(shot_position_m, surface_positions_m, surface_elevations_m))
        - source_depth_m
    )
    station_elevations_m = (
        np.interp(shot_position_m + station_positions_m, surface_positions_m, surface_elevations_m)
        - station_depths_m
    )
    deepest_m = min(
        bounds.deepest_elevation_m, source_elevation_m, float(station_elevations_m.min())
    )
    depth_m = max(
        -deepest_m + 2 * pml_element_m,
        DEPTH_IN_WAVELENGTHS * half_space_velocity_m_per_s / min_frequency_hz
        - float(surface_elevations_m.min()),
        -math.inf if frame_depth_m is None else frame_depth_m,
    )
    return MeshLayout(
        axisymmetric=axisymmetric,
        left_m=left_m,
        right_m=right_m,
        left_pml_m=left_pml_m,
        right_pml_m=right_pml_m,
        pml_top_m=-depth_m,
        bottom_m=-depth_m - thickness_m,
        boundaries=bounds,
        source_position_m=np.array([0.0, source_elevation_m]),
        nearest_station_m=float(
            np.hypot(station_positions_m, station_depths_m - source_depth_m).min()
        ),
        size_per_velocity_s=size_per_velocity_s,
    )


def _meshed(ground: ModeledGround, shot_position_m: float, layout: MeshLayout) -> Mesh:
    """The mesh of side_mesh or section_mesh, where `layout` says it lies."""
    gmsh = _gmsh()
    with _session(gmsh):
        _geometry(gmsh, layout, shot_position_m)
        start = _generate(gmsh, None, None, max_size_m=_NO_LIMIT_M, quads=False)
        sizing = _Sizing(
            ground=ground,
            shot_position_m=shot_position_m,
            regions=_face_regions(ground, shot_position_m, start),
            size_per_velocity_s=layout.size_per_velocity_s,
            source_position_m=layout.source_position_m,
            nearest_station_m=layout.nearest_station_m,
        )
        carrier, shear_velocities_m_per_s = start, _least_shear_velocities(start, sizing)
        constraints = [(layout.source_position_m, sizing.nearest_station_m)]
        for _ in range(_REFINEMENT_COUNT):
            sizes_m = _graded(
                carrier, _node_limits(carrier, shear_velocities_m_per_s, sizing), constraints
            )
            carrier = _generate(gmsh, carrier, sizes_m, max_size_m=_NO_LIMIT_M, quads=False)
            shear_velocities_m_per_s = _least_shear_velocities(carrier, sizing)
        # The best mesh yet: its score, its elements, their materials and its critical step (s;
        # None: not needed).
        best: tuple[tuple[float, float], _Elements, np.ndarray, float | None] | None = None
        fraction = _SIZE_FRACTION
        remakes = retries = 0
        while True:
            limits_m = _node_limits(carrier, shear_velocities_m_per_s, sizing)
            sizes_m = _graded(carrier, limits_m, constraints)
            elements = _graded_rows(
                _generate(
                    gmsh, carrier, 2 * fraction * sizes_m, max_size_m=_NO_LIMIT_M, quads=True
                ),
                layout,
            )
            found, _ = _materials(elements, sizing, None)
            made_velocities_m_per_s = found[0].min(axis=(1, 2))
            ratios = _ratios(elements, sizing, made_velocities_m_per_s)
            flat_count = _flat_corner_count(elements.positions_m[elements.nodes])
            fits = bool(ratios.max() <= 1.0 + _SIZE_MARGIN)
            # The meshes that fit are kept by what a run of them costs, once there is a choice.
            step_s = (
                _critical_step_s(elements, found[1].max(axis=(1, 2)))
                if fits and (flat_count or best is not None)
                else None
            )
            cost = 0.0 if step_s is None else len(elements.nodes) / step_s
            score = (max(float(ratios.max()), 1.0), cost)
            if best is None or score < best[0]:
                best = (score, elements, found, step_s)
            if fits:
                # Gmsh leaves a corner flat by chance: the mesh made again a little finer.
                if not flat_count or retries == _RETRY_COUNT:
                    break
                retries += 1
                fraction *= _RETRY_FRACTION
                continue
            if remakes == _REMAKE_COUNT:
                break
            remakes += 1
            fraction *= _SHRINK_FRACTION
            # Finer where it is too long: the size map there, by how much too long.
            graded_m = _graded(
                elements, _node_limits(elements, made_velocities_m_per_s, sizing), constraints
            )
            for element in np.flatnonzero(ratios > 1.0 + _SIZE_MARGIN).tolist():
                nodes = elements.nodes[element]
                constraints.append(
                    (
                        elements.positions_m[nodes].mean(axis=0),
                        _CORRECTION_FRACTION
                        * float(graded_m[nodes].mean())
                        / float(ratios[element]),
                    )
                )
            carrier, shear_velocities_m_per_s = elements, made_velocities_m_per_s
        assert best is not None
        _, elements, found, step_s = best
        if layout.axisymmetric:
            positions_m, nodes, faces = _axial(gmsh, elements)
            elements = _Elements(
                positions_m=positions_m,
                nodes=nodes,
                faces=faces,
                curve_edges=np.zeros((0, 3), dtype=np.int64),
            )
    return _finished(elements, found, step_s, sizing, layout)


def _rows_meshed(ground: ModeledGround, shot_position_m: float, layout: MeshLayout) -> Mesh:
    """The mesh of section_mesh in rows, where `layout` says it lies: made again finer where an
    element is too long (as _meshed does) or of a quality under MIN_ELEMENT_QUALITY that a shorter
    one would mend, as often as _REMAKE_COUNT times, the last kept. Each such element asks
    row_elements, where it made it, for _CORRECTION_FRACTION of its length by how much too long
    it is, or by how far under MIN_ELEMENT_QUALITY."""
    constraints = [(layout.source_position_m, layout.nearest_station_m)]
    remakes = 0
    while True:
        positions_m, nodes, regions = row_elements(
            ground,
            shot_position_m,
            layout,
            constraints,
            growth=SIZE_GROWTH,
            turn_element_count=_CURVATURE_ELEMENT_COUNT,
        )
        elements = _Elements(
            positions_m=positions_m,
            nodes=nodes,
            faces=regions,
            curve_edges=np.zeros((0, 3), dtype=np.int64),
        )
        sizing = _Sizing(
            ground=ground,
            shot_position_m=shot_position_m,
            regions={region: region for region in np.unique(regions).tolist()},
            size_per_velocity_s=layout.size_per_velocity_s,
            source_position_m=layout.source_position_m,
            nearest_station_m=layout.nearest_station_m,
        )
        found, _ = _materials(elements, sizing, None)
        ratios = _ratios(elements, sizing, found[0].min(axis=(1, 2)))
        corners_m = elements.positions_m[elements.nodes]
        edges_m = np.linalg.norm(corners_m - np.roll(corners_m, -1, axis=1), axis=2)
        aspects = edges_m.max(axis=1) / edges_m.min(axis=1)
        qualities = _corner_qualities(corners_m)
        too_long = ratios > 1.0 + _SIZE_MARGIN
        # An element's quality is that of a rectangle as long for its width (2a / (1 + a²), a its
        # aspect) times the sine of its angles: under MIN_ELEMENT_QUALITY with a sine above it, it
        # is too long for its width, and shorter, mended (a slope's shear is not).
        elongated = (qualities < MIN_ELEMENT_QUALITY) & (
            qualities * (1 + aspects**2) / (2 * aspects) >= MIN_ELEMENT_QUALITY
        )
        if remakes == _REMAKE_COUNT or not (too_long.any() or elongated.any()):
            return _finished(elements, found, None, sizing, layout)
        remakes += 1
        made_m = positions_m[nodes]
        made_lengths_m = np.linalg.norm(made_m - np.roll(made_m, -1, axis=1), axis=2).max(axis=1)
        fractions = np.minimum(
            np.where(too_long, 1.0 / ratios, 1.0),
            np.where(elongated, qualities / MIN_ELEMENT_QUALITY, 1.0),
        )
        for element in np.flatnonzero(too_long | elongated).tolist():
            constraints.append(
                (
                    made_m[element].mean(axis=0),
                    _CORRECTION_FRACTION * float(made_lengths_m[element] * fractions[element]),
                )
            )


def _gmsh() -> ModuleType:
    """The gmsh module; ImportError, naming the extra, where it is not installed."""
    try:
        import gmsh
    except ImportError as error:
        raise ImportError(
            "A full-wave mesh needs Gmsh, which is not installed. Install sigpipe's `fullwave` "
            "extra with uv sync --extra fullwave or pip install 'sigpipe[fullwave]'."
        ) from error
    return gmsh


@contextmanager
def _sigpipe_kept() -> Generator[None]:
    """SIGPIPE handled after the block as before it, where Python set it (ignored, as Python
    starts, or its default): Gmsh's initialize sets it back to its default, which ends the process
    at a write to a closed pipe or socket (a server whose client left). Set again by C's signal(),
    which any thread may call (Python's signal.signal, its main thread alone)."""
    handling = signal.getsignal(signal.SIGPIPE) if hasattr(signal, "SIGPIPE") else None
    try:
        yield
    finally:
        if isinstance(handling, signal.Handlers):
            c_signal = ctypes.CDLL(None).signal
            c_signal.argtypes, c_signal.restype = (ctypes.c_int, ctypes.c_void_p), ctypes.c_void_p
            c_signal(signal.SIGPIPE, handling.value)


@contextmanager
def _session(gmsh: ModuleType) -> Generator[None]:
    """Gmsh initialised with an empty model, one mesh's, then finalised; SIGPIPE handled as before
    (_sigpipe_kept)."""
    with _GMSH_LOCK:
        with _sigpipe_kept():
            gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("mesh")
            yield
        finally:
            gmsh.finalize()


def _half_space_velocity(ground: ModeledGround, start_m: float, end_m: float) -> float:
    """The fastest Vs (m/s) of the half-spaces of the columns of `ground` probed from `start_m` to
    `end_m` (m along the profile)."""
    return max(
        float(ground.column(float(x_m)).shear_velocities_m_per_s[-1])
        for x_m in np.linspace(start_m, end_m, _PROBE_COUNT)
    )


def _sorted(boundary: Boundary) -> tuple[np.ndarray, np.ndarray]:
    """The `boundary`'s points' x and elevation, by increasing x."""
    order = np.argsort(boundary.points_m[:, 0], kind="stable")
    return boundary.points_m[order, 0], boundary.points_m[order, 1]


def _geometry(gmsh: ModuleType, layout: MeshLayout, shift_m: float) -> list[int]:
    """Gmsh's model of the domain: the ground below its surface, its sides and bottom, cut by
    every boundary, the lines of the PML included (r = x - `shift_m`); the faces (their tags)."""
    occ = gmsh.model.occ
    bounds = layout.boundaries

    def curve_of(points_m: np.ndarray, smooth: bool, closed: bool) -> tuple[list[int], int, int]:
        """A line through `points_m` (x, elevation), in the model: its curves, the first point and
        the last (the same, closed)."""
        points_m = _distinct(points_m, closed)
        ids = [occ.addPoint(float(x_m - shift_m), float(z_m), 0.0) for x_m, z_m in points_m]
        if smooth and len(ids) > (2 if not closed else 3):
            return [occ.addSpline([*ids, ids[0]] if closed else ids)], ids[0], ids[-1]
        links = [*pairwise(ids), *([(ids[-1], ids[0])] if closed else [])]
        return [occ.addLine(a, b) for a, b in links], ids[0], ids[-1]

    surface, left_top, right_top = curve_of(bounds.surface.points_m, bounds.surface.smooth, False)
    left_m = bounds.surface.points_m[0, 0] - shift_m
    right_m = bounds.surface.points_m[-1, 0] - shift_m
    bottom_left = occ.addPoint(float(left_m), layout.bottom_m, 0.0)
    bottom_right = occ.addPoint(float(right_m), layout.bottom_m, 0.0)
    sides = [
        occ.addLine(right_top, bottom_right),
        occ.addLine(bottom_right, bottom_left),
        occ.addLine(bottom_left, left_top),
    ]
    domain = occ.addPlaneSurface([occ.addCurveLoop([*surface, *sides])])
    tools: list[tuple[int, int]] = []
    for interface in bounds.interfaces:
        tools += [
            (1, tag) for tag in curve_of(interface.points_m, interface.smooth, interface.closed)[0]
        ]
    for x_m, top_m in bounds.verticals_m.tolist():
        tools.append((1, occ.addLine(
            occ.addPoint(x_m - shift_m, top_m, 0.0), occ.addPoint(x_m - shift_m, layout.bottom_m, 0.0)
        )))  # fmt: skip
    # Where the PML begins, inside the domain (without one, its edges).
    above_m = float(bounds.surface.points_m[:, 1].max()) + 1.0
    for pml_m in (layout.left_pml_m, layout.right_pml_m):
        if left_m + _TOLERANCE_M < pml_m < right_m - _TOLERANCE_M:
            tools.append((1, occ.addLine(
                occ.addPoint(pml_m, above_m, 0.0), occ.addPoint(pml_m, layout.bottom_m, 0.0)
            )))  # fmt: skip
    if layout.pml_top_m > layout.bottom_m + _TOLERANCE_M:
        tools.append((1, occ.addLine(
            occ.addPoint(float(left_m), layout.pml_top_m, 0.0),
            occ.addPoint(float(right_m), layout.pml_top_m, 0.0),
        )))  # fmt: skip
    occ.fragment([(2, domain)], tools)
    occ.synchronize()
    faces = [tag for _, tag in gmsh.model.getEntities(2)]
    bounding = {
        tag
        for face in faces
        for _, tag in gmsh.model.getBoundary([(2, face)], combined=False, oriented=False)
    }
    dangling = [(1, tag) for _, tag in gmsh.model.getEntities(1) if tag not in bounding]
    if dangling:  # what lies outside the domain, and what crosses it above the surface
        occ.remove(dangling, recursive=True)
        occ.synchronize()
    return [tag for _, tag in gmsh.model.getEntities(2)]


def _distinct(points_m: np.ndarray, closed: bool) -> np.ndarray:
    """`points_m` (n, 2) of a line without the points within VERTEX_TOLERANCE_M of the one before
    (of the first, the last of a `closed` line): the kernel that cuts the ground tells no two
    apart that close, and makes no line between them."""
    kept = [points_m[0]]
    for point_m in points_m[1:]:
        if np.hypot(*(point_m - kept[-1])) > VERTEX_TOLERANCE_M:
            kept.append(point_m)
    if closed and len(kept) > 1 and np.hypot(*(kept[-1] - kept[0])) <= VERTEX_TOLERANCE_M:
        kept.pop()
    return np.array(kept)


def _generate(
    gmsh: ModuleType,
    carrier: _Elements | None,
    sizes_m: np.ndarray | None,
    *,
    max_size_m: float,
    quads: bool,
) -> _Elements:
    """The model meshed: by `quads` (all of them) or triangles; of the sizes `sizes_m` at the
    nodes of the mesh `carrier` (Gmsh's background mesh), or as large as `max_size_m`."""
    gmsh.model.mesh.clear()
    field: int | None = None
    view: int | None = None
    if carrier is not None and sizes_m is not None:
        corners_m = carrier.positions_m[carrier.nodes]
        count, corner_count = carrier.nodes.shape
        data = np.concatenate(
            (
                corners_m[..., 0],
                corners_m[..., 1],
                np.zeros((count, corner_count)),
                sizes_m[carrier.nodes],
            ),
            axis=1,
        )
        view = gmsh.view.add("sizes")
        gmsh.view.addListData(view, "ST" if corner_count == 3 else "SQ", count, data.ravel())
        field = gmsh.model.mesh.field.add("PostView")
        gmsh.model.mesh.field.setNumber(field, "ViewTag", view)
        gmsh.model.mesh.field.setAsBackgroundMesh(field)
    for name, value in {
        "MeshSizeExtendFromBoundary": 0,
        "MeshSizeFromPoints": 0,
        "MeshSizeFromCurvature": _CURVATURE_ELEMENT_COUNT,
        "MeshSizeMax": max_size_m,
        "MinimumCurveNodes": 3,
        "MinimumLineNodes": 3,
        "Algorithm": 8 if quads else 6,
        "RecombineAll": int(quads),
        "RecombinationAlgorithm": 1,
        "SubdivisionAlgorithm": int(quads),
    }.items():
        gmsh.option.setNumber(f"Mesh.{name}", value)
    if quads:
        # Blossom has the curves meshed with an even number of segments each, which the full-quad
        # algorithms need of every face's boundary; the 2D mesh is then made by one of them.
        gmsh.model.mesh.generate(1)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", _RECOMBINATION)
    gmsh.model.mesh.generate(2)
    elements = _read(gmsh)
    if quads and _corner_qualities(elements.positions_m[elements.nodes]).min() <= 0.0:
        gmsh.model.mesh.optimize("UntangleMeshGeometry")  # a quadrilateral folded on itself
        elements = _read(gmsh)
    if field is not None and view is not None:
        gmsh.model.mesh.field.remove(field)
        gmsh.view.remove(view)
    return elements


def _read(gmsh: ModuleType) -> _Elements:
    """The mesh Gmsh has made of the model's faces, triangles or quadrilaterals alone,
    counterclockwise."""
    tags, coordinates, _ = gmsh.model.mesh.getNodes()
    index = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
    index[tags] = np.arange(len(tags))
    positions_m = coordinates.reshape(-1, 3)[:, :2].copy()
    nodes: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    for _, face in gmsh.model.getEntities(2):
        types, _, node_tags = gmsh.model.mesh.getElements(2, face)
        for element_type, tags_of_nodes in zip(types, node_tags, strict=True):
            corner_count = {2: 3, 3: 4}[int(element_type)]
            found = index[np.asarray(tags_of_nodes).reshape(-1, corner_count)]
            nodes.append(found)
            faces.append(np.full(len(found), face))
    corner_counts = {found.shape[1] for found in nodes}
    if len(corner_counts) != 1:
        raise AssertionError(
            f"Gmsh meshed the model with elements of {sorted(corner_counts)} nodes"
        )
    element_nodes = np.concatenate(nodes)
    corners_m = positions_m[element_nodes]
    area = _signed_areas(corners_m)
    clockwise = area < 0
    element_nodes[clockwise] = element_nodes[clockwise][:, ::-1]
    curve_edges: list[np.ndarray] = []
    for _, curve in gmsh.model.getEntities(1):
        for line_nodes in gmsh.model.mesh.getElements(1, curve)[2]:
            ends = index[np.asarray(line_nodes).reshape(-1, 2)]
            curve_edges.append(
                np.column_stack((ends.min(axis=1), ends.max(axis=1), np.full(len(ends), curve)))
            )
    return _Elements(
        positions_m=positions_m,
        nodes=element_nodes,
        faces=np.concatenate(faces),
        curve_edges=np.concatenate(curve_edges)
        if curve_edges
        else np.zeros((0, 3), dtype=np.int64),
    )


def _corners(corners_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The qualities (m, 4) of the corners of each quadrilateral (m, 4, 2), and whether they are
    obtuse (m, 4): twice the cross product of the two edges at the corner over the sum of their
    squares, 1 for a square corner, 0 for one that is flat, negative for one that is folded."""
    qualities = np.empty(corners_m.shape[:2])
    obtuse = np.empty(corners_m.shape[:2], dtype=bool)
    for i in range(4):
        along_m = corners_m[:, (i + 1) % 4] - corners_m[:, i]
        back_m = corners_m[:, i - 1] - corners_m[:, i]
        cross_m2 = along_m[:, 0] * back_m[:, 1] - along_m[:, 1] * back_m[:, 0]
        qualities[:, i] = 2 * cross_m2 / ((along_m**2).sum(axis=1) + (back_m**2).sum(axis=1))
        obtuse[:, i] = (along_m * back_m).sum(axis=1) < 0
    return qualities, obtuse


def _corner_qualities(corners_m: np.ndarray) -> np.ndarray:
    """The least over the corners of each quadrilateral (m, 4, 2) of twice the cross product of
    its two edges over the sum of their squares: 1 for a square corner, 0 for one that is flat,
    negative for one that is folded."""
    return _corners(corners_m)[0].min(axis=1)


def _graded_rows(elements: _Elements, layout: MeshLayout) -> _Elements:
    """`elements` with the rows of an axisymmetric mesh's bottom PML grown outward: their heights,
    all alike in the rectangle Gmsh meshes there, run from (1 - _PML_ROW_GRADING) of their mean at
    the PML's top to (1 + _PML_ROW_GRADING) at its bottom, the elements staying rectangles.
    SPECFEM2D's C-PML grows, at a grid scale, in a column of equal elements beside the axis (an
    elastic run over a layer: test_a_layer_over_a_half_space_images_its_true_mode_0), and does not
    where the rows differ. A mesh of plane strain has no axis, and one without a PML no bottom
    PML: each comes back as it is."""
    if not layout.axisymmetric or layout.pml_top_m <= layout.bottom_m + _TOLERANCE_M:
        return elements
    positions_m = elements.positions_m.copy()
    inside = positions_m[:, 1] < layout.pml_top_m - _TOLERANCE_M
    thickness_m = layout.pml_top_m - layout.bottom_m
    fractions = (positions_m[inside, 1] - layout.bottom_m) / thickness_m  # 0 at the bottom
    positions_m[inside, 1] = layout.bottom_m + thickness_m * (
        (1 + _PML_ROW_GRADING) * fractions - _PML_ROW_GRADING * fractions**2
    )
    return elements.model_copy(update={"positions_m": positions_m})


def _critical_step_s(elements: _Elements, compressional_velocities_m_per_s: np.ndarray) -> float:
    """The critical time step (s) of `elements` (m) with the given fastest P speeds, none of them
    on the axis."""
    used, nodes = np.unique(elements.nodes, return_inverse=True)
    return critical_time_step_s(
        elements.positions_m[used],
        nodes.reshape(elements.nodes.shape),
        compressional_velocities_m_per_s,
        np.zeros(len(elements.nodes), dtype=bool),
    )


def _flat_corner_count(corners_m: np.ndarray) -> int:
    """How many corners of the quadrilaterals (m, 4, 2) are flat: obtuse, of a quality under
    MIN_ELEMENT_QUALITY."""
    qualities, obtuse = _corners(corners_m)
    return int(((qualities < MIN_ELEMENT_QUALITY) & obtuse).sum())


def element_qualities(mesh: Mesh) -> np.ndarray:
    """The quality (m,) of each of `mesh`'s elements: the least over its corners of twice the cross
    product of its two edges over the sum of their squares, 1 for a square, 0 for an element with a
    flat corner and negative for one folded on itself."""
    return _corner_qualities(mesh.node_positions_m[mesh.element_nodes])


def _signed_areas(corners_m: np.ndarray) -> np.ndarray:
    """The areas (m²) of the polygons with `corners_m` (m, k, 2), negative where they run
    clockwise."""
    next_m = np.roll(corners_m, -1, axis=1)
    return 0.5 * (corners_m[..., 0] * next_m[..., 1] - next_m[..., 0] * corners_m[..., 1]).sum(
        axis=1
    )


def _face_regions(ground: ModeledGround, shift_m: float, elements: _Elements) -> dict[int, int]:
    """The region of each face of the geometry, where a point of it lies: the middle of its
    largest triangle."""
    corners_m = elements.positions_m[elements.nodes]
    areas = _signed_areas(corners_m)
    regions: dict[int, int] = {}
    faces = np.unique(elements.faces)
    points_m = np.array(
        [
            corners_m[
                np.flatnonzero(elements.faces == face)[np.argmax(areas[elements.faces == face])]
            ].mean(axis=0)
            for face in faces
        ]
    )
    for face, region in zip(
        faces.tolist(),
        region_indices(ground, points_m + np.array([shift_m, 0.0])).tolist(),
        strict=True,
    ):
        regions[face] = region
    return regions


def _sample_points(elements: _Elements) -> np.ndarray:
    """Points of each element of `elements` (m, k, 2: r, z in m) to sample its material at: a
    quadrilateral's GLL points, a triangle's, its corners and the points a quarter of the way
    between them."""
    corners_m = elements.positions_m[elements.nodes]
    if elements.nodes.shape[1] == 4:
        return _points(corners_m, np.zeros(len(corners_m), dtype=bool)).reshape(
            len(corners_m), -1, 2
        )
    weights = np.array(
        [(1 - (i + j) / 4, i / 4, j / 4) for i in range(5) for j in range(5 - i)]
    )  # (15, 3)
    return np.einsum("kc,mcd->mkd", weights, corners_m)


def _least_shear_velocities(elements: _Elements, sizing: _Sizing) -> np.ndarray:
    """The least Vs (m/s) of the sample points of each element of `elements`, of its region."""
    points_m = _sample_points(elements)
    centers_m = elements.positions_m[elements.nodes].mean(axis=1)
    regions = np.array([sizing.regions[face] for face in elements.faces.tolist()])
    least = np.full(len(points_m), np.inf)
    for region in np.unique(regions).tolist():
        held = np.flatnonzero(regions == region)
        found = _properties(sizing, region, points_m[held], centers_m[held])[0].reshape(
            len(held), -1
        )
        least[held] = np.where(np.isfinite(found) & (found > 0), found, np.inf).min(axis=1)
    return least


def _node_limits(
    elements: _Elements, shear_velocities_m_per_s: np.ndarray, sizing: _Sizing
) -> np.ndarray:
    """The longest element (m) the slowest S wave allows at each node of `elements`: that of the
    slowest of the elements it belongs to, whose least Vs are `shear_velocities_m_per_s`."""
    least = np.full(len(elements.positions_m), np.inf)
    np.minimum.at(
        least,
        elements.nodes.ravel(),
        np.repeat(shear_velocities_m_per_s, elements.nodes.shape[1]),
    )
    return np.minimum(sizing.size_per_velocity_s * least, _NO_LIMIT_M)


def _graded(
    elements: _Elements, limits_m: np.ndarray, constraints: list[tuple[np.ndarray, float]]
) -> np.ndarray:
    """The sizes (m) at the nodes of `elements`: the limits `limits_m`, the `constraints` (points
    (r, z in m) and the size at each) and the source's, none grown from by more than SIZE_GROWTH
    an element: the least of each size grown along the elements' edges (1 - 1 / SIZE_GROWTH of the
    way for each metre)."""
    count = len(limits_m)
    slope = SIZE_GROWTH - 1.0
    sizes_m = limits_m.copy()
    if constraints:
        points_m = np.array([point_m for point_m, _ in constraints])
        values_m = np.array([value_m for _, value_m in constraints])
        used = np.unique(elements.nodes)
        distances_m, nearest = KDTree(elements.positions_m[used]).query(points_m)
        np.minimum.at(sizes_m, used[nearest], values_m + slope * distances_m)
    corner_count = elements.nodes.shape[1]
    edges = np.concatenate(
        [elements.nodes[:, [i, (i + 1) % corner_count]] for i in range(corner_count)]
    )
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    lengths_m = np.linalg.norm(
        elements.positions_m[edges[:, 0]] - elements.positions_m[edges[:, 1]], axis=1
    )
    nodes = np.arange(count)
    graph = coo_array(
        (
            np.concatenate((slope * lengths_m, slope * lengths_m, sizes_m)),
            (
                np.concatenate((edges[:, 0], edges[:, 1], np.full(count, count))),
                np.concatenate((edges[:, 1], edges[:, 0], nodes)),
            ),
        ),
        shape=(count + 1, count + 1),
    ).tocsr()
    return dijkstra(graph, directed=True, indices=count)[:count]


def _properties(
    sizing: _Sizing, region: int, points_m: np.ndarray, centers_m: np.ndarray
) -> np.ndarray:
    """The shear and compressional velocities (m/s) and density (kg/m³) of `region` (of the
    ground, along the profile) at `points_m` (elements, ..., 2: r, z in m), each element's from the
    side of its center `centers_m` (elements, 2): (3, points)."""
    shift_m = np.array([sizing.shot_position_m, 0.0])
    per_element = points_m.reshape(len(points_m), -1, 2)
    return region_properties(
        sizing.ground,
        region,
        per_element.reshape(-1, 2) + shift_m,
        np.repeat(centers_m + shift_m, per_element.shape[1], axis=0),
    )


def _materials(
    elements: _Elements, sizing: _Sizing, on_axis: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """The shear and compressional velocities (m/s) and density (kg/m³) of each element of the
    quadrilaterals `elements` at its GLL points (3, m, GLL_POINT_COUNT, GLL_POINT_COUNT), its
    region's there (those `on_axis` (m) with GLJ along r), and the elements' regions (m).
    ValueError where a point holds no material."""
    count = len(elements.nodes)
    points_m = _points(
        elements.positions_m[elements.nodes],
        np.zeros(count, dtype=bool) if on_axis is None else on_axis,
    )
    centers_m = elements.positions_m[elements.nodes].mean(axis=1)
    regions = np.array([sizing.regions[face] for face in elements.faces.tolist()])
    found = np.empty((3, count, GLL_POINT_COUNT, GLL_POINT_COUNT))
    for region in np.unique(regions).tolist():
        held = np.flatnonzero(regions == region)
        found[:, held] = _properties(sizing, region, points_m[held], centers_m[held]).reshape(
            3, len(held), GLL_POINT_COUNT, GLL_POINT_COUNT
        )
    if not (np.isfinite(found).all() and (found > 0).all()):
        bad = ~np.isfinite(found).all(axis=0) | (found <= 0).any(axis=0)
        where_m = points_m[bad][0] + np.array([sizing.shot_position_m, 0.0])
        raise ValueError(
            f"The ground has no material at x = {where_m[0]:g} m, elevation {where_m[1]:g} m."
        )
    return found, regions


def _ratios(
    elements: _Elements, sizing: _Sizing, shear_velocities_m_per_s: np.ndarray
) -> np.ndarray:
    """How many times too long each quadrilateral of `elements` is, the least Vs of its points
    `shear_velocities_m_per_s`: its longest edge over the least of what its slowest S wave allows
    and what the source's neighbourhood allows."""
    corners_m = elements.positions_m[elements.nodes]
    longest_m = np.linalg.norm(corners_m - np.roll(corners_m, -1, axis=1), axis=2).max(axis=1)
    near_m = np.linalg.norm(corners_m - sizing.source_position_m, axis=2).min(axis=1)
    return longest_m / np.minimum(
        sizing.size_per_velocity_s * shear_velocities_m_per_s,
        sizing.nearest_station_m + (SIZE_GROWTH - 1.0) * near_m,
    )


def _finished(
    elements: _Elements,
    found: np.ndarray,
    critical_step_s: float | None,
    sizing: _Sizing,
    layout: MeshLayout,
) -> Mesh:
    """The mesh `elements` (beside the axis, each touching it by a whole edge) as SPECFEM2D takes
    it: its materials, its PML and its absorbing edges. `found` are its materials at its GLL
    points and `critical_step_s` its critical time step (s; None: not found), as the meshing found
    them: an axisymmetric mesh's are found again, GLJ along r beside the axis."""
    positions_m, nodes, faces = elements.positions_m, elements.nodes, elements.faces
    used = np.unique(nodes)
    renumbered = np.full(len(positions_m), -1, dtype=np.int64)
    renumbered[used] = np.arange(len(used))
    positions_m, nodes = positions_m[used], renumbered[nodes]
    axial_edges = np.zeros((0, 3), dtype=np.int64)
    on_axis = np.zeros(len(nodes), dtype=bool)
    if layout.axisymmetric:
        nodes, axial_edges = _on_the_axis(positions_m, nodes)
        on_axis = np.isin(np.arange(len(nodes)), axial_edges[:, 0])
        ordered = _Elements(
            positions_m=positions_m,
            nodes=nodes,
            faces=faces,
            curve_edges=np.zeros((0, 3), dtype=np.int64),
        )
        found, _ = _materials(ordered, sizing, on_axis)
        critical_step_s = None
    if critical_step_s is None:
        critical_step_s = critical_time_step_s(
            positions_m, nodes, found[1].max(axis=(1, 2)), on_axis
        )
    corners_m = positions_m[nodes]
    centers_m = corners_m.mean(axis=1)
    beyond = (centers_m[:, 0] < layout.left_pml_m) | (centers_m[:, 0] > layout.right_pml_m)
    below = centers_m[:, 1] < layout.pml_top_m
    regions = np.where(beyond & below, 3, np.where(below, 2, np.where(beyond, 1, 0)))
    return Mesh(
        node_positions_m=positions_m,
        element_nodes=nodes,
        densities_kg_per_m3=found[2],
        compressional_velocities_m_per_s=found[1],
        shear_velocities_m_per_s=found[0],
        axial_edges=axial_edges,
        pml_regions=np.column_stack((np.flatnonzero(regions), regions[regions > 0])).astype(
            np.int64
        ),
        absorbing_edges=_absorbing_edges(positions_m, nodes, layout),
        surface_points_m=_surface_points(positions_m, nodes),
        max_time_step_s=STABLE_FRACTION * critical_step_s,
        axisymmetric=layout.axisymmetric,
    )


def _axial(gmsh: ModuleType, elements: _Elements) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mesh with no element touching the axis at a corner only: itself where none does;
    else a layer of elements along the axis, each by a whole edge of it. Each node on the axis gets
    a node beside it, a fraction of the way along the edge from it that lies on a boundary the axis
    meets (an interface, the surface, the PML's top) where one does, else along the edge that
    leaves it the most across (half of it, and less where the elements that had the node would
    fold, or come out worse than the mesh's worst); the elements that had it take that node
    instead, and the new elements join each two beside the axis."""
    positions_m, nodes, faces = elements.positions_m, elements.nodes, elements.faces
    on_axis = np.abs(positions_m[:, 0]) <= _TOLERANCE_M
    if not (on_axis[nodes].sum(axis=1) == 1).any():
        return positions_m, nodes, faces
    curve_of_edge = {(a, b): curve for a, b, curve in elements.curve_edges.tolist()}
    axis = np.flatnonzero(on_axis)
    axis = axis[np.argsort(positions_m[axis, 1])]
    off_axis: dict[int, set[int]] = {int(a): set() for a in axis}
    axis_faces: dict[tuple[int, int], int] = {}
    for element in np.flatnonzero(on_axis[nodes].any(axis=1)).tolist():
        cycle = nodes[element].tolist()
        for i, a in enumerate(cycle):
            for b in (cycle[i - 1], cycle[(i + 1) % 4]) if on_axis[a] else ():
                if on_axis[b]:
                    axis_faces[(min(a, b), max(a, b))] = int(faces[element])
                else:
                    off_axis[a].add(b)
    chosen: list[tuple[int, int | None]] = []  # each axis node's neighbour, the curve between them
    for a in axis.tolist():
        candidates = sorted(off_axis[a])
        on_curve = [b for b in candidates if (min(a, b), max(a, b)) in curve_of_edge]
        edge_vectors_m = positions_m[candidates] - positions_m[a]
        across = edge_vectors_m[:, 0] / np.linalg.norm(edge_vectors_m, axis=1)
        b = max(on_curve or candidates, key=lambda node: across[candidates.index(node)])
        chosen.append((b, curve_of_edge.get((min(a, b), max(a, b)))))
    layer_faces = np.array([axis_faces[(min(a, b), max(a, b))] for a, b in pairwise(axis.tolist())])
    worst_before = float(_corner_qualities(positions_m[nodes]).min())
    bar = min(_PILLOW_QUALITY, worst_before) / 2

    def placed(fractions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The mesh with each axis node's new node at its `fractions` of the way to its
        neighbour."""
        replacements = np.arange(len(positions_m))
        beside: list[np.ndarray] = []
        for index, (a, (b, curve)) in enumerate(zip(axis.tolist(), chosen, strict=True)):
            point_m = positions_m[a] + fractions[index] * (positions_m[b] - positions_m[a])
            if curve is not None:
                point_m = np.array(gmsh.model.getClosestPoint(1, curve, [*point_m, 0.0])[0][:2])
            replacements[a] = len(positions_m) + index
            beside.append(point_m)
        layer = np.array(
            [[a, replacements[a], replacements[b], b] for a, b in pairwise(axis.tolist())]
        )
        return (
            np.vstack((positions_m, beside)),
            np.vstack((replacements[nodes], layer)),
            np.concatenate((faces, layer_faces)),
        )

    fractions = np.full(len(axis), _PILLOW_FRACTION)
    found = placed(fractions)
    for _ in range(_PILLOW_ATTEMPTS - 1):
        bad = np.flatnonzero(_corner_qualities(found[0][found[1]]) <= bar)
        if not bad.size:
            break
        # the axis nodes whose new node a bad element has: a shorter step for those
        new_nodes = found[1][bad].ravel() - len(positions_m)
        fractions[np.unique(new_nodes[new_nodes >= 0])] /= 2
        found = placed(fractions)
    return found


def _on_the_axis(positions_m: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`nodes` with each element on the axis starting at its lower node on it (its first and
    fourth the ones on the axis), and the axial edges (element, lower node, upper node)."""
    on_axis = np.abs(positions_m[:, 0]) <= _TOLERANCE_M
    flags = on_axis[nodes]
    if not np.isin(flags.sum(axis=1), (0, 2)).all():
        raise AssertionError("An element touches the axis at a corner only")
    rotated = nodes.copy()
    axial = np.flatnonzero(flags.sum(axis=1) == 2)
    for element in axial.tolist():
        cycle = nodes[element]
        # counterclockwise, the axis edge runs down: from its upper node to its lower
        edge = next(
            i
            for i in range(4)
            if flags[element, i]
            and flags[element, (i + 1) % 4]
            and positions_m[cycle[i], 1] > positions_m[cycle[(i + 1) % 4], 1]
        )
        rotated[element] = np.roll(cycle, -(edge + 1))
    return rotated, np.column_stack((axial, rotated[axial, 0], rotated[axial, 3]))


def _sides(positions_m: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Whether each edge of the quadrilaterals `nodes` (4 for each element) lies on the mesh's
    left (0), right (1), bottom (2) or elsewhere (3: the top, or inside): (4, m)."""
    r_m, z_m = positions_m[:, 0], positions_m[:, 1]
    found = np.full((4, len(nodes)), 3)
    for i in range(4):
        a, b = nodes[:, i], nodes[:, (i + 1) % 4]
        for side, (coordinate_m, edge_m) in enumerate(
            ((r_m, r_m.min()), (r_m, r_m.max()), (z_m, z_m.min()))
        ):
            on = (np.abs(coordinate_m[a] - edge_m) <= _TOLERANCE_M) & (
                np.abs(coordinate_m[b] - edge_m) <= _TOLERANCE_M
            )
            found[i, on] = side
    return found


def _absorbing_edges(positions_m: np.ndarray, nodes: np.ndarray, layout: MeshLayout) -> np.ndarray:
    """The absorbing edges of the mesh: the elements' edges on its bottom (1), right (2) and, across
    a section, left (4), bottom to top or left to right."""
    sides = _sides(positions_m, nodes)
    rows: list[np.ndarray] = []
    for side, code, coordinate in ((2, 1, 0), (1, 2, 1), (0, 4, 1)):
        if side == 0 and layout.axisymmetric:
            continue
        for i in range(4):
            elements = np.flatnonzero(sides[i] == side)
            a, b = nodes[elements, i], nodes[elements, (i + 1) % 4]
            swap = positions_m[a, coordinate] > positions_m[b, coordinate]
            rows.append(
                np.column_stack(
                    (
                        elements,
                        np.where(swap, b, a),
                        np.where(swap, a, b),
                        np.full(len(elements), code),
                    )
                )
            )
    return np.concatenate(rows).astype(np.int64)


def _surface_points(positions_m: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """The nodes along the mesh's top from its left end to its right (r, z in m): the edges only
    one element has that lie on none of its other sides, followed."""
    sides = _sides(positions_m, nodes)
    edges = np.concatenate([nodes[:, [i, (i + 1) % 4]] for i in range(4)])
    edges = np.sort(edges, axis=1)
    top = edges[sides.ravel() == 3]
    unique, counts = np.unique(top, axis=0, return_counts=True)
    neighbours: dict[int, list[int]] = {}
    for a, b in unique[counts == 1].tolist():
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    start = min((a for a, around in neighbours.items() if len(around) == 1),
                key=lambda a: positions_m[a, 0])  # fmt: skip
    chain, previous = [start], -1
    while followed := [a for a in neighbours[chain[-1]] if a != previous]:
        previous = chain[-1]
        chain.append(followed[0])
    return positions_m[chain]


def gll_points(mesh: Mesh) -> np.ndarray:
    """Each element's GLL points (m, GLL_POINT_COUNT, GLL_POINT_COUNT, 2: r, z in m), [eta][xi]
    as SPECFEM2D holds them, its corners' bilinear map of the nodes: GLL, GLJ along r in an
    element on the axis (its first and fourth nodes there)."""
    on_axis = np.isin(np.arange(len(mesh.element_nodes)), mesh.axial_edges[:, 0])
    return _points(mesh.node_positions_m[mesh.element_nodes], on_axis)


def _points(corners_m: np.ndarray, on_axis: np.ndarray) -> np.ndarray:
    """gll_points of the elements whose corners are `corners_m` (m, 4, 2), those `on_axis` (m,) on
    the axis."""
    points = _mapped(corners_m, _GLL_NODES)
    points[on_axis] = _mapped(corners_m[on_axis], _GLJ_NODES)
    return points.transpose(0, 2, 1, 3)


def _mapped(corners_m: np.ndarray, xi_nodes: np.ndarray) -> np.ndarray:
    """The bilinear map (m, xi, eta, 2: r, z in m) of the nodes `xi_nodes` along xi and GLL along
    eta in the elements whose corners are `corners_m` (m, 4, 2), counterclockwise from (-1, -1)."""
    xi_grid, eta_grid = np.meshgrid(xi_nodes, _GLL_NODES, indexing="ij")
    shape_functions = 0.25 * np.stack(
        [
            (1 - xi_grid) * (1 - eta_grid),
            (1 + xi_grid) * (1 - eta_grid),
            (1 + xi_grid) * (1 + eta_grid),
            (1 - xi_grid) * (1 + eta_grid),
        ],
        axis=-1,
    )  # (GLL_POINT_COUNT, GLL_POINT_COUNT, 4)
    return np.einsum("ijc,mcd->mijd", shape_functions, corners_m)


def critical_time_step_s(
    node_positions_m: np.ndarray,
    element_nodes: np.ndarray,
    max_compressional_velocities_m_per_s: np.ndarray,
    on_axis: np.ndarray,
) -> float:
    """The critical time step (s) of the explicit scheme on quadrilaterals' GLL points: 2 over the
    square root of the largest eigenvalue of the wave operator on them, the mass lumped at the
    points, the P speed of each element `max_compressional_velocities_m_per_s` (m,) its fastest.
    The elements have the corner `element_nodes` (m, 4) at `node_positions_m` (n, 2),
    counterclockwise from (-1, -1) of their reference square; those `on_axis` (m,) have their
    points GLJ's, a little closer along xi: their map's xi is taken shortened by that much."""
    count = len(element_nodes)
    xi, eta = np.meshgrid(_GLL_NODES, _GLL_NODES, indexing="ij")
    d_xi = 0.25 * np.stack([-(1 - eta), 1 - eta, 1 + eta, -(1 + eta)], axis=-1)
    d_eta = 0.25 * np.stack([-(1 - xi), -(1 + xi), 1 + xi, 1 - xi], axis=-1)
    corners_m = node_positions_m[element_nodes]
    shortened = np.where(on_axis, _AXIS_CLOSENESS, 1.0)[:, None, None, None]
    jacobian = np.stack(
        (
            shortened * np.einsum("ijc,mcd->mijd", d_xi, corners_m),
            np.einsum("ijc,mcd->mijd", d_eta, corners_m),
        ),
        axis=-1,
    )  # (m, xi, eta, 2: r and z, 2: along xi and eta)
    # An element with an area of zero at a point (the mesh's checks say so) has a step of next to
    # nothing, not a singular map: each Jacobian is taken a billionth of its element's off.
    jacobian = jacobian + _SINGULARITY * np.abs(jacobian).max(
        axis=(1, 2, 3, 4), keepdims=True
    ) * np.eye(2)
    determinant = np.linalg.det(jacobian)
    inverse = np.linalg.inv(jacobian)
    metric = np.einsum("mijab,mijcb->mijac", inverse, inverse)  # the gradients' products
    # The areas without their signs: an element folded on itself (the mesh's checks say so) has
    # a step as any other, not an operator that is not one.
    weights = (_GLL_WEIGHTS[:, None] * _GLL_WEIGHTS[None, :])[None] * np.abs(determinant)
    stiffness_weights = (
        weights * max_compressional_velocities_m_per_s[:, None, None] ** 2
    ).reshape(count, -1)
    # The derivatives along xi and along eta at each of the 25 points of an element, by the
    # element's 25 values.
    along_xi = np.kron(_derivative_matrix(_GLL_NODES), np.eye(GLL_POINT_COUNT))
    along_eta = np.kron(np.eye(GLL_POINT_COUNT), _derivative_matrix(_GLL_NODES))
    stiffness = np.zeros((count, GLL_POINT_COUNT**2, GLL_POINT_COUNT**2))
    for left, right, term in (
        (along_xi, along_xi, metric[..., 0, 0]),
        (along_xi, along_eta, metric[..., 0, 1]),
        (along_eta, along_xi, metric[..., 0, 1]),
        (along_eta, along_eta, metric[..., 1, 1]),
    ):
        stiffness += np.einsum(
            "pa,mp,pb->mab", left, stiffness_weights * term.reshape(count, -1), right
        )
    numbers = _point_numbers(element_nodes, len(node_positions_m)).reshape(count, -1)
    size = int(numbers.max()) + 1
    operator = coo_array(
        (
            stiffness.ravel(),
            (
                np.repeat(numbers, numbers.shape[1], axis=1).ravel(),
                np.tile(numbers, (1, numbers.shape[1])).ravel(),
            ),
        ),
        shape=(size, size),
    ).tocsr()
    lumped = np.bincount(numbers.ravel(), weights=weights.ravel(), minlength=size)
    scaling = diags_array(1 / np.sqrt(lumped))
    start = np.random.default_rng(0).standard_normal(size)  # the same mesh, the same step
    largest = eigsh(
        scaling @ operator @ scaling,
        k=1,
        which="LA",
        tol=1e-3,  # pyright: ignore[reportArgumentType]
        v0=start,
    )[0][0]
    return 2 / math.sqrt(float(largest))


def _point_numbers(nodes: np.ndarray, node_count: int) -> np.ndarray:
    """The number of each of the 5 by 5 GLL points [xi][eta] of the elements with the corner
    `nodes` (m, 4), the points that elements share (their corners, those along an edge they
    share) with one number: the corners their nodes' numbers, then three points along each edge
    in its nodes' order, then nine inside each element."""
    count, last = len(nodes), GLL_POINT_COUNT - 1
    numbers = np.empty((count, GLL_POINT_COUNT, GLL_POINT_COUNT), dtype=np.int64)
    numbers[:, 0, 0], numbers[:, last, 0], numbers[:, last, last], numbers[:, 0, last] = nodes.T
    # Each edge by the corners its points run between and the indices of those points [xi][eta].
    inside = slice(1, last)
    edges_of = (
        ((0, 1), (inside, 0)),
        ((1, 2), (last, inside)),
        ((3, 2), (inside, last)),
        ((0, 3), (0, inside)),
    )
    edges, edge_of = np.unique(
        np.concatenate([np.sort(nodes[:, run], axis=1) for run, _ in edges_of]),
        axis=0,
        return_inverse=True,
    )
    edge_of = edge_of.reshape(len(edges_of), count)
    along_edge = np.arange(1, last)
    for number, ((start, end), (xi_index, eta_index)) in enumerate(edges_of):
        ascending = nodes[:, start] < nodes[:, end]
        along = np.where(ascending[:, None], along_edge - 1, last - 1 - along_edge)
        numbers[:, xi_index, eta_index] = node_count + (last - 1) * edge_of[number][:, None] + along
    numbers[:, 1:last, 1:last] = (
        node_count
        + (last - 1) * len(edges)
        + (last - 1) ** 2 * np.arange(count)[:, None, None]
        + np.arange((last - 1) ** 2).reshape(last - 1, last - 1)
    )
    return numbers


def _derivative_matrix(nodes: np.ndarray) -> np.ndarray:
    """The matrix (n, n) of the derivatives at the `nodes` of the polynomials through their n points
    (barycentric): row i holds the derivative at node i of each node's Lagrange polynomial."""
    differences = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(differences, 1.0)
    weights = 1 / differences.prod(axis=1)
    matrix = (weights[None, :] / weights[:, None]) / differences
    np.fill_diagonal(matrix, 0.0)
    np.fill_diagonal(matrix, -matrix.sum(axis=1))
    return matrix
