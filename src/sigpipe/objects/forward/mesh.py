"""A SPECFEM2D run's mesh (Mesh: the mesher's, algorithms.forward.waveform.fullwave.mesh), the
mesh of a profile's run placed along the profile (MeshedRun: its source, its stations and the shots
it models), a run's plan (RunPlan: what it meshes, where its shot and stations are) and where its
mesh lies before it is made (MeshLayout)."""

from typing import Annotated, ClassVar

import numpy as np

from sigpipe.objects.forward.modeling import AbsorbingBoundary
from sigpipe.objects.grounds.boundaries import Boundaries
from sigpipe.objects.grounds.drawing import ModeledGround
from sigpipe.objects.model import Array, Float64Array, Model, array_schema


class Mesh(Model):
    """A side's mesh: `node_positions_m` (n, 2: r, z in m), `element_nodes` (m, 4: nodes,
    counterclockwise), `densities_kg_per_m3`, `compressional_velocities_m_per_s` and
    `shear_velocities_m_per_s` (each m, GLL_POINT_COUNT, GLL_POINT_COUNT: the density, Vp and Vs at
    each element's GLL points, as gll_points gives them), `axial_edges` (a, 3: element and its two
    nodes on r = 0), `pml_regions` (p, 2: element and its region, 1 along r, 2 along z, 3 both),
    `absorbing_edges` (e, 4: element, its two nodes on the outer boundary, 1 the bottom, 2 the
    right, 4 the left), its top nodes `surface_points_m` (t, 2: r, z in m, r increasing along the
    surface, a cliff's two ends at one r), `max_time_step_s`, and whether it is `axisymmetric` (a
    side's; else a section's, with no axis). GLL_POINT_COUNT and gll_points are the mesher's."""

    HDF5: ClassVar[bool] = True

    node_positions_m: Annotated[Float64Array, array_schema(2)]
    element_nodes: Annotated[Array, array_schema(2)]
    densities_kg_per_m3: Annotated[Array, array_schema(3)]
    compressional_velocities_m_per_s: Annotated[Array, array_schema(3)]
    shear_velocities_m_per_s: Annotated[Array, array_schema(3)]
    axial_edges: Annotated[Array, array_schema(2)]
    pml_regions: Annotated[Array, array_schema(2)]
    absorbing_edges: Annotated[Array, array_schema(2)]
    surface_points_m: Annotated[Float64Array, array_schema(2)]
    max_time_step_s: float
    axisymmetric: bool


class MeshedRun(Model):
    """The `mesh` of a profile's SPECFEM2D run, placed along the profile: its r or x from the shot
    at `shot_position_m` (m along the profile; 0 for a run of a ground the same all along, which
    models each of its shots at their receivers' distances from it: the run's own frame), its z the
    elevation; its source and stations (`source_position_m`, 2, and `station_positions_m`, n,
    2: r or x, and z in m, as the run places them), the profile's shots it models (`shot_indices`,
    from 0 in their order: one, or every shot at one depth of a ground the same all along),
    whether it is `folded` (its RunPlan's: a ground the same all along, the run in its own frame,
    its stations at the receivers' distances from each shot it models, the shot's other side their
    mirror) and its `absorbing_boundary`: the layers of the mesh's pml_regions (C-PML), or its
    absorbing_edges under Stacey's condition (no layer past them), or none (its edges
    free)."""

    HDF5: ClassVar[bool] = True

    mesh: Mesh
    shot_position_m: float
    source_position_m: Float64Array
    station_positions_m: Annotated[Float64Array, array_schema(2)]
    shot_indices: tuple[int, ...]
    folded: bool
    absorbing_boundary: AbsorbingBoundary


def center_values(values: np.ndarray) -> np.ndarray:
    """Each element's value at its center GLL point, of `values` at its GLL points (as a Mesh's
    densities and velocities are: elements, then [eta][xi] as gll_points gives them)."""
    return values[:, values.shape[1] // 2, values.shape[2] // 2]


class MeshLayout(Model):
    """Where a shot's mesh lies before Gmsh makes it, r (m) from the shot (x either way across a
    section) and z the elevation (m): whether it is `axisymmetric` (a side's; else a section's),
    its ends `left_m` (0 on the axis) and `right_m`, the inner sides of its PML beside it
    (`left_pml_m`, -inf beside the axis, and `right_pml_m`) and the top of the bottom one
    (`pml_top_m`), its `bottom_m`; the ground's `boundaries` over it (m along the profile); the
    `source_position_m` (r, z), the distance from it of the nearest station (`nearest_station_m`, by its
    offset and its depth) and an element's longest edge for each m/s of the slowest S wave at its
    points (`size_per_velocity_s`, s)."""

    axisymmetric: bool
    left_m: float
    right_m: float
    left_pml_m: float
    right_pml_m: float
    pml_top_m: float
    bottom_m: float
    boundaries: Boundaries
    source_position_m: Array
    nearest_station_m: float
    size_per_velocity_s: float


class RunPlan(Model):
    """A run that models shots: its `ground` (the one it meshes, read at its shot's position plus
    r), its shot's position (`shot_position_m`, m along that ground) and depth (`source_depth_m`,
    m below the surface there), its stations (`station_positions_m`, m from the shot, signed
    across a section) and their depths (`station_depths_m`, m below the surface where each is),
    whether it is `folded`: its receivers read by their distance from the shot, the shot's other
    side the mirror of its stations' (a ground the same all along); and the model's frame it
    covers whole, its PML around it (a drawing's; None: a ground along the whole profile, cut around
    the stations): the frame's span from the shot (`frame_span_m`, m, signed; a folded run's, its
    side's, out to the frame's end farthest from any of its shots) and its depth (`frame_depth_m`,
    m down from elevation 0)."""

    ground: ModeledGround
    shot_position_m: float
    source_depth_m: float
    station_positions_m: Array
    station_depths_m: Array
    folded: bool
    frame_span_m: tuple[float, float] | None = None
    frame_depth_m: float | None = None
