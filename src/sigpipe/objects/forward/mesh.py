"""A SPECFEM2D run's mesh (Mesh: the mesher's, algorithms.forward.waveform.fullwave.mesh), the
mesh of a line's run placed along the line (MeshedRun: its source, its stations and the shots it
makes)."""

from typing import Literal

import numpy as np

from sigpipe.objects.model import Array, Model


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

    node_positions_m: Array
    element_nodes: Array
    densities_kg_per_m3: Array
    compressional_velocities_m_per_s: Array
    shear_velocities_m_per_s: Array
    axial_edges: Array
    pml_regions: Array
    absorbing_edges: Array
    surface_points_m: Array
    max_time_step_s: float
    axisymmetric: bool


class MeshedRun(Model):
    """The `mesh` of a line's SPECFEM2D run, placed along the line: its r or x from the shot at
    `shot_position_m` (m along the line; 0 for a run of a ground the same all along, which makes
    each of its shots at their receivers' distances from it: the run's own frame), its z the
    elevation; its source and stations (`source_m`, 2, and `stations_m`, n, 2: r or x, and z in
    m, as the run places them), the line's shots it makes (`shot_indices`, from 0 in their order:
    one, or every shot at one depth of a ground the same all along) and its
    `absorbing_boundary`: the layers of the mesh's pml_regions (C-PML), or its absorbing_edges
    under Stacey's condition (its layers then plain elements)."""

    mesh: Mesh
    shot_position_m: float
    source_m: Array
    stations_m: Array
    shot_indices: tuple[int, ...]
    absorbing_boundary: Literal["c-pml", "stacey"]


def centre_values(values: np.ndarray) -> np.ndarray:
    """Each element's value at its centre GLL point, of `values` at its GLL points (as a Mesh's
    densities and velocities are: elements, GLL points along r, along z)."""
    return values[:, values.shape[1] // 2, values.shape[2] // 2]
