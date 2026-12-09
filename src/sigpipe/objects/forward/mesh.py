"""A SPECFEM2D run's mesh (Mesh: the mesher's, algorithms.forward.waveform.fullwave.mesh), the
mesh of a line's run placed along the line (MeshedRun: its source, its stations and the shots it
makes), and where a shot's mesh lies along the line before it is made (ShotDomain)."""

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


class ShotDomain(Model):
    """Where the mesh of a shot's run lies along the line (x in m along it, elevations in m), as
    its layout places it before Gmsh makes it: its outline, from `left_m` to `right_m`, the ground's
    surface its top and `bottom_m` its bottom's elevation; where its absorbing layers begin, their
    inner edges (`absorbing_left_m`, `absorbing_right_m`, and `absorbing_bottom_m`, the bottom
    layer's top: C-PML's; under Stacey's condition the outline, whose edges absorb); and the top of
    its half-space along it (`half_space_top_m`, n, 2: x increasing and elevation; the deepest
    boundary its mesh follows, the surface where it follows none). An axisymmetric shot's, or one
    of a ground the same all along (its run one side of it), covers both its sides, one the
    other's mirror."""

    left_m: float
    right_m: float
    bottom_m: float
    absorbing_left_m: float
    absorbing_right_m: float
    absorbing_bottom_m: float
    half_space_top_m: Array


def centre_values(values: np.ndarray) -> np.ndarray:
    """Each element's value at its centre GLL point, of `values` at its GLL points (as a Mesh's
    densities and velocities are: elements, GLL points along r, along z)."""
    return values[:, values.shape[1] // 2, values.shape[2] // 2]
