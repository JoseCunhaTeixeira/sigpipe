"""A profile's SPECFEM2D run's mesh along the profile (plot_run_mesh)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from sigpipe.figures.style import (
    DISPLAY_DPI,
    DOUBLE_COLUMN_M,
    INCHES_PER_M,
    RED,
    SMALL_TEXT_SIZE_PT,
    TERRAIN_TO_BROWN,
    TEXT_SIZE_PT,
)
from sigpipe.objects.forward.mesh import MeshedRun, center_values

# A run's mesh is drawn as wide as a page; its height the mesh's at equal scales, from these
# fractions of its width (the color bar's and the labels' room added).
MESH_HEIGHT_FRACTIONS = (0.25, 1.5)
_EDGE_COLOR = (0.0, 0.0, 0.0, 0.35)
_LAYER_COLOR = (1.0, 1.0, 1.0, 0.45)
_MARKED = RED


def plot_run_mesh(run: MeshedRun) -> Figure:
    """`run`'s mesh along the profile, x along it and the elevation upward at equal scales: its
    elements thinly outlined, each filled by its Vs at its center GLL point (terrain to its
    brown, as a ground's; its color bar in m/s), its absorbing layers veiled in white (C-PML) or
    its absorbing edges drawn (Stacey's condition; free edges, nothing), its source a star and its
    stations triangles (drawn whole on the surface)."""
    mesh = run.mesh
    nodes_m = mesh.node_positions_m + np.array([run.shot_position_m, 0.0])
    quadrilaterals_m = nodes_m[mesh.element_nodes]
    (left_m, bottom_m), (right_m, top_m) = nodes_m.min(axis=0), nodes_m.max(axis=0)
    width_in = DOUBLE_COLUMN_M * INCHES_PER_M
    low, high = MESH_HEIGHT_FRACTIONS
    height_fraction = min(max((top_m - bottom_m) / (right_m - left_m), low), high)
    figure, axes = plt.subplots(
        figsize=(width_in, width_in * height_fraction + 0.8),
        dpi=DISPLAY_DPI,
        layout="constrained",
    )
    elements = PolyCollection(
        list(quadrilaterals_m),
        array=center_values(mesh.shear_velocities_m_per_s),
        cmap=TERRAIN_TO_BROWN,
        edgecolors=_EDGE_COLOR,
        linewidths=0.1,
    )
    axes.add_collection(elements)
    colorbar = figure.colorbar(elements, ax=axes, pad=0.01, fraction=0.035)
    colorbar.set_label("Vs [m/s]", fontsize=TEXT_SIZE_PT)
    colorbar.ax.tick_params(labelsize=SMALL_TEXT_SIZE_PT)
    absorbing: list[Patch | Line2D] = []
    if run.absorbing_boundary == "c-pml":
        layers = list(quadrilaterals_m[mesh.pml_regions[:, 0]])
        axes.add_collection(PolyCollection(layers, facecolors=_LAYER_COLOR, edgecolors="none"))
        absorbing.append(
            Patch(facecolor=_LAYER_COLOR, edgecolor=_EDGE_COLOR, label="Absorbing layers")
        )
    elif run.absorbing_boundary == "stacey":
        edges_m = list(nodes_m[mesh.absorbing_edges[:, 1:3]])
        axes.add_collection(LineCollection(edges_m, colors=_MARKED, linewidths=1.2))
        absorbing.append(Line2D([], [], color=_MARKED, linewidth=1.2, label="Absorbing edges"))
    shift_m = np.array([run.shot_position_m, 0.0])
    source_x_m, source_z_m = run.source_position_m + shift_m
    stations_m = run.station_positions_m + shift_m
    axes.plot(
        source_x_m, source_z_m, "*", color=_MARKED, markersize=7, clip_on=False, label="Source"
    )
    axes.plot(
        stations_m[:, 0], stations_m[:, 1], "v", color="white", markeredgecolor="black",
        markeredgewidth=0.3, markersize=3, linestyle="none", clip_on=False, label="Stations",
    )  # fmt: skip
    axes.set_xlim(left_m, right_m)
    axes.set_ylim(bottom_m, top_m)
    axes.set_aspect("equal")
    axes.set_xlabel("Position [m]", fontsize=TEXT_SIZE_PT)
    axes.set_ylabel("Elevation [m]", fontsize=TEXT_SIZE_PT)
    axes.tick_params(labelsize=SMALL_TEXT_SIZE_PT)
    handles, _ = axes.get_legend_handles_labels()
    axes.legend(
        handles=[*absorbing, *handles],
        fontsize=SMALL_TEXT_SIZE_PT,
        loc="lower right",
        framealpha=0.8,
    )
    return figure
