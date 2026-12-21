"""What a display draws of a profile's modeling: a run's mesh along the profile (plot_run_mesh)."""

from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sigpipe.figures.forward import (
    plot_run_mesh,
)
from sigpipe.figures.style import save_figure
from sigpipe.objects.forward.mesh import Mesh, MeshedRun


def _run_mesh(absorbing_boundary: Literal["c-pml", "stacey", "none"]) -> MeshedRun:
    """A section's mesh made by hand, two layers of three elements each (x from -3 to 3 m from the
    shot at 10 m), its Vs rising downward, a layer of the PML along each side and the bottom; its
    source at the shot, its stations 1 and 2 m from it, the second 1 m down."""
    nodes_m = np.array([[x_m, z_m] for z_m in (-2.0, -1.0, 0.0) for x_m in (-3.0, -1.0, 1.0, 3.0)])
    element_nodes = np.array([[i, i + 1, i + 5, i + 4] for i in (0, 1, 2, 4, 5, 6)])
    shape = (6, 5, 5)
    shear_velocities_m_per_s = np.repeat([300.0, 300.0, 300.0, 150.0, 150.0, 150.0], 25).reshape(
        shape
    )
    return MeshedRun(
        mesh=Mesh(
            node_positions_m=nodes_m,
            element_nodes=element_nodes,
            densities_kg_per_m3=np.full(shape, 1_800.0),
            compressional_velocities_m_per_s=2 * shear_velocities_m_per_s,
            shear_velocities_m_per_s=shear_velocities_m_per_s,
            axial_edges=np.zeros((0, 3), dtype=np.int64),
            pml_regions=np.array([[0, 3], [1, 2], [2, 3], [3, 1], [5, 1]]),
            absorbing_edges=np.array([[0, 0, 1, 1], [1, 1, 2, 1], [2, 2, 3, 1], [0, 0, 4, 4]]),
            surface_points_m=nodes_m[8:],
            max_time_step_s=1e-4,
            axisymmetric=False,
        ),
        shot_position_m=10.0,
        source_position_m=np.array([0.0, 0.0]),
        station_positions_m=np.array([[1.0, 0.0], [2.0, -1.0]]),
        shot_indices=(0,),
        folded=False,
        absorbing_boundary=absorbing_boundary,
    )


@pytest.mark.parametrize("absorbing_boundary", ["c-pml", "stacey", "none"])
def test_a_runs_mesh_is_drawn_along_the_profile_and_saved_as_a_png(
    absorbing_boundary: Literal["c-pml", "stacey", "none"], tmp_path: Path
) -> None:
    figure = plot_run_mesh(_run_mesh(absorbing_boundary))
    (axes, colorbar) = figure.axes
    path = tmp_path / "shot1.png"

    save_figure(figure, path)
    plt.close(figure)

    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert axes.get_xlim() == (7.0, 13.0) and axes.get_ylim() == (-2.0, 0.0)  # along the profile
    assert axes.get_aspect() == 1.0
    assert colorbar.get_ylabel() == "Vs [m/s]"
    legend = axes.get_legend()
    assert legend is not None
    marks = {"c-pml": ["Absorbing layers"], "stacey": ["Absorbing edges"], "none": []}
    assert [text.get_text() for text in legend.get_texts()] == [
        *marks[absorbing_boundary],
        "Source",
        "Stations",
    ]
    (source,), (stations,) = (
        [line for line in axes.get_lines() if line.get_label() == label]
        for label in ("Source", "Stations")
    )
    assert np.asarray(source.get_xydata()).tolist() == [[10.0, 0.0]]
    assert np.asarray(stations.get_xydata()).tolist() == [[11.0, 0.0], [12.0, -1.0]]


def test_a_runs_mesh_is_coloured_as_the_grounds_are() -> None:
    # Its shear velocities in terrain's colors up to its brown, as a ground's (test_grounds_figures).
    figure = plot_run_mesh(_run_mesh("c-pml"))
    colors = figure.axes[0].collections[0].get_cmap()
    plt.close(figure)

    assert colors(0.0) == pytest.approx(plt.get_cmap("terrain")(0.0))
    assert colors(1.0) == pytest.approx(plt.get_cmap("terrain")(0.75))
