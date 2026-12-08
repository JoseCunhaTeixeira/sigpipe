"""A beam: the power each direction receives, over the stations that formed it."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from sigpipe.objects.beam import Beam
from sigpipe.objects.coordinate import coordinates_to_tuples
from sigpipe.pipelines.figures.style import CM, DISP_DPI, HEIGHT_CM, SINGLE_COLUMN_CM


def plot_beamforming(
    beam: Beam,
    show_colorbar: bool = False,
) -> Figure:
    """`beam`'s powers over its plane, the stations that formed it as triangles; a colour bar
    when `show_colorbar`."""
    stations = np.array(coordinates_to_tuples(beam.acquisition.receivers))

    figure, axes = plt.subplots(
        figsize=(SINGLE_COLUMN_CM * CM, HEIGHT_CM * CM),
        dpi=DISP_DPI,
    )
    mesh = axes.pcolormesh(
        beam.x_positions, beam.y_positions, beam.powers.T, cmap="PuOr", vmin=-1, vmax=1
    )
    axes.scatter(stations[:, 0], stations[:, 1], marker="v", s=25, label="station", ec="k", lw=0.5)
    if show_colorbar:
        figure.colorbar(mesh, ax=axes, pad=0.02, aspect=40)
    axes.set_xlabel("x [m]")
    axes.set_ylabel("y [m]")
    figure.tight_layout()
    return figure
