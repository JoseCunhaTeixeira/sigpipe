"""A profile's sections, for the figures a run saves: panels over
position and elevation (or a pseudo-section's frequency or wavelength), stacked, each with its
color bar; the depth the data inform, veiled below its dashed line; the water table."""

from collections.abc import Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from sigpipe.figures.style import (
    DASHES,
    DISPLAY_DPI,
    DOUBLE_COLUMN_M,
    INCHES_PER_M,
    INFORMED_COLOR,
    SMALL_TEXT_SIZE_PT,
    TEXT_SIZE_PT,
    WATER_TABLE_COLOR,
    WATER_TABLE_HALO,
)
from sigpipe.objects.model import Array, Float32Array, Model, array_schema

# The veil below the depth informed (light theme).
_VEIL = (1.0, 1.0, 1.0, 0.62)


class SectionPanel(Model):
    """One section: `values` (positions x y_values, NaN: empty) at `positions_m` and `y_values`
    (elevations, or a pseudo-section's frequencies or wavelengths), colored by `colormap` over
    `normalization`; with, per position, the elevation down to which the data inform it
    (`informed_elevations_m`, NaN: not known) above the lowest one drawn (`floor_elevations_m`), and
    the water table's elevation (`water_table_elevations_m`)."""

    positions_m: Array
    y_values: Array
    values: Annotated[Float32Array, array_schema(2, nullable=True)]
    label: str  # its color bar's
    colormap: str | colors.Colormap
    normalization: colors.Normalize | None = None
    # Categories (soils, N): the color bar's ticks, a value's name.
    ticks: dict[float, str] | None = None
    informed_elevations_m: Annotated[Array, array_schema(nullable=True)] | None = None
    floor_elevations_m: Array | None = None
    water_table_elevations_m: Array | None = None


def plot_sections(
    panels: Sequence[SectionPanel], y_label: str = "Elevation [m]", downward: bool = False
) -> Figure:
    """`panels` stacked, one position axis; their y_values labelled `y_label`, increasing
    downward when `downward` (a pseudo-section's wavelengths, as depths); one legend under them
    for what the overlays mean."""
    figure, panel_axes = plt.subplots(
        len(panels),
        1,
        figsize=(DOUBLE_COLUMN_M * INCHES_PER_M, (0.044 * len(panels) + 0.016) * INCHES_PER_M),
        dpi=DISPLAY_DPI,
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    legend: dict[str, Artist] = {}
    for axes, panel in zip(panel_axes[:, 0], panels, strict=True):
        mesh = axes.pcolormesh(
            panel.positions_m,
            panel.y_values,
            np.ma.masked_invalid(panel.values).T,
            shading="nearest",
            cmap=panel.colormap,
            norm=panel.normalization,
        )
        colorbar = figure.colorbar(mesh, ax=axes, pad=0.01, fraction=0.035)
        colorbar.set_label(panel.label, fontsize=TEXT_SIZE_PT)
        if panel.ticks:
            colorbar.set_ticks(list(panel.ticks), labels=list(panel.ticks.values()))
        colorbar.ax.tick_params(labelsize=SMALL_TEXT_SIZE_PT)
        if panel.informed_elevations_m is not None:
            floor_elevations_m = (
                panel.floor_elevations_m
                if panel.floor_elevations_m is not None
                else np.full(panel.positions_m.size, float(np.nanmin(panel.y_values)))
            )
            known = ~np.isnan(panel.informed_elevations_m)
            axes.fill_between(
                panel.positions_m,
                np.where(known, panel.informed_elevations_m, floor_elevations_m),
                floor_elevations_m,
                where=known,
                step="mid",
                color=_VEIL,
                linewidth=0,
            )
            axes.step(
                panel.positions_m,
                panel.informed_elevations_m,
                where="mid",
                color="white",
                linewidth=2.2,
            )
            axes.step(
                panel.positions_m,
                panel.informed_elevations_m,
                where="mid",
                color=INFORMED_COLOR,
                linewidth=1.0,
                linestyle=(0, (5, 4)),
            )
            legend["depth informed"] = Line2D([], [], color=INFORMED_COLOR, linestyle=(0, (5, 4)))
            legend["not informed by the data"] = Patch(facecolor="#d9d9d9", edgecolor="none")
        if panel.water_table_elevations_m is not None:
            axes.step(
                panel.positions_m,
                panel.water_table_elevations_m,
                where="mid",
                color=WATER_TABLE_COLOR,
                linewidth=1.0,
                linestyle=DASHES,
                path_effects=WATER_TABLE_HALO,
            )
            legend["water table"] = Line2D([], [], color=WATER_TABLE_COLOR, linestyle=DASHES)
        axes.set_xlim(float(panel.positions_m[0]), float(panel.positions_m[-1]))
        low, high = float(np.nanmin(panel.y_values)), float(np.nanmax(panel.y_values))
        axes.set_ylim((high, low) if downward else (low, high))
        axes.set_ylabel(y_label, fontsize=TEXT_SIZE_PT)
        axes.tick_params(labelsize=SMALL_TEXT_SIZE_PT)
    panel_axes[-1, 0].set_xlabel("Position [m]", fontsize=TEXT_SIZE_PT)
    if legend:
        figure.legend(
            list(legend.values()),
            list(legend),
            loc="outside lower center",
            ncol=len(legend),
            fontsize=SMALL_TEXT_SIZE_PT,
            frameon=False,
        )
    return figure


def categories(
    names: Sequence[str], category_colors: Sequence[str]
) -> tuple[colors.ListedColormap, colors.BoundaryNorm, dict[float, str]]:
    """The color map, normalization and ticks of categories `names` (each its color of
    `colors`), the values their indices."""
    colormap = colors.ListedColormap(list(category_colors))
    normalization = colors.BoundaryNorm(np.arange(len(names) + 1) - 0.5, len(names))
    return colormap, normalization, {float(i): name for i, name in enumerate(names)}
