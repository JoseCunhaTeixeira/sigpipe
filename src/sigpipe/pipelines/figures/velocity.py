"""Shear velocity models: profiles with depth, and a line's section of any of its quantities."""

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from sigpipe.objects.velocity_model import VelocityModel, VelocitySection
from sigpipe.pipelines.figures.style import CM, DISP_DPI, HEIGHT_CM, SINGLE_COLUMN_CM

type VelocityModelField = Literal[
    "shear_velocities", "compressional_velocities", "densities", "shear_velocity_stds"
]

_QUANTITY_LABELS: dict[VelocityModelField, str] = {
    "shear_velocities": "Shear wave velocity $v_{S}$ [m/s]",
    "compressional_velocities": "Compression wave velocity $v_{P}$ [m/s]",
    "densities": "Density [kg/m$^3$]",
    "shear_velocity_stds": "Shear wave velocity std [m/s]",
}


def plot_velocity_models(
    velocity_models: dict[str, VelocityModel] | VelocityModel,
    *,
    show_spread: bool = False,
) -> Figure:
    """
    Plot one or more named Vs profiles (depth on the y-axis, inverted).

    velocity_models maps a label (e.g. "Best", "Median", "Ensemble") to the
    profile to draw with that label, or a single VelocityModel; with `show_spread`, each
    one's spread around it where it holds one.
    """
    if isinstance(velocity_models, VelocityModel):
        velocity_models = {"Model": velocity_models}

    figure, axes = plt.subplots(
        figsize=(SINGLE_COLUMN_CM * CM, HEIGHT_CM * CM),
        dpi=DISP_DPI,
    )

    max_depth = 0.0
    for label, velocity_model in velocity_models.items():
        depths = np.insert(velocity_model.depths, 0, 0.0)
        max_depth = max(max_depth, float(depths[-1]))

        shear_velocities = np.append(
            velocity_model.shear_velocities, velocity_model.shear_velocities[-1]
        )

        # where="pre": each layer's own Vs spans its own depth range (depths[i]
        # to depths[i+1]); where="post" would draw the *next* layer's Vs there
        # instead, collapsing the first layer to a zero-length point at depth 0.
        (line,) = axes.step(shear_velocities, depths, where="pre", label=label, linewidth=1)
        color = line.get_color()

        shear_velocity_stds = velocity_model.shear_velocity_stds
        if show_spread and shear_velocity_stds is not None:
            shear_velocity_stds = np.append(shear_velocity_stds, shear_velocity_stds[-1])
            for sign in (-1, 1):
                axes.step(
                    shear_velocities + sign * shear_velocity_stds,
                    depths,
                    where="pre",
                    color=color,
                    linewidth=0.5,
                    linestyle="dotted",
                    label="_nolegend_",
                )

    axes.invert_yaxis()
    axes.set_ylim(max_depth, 0)
    axes.set_ylabel("Depth [m]")
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2))
    axes.set_xlabel("$v_S$ [m/s]")
    figure.tight_layout()

    return figure


def plot_velocity_models_section(
    velocity_section: VelocitySection,
    *,
    quantity: VelocityModelField = "shear_velocities",
    depth_step: float = 0.01,
    position_step: float | None = None,
) -> Figure:
    """
    Velocity section.

    X-axis: position [m]
    Y-axis: elevation [m] (decreasing downward)
    Color: the grid's field `quantity`
    """
    grid = velocity_section.to_grid(depth_step=depth_step, position_step=position_step)
    values = {
        "shear_velocities": grid.shear_velocities,
        "compressional_velocities": grid.compressional_velocities,
        "densities": grid.densities,
        "shear_velocity_stds": grid.shear_velocity_stds,
    }[quantity]
    if values is None:
        raise ValueError(f"The section's grid holds no {quantity}")

    figure, axes = plt.subplots(
        figsize=(SINGLE_COLUMN_CM * CM, HEIGHT_CM * CM),
        dpi=DISP_DPI,
    )

    mesh = axes.pcolormesh(
        grid.positions, grid.elevations, values.T, shading="nearest", cmap="viridis"
    )

    axes.set_xlim(grid.positions[0], grid.positions[-1])

    colorbar = figure.colorbar(mesh, ax=axes)
    colorbar.set_label(_QUANTITY_LABELS[quantity])

    axes.set_xlabel("Position [m]")
    axes.set_ylabel("Elevation [m]")
    figure.tight_layout()

    return figure
