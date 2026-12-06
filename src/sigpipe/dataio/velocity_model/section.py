from typing import Literal

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from sigpipe.dataio.plot_config import CM, DISP_DPI, HEIGHT_CM, SINGLE_COLUMN_CM
from sigpipe.objects.velocity_model import VelocitySection

type Quantity = Literal[
    "shear_velocities", "compressional_velocities", "densities", "shear_velocity_stds"
]

_QUANTITY_LABELS: dict[Quantity, str] = {
    "shear_velocities": "Shear wave velocity $v_{S}$ [m/s]",
    "compressional_velocities": "Compression wave velocity $v_{P}$ [m/s]",
    "densities": "Density [kg/m$^3$]",
    "shear_velocity_stds": "Shear wave velocity std [m/s]",
}


def plot_velocity_models_section(
    velocity_section: VelocitySection,
    *,
    quantity: Quantity = "shear_velocities",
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

    fig, ax = plt.subplots(
        figsize=(SINGLE_COLUMN_CM * CM, HEIGHT_CM * CM),
        dpi=DISP_DPI,
    )

    pcm = ax.pcolormesh(
        grid.positions, grid.elevations, values.T, shading="nearest", cmap="viridis"
    )

    ax.set_xlim(grid.positions[0], grid.positions[-1])

    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label(_QUANTITY_LABELS[quantity])

    ax.set_xlabel("Position [m]")
    ax.set_ylabel("Elevation [m]")
    fig.tight_layout()

    return fig
