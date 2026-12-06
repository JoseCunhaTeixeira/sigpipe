from typing import Literal

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from sigpipe.dataio.plot_config import CM, DISP_DPI, HEIGHT_CM, SINGLE_COLUMN_CM
from sigpipe.objects.velocity_model import VelocitySection

_QUANTITY_LABELS = {
    "vs": "Shear wave velocity $v_{S}$ [m/s]",
    "vp": "Compression wave velocity $v_{P}$ [m/s]",
    "rho": "Density [kg/m$^3$]",
    "vs_std": "Shear wave velocity std [m/s]",
}


def plot_velocity_models_section(
    velocity_section: VelocitySection,
    *,
    quantity: Literal["vs", "vp", "rho", "vs_std"] = "vs",
    dz: float = 0.01,
    dx: float | None = None,
) -> Figure:
    """
    Velocity section.

    X-axis: position [m]
    Y-axis: elevation [m] (decreasing downward)
    Color: requested quantity
    """
    grid = velocity_section.to_grid(dz=dz, dx=dx)
    values = {"vs": grid.vs, "vp": grid.vp, "rho": grid.rho, "vs_std": grid.vs_std}[quantity]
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
