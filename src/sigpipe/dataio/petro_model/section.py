import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure

from sigpipe.dataio.plot_config import (
    CM,
    DISP_DPI,
    DOUBLE_COLUMN_CM,
    NO_DATA_COLOR,
    SOIL_TYPE_COLORS,
    n_value_colors,
    soil_types_in,
)
from sigpipe.objects.petro_model import PetroSection


def plot_petro_models_section(
    petro_section: PetroSection,
    *,
    dz: float = 0.01,
    dx: float | None = None,
) -> Figure:
    """
    Soil-type section, with the grains' coordination numbers (N) and the water table.

    X-axis: position [m]
    Y-axis: elevation [m] (decreasing downward)
    Top: soil type (categorical), water table as a dashed line.
    Bottom: N, also categorical -- N is a small set of integers, not a
    continuous field, so it gets one solid color per class rather than a
    gradient.
    """
    grid = petro_section.to_grid(dz=dz, dx=dx)

    # No soil ("", above a shallower position's local topography) isn't in
    # SOIL_TYPE_COLORS/soil_order at all -- it maps to NaN, which set_bad
    # below renders as plain white with no colorbar entry, rather than being
    # a labeled class of its own.
    soil_order = soil_types_in(grid.soil.ravel())
    soil_to_code = {soil.value: code for code, soil in enumerate(soil_order)}
    soil_code_grid = np.array(
        [[soil_to_code.get(soil, np.nan) for soil in column] for column in grid.soil.tolist()],
        dtype=np.float32,
    )

    soil_cmap = ListedColormap([SOIL_TYPE_COLORS[soil] for soil in soil_order])
    soil_cmap.set_bad(NO_DATA_COLOR)
    soil_norm = BoundaryNorm(np.arange(-0.5, len(soil_order) + 0.5), soil_cmap.N)

    n_valid = ~np.isnan(grid.n)
    n_values = sorted({int(v) for v in grid.n[n_valid]})
    n_colors = n_value_colors(n_values)
    n_value_to_code = {value: code for code, value in enumerate(n_values)}
    n_code_grid = np.full(grid.n.shape, np.nan, dtype=np.float32)
    n_code_grid[n_valid] = np.vectorize(n_value_to_code.get)(grid.n[n_valid].astype(int))

    n_cmap = ListedColormap([n_colors[value] for value in n_values])
    n_cmap.set_bad(NO_DATA_COLOR)
    n_norm = BoundaryNorm(np.arange(-0.5, len(n_values) + 0.5), n_cmap.N)

    fig, (ax_soil, ax_n) = plt.subplots(
        2, 1, figsize=(DOUBLE_COLUMN_CM * CM, 10 * CM), dpi=DISP_DPI, sharex=True
    )

    pcm_soil = ax_soil.pcolormesh(
        grid.positions,
        grid.elevations,
        soil_code_grid.T,
        cmap=soil_cmap,
        norm=soil_norm,
        shading="nearest",
    )
    ax_soil.plot(
        grid.positions,
        grid.water_table,
        color="royalblue",
        linewidth=1.5,
        linestyle="--",
        label="Water table",
    )
    # ticks=range(len(soil_order)) + set_yticklabels below: exactly one tick per
    # class, no extra interpolated ticks in between (BoundaryNorm's continuous
    # default locator would otherwise add those).
    cbar_soil = fig.colorbar(pcm_soil, ax=ax_soil, ticks=range(len(soil_order)))
    cbar_soil.ax.set_yticklabels([soil.value for soil in soil_order])
    ax_soil.set_ylabel("Elevation [m]")
    ax_soil.legend(loc="lower right")

    pcm_n = ax_n.pcolormesh(
        grid.positions, grid.elevations, n_code_grid.T, cmap=n_cmap, norm=n_norm, shading="nearest"
    )
    cbar_n = fig.colorbar(pcm_n, ax=ax_n, ticks=range(len(n_values)))
    cbar_n.ax.set_yticklabels([str(value) for value in n_values])
    cbar_n.set_label("N [#]")
    ax_n.set_xlabel("Position [m]")
    ax_n.set_ylabel("Elevation [m]")

    ax_soil.set_xlim(grid.positions[0], grid.positions[-1])
    ax_n.set_xlim(grid.positions[0], grid.positions[-1])

    fig.tight_layout()

    return fig
