import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure

from sigpipe.dataio.plot_config import (
    CM,
    DISP_DPI,
    DOUBLE_COLUMN_CM,
    NO_DATA_COLOR,
    coordination_number_colors,
    soil_colors,
)
from sigpipe.objects.petro_model import PetroSection


def plot_petro_models_section(
    petro_section: PetroSection,
    *,
    depth_step: float = 0.01,
    position_step: float | None = None,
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
    grid = petro_section.to_grid(depth_step=depth_step, position_step=position_step)

    # No soil ("", above a shallower position's local topography) isn't in
    # soil_colors/soil_order at all -- it maps to NaN, which set_bad
    # below renders as plain white with no colorbar entry, rather than being
    # a labeled class of its own.
    colours = soil_colors(grid.soil_names.ravel().tolist())
    soil_order = list(colours)
    soil_to_code = {soil: code for code, soil in enumerate(soil_order)}
    soil_code_grid = np.array(
        [
            [soil_to_code.get(soil, np.nan) for soil in column]
            for column in grid.soil_names.tolist()
        ],
        dtype=np.float32,
    )

    soil_cmap = ListedColormap(list(colours.values()))
    soil_cmap.set_bad(NO_DATA_COLOR)
    soil_norm = BoundaryNorm(np.arange(-0.5, len(soil_order) + 0.5), soil_cmap.N)

    coordination_numbers = grid.coordination_numbers
    held = ~np.isnan(coordination_numbers)
    numbers = sorted({int(number) for number in coordination_numbers[held]})
    number_colors = coordination_number_colors(numbers)
    number_to_code = {number: code for code, number in enumerate(numbers)}
    number_code_grid = np.full(coordination_numbers.shape, np.nan, dtype=np.float32)
    number_code_grid[held] = np.vectorize(number_to_code.get)(
        coordination_numbers[held].astype(int)
    )

    number_cmap = ListedColormap([number_colors[number] for number in numbers])
    number_cmap.set_bad(NO_DATA_COLOR)
    number_norm = BoundaryNorm(np.arange(-0.5, len(numbers) + 0.5), number_cmap.N)

    fig, (ax_soil, ax_number) = plt.subplots(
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
        grid.water_table_elevations,
        color="royalblue",
        linewidth=1.5,
        linestyle="--",
        label="Water table",
    )
    # ticks=range(len(soil_order)) + set_yticklabels below: exactly one tick per
    # class, no extra interpolated ticks in between (BoundaryNorm's continuous
    # default locator would otherwise add those).
    cbar_soil = fig.colorbar(pcm_soil, ax=ax_soil, ticks=range(len(soil_order)))
    cbar_soil.ax.set_yticklabels(soil_order)
    ax_soil.set_ylabel("Elevation [m]")
    ax_soil.legend(loc="lower right")

    pcm_number = ax_number.pcolormesh(
        grid.positions,
        grid.elevations,
        number_code_grid.T,
        cmap=number_cmap,
        norm=number_norm,
        shading="nearest",
    )
    cbar_number = fig.colorbar(pcm_number, ax=ax_number, ticks=range(len(numbers)))
    cbar_number.ax.set_yticklabels([str(number) for number in numbers])
    cbar_number.set_label("N [#]")
    ax_number.set_xlabel("Position [m]")
    ax_number.set_ylabel("Elevation [m]")

    ax_soil.set_xlim(grid.positions[0], grid.positions[-1])
    ax_number.set_xlim(grid.positions[0], grid.positions[-1])

    fig.tight_layout()

    return fig
