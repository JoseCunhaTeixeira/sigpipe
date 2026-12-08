"""Soil columns: profiles side by side, a line's section of soils and coordination numbers, and
one window's picked curve against the one its soil column gives back."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.objects.petro_model import PetroModel, PetroSection, SoilType, soil_name
from sigpipe.pipelines.figures.style import (
    CM,
    DISP_DPI,
    DOUBLE_COLUMN_CM,
    HEIGHT_CM,
    NO_DATA_COLOR,
    SINGLE_COLUMN_CM,
    coordination_number_colors,
    soil_colors,
)

# The window figure's colours: the picks, the curve a model gives back, the water table.
_PICKED = "#2a78d6"
_MODELLED = "#d63c3c"
_WATER = "darkblue"
_SMALL = 7


def _bar_column(axes: Axes, petro_model: PetroModel, colors: list[str]) -> None:
    """Draw one profile as horizontal bands at negative depth (0 at the
    surface, more negative going down) -- plain non-inverted axes then
    already put the surface at the top and read out in negative meters,
    with no invert_yaxis() needed."""
    top_depths = np.insert(petro_model.depths[:-1], 0, 0.0)
    for top_depth, thickness, color in zip(
        top_depths, petro_model.thicknesses, colors, strict=True
    ):
        axes.barh(
            y=-(top_depth + thickness / 2),
            width=1.0,
            height=thickness,
            color=color,
            edgecolor="black",
            linewidth=0.5,
        )
    axes.axhline(-petro_model.water_table_depth, color="royalblue", linestyle="--", linewidth=1.5)
    axes.set_xlim(0, 1)
    axes.set_xticks([])


def plot_petro_models(
    petro_models: dict[str, PetroModel] | PetroModel,
) -> Figure:
    """
    Plot one or more named profiles (depth on the y-axis, inverted) side by
    side, each as a soil-type column and a column of its grains' coordination
    numbers (N), with the water table marked on both.

    petro_models maps a label (e.g. "Best", "Median") to the profile to draw
    under that label, or a single PetroModel.
    """
    if isinstance(petro_models, PetroModel):
        petro_models = {"Model": petro_models}

    # N is open-ended, not a fixed enum like SoilType, so its color mapping is
    # built from whatever values are actually present across all profiles being
    # plotted here (as integers) -- keeps a given N the same color in every
    # column of this figure.
    coordination_numbers = [
        int(number)
        for petro_model in petro_models.values()
        for number in petro_model.coordination_numbers
    ]
    number_colors = coordination_number_colors(coordination_numbers)
    # Each soil the same colour in every column, those of their own properties too.
    colours = soil_colors(
        soil_name(soil) for petro_model in petro_models.values() for soil in petro_model.soils
    )

    figure, axes = plt.subplots(
        2,
        len(petro_models),
        figsize=(SINGLE_COLUMN_CM * CM * len(petro_models), HEIGHT_CM * CM * 1.6),
        dpi=DISP_DPI,
        sharey="row",
        squeeze=False,
    )
    soil_row, number_row = axes[0], axes[1]

    max_depth = max(petro_model.depths[-1] for petro_model in petro_models.values())

    for soil_axes, number_axes, (label, petro_model) in zip(
        soil_row, number_row, petro_models.items(), strict=True
    ):
        _bar_column(
            soil_axes, petro_model, [colours[soil_name(soil)] for soil in petro_model.soils]
        )
        soil_axes.set_title(label)

        _bar_column(
            number_axes,
            petro_model,
            [number_colors[int(number)] for number in petro_model.coordination_numbers],
        )

    # sharey="row" only shares within each row (all soil columns together, all
    # N columns together) -- it does NOT share soil's row with N's row, so
    # both need this set explicitly or the N row is left at its own default
    # (non-negative, un-inverted) autoscale and reads upside down.
    soil_row[0].set_ylim(-max_depth, 0)
    soil_row[0].set_ylabel("Depth [m]")
    number_row[0].set_ylim(-max_depth, 0)
    number_row[0].set_ylabel("Depth [m]")

    # Legends attached to each row's own rightmost axes (rather than floating
    # fig-level legends) so tight_layout accounts for them and they can't
    # overlap the plot or each other.
    soil_handles: list[Patch | Line2D] = [
        Patch(facecolor=colour, edgecolor="black", label=soil) for soil, colour in colours.items()
    ]
    soil_handles.append(Line2D([0], [0], color="royalblue", linestyle="--", label="Water table"))
    soil_row[-1].legend(
        handles=soil_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        title="Soil",
        borderaxespad=0,
    )

    number_handles = [
        Patch(facecolor=color, edgecolor="black", label=str(number))
        for number, color in number_colors.items()
    ]
    number_row[-1].legend(
        handles=number_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        title="N [#]",
        borderaxespad=0,
    )

    figure.tight_layout()

    return figure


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
    # soil_colors/soil_order at all -- it maps to NaN, which the colormap's
    # bad colour below renders as plain white with no colorbar entry, rather than being
    # a labeled class of its own.
    colours = soil_colors(grid.soil_names.ravel().tolist())
    soil_order = list(colours)
    soil_to_code = {soil: code for code, soil in enumerate(soil_order)}
    soil_code_grid = np.array(
        [[soil_to_code.get(soil, np.nan) for soil in column] for column in grid.soil_names.tolist()]
    )

    soil_colormap = ListedColormap(list(colours.values())).with_extremes(bad=NO_DATA_COLOR)
    soil_normalization = BoundaryNorm(np.arange(-0.5, len(soil_order) + 0.5), soil_colormap.N)

    coordination_numbers = grid.coordination_numbers
    held = ~np.isnan(coordination_numbers)
    numbers = sorted({int(number) for number in coordination_numbers[held]})
    number_colors = coordination_number_colors(numbers)
    number_to_code = {number: code for code, number in enumerate(numbers)}
    number_code_grid = np.full(coordination_numbers.shape, np.nan, dtype=np.float32)
    number_code_grid[held] = np.vectorize(number_to_code.get)(
        coordination_numbers[held].astype(int)
    )

    number_colormap = ListedColormap([number_colors[number] for number in numbers]).with_extremes(
        bad=NO_DATA_COLOR
    )
    number_normalization = BoundaryNorm(np.arange(-0.5, len(numbers) + 0.5), number_colormap.N)

    figure, (soil_axes, number_axes) = plt.subplots(
        2, 1, figsize=(DOUBLE_COLUMN_CM * CM, 10 * CM), dpi=DISP_DPI, sharex=True
    )

    soil_mesh = soil_axes.pcolormesh(
        grid.positions,
        grid.elevations,
        soil_code_grid.T,
        cmap=soil_colormap,
        norm=soil_normalization,
        shading="nearest",
    )
    soil_axes.plot(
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
    soil_colorbar = figure.colorbar(soil_mesh, ax=soil_axes, ticks=range(len(soil_order)))
    soil_colorbar.ax.set_yticklabels(soil_order)
    soil_axes.set_ylabel("Elevation [m]")
    soil_axes.legend(loc="lower right")

    number_mesh = number_axes.pcolormesh(
        grid.positions,
        grid.elevations,
        number_code_grid.T,
        cmap=number_colormap,
        norm=number_normalization,
        shading="nearest",
    )
    number_colorbar = figure.colorbar(number_mesh, ax=number_axes, ticks=range(len(numbers)))
    number_colorbar.ax.set_yticklabels([str(number) for number in numbers])
    number_colorbar.set_label("N [#]")
    number_axes.set_xlabel("Position [m]")
    number_axes.set_ylabel("Elevation [m]")

    soil_axes.set_xlim(grid.positions[0], grid.positions[-1])
    number_axes.set_xlim(grid.positions[0], grid.positions[-1])

    figure.tight_layout()

    return figure


def plot_petro_window(
    observed: DispersionCurve, modelled: DispersionCurve | None, model: PetroModel
) -> Figure:
    """Left, the picked fundamental mode with its uncertainties and the curve the soil column
    `model` gives back (`modelled`, none when it gave none back); right, the column to scale:
    each layer in its soil's colour with its N value, the water table dashed."""
    figure = plt.figure(figsize=(DOUBLE_COLUMN_CM * CM, 10.0 * CM), dpi=DISP_DPI)
    grid = figure.add_gridspec(1, 2, width_ratios=(1.5, 0.7), wspace=0.3)
    fit_axes = figure.add_subplot(grid[0])
    column_axes = figure.add_subplot(grid[1])

    order = np.argsort(observed.frequencies)
    fit_axes.errorbar(
        np.asarray(observed.frequencies)[order],
        np.asarray(observed.velocities)[order],
        yerr=None if observed.velocity_stds is None else np.asarray(observed.velocity_stds)[order],
        fmt="o",
        color=_PICKED,
        markersize=1.8,
        elinewidth=0.4,
        capsize=0,
        label="picked, ± its uncertainty",
    )
    if modelled is not None:
        order = np.argsort(modelled.frequencies)
        fit_axes.plot(
            np.asarray(modelled.frequencies)[order],
            np.asarray(modelled.velocities)[order],
            color=_MODELLED,
            linestyle="--",
            linewidth=1.0,
            label="given back by the soil column",
        )
    fit_axes.set_xlabel("Frequency [Hz]", fontsize=_SMALL)
    fit_axes.set_ylabel("Phase velocity [m/s]", fontsize=_SMALL)
    fit_axes.set_title("Picked and modelled curve", fontsize=_SMALL + 1, loc="left")
    fit_axes.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=_SMALL - 1, frameon=False, ncol=2
    )

    thicknesses = model.thicknesses
    top_depths = np.concatenate(([0.0], np.cumsum(thicknesses)[:-1]))
    total = float(thicknesses.sum())
    names = [soil_name(soil) for soil in model.soils]
    colours = soil_colors(names)
    for top_depth, thickness, soil, name, coordination_number in zip(
        top_depths, thicknesses, model.soils, names, model.coordination_numbers, strict=True
    ):
        column_axes.add_patch(
            Rectangle(
                (0.0, top_depth),
                1.0,
                thickness,
                facecolor=colours[name],
                edgecolor="white",
                linewidth=1,
            )
        )
        if thickness >= 0.035 * total:
            column_axes.text(
                0.5,
                top_depth + thickness / 2,
                # A soil of its own properties named briefly: its name does not fit.
                f"{soil.value if isinstance(soil, SoilType) else 'own soil'} · N {coordination_number:g}",
                ha="center",
                va="center",
                fontsize=_SMALL - 1,
                color="#1a1a1a",
            )
    column_axes.axhline(model.water_table_depth, color=_WATER, linestyle=(0, (4, 3)), linewidth=1.0)
    column_axes.text(
        0.98,
        model.water_table_depth,
        f"water table {model.water_table_depth:.1f} m",
        ha="right",
        va="bottom",
        fontsize=_SMALL - 1,
        color=_WATER,
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.0},
    )
    column_axes.set_xlim(0.0, 1.0)
    column_axes.set_ylim(total, 0.0)
    column_axes.set_xticks([])
    column_axes.set_ylabel("Depth [m]", fontsize=_SMALL)
    column_axes.set_title("Soil column", fontsize=_SMALL + 1, loc="left")
    for axes in (fit_axes, column_axes):
        axes.tick_params(labelsize=_SMALL - 1)
    fit_axes.grid(color="#ecebe6", linewidth=0.5)
    fit_axes.set_axisbelow(True)
    figure.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.24)
    return figure
