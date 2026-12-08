"""Shear velocity models: profiles with depth, and a line's section of any of its quantities."""

from collections.abc import Mapping
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from sigpipe.figures.sections import SectionPanel, categories, plot_sections
from sigpipe.figures.style import (
    CM,
    DISP_DPI,
    DOUBLE_COLUMN_CM,
    HEIGHT_CM,
    NO_DATA_COLOR,
    SINGLE_COLUMN_CM,
    coordination_number_colors,
    soil_colors,
)
from sigpipe.objects.grounds.petro_model import PetroGrid, PetroModel, PetroSection, soil_name
from sigpipe.objects.grounds.sections import LineSection, RockPhysicsGrid, RockPhysicsQuantity
from sigpipe.objects.grounds.velocity_model import VelocityModel, VelocitySection
from sigpipe.objects.model import Model


class SectionQuantity(Model):
    """A rock-physics quantity as the line's section shows it: the profile's field it is read
    from, its scale to the section's units, its colour bar's label and its colour map."""

    field: str  # the RockPhysicsProfile's, in SI units
    scale: float  # from SI units to the section's
    label: str  # the section's colour bar
    colormap: str


ROCK_PHYSICS_QUANTITIES: dict[RockPhysicsQuantity, SectionQuantity] = {
    "shear_modulus": SectionQuantity(
        field="frame_shear_moduli",
        scale=1e-9,  # Pa to GPa
        label="Shear modulus [GPa]",
        colormap="viridis",
    ),
    "shear_velocity": SectionQuantity(
        field="shear_velocities", scale=1.0, label="Vs [m/s]", colormap="terrain"
    ),
}


def plot_petro_grid(grid: PetroGrid) -> Figure:
    """The soils over the coordination numbers (the soils' own colours, N's categorical ones),
    the water table on both."""
    soil_colours = soil_colors(grid.soil_names.ravel().tolist())
    kinds = list(soil_colours)
    soils = np.array(
        [
            [kinds.index(soil) if soil else np.nan for soil in column]
            for column in grid.soil_names.tolist()
        ]
    )
    soil_map, soil_norm, soil_ticks = categories(kinds, list(soil_colours.values()))
    rounded = np.round(grid.coordination_numbers)
    found = sorted({int(number) for number in rounded[np.isfinite(rounded)]})
    number_colours = coordination_number_colors(found)
    index = {number: i for i, number in enumerate(found)}
    # Each cell's category; float, empty cells NaN (vectorize would take the first cell's type).
    number_codes = np.vectorize(
        lambda number: index.get(int(number), np.nan) if np.isfinite(number) else np.nan,  # pyright: ignore[reportUnknownLambdaType]
        otypes=[float],
    )(rounded)
    number_map, number_norm, number_ticks = categories(
        [f"{number}" for number in found], [number_colours[number] for number in found]
    )
    water_table_elevations = grid.water_table_elevations
    return plot_sections(
        [
            SectionPanel(
                positions=grid.positions,
                y_values=grid.elevations,
                values=soils,
                label="Soil",
                colormap=soil_map,
                normalization=soil_norm,
                ticks=soil_ticks,
                water_table_elevations=water_table_elevations,
            ),
            SectionPanel(
                positions=grid.positions,
                y_values=grid.elevations,
                values=number_codes,
                label="N",
                colormap=number_map,
                normalization=number_norm,
                ticks=number_ticks,
                water_table_elevations=water_table_elevations,
            ),
        ]
    )


def plot_rock_physics_grids(grids: Mapping[RockPhysicsQuantity, RockPhysicsGrid]) -> Figure:
    """`grids` stacked, each quantity with its label and colours."""
    return plot_sections(
        [
            SectionPanel(
                positions=grid.positions,
                y_values=grid.elevations,
                values=grid.values,
                label=ROCK_PHYSICS_QUANTITIES[quantity].label,
                colormap=ROCK_PHYSICS_QUANTITIES[quantity].colormap,
            )
            for quantity, grid in grids.items()
        ]
    )


def plot_line_section(section: LineSection) -> Figure:
    """`section`'s shear velocities, their uncertainty U and its interfaces stacked (terrain,
    afmhot_r from 0, Purples on a square-root scale from 0), each veiled below the depth the data
    inform; U or the interfaces left out when none is known."""
    grid = section.grid
    panels = [
        SectionPanel(
            positions=grid.positions,
            y_values=grid.elevations,
            values=grid.shear_velocities,
            label="Vs [m/s]",
            colormap="terrain",
            informed_elevations=section.informed_elevations,
            floor_elevations=grid.floor_elevations,
        )
    ]
    uncertainties = 100 * section.shear_velocity_uncertainties
    if np.isfinite(uncertainties).any():
        panels.append(
            SectionPanel(
                positions=grid.positions,
                y_values=grid.elevations,
                values=uncertainties,
                label="Vs uncertainty [%]",
                colormap="afmhot_r",
                normalization=colors.Normalize(
                    vmin=0.0, vmax=max(1.0, float(np.nanmax(uncertainties)))
                ),
                informed_elevations=section.informed_elevations,
                floor_elevations=grid.floor_elevations,
            )
        )
    interface_shares = 100 * section.interface_shares
    if np.isfinite(interface_shares).any():
        top = max(1.0, float(np.nanmax(interface_shares)))
        panels.append(
            SectionPanel(
                positions=grid.positions,
                y_values=grid.elevations,
                values=interface_shares,
                label="Interfaces [%]",
                colormap="Purples",
                normalization=colors.PowerNorm(0.5, vmin=0.0, vmax=top),
                informed_elevations=section.informed_elevations,
                floor_elevations=grid.floor_elevations,
            )
        )
    return plot_sections(panels)


# The window figure's colours: the picks, the curve a model gives back, the water table.
_PICKED = "#2a78d6"

_MODELLED = "#d63c3c"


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
