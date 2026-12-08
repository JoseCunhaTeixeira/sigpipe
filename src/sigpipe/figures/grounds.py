"""Shear velocity models: profiles with depth, and a line's section of any of its quantities; a
drawn section's grid as a picture (drawn_grid_picture)."""

import base64
import io
from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import imsave
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from sigpipe.figures.sections import SectionPanel, categories, plot_sections
from sigpipe.figures.style import (
    DISP_DPI,
    HEIGHT_M,
    INCHES_PER_M,
    SINGLE_COLUMN_M,
    coordination_number_colors,
    soil_colors,
)
from sigpipe.objects.grounds.drawing import GridPicture, Shapes
from sigpipe.objects.grounds.petro_model import PetroGrid, PetroModel, soil_name
from sigpipe.objects.grounds.sections import LineSection, RockPhysicsGrid, RockPhysicsQuantity
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.inversion.inversion import ShearVelocitySpread
from sigpipe.objects.model import Float64Array, Model


class SectionQuantity(Model):
    """A rock-physics quantity as the line's section draws it: its scale from its grid's SI unit
    to the drawn one, its colour bar's label and its colour map."""

    scale: float  # from SI units to the drawn ones
    label: str  # the section's colour bar
    colormap: str


ROCK_PHYSICS_QUANTITIES: dict[RockPhysicsQuantity, SectionQuantity] = {
    "shear_modulus_pa": SectionQuantity(
        scale=1e-9,  # Pa to GPa
        label="Shear modulus [GPa]",
        colormap="viridis",
    ),
    "shear_velocity_m_per_s": SectionQuantity(scale=1.0, label="Vs [m/s]", colormap="terrain"),
}


# The most points of a profile a view draws.
PROFILE_POINT_COUNT = 400


class ThinnedProfile(Model):
    """A shear velocity profile as a view draws it (thinned_profile): the column's layers, their
    top depths and Vs, and the kept models' spread of Vs, at its depths: the 10th and 90th
    percentiles and the relative uncertainty U, (P90 - P10) / (2 P50)."""

    top_depths_m: Float64Array
    shear_velocities_m_per_s: Float64Array
    spread_depths_m: Float64Array
    spread_low_shear_velocities_m_per_s: Float64Array
    spread_high_shear_velocities_m_per_s: Float64Array
    relative_uncertainties: Float64Array


def thinned_profile(
    model: VelocityModel,
    spread: ShearVelocitySpread,
    max_point_count: int = PROFILE_POINT_COUNT,
) -> ThinnedProfile:
    """Column `model` and the kept models' `spread` of it as a view draws them: of each, one point
    in n, n the least that keeps at most `max_point_count` of them, and the last point too (the
    half-space's top, the deepest depth)."""
    if max_point_count < 1:
        raise ValueError(f"max_point_count ({max_point_count}) must be at least 1")
    layers = _thinned(model.layer_count, max_point_count)
    depths = _thinned(spread.depths_m.size, max_point_count)
    return ThinnedProfile(
        top_depths_m=model.top_depths_m[layers],
        shear_velocities_m_per_s=model.shear_velocities_m_per_s[layers],
        spread_depths_m=spread.depths_m[depths],
        spread_low_shear_velocities_m_per_s=spread.low_shear_velocities_m_per_s[depths],
        spread_high_shear_velocities_m_per_s=spread.high_shear_velocities_m_per_s[depths],
        relative_uncertainties=spread.uncertainties()[depths],
    )


def _thinned(point_count: int, max_point_count: int) -> np.ndarray:
    """The indices of one point in n of `point_count`, n the least that keeps at most
    `max_point_count` of them, and of the last point."""
    stride = max(1, -(-point_count // max_point_count))
    return np.unique(np.append(np.arange(0, point_count, stride), point_count - 1))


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
    water_table_elevations_m = grid.water_table_elevations_m
    return plot_sections(
        [
            SectionPanel(
                positions_m=grid.positions_m,
                y_values=grid.elevations_m,
                values=soils,
                label="Soil",
                colormap=soil_map,
                normalization=soil_norm,
                ticks=soil_ticks,
                water_table_elevations_m=water_table_elevations_m,
            ),
            SectionPanel(
                positions_m=grid.positions_m,
                y_values=grid.elevations_m,
                values=number_codes,
                label="N",
                colormap=number_map,
                normalization=number_norm,
                ticks=number_ticks,
                water_table_elevations_m=water_table_elevations_m,
            ),
        ]
    )


def plot_rock_physics_grids(grids: Mapping[RockPhysicsQuantity, RockPhysicsGrid]) -> Figure:
    """`grids` stacked, each quantity drawn at its scale (the shear modulus in GPa) with its label
    and colours."""
    return plot_sections(
        [
            SectionPanel(
                positions_m=grid.positions_m,
                y_values=grid.elevations_m,
                values=grid.values * ROCK_PHYSICS_QUANTITIES[quantity].scale,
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
            positions_m=grid.positions_m,
            y_values=grid.elevations_m,
            values=grid.shear_velocities_m_per_s,
            label="Vs [m/s]",
            colormap="terrain",
            informed_elevations_m=section.informed_elevations_m,
            floor_elevations_m=grid.floor_elevations_m,
        )
    ]
    uncertainties = 100 * section.shear_velocity_uncertainties
    if np.isfinite(uncertainties).any():
        panels.append(
            SectionPanel(
                positions_m=grid.positions_m,
                y_values=grid.elevations_m,
                values=uncertainties,
                label="Vs uncertainty [%]",
                colormap="afmhot_r",
                normalization=colors.Normalize(
                    vmin=0.0, vmax=max(1.0, float(np.nanmax(uncertainties)))
                ),
                informed_elevations_m=section.informed_elevations_m,
                floor_elevations_m=grid.floor_elevations_m,
            )
        )
    interface_fractions = 100 * section.interface_fractions
    if np.isfinite(interface_fractions).any():
        top = max(1.0, float(np.nanmax(interface_fractions)))
        panels.append(
            SectionPanel(
                positions_m=grid.positions_m,
                y_values=grid.elevations_m,
                values=interface_fractions,
                label="Interfaces [%]",
                colormap="Purples",
                normalization=colors.PowerNorm(0.5, vmin=0.0, vmax=top),
                informed_elevations_m=section.informed_elevations_m,
                floor_elevations_m=grid.floor_elevations_m,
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
    top_depths_m = np.insert(petro_model.depths_m[:-1], 0, 0.0)
    for top_depth_m, thickness_m, color in zip(
        top_depths_m, petro_model.thicknesses_m, colors, strict=True
    ):
        axes.barh(
            y=-(top_depth_m + thickness_m / 2),
            width=1.0,
            height=thickness_m,
            color=color,
            edgecolor="black",
            linewidth=0.5,
        )
    axes.axhline(-petro_model.water_table_depth_m, color="royalblue", linestyle="--", linewidth=1.5)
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
        figsize=(SINGLE_COLUMN_M * INCHES_PER_M * len(petro_models), HEIGHT_M * INCHES_PER_M * 1.6),
        dpi=DISP_DPI,
        sharey="row",
        squeeze=False,
    )
    soil_row, number_row = axes[0], axes[1]

    max_depth_m = max(petro_model.depths_m[-1] for petro_model in petro_models.values())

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
    soil_row[0].set_ylim(-max_depth_m, 0)
    soil_row[0].set_ylabel("Depth [m]")
    number_row[0].set_ylim(-max_depth_m, 0)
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
        figsize=(SINGLE_COLUMN_M * INCHES_PER_M, HEIGHT_M * INCHES_PER_M),
        dpi=DISP_DPI,
    )

    max_depth_m = 0.0
    for label, velocity_model in velocity_models.items():
        depths_m = np.insert(velocity_model.depths_m, 0, 0.0)
        max_depth_m = max(max_depth_m, float(depths_m[-1]))

        shear_velocities_m_per_s = np.append(
            velocity_model.shear_velocities_m_per_s, velocity_model.shear_velocities_m_per_s[-1]
        )

        # where="pre": each layer's own Vs spans its own depth range (depths[i]
        # to depths[i+1]); where="post" would draw the *next* layer's Vs there
        # instead, collapsing the first layer to a zero-length point at depth 0.
        (line,) = axes.step(
            shear_velocities_m_per_s, depths_m, where="pre", label=label, linewidth=1
        )
        color = line.get_color()

        shear_velocity_stds_m_per_s = velocity_model.shear_velocity_stds_m_per_s
        if show_spread and shear_velocity_stds_m_per_s is not None:
            shear_velocity_stds_m_per_s = np.append(
                shear_velocity_stds_m_per_s, shear_velocity_stds_m_per_s[-1]
            )
            for sign in (-1, 1):
                axes.step(
                    shear_velocities_m_per_s + sign * shear_velocity_stds_m_per_s,
                    depths_m,
                    where="pre",
                    color=color,
                    linewidth=0.5,
                    linestyle="dotted",
                    label="_nolegend_",
                )

    axes.invert_yaxis()
    axes.set_ylim(max_depth_m, 0)
    axes.set_ylabel("Depth [m]")
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2))
    axes.set_xlabel("$v_S$ [m/s]")
    figure.tight_layout()

    return figure


def drawn_grid_picture(shapes: Shapes, cells: np.ndarray) -> GridPicture:
    """The grid of the drawing `shapes` (`cells`: its painted cells, (3, positions, elevations):
    shear and compressional velocities and density) as a picture of its shear velocities: a pixel
    a cell, grey from the least (black) to the greatest (white), transparent where a cell holds
    none."""
    shear_velocities_m_per_s = cells[0].T  # a row a depth, from the surface down
    held = np.isfinite(shear_velocities_m_per_s)
    grey = np.zeros(shear_velocities_m_per_s.shape, dtype=np.uint8)
    min_m_per_s = max_m_per_s = None
    if held.any():
        min_m_per_s = float(shear_velocities_m_per_s[held].min())
        max_m_per_s = float(shear_velocities_m_per_s[held].max())
        if max_m_per_s > min_m_per_s:
            grey[held] = np.round(
                255 * (shear_velocities_m_per_s[held] - min_m_per_s) / (max_m_per_s - min_m_per_s)
            )
    buffer = io.BytesIO()
    imsave(
        buffer, np.dstack((grey, grey, grey, np.where(held, 255, 0).astype(np.uint8))), format="png"
    )
    (start_m, _), (across_m, down_m) = shapes.span_m, shapes.cell_m
    position_count, elevation_count = cells[0].shape
    return GridPicture(
        png="data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
        start_m=start_m - across_m / 2,
        end_m=start_m + across_m * (position_count - 1) + across_m / 2,
        depth_m=elevation_count * down_m,
        min_shear_velocity_m_per_s=min_m_per_s,
        max_shear_velocity_m_per_s=max_m_per_s,
    )
