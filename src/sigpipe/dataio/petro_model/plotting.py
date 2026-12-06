import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from sigpipe.dataio.plot_config import (
    CM,
    DISP_DPI,
    HEIGHT_CM,
    SINGLE_COLUMN_CM,
    coordination_number_colors,
    soil_colors,
)
from sigpipe.objects.petro_model import PetroModel, soil_name


def _bar_column(ax: Axes, petro_model: PetroModel, colors: list[str]) -> None:
    """Draw one profile as horizontal bands at negative depth (0 at the
    surface, more negative going down) -- plain non-inverted axes then
    already put the surface at the top and read out in negative meters,
    with no invert_yaxis() needed."""
    top_depths = np.insert(np.asarray(petro_model.depths[:-1], dtype=np.float32), 0, 0.0)
    for top_depth, thickness, color in zip(
        top_depths, petro_model.thicknesses, colors, strict=True
    ):
        ax.barh(
            y=-(top_depth + thickness / 2),
            width=1.0,
            height=thickness,
            color=color,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.axhline(-petro_model.water_table_depth, color="royalblue", linestyle="--", linewidth=1.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([])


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

    fig, axes = plt.subplots(
        2,
        len(petro_models),
        figsize=(SINGLE_COLUMN_CM * CM * len(petro_models), HEIGHT_CM * CM * 1.6),
        dpi=DISP_DPI,
        sharey="row",
        squeeze=False,
    )
    soil_axes, number_axes = axes[0], axes[1]

    max_depth = max(petro_model.depths[-1] for petro_model in petro_models.values())

    for ax_soil, ax_number, (label, petro_model) in zip(
        soil_axes, number_axes, petro_models.items(), strict=True
    ):
        _bar_column(ax_soil, petro_model, [colours[soil_name(soil)] for soil in petro_model.soils])
        ax_soil.set_title(label)

        _bar_column(
            ax_number,
            petro_model,
            [number_colors[int(number)] for number in petro_model.coordination_numbers],
        )

    # sharey="row" only shares within each row (all soil columns together, all
    # N columns together) -- it does NOT share soil's row with N's row, so
    # both need this set explicitly or the N row is left at its own default
    # (non-negative, un-inverted) autoscale and reads upside down.
    soil_axes[0].set_ylim(-max_depth, 0)
    soil_axes[0].set_ylabel("Depth [m]")
    number_axes[0].set_ylim(-max_depth, 0)
    number_axes[0].set_ylabel("Depth [m]")

    # Legends attached to each row's own rightmost axes (rather than floating
    # fig-level legends) so tight_layout accounts for them and they can't
    # overlap the plot or each other.
    soil_handles: list[Patch | Line2D] = [
        Patch(facecolor=colour, edgecolor="black", label=soil) for soil, colour in colours.items()
    ]
    soil_handles.append(Line2D([0], [0], color="royalblue", linestyle="--", label="Water table"))
    soil_axes[-1].legend(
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
    number_axes[-1].legend(
        handles=number_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        title="N [#]",
        borderaxespad=0,
    )

    fig.tight_layout()

    return fig
