"""What the figures share: their sizes and resolution, their text's sizes, their colors (the
soils' and the shear velocities' among them), the labels of the velocity axes, and
`save_figure`, how every figure of sigpipe is saved."""

from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import ListedColormap, to_hex
from matplotlib.figure import Figure

from sigpipe.objects.dispersion.dispersion import VelocityType, WaveType
from sigpipe.objects.grounds.petro_model import NO_SOIL, SoilType

INCHES_PER_M = 39.37008  # matplotlib sizes a figure in inches
SINGLE_COLUMN_M = 0.09
DOUBLE_COLUMN_M = 0.18
HEIGHT_M = 0.09
DISPLAY_DPI = 300
SAVING_DPI = 300
# The figures' text, in points as matplotlib sizes it: an axis's label; a tick's, a legend's or
# a note's; a panel's title.
TEXT_SIZE_PT = 7
SMALL_TEXT_SIZE_PT = 6
TITLE_SIZE_PT = 8

# The figures' colors, each written once. Two hues mark what a figure is about, each figure
# saying what (a picked curve and its model, a value and one off its limits); the others mark
# one thing on every figure.
BLUE = "#2a78d6"
RED = "#d63c3c"
ORANGE = "#eb6834"
LIMIT_COLOR = "#898781"  # a limit: a threshold, a bound
INFORMED_COLOR = "#d98a04"  # the depth the data inform
INK_COLOR = "#1a1a1a"  # a gather's traces, a figure's notes
GRID_COLOR = "#ecebe6"
DASHES = (0, (4, 3))  # a limit's line, the water table's
# A ground's shear velocities: matplotlib's terrain up to its brown (0.75), without the white that
# tops it, which a light page hides.
TERRAIN_TO_BROWN = ListedColormap(
    plt.get_cmap("terrain")(np.linspace(0.0, 0.75, 256)), name="terrain_to_brown"
)


def save_figure(figure: Figure, path: Path) -> None:
    """`figure` saved at `path`, as every figure of sigpipe is."""
    figure.savefig(path, bbox_inches="tight", dpi=SAVING_DPI)


# A velocity axis's label, by the velocities it shows.
VELOCITY_LABELS: dict[VelocityType, str] = {
    "phase": "Phase velocity [m/s]",
    "group": "Group velocity [m/s]",
}


def kind_title(wave_type: WaveType, velocity_type: VelocityType) -> str:
    """A panel's title for the curves of `wave_type` waves' `velocity_type` velocities: Rayleigh
    waves, phase velocities."""
    return f"{wave_type.capitalize()} waves, {velocity_type} velocities"


# Fixed order/colors shared by every soil-type plot (single-profile columns and
# sections alike) so the same soil always reads as the same color everywhere, each told
# apart from every other: clays red, sands yellow to cream, loams green to ochre, silt
# lavender. A grid's cell without a soil (NO_SOIL, e.g. above a shallower position's local
# topography in a section) gets none: see NO_DATA_COLOR.
SOIL_TYPE_COLORS: dict[SoilType, str] = {
    SoilType.CLAY: "#64252D",
    SoilType.SILT: "#9481B6",
    SoilType.CLAY_LOAM: "#A13F16",
    SoilType.LOAM: "#4C6A52",
    SoilType.LOAMY_SAND: "#E3B28B",
    SoilType.CLEAN_SAND: "#ECEED5",
    SoilType.SAND: "#FADC20",
    SoilType.SANDY_CLAY: "#E5646A",
    SoilType.SANDY_CLAY_LOAM: "#AF7C01",
    SoilType.SANDY_LOAM: "#93B742",
}


# The soils of their own properties', in turn: purples, blues, cyan and pink, told apart
# from the types' and from each other.
OWN_SOIL_COLORS = ("#57069A", "#023E68", "#19DFE0", "#ED79EC", "#9E37AB", "#405FDB")


def soil_colors(names: Iterable[str]) -> dict[str, str]:
    """Each soil among `names` (soils' names, soil_name: a column's, a grid's cells) with its
    color, NO_SOIL left out: the types' first, in SOIL_TYPE_COLORS' order, then those of their
    own properties by name, each one of OWN_SOIL_COLORS in turn; those a figure's legend lists."""
    found = set(names) - {NO_SOIL}
    types = [soil.value for soil in SOIL_TYPE_COLORS if soil in found]
    own = sorted(found - set(types))
    return {soil: SOIL_TYPE_COLORS[SoilType(soil)] for soil in types} | {
        soil: OWN_SOIL_COLORS[i % len(OWN_SOIL_COLORS)] for i, soil in enumerate(own)
    }


# Shared "no data" color for section plots (soil and N alike): cells above a
# position's local topography, rendered as a colormap's bad color on NaN rather
# than as a labeled class, so it never shows up as a colorbar/legend entry.
NO_DATA_COLOR = "#FFFFFF"
WATER_TABLE_COLOR = "darkblue"  # the water table, in DASHES, on a column or a section
# Under the water table's dashes, a white halo: the line seen on every soil's color.
WATER_TABLE_HALO = [
    patheffects.Stroke(linewidth=3.5, foreground="white", alpha=0.85),
    patheffects.Normal(),
]


def coordination_number_classes(coordination_numbers: np.ndarray) -> np.ndarray:
    """Each coordination number's class, as its colour and legend take it: its nearest whole
    number, a half to the even one (numpy's rounding; a section smoothed along the line holds N
    between whole numbers); NaN (an empty cell) kept."""
    return np.round(coordination_numbers)


def coordination_number_colors(values: Iterable[float]) -> dict[int, str]:
    """Categorical colors for the classes (coordination_number_classes) of a set of coordination
    numbers (N, a grain's contacts), NaN skipped, sorted ascending so the same set of classes
    always maps to the same colors.

    Unlike SOIL_TYPE_COLORS, N isn't a fixed enum -- it's an open-ended integer -- so this has
    to build the mapping from whatever distinct values are actually present, per call, rather
    than being a constant.
    """
    classes = coordination_number_classes(np.asarray(list(values), dtype=float))
    sorted_values = sorted({int(value) for value in classes[np.isfinite(classes)]})
    colormap = plt.get_cmap("tab10" if len(sorted_values) <= 10 else "tab20")
    return {value: to_hex(colormap(i)) for i, value in enumerate(sorted_values)}
