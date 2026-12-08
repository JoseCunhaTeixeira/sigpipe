"""What the figures share: their sizes and resolution, the colours of the soils, the labels of the
velocity axes, and `save_figure`, how every figure of sigpipe is saved."""

from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from sigpipe.objects.dispersion.dispersion import VelocityType, WaveType
from sigpipe.objects.grounds.petro_model import SoilType

INCHES_PER_M = 39.37008  # matplotlib sizes a figure in inches
SINGLE_COLUMN_M = 0.09
DOUBLE_COLUMN_M = 0.18
HEIGHT_M = 0.09
DISP_DPI = 300
SAVING_DPI = 300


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
# sections alike) so the same soil always reads as the same color everywhere.
# SoilType.NONE is deliberately absent: it's the "no data" sentinel (e.g. above
# a shallower position's local topography in a section), not a real soil type,
# and shouldn't get its own colorbar/legend entry -- see NO_DATA_COLOR.
SOIL_TYPE_COLORS: dict[SoilType, str] = {
    SoilType.CLAY: "#8B5A2B",
    SoilType.SILT: "#C2B280",
    SoilType.CLAY_LOAM: "#A0522D",
    SoilType.LOAM: "#6B6B3A",
    SoilType.LOAMY_SAND: "#D9B44A",
    SoilType.CLEAN_SAND: "#FFF1C1",
    SoilType.SAND: "#F2D57E",
    SoilType.SANDY_CLAY: "#C2763C",
    SoilType.SANDY_CLAY_LOAM: "#8F7A3F",
    SoilType.SANDY_LOAM: "#9E9A5A",
}


# The soils of their own properties', in turn: cool hues, apart from the types' earthy ones.
OWN_SOIL_COLORS = ("#4C78A8", "#72B7B2", "#B279A2", "#54A24B", "#E45756", "#79706E")


def soil_colors(names: Iterable[str]) -> dict[str, str]:
    """Each soil among `names` (soils' names, soil_name: a column's, a grid's cells) with its
    colour, "" left out: the types' first, in SOIL_TYPE_COLORS' order, then those of their own
    properties by name, each one of OWN_SOIL_COLORS in turn; those a figure's legend lists."""
    found = set(names) - {""}
    types = [soil.value for soil in SOIL_TYPE_COLORS if soil in found]
    own = sorted(found - set(types))
    return {soil: SOIL_TYPE_COLORS[SoilType(soil)] for soil in types} | {
        soil: OWN_SOIL_COLORS[i % len(OWN_SOIL_COLORS)] for i, soil in enumerate(own)
    }


# Shared "no data" color for section plots (soil and N alike): cells above a
# position's local topography, rendered as a colormap's bad colour on NaN rather
# than as a labeled class, so it never shows up as a colorbar/legend entry.
NO_DATA_COLOR = "#FFFFFF"
WATER_TABLE_COLOR = "darkblue"  # the water table, dashed, on a column or a section


def coordination_number_colors(values: Iterable[int]) -> dict[int, str]:
    """Categorical colors for a set of coordination numbers (N, a grain's contacts), sorted
    ascending so the same set of values always maps to the same colors.

    Unlike SOIL_TYPE_COLORS, N isn't a fixed enum -- it's an open-ended integer -- so this has
    to build the mapping from whatever distinct values are actually present, per call, rather
    than being a constant.
    """
    sorted_values = sorted({int(value) for value in values})
    colormap = plt.get_cmap("tab10" if len(sorted_values) <= 10 else "tab20")
    return {value: to_hex(colormap(i)) for i, value in enumerate(sorted_values)}
