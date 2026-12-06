"""The petrophysical figures name the soils they hold and no others, in their colours' order (the
types', then those of their own properties): a window's columns (plot_petro_models) and its
figure (plot_petro_window), the line's section (plot_petro_models_section) and Visualization's
card (petro_figure)."""

import numpy as np
from matplotlib.figure import Figure

from sigpipe.dataio.petro_model.line import petro_figure, petro_grid
from sigpipe.dataio.petro_model.plotting import plot_petro_models
from sigpipe.dataio.petro_model.section import plot_petro_models_section
from sigpipe.dataio.petro_model.window_plotting import plot_petro_window
from sigpipe.dataio.plot_config import SOIL_TYPE_COLORS, soil_colors
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.objects.petro_model import (
    SOILS,
    PetroModel,
    PetroSection,
    SoilProperties,
    SoilType,
    soil_name,
)


def _model(x: float, soils: tuple[SoilType | SoilProperties, ...]) -> PetroModel:
    return PetroModel(
        thicknesses=np.array([2.0] * len(soils)),
        soils=soils,
        coordination_numbers=np.array([9] * len(soils)),
        non_slipping_fractions=np.array([0.3] * len(soils)),
        water_table_depth=1.5,
        position=Coordinate(x=x, y=0.0, z=0.0),
    )


SECTION = PetroSection(
    models=(
        _model(0.0, (SoilType.SAND, SoilType.CLAY)),
        _model(2.0, (SoilType.SAND, SoilType.LOAMY_SAND)),
    )
)
HELD = ["clay", "loamysand", "sand"]  # in SOIL_TYPE_COLORS' order
# A soil of its own properties, under the sand of the first column.
OWN = SOILS[SoilType.LOAM].replace(porosity=0.5)
MIXED = PetroSection(
    models=(_model(0.0, (SoilType.SAND, OWN)), _model(2.0, (SoilType.SAND, SoilType.CLAY)))
)
HELD_MIXED = ["clay", "sand", soil_name(OWN)]
NAMES = {str(soil) for soil in SOILS} | {soil_name(OWN)}


def _ticks(figure: Figure) -> list[str]:
    """The soils named on `figure`'s colour bars."""
    found = [label.get_text() for ax in figure.axes for label in ax.get_yticklabels()]
    return [name for name in found if name in NAMES]


def _legend(figure: Figure) -> list[str]:
    """The soils and lines named by `figure`'s soil legend."""
    (legend,) = [found for ax in figure.axes if (found := ax.get_legend()) is not None
                 and found.get_title().get_text() == "Soil"]  # fmt: skip
    return [text.get_text() for text in legend.get_texts()]


def test_the_soils_held_come_in_their_colours_order_those_of_their_own_properties_last() -> None:
    colours = soil_colors(["sand", soil_name(OWN), SoilType.CLAY, "", "sand"])

    assert list(colours) == ["clay", "sand", soil_name(OWN)]
    assert colours["clay"] == SOIL_TYPE_COLORS[SoilType.CLAY]
    assert colours[soil_name(OWN)] not in SOIL_TYPE_COLORS.values()


def test_a_windows_columns_name_the_soils_they_hold() -> None:
    figure = plot_petro_models({"Best": SECTION.models[0], "Median": SECTION.models[1]})
    assert _legend(figure) == [*HELD, "Water table"]
    mixed = plot_petro_models({"Best": MIXED.models[0], "Median": MIXED.models[1]})
    assert _legend(mixed) == [*HELD_MIXED, "Water table"]


def test_the_lines_section_names_the_soils_it_holds() -> None:
    assert _ticks(plot_petro_models_section(SECTION, depth_step=0.1)) == HELD
    assert _ticks(plot_petro_models_section(MIXED, depth_step=0.1)) == HELD_MIXED


def test_the_cards_section_names_the_soils_it_holds() -> None:
    assert _ticks(petro_figure(petro_grid(SECTION))) == HELD
    assert _ticks(petro_figure(petro_grid(MIXED))) == HELD_MIXED
    smoothed = petro_grid(MIXED, lateral_smoothing=True, window_m=4.0)
    assert set(_ticks(petro_figure(smoothed))) <= set(HELD_MIXED)


def test_a_windows_figure_names_a_soil_of_its_own_properties_briefly() -> None:
    fs = np.linspace(10.0, 40.0, 8)
    receivers = tuple(Coordinate(x=float(x), y=0.0, z=0.0) for x in range(4))
    acquisition = LinearAcquisition(source=Coordinate(x=-3.0, y=0.0, z=0.0), receivers=receivers)
    curve = DispersionCurve(
        frequencies=fs,
        velocities=300.0 - 2.0 * fs,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=acquisition,
    )

    figure = plot_petro_window(curve, None, MIXED.models[0])

    texts = [text.get_text() for ax in figure.axes for text in ax.texts]
    assert "sand · N 9" in texts and "own soil · N 9" in texts
