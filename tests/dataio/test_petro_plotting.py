"""The petrophysical figures name the soil types they hold and no others, in their colours'
order: a window's columns (plot_petro_models), the line's section (plot_petro_models_section)
and Visualization's card (petro_figure)."""

from matplotlib.figure import Figure

from sigpipe.dataio.petro_model.line import petro_figure, petro_grid
from sigpipe.dataio.petro_model.plotting import plot_petro_models
from sigpipe.dataio.petro_model.section import plot_petro_models_section
from sigpipe.dataio.plot_config import soil_types_in
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.petro_model import SOILS, PetroModel, PetroSection, SoilType


def _model(x: float, soils: tuple[SoilType, ...]) -> PetroModel:
    return PetroModel(thickness=[2.0] * len(soils), soil=soils, n=[9] * len(soils),
                      frac=[0.3] * len(soils), water_table=1.5,
                      position=Coordinate(x=x, y=0.0, z=0.0))  # fmt: skip


SECTION = PetroSection(
    models=(
        _model(0.0, (SoilType.SAND, SoilType.CLAY)),
        _model(2.0, (SoilType.SAND, SoilType.LOAMY_SAND)),
    )
)
HELD = ["clay", "loamysand", "sand"]  # in SOIL_TYPE_COLORS' order
NAMES = {str(soil) for soil in SOILS}


def _ticks(figure: Figure) -> list[str]:
    """The soil types named on `figure`'s colour bars."""
    found = [label.get_text() for ax in figure.axes for label in ax.get_yticklabels()]
    return [name for name in found if name in NAMES]


def test_the_soil_types_held_come_in_their_colours_order() -> None:
    assert soil_types_in(["sand", SoilType.CLAY, "", "sand"]) == [SoilType.CLAY, SoilType.SAND]


def test_a_windows_columns_name_the_soils_they_hold() -> None:
    figure = plot_petro_models({"Best": SECTION.models[0], "Median": SECTION.models[1]})
    (legend,) = [found for ax in figure.axes if (found := ax.get_legend()) is not None
                 and found.get_title().get_text() == "Soil"]  # fmt: skip
    assert [text.get_text() for text in legend.get_texts()] == [*HELD, "Water table"]


def test_the_lines_section_names_the_soils_it_holds() -> None:
    assert _ticks(plot_petro_models_section(SECTION, dz=0.1)) == HELD


def test_the_cards_section_names_the_soils_it_holds() -> None:
    assert _ticks(petro_figure(petro_grid(SECTION))) == HELD
