"""The petrophysical figures name the soils they hold and no others, in their colors' order (the
types', then those of their own properties): a window's columns (plot_petro_models) and its
figure (plot_petro_window) and the line's section (plot_petro_grid)."""

import numpy as np
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from sigpipe.algorithms.grounds.sections.petro import petro_grid
from sigpipe.figures.grounds import plot_petro_grid, plot_petro_models, plot_rock_physics_grids
from sigpipe.figures.inversion import plot_petro_window
from sigpipe.figures.style import (
    SOIL_TYPE_COLORS,
    WATER_TABLE_COLOR,
    coordination_number_colors,
    soil_colors,
)
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.grounds.petro_model import (
    SOILS,
    PetroModel,
    PetroSection,
    SoilProperties,
    SoilType,
    soil_name,
)
from sigpipe.objects.grounds.sections import RockPhysicsGrid


def _model(x: float, soils: tuple[SoilType | SoilProperties, ...]) -> PetroModel:
    return PetroModel(
        thicknesses_m=np.array([2.0] * len(soils)),
        soils=soils,
        coordination_numbers=np.array([9] * len(soils)),
        non_slipping_fractions=np.array([0.3] * len(soils)),
        water_table_depth_m=1.5,
        position=Coordinate(x_m=x, y_m=0.0, z_m=0.0),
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
    """The soils named on `figure`'s color bars."""
    found = [label.get_text() for ax in figure.axes for label in ax.get_yticklabels()]
    return [name for name in found if name in NAMES]


def _legend(figure: Figure) -> list[str]:
    """The soils and lines named by `figure`'s soil legend."""
    (legend,) = [found for ax in figure.axes if (found := ax.get_legend()) is not None
                 and found.get_title().get_text() == "Soil"]  # fmt: skip
    return [text.get_text() for text in legend.get_texts()]


def test_the_soils_held_come_in_their_colors_order_those_of_their_own_properties_last() -> None:
    colors_by_soil = soil_colors(["sand", soil_name(OWN), SoilType.CLAY, "", "sand"])

    assert list(colors_by_soil) == ["clay", "sand", soil_name(OWN)]
    assert colors_by_soil["clay"] == SOIL_TYPE_COLORS[SoilType.CLAY]
    assert colors_by_soil[soil_name(OWN)] not in SOIL_TYPE_COLORS.values()


def test_n_is_coloured_by_its_nearest_whole_number_a_half_to_the_even_one() -> None:
    # A section smoothed along the line holds N between whole numbers; an empty cell holds none.
    colors = coordination_number_colors([8.5, 9.4, float("nan"), 3.0, 7.5])
    assert list(colors) == [3, 8, 9]
    assert colors == coordination_number_colors([3, 8, 9])


def test_a_windows_columns_name_the_soils_they_hold() -> None:
    figure = plot_petro_models({"Best": SECTION.models[0], "Median": SECTION.models[1]})
    assert _legend(figure) == [*HELD, "Water table"]
    mixed = plot_petro_models({"Best": MIXED.models[0], "Median": MIXED.models[1]})
    assert _legend(mixed) == [*HELD_MIXED, "Water table"]


def test_a_windows_columns_draw_the_water_table_as_every_figure_does() -> None:
    figure = plot_petro_models({"Best": SECTION.models[0], "Median": SECTION.models[1]})
    (legend,) = [found for ax in figure.axes if (found := ax.get_legend()) is not None
                 and found.get_title().get_text() == "Soil"]  # fmt: skip
    (handle,) = [one for one, text in zip(legend.legend_handles, legend.get_texts(), strict=True)
                 if isinstance(one, Line2D) and text.get_text() == "Water table"]  # fmt: skip
    tables = [line for ax in figure.axes for line in ax.get_lines()]

    assert len(tables) == 4  # one a column, two columns a model
    assert {to_hex(line.get_color()) for line in [*tables, handle]} == {to_hex(WATER_TABLE_COLOR)}


def test_the_cards_section_names_the_soils_it_holds() -> None:
    assert _ticks(plot_petro_grid(petro_grid(SECTION))) == HELD
    assert _ticks(plot_petro_grid(petro_grid(MIXED))) == HELD_MIXED
    smoothed = petro_grid(MIXED, lateral_smoothing=True, window_length_m=4.0)
    assert set(_ticks(plot_petro_grid(smoothed))) <= set(HELD_MIXED)


def test_a_windows_figure_names_a_soil_of_its_own_properties_briefly() -> None:
    frequencies_hz = np.linspace(10.0, 40.0, 8)
    receivers = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in range(4))
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=-3.0, y_m=0.0, z_m=0.0), receivers=receivers
    )
    curve = DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=300.0 - 2.0 * frequencies_hz,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=acquisition,
        position=acquisition.mid_position_m,
    )

    figure = plot_petro_window(curve, None, MIXED.models[0])

    texts = [text.get_text() for ax in figure.axes for text in ax.texts]
    assert "sand · N 9" in texts and "own soil · N 9" in texts


def test_the_rock_physics_section_draws_the_shear_modulus_in_gpa_from_its_grid_in_pa() -> None:
    grid = RockPhysicsGrid(
        positions_m=np.array([0.0, 10.0]),
        elevations_m=np.array([0.0, -1.0]),
        values=np.array([[2e9, 4e9], [2e9, 4e9]], dtype=np.float32),
        quantity="shear_modulus_pa",
    )

    figure = plot_rock_physics_grids({"shear_modulus_pa": grid})

    drawn = figure.axes[0].collections[0].get_array()
    assert drawn is not None and np.ma.getdata(drawn).max() == pytest.approx(4.0)
    assert any(ax.get_ylabel() == "Shear modulus [GPa]" for ax in figure.axes)
    assert grid.values.max() == pytest.approx(4e9)
