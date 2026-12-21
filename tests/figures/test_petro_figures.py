"""The petrophysical figures name the soils they hold and no others, in their colors' order (the
types', then those of their own properties): a window's columns (plot_petro_models) and its
figure (plot_petro_window) and the profile's section (plot_petro_grid); every two soils told apart
by their colors, and the water table seen on each."""

import itertools

import numpy as np
import pytest
from matplotlib.colors import to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from sigpipe.algorithms.grounds.sections.petro import petro_grid
from sigpipe.figures.grounds import plot_petro_grid, plot_petro_models, plot_rock_physics_grids
from sigpipe.figures.inversion import plot_petro_window
from sigpipe.figures.style import (
    OWN_SOIL_COLORS,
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


# OKLab's distance under which two colors are hard to tell apart.
TOLD_APART = 0.15
# sRGB's linear light to the cone responses, and their cube roots to OKLab (Ottosson, 2020).
_TO_CONES = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                      [0.2119034982, 0.6806995451, 0.1073969566],
                      [0.0883024619, 0.2817188376, 0.6299787005]])  # fmt: skip
_TO_OKLAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                      [1.9779984951, -2.4285922050, 0.4505937099],
                      [0.0259040371, 0.7827717662, -0.8086757660]])  # fmt: skip


def _oklab(color: str) -> np.ndarray:
    """`color` in OKLab, where the distance between two colors is how different they look."""
    srgb = np.array(to_rgb(color))
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return _TO_OKLAB @ np.cbrt(_TO_CONES @ linear)


def _curve() -> DispersionCurve:
    """A window's picked curve, for its figure."""
    frequencies_hz = np.linspace(10.0, 40.0, 8)
    receivers = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in range(4))
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=-3.0, y_m=0.0, z_m=0.0), receivers=receivers
    )
    return DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=300.0 - 2.0 * frequencies_hz,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=acquisition,
        position=acquisition.mid_position_m,
    )


def _tables(figure: Figure) -> list[Line2D]:
    """The water table's lines on `figure`."""
    return [line for ax in figure.axes for line in ax.get_lines()
            if to_hex(line.get_color()) == to_hex(WATER_TABLE_COLOR)]  # fmt: skip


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


def test_every_two_soils_are_told_apart_by_their_colors() -> None:
    # The types' and those of their own properties': any two may lie side by side.
    colors = [*SOIL_TYPE_COLORS.values(), *OWN_SOIL_COLORS]
    distances = [float(np.linalg.norm(_oklab(one) - _oklab(other)))
                 for one, other in itertools.combinations(colors, 2)]  # fmt: skip

    assert min(distances) >= TOLD_APART


def test_the_water_table_shows_on_the_darkest_soil() -> None:
    darkest = min(SOIL_TYPE_COLORS, key=lambda soil: _oklab(SOIL_TYPE_COLORS[soil])[0])
    model = PetroModel(
        thicknesses_m=np.array([4.0]),
        soils=(darkest,),
        coordination_numbers=np.array([9]),
        non_slipping_fractions=np.array([0.3]),
        water_table_depth_m=2.0,
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )
    figure = plot_petro_models({"Best": model})
    figure.canvas.draw()
    pixels = np.asarray(figure.canvas.buffer_rgba())[..., :3] / 255  # pyright: ignore[reportAttributeAccessIssue]
    (table, *_) = _tables(figure)
    ((left_px, y_px), (right_px, _)) = table.get_transform().transform(table.get_xydata())
    row = pixels.shape[0] - round(y_px)
    # Half a point beyond the line's edge, each side: light where a halo sets it off the soil.
    offset_px = round((table.get_linewidth() / 2 + 0.5) * figure.dpi / 72)
    beside = pixels[[row - offset_px, row + offset_px], round(left_px) + 2 : round(right_px) - 2]

    assert (beside.min(axis=-1) > 0.75).mean() > 0.2


def test_n_is_coloured_by_its_nearest_whole_number_a_half_to_the_even_one() -> None:
    # A section smoothed along the profile holds N between whole numbers; an empty cell holds none.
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
    others = [*_tables(plot_petro_grid(petro_grid(SECTION))),
              *_tables(plot_petro_window(_curve(), None, SECTION.models[0]))]  # fmt: skip

    assert len(tables) == 4  # one a column, two columns a model
    assert {to_hex(line.get_color()) for line in [*tables, handle]} == {to_hex(WATER_TABLE_COLOR)}
    # On its halo, the profile's section (its soils' panel and N's) and the window's figure as the
    # columns.
    assert tables[0].get_path_effects() and len(others) == 3
    assert all(
        line.get_path_effects() == tables[0].get_path_effects() for line in [*tables, *others]
    )


def test_the_cards_section_names_the_soils_it_holds() -> None:
    assert _ticks(plot_petro_grid(petro_grid(SECTION))) == HELD
    assert _ticks(plot_petro_grid(petro_grid(MIXED))) == HELD_MIXED
    smoothed = petro_grid(MIXED, lateral_smoothing=True, window_length_m=4.0)
    assert set(_ticks(plot_petro_grid(smoothed))) <= set(HELD_MIXED)


def test_a_windows_figure_says_each_layers_soil_thickness_and_n() -> None:
    figure = plot_petro_window(_curve(), None, MIXED.models[0])

    # A soil of its own properties named briefly: its name does not fit.
    texts = [text.get_text() for ax in figure.axes for text in ax.texts]
    assert "sand · 2 m · N 9" in texts and "own soil · 2 m · N 9" in texts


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
