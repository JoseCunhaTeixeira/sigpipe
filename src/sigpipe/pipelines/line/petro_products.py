"""The line's petrophysical views, from its windows' petrophysical inversions: the soils and their
coordination numbers, the rock physics with depth (shear modulus and shear velocity), and the picked
curves against those the models give back. Builders take a run folder and window folders of it
(`units`); each needs two inverted windows, the least a section has, and returns None with fewer.
What the line shows of them, the run's products (sigpipe.objects.products): its sections
(PetroSections) and the Silex model's coverage of its curves with their comparison
(PetroComparison), each figure drawn from them; the grids' math is sigpipe.algorithms.sections's."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from sigpipe.algorithms.inversion.petro.catalog import (
    CARD_FILE,
    bundled_silex_model_dir,
    list_bundled_silex_models,
    range_gaps,
)
from sigpipe.algorithms.sections.comparison import grids_of
from sigpipe.algorithms.sections.petro import petro_grid, rock_physics_grid
from sigpipe.algorithms.sections.smoothing import smoothed_name
from sigpipe.objects.dispersion import DispersionCurve, DispersionSection, mode_name
from sigpipe.objects.model import Model
from sigpipe.objects.petro_model import PetroGrid, PetroModel, PetroSection
from sigpipe.objects.products import (
    ComparisonGrids,
    PetroComparison,
    PetroSections,
    RockPhysicsGrid,
    RockPhysicsQuantity,
)
from sigpipe.objects.rock_physics import RockPhysicsProfile
from sigpipe.objects.silex import RangeGap, SilexCard
from sigpipe.pipelines.figures.sections import SectionPanel, categories, plot_sections
from sigpipe.pipelines.figures.style import coordination_number_colors, save_figure, soil_colors
from sigpipe.pipelines.line.folder import product_inputs, window_folders
from sigpipe.pipelines.line.inversion_products import WAVELENGTH_SUFFIX, save_comparison_figures
from sigpipe.pipelines.line.manifest import window_length
from sigpipe.pipelines.line.petro import load_modeled_curve, load_petro_model, load_rock_physics
from sigpipe.pipelines.line.picking import load_mode_0

# The figures of the line a petrophysical run saves: the views not smoothed laterally and by
# frequency; smoothed, "_lateralsmooth" before ".png"; by wavelength, "_wavelength".
SECTION_FIGURE = "PetroInversion_Section_0000.png"
ROCK_PHYSICS_FIGURE = "PetroInversion_RockPhysicsSection_0000.png"
COMPARISON_STEM = f"PetroInversion_PseudoSectionComparison_0000_{mode_name('rayleigh', 0)}"


class SectionQuantity(Model):
    """A rock-physics quantity as the line's section shows it: the profile's field it is read
    from, its scale to the section's units, its colour bar's label and its colour map."""

    field: str  # the RockPhysicsProfile's, in SI units
    scale: float  # from SI units to the section's
    label: str  # the section's colour bar
    colormap: str


QUANTITIES: dict[RockPhysicsQuantity, SectionQuantity] = {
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


def petro_models(run_folder: Path, units: Sequence[str]) -> PetroSection | None:
    """The petrophysical model of each window folder of `units` that holds one, sorted by
    position."""
    models = [found for unit in units if (found := load_petro_model(run_folder / unit)) is not None]
    if len(models) < 2:
        return None
    return PetroSection(models=tuple(models))


def petro_figure(grid: PetroGrid) -> Figure:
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


def rock_physics_grids(
    run_folder: Path,
    units: Sequence[str],
    lateral_smoothing: bool = False,
    window_length: float | None = None,
) -> dict[RockPhysicsQuantity, RockPhysicsGrid]:
    """Each quantity's (QUANTITIES) grid of the rock physics the window folders of `units` hold
    (rock_physics_grid), each window's soil column and profile read once; the quantities two
    windows hold, none otherwise."""
    models: list[PetroModel] = []
    profiles: list[RockPhysicsProfile] = []
    for unit in units:
        model = load_petro_model(run_folder / unit)
        profile = None if model is None else load_rock_physics(run_folder / unit)
        if model is not None and profile is not None:
            models.append(model)
            profiles.append(profile)
    grids: dict[RockPhysicsQuantity, RockPhysicsGrid | None] = {
        quantity: rock_physics_grid(
            models, profiles, found.field, found.scale, lateral_smoothing, window_length
        )
        for quantity, found in QUANTITIES.items()
    }
    return {quantity: grid for quantity, grid in grids.items() if grid is not None}


def rock_physics_figure(grids: Mapping[RockPhysicsQuantity, RockPhysicsGrid]) -> Figure:
    """`grids` stacked, each quantity with its label and colours."""
    return plot_sections(
        [
            SectionPanel(
                positions=grid.positions,
                y_values=grid.elevations,
                values=grid.values,
                label=QUANTITIES[quantity].label,
                colormap=QUANTITIES[quantity].colormap,
            )
            for quantity, grid in grids.items()
        ]
    )


def petro_sections(run_folder: Path) -> PetroSections:
    """Run `run_folder`'s sections, of the soil columns its windows hold now, smoothed over its
    window length."""
    made_of = product_inputs(run_folder, PetroSections)
    units = window_folders(run_folder)
    length = window_length(run_folder)
    section = petro_models(run_folder, units)
    return PetroSections(
        soils=None if section is None else petro_grid(section, False, length),
        soils_smoothed=None if section is None else petro_grid(section, True, length),
        rock_physics=rock_physics_grids(run_folder, units, False, length),
        rock_physics_smoothed=rock_physics_grids(run_folder, units, True, length),
        made_of=made_of,
    )


def save_petro_figures(run_folder: Path, product: PetroSections) -> None:
    """The figures of `product`, at run folder `run_folder`'s root:
    the soils and coordination numbers with the water table (petro_figure, SECTION_FIGURE) and
    the rock physics stacked (rock_physics_figure, ROCK_PHYSICS_FIGURE), as the windows' columns
    and smoothed along the line (smoothed_name). Those from before removed."""
    soils = {SECTION_FIGURE: product.soils, smoothed_name(SECTION_FIGURE): product.soils_smoothed}
    rock_physics = {
        ROCK_PHYSICS_FIGURE: product.rock_physics,
        smoothed_name(ROCK_PHYSICS_FIGURE): product.rock_physics_smoothed,
    }
    for name in (*soils, *rock_physics):
        (run_folder / name).unlink(missing_ok=True)
    figures = [
        *((name, petro_figure(grid)) for name, grid in soils.items() if grid is not None),
        *((name, rock_physics_figure(grids)) for name, grids in rock_physics.items() if grids),
    ]
    for name, figure in figures:
        save_figure(figure, run_folder / name)
        plt.close(figure)


def comparison_grids(run_folder: Path, units: Sequence[str]) -> ComparisonGrids | None:
    """The fundamental modes picked along the line against the curves the models give back,
    over the window folders holding both."""
    observed: list[DispersionCurve] = []
    predicted: list[DispersionCurve] = []
    for unit in units:
        try:
            picked = load_mode_0(run_folder / unit)
        except ValueError:
            continue
        modeled = load_modeled_curve(run_folder / unit)
        if modeled is None:
            continue
        observed.append(picked)
        # The forward model knows no position: the pick's, so that both sort alike.
        predicted.append(modeled.replace(acquisition=picked.acquisition))
    if len(observed) < 2:
        return None
    return grids_of(
        DispersionSection(curves=tuple(observed)),
        DispersionSection(curves=tuple(predicted)),
    )


def petro_comparison(run_folder: Path, silex_model: str) -> PetroComparison:
    """Run `run_folder`'s comparison with Silex model `silex_model`, of the curves and soil
    columns its windows hold now: each window's coverage though it holds no soil column (its
    inversion refused, say)."""
    made_of = product_inputs(run_folder, PetroComparison)
    units = window_folders(run_folder)
    card = (
        SilexCard.load(bundled_silex_model_dir(silex_model) / CARD_FILE)
        if silex_model in list_bundled_silex_models()
        else None
    )
    coverage: dict[str, tuple[RangeGap, ...]] = {}
    if card is not None:
        for unit in units:
            try:
                curve = load_mode_0(run_folder / unit)
            except ValueError:
                continue
            coverage[unit] = range_gaps(card, curve)
    return PetroComparison(
        silex_model=silex_model,
        card=card,
        coverage=coverage,
        comparison=comparison_grids(run_folder, units),
        made_of=made_of,
    )


def save_petro_comparison(run_folder: Path, product: PetroComparison) -> None:
    """The figures of `product`'s comparison, drawn as the seismic one's
    (save_comparison_figures), by frequency and by wavelength, at run folder `run_folder`'s root
    (COMPARISON_STEM); those from before removed."""
    for suffix in ("", WAVELENGTH_SUFFIX):
        (run_folder / f"{COMPARISON_STEM}{suffix}.png").unlink(missing_ok=True)
    if product.comparison is not None:
        save_comparison_figures(product.comparison, run_folder / COMPARISON_STEM)
