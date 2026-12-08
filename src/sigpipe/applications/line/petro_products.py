"""The line's petrophysical views, from its windows' petrophysical inversions: the soils and their
coordination numbers, the rock physics with depth (shear modulus and shear velocity), and the picked
curves against those the models give back. Builders take a run folder and window folders of it
(`units`); each needs two inverted windows, the least a section has, and returns None with fewer.
What the line shows of them, the run's products (sigpipe.applications.line.products): its sections
(PetroSections) and the Silex model's coverage of its curves with their comparison
(PetroComparison), each figure drawn from them; the grids' math is sigpipe.algorithms.grounds.sections's."""

from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import matplotlib.pyplot as plt
from pydantic import Field

from sigpipe.algorithms.dispersion.sections import grids_of
from sigpipe.algorithms.grounds.sections.petro import petro_grid, rock_physics_grid
from sigpipe.algorithms.grounds.sections.smoothing import smoothed_name
from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    CARD_FILE,
    bundled_silex_model_dir,
    list_bundled_silex_models,
    range_gaps,
)
from sigpipe.applications.line.folder import LineProduct, Stage, product_inputs, window_folders
from sigpipe.applications.line.inversion_products import WAVELENGTH_SUFFIX, save_comparison_figures
from sigpipe.applications.line.manifest import window_length
from sigpipe.applications.line.petro import load_modeled_curve, load_petro_model, load_rock_physics
from sigpipe.applications.line.picking import load_mode_0
from sigpipe.figures.grounds import (
    ROCK_PHYSICS_QUANTITIES,
    plot_petro_grid,
    plot_rock_physics_grids,
)
from sigpipe.figures.style import save_figure
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    mode_name,
)
from sigpipe.objects.dispersion.sections import ComparisonGrids, DispersionSection
from sigpipe.objects.grounds.petro_model import PetroGrid, PetroModel, PetroSection
from sigpipe.objects.grounds.rock_physics import RockPhysicsProfile
from sigpipe.objects.grounds.sections import RockPhysicsGrid, RockPhysicsQuantity
from sigpipe.objects.inversion.silex import RangeGap, SilexCard


class PetroSections(LineProduct):
    """The line's soils and coordination numbers (`petro_grid` of
    sigpipe.algorithms.grounds.sections.petro) and each rock-physics quantity two windows hold (its
    `rock_physics_grid`), as the windows' columns and smoothed along the line over a share of a
    window's length; none with fewer than two soil columns."""

    FILE: ClassVar[str] = "PetroInversion_Sections_0000.hdf5"
    STAGE: ClassVar[Stage] = "petro_inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("petro_inversion",)

    soils: PetroGrid | None = None
    soils_smoothed: PetroGrid | None = None
    rock_physics: dict[RockPhysicsQuantity, RockPhysicsGrid] = Field(default_factory=dict)
    rock_physics_smoothed: dict[RockPhysicsQuantity, RockPhysicsGrid] = Field(default_factory=dict)


class PetroComparison(LineProduct):
    """The Silex model the windows' soil columns were inverted with, what it was trained on
    (`card`; None when sigpipe bundles it no longer), how each window's picked fundamental mode
    falls outside its range (`range_gaps` of sigpipe.algorithms.inversion.dispersion.petro.catalog, by
    window; none when it covers it), and those modes against the curves the soil columns give
    back (`comparison_grids` of sigpipe.applications.line.petro_products; None with fewer than two)."""

    FILE: ClassVar[str] = "PetroInversion_Comparison_0000.hdf5"
    STAGE: ClassVar[Stage] = "petro_inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("picking", "petro_inversion")

    silex_model: str | None = None
    card: SilexCard | None = None
    coverage: dict[str, tuple[RangeGap, ...]] = Field(default_factory=dict)
    comparison: ComparisonGrids | None = None


# The figures of the line a petrophysical run saves: the views not smoothed laterally and by
# frequency; smoothed, "_lateralsmooth" before ".png"; by wavelength, "_wavelength".
SECTION_FIGURE = "PetroInversion_Section_0000.png"
ROCK_PHYSICS_FIGURE = "PetroInversion_RockPhysicsSection_0000.png"
COMPARISON_STEM = f"PetroInversion_PseudoSectionComparison_0000_{mode_name('rayleigh', 0)}"


def petro_models(run_folder: Path, units: Sequence[str]) -> PetroSection | None:
    """The petrophysical model of each window folder of `units` that holds one, sorted by
    position."""
    models = [found for unit in units if (found := load_petro_model(run_folder / unit)) is not None]
    if len(models) < 2:
        return None
    return PetroSection(models=tuple(models))


def rock_physics_grids(
    run_folder: Path,
    units: Sequence[str],
    lateral_smoothing: bool = False,
    window_length: float | None = None,
) -> dict[RockPhysicsQuantity, RockPhysicsGrid]:
    """Each quantity's (ROCK_PHYSICS_QUANTITIES) grid of the rock physics the window folders of `units` hold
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
        for quantity, found in ROCK_PHYSICS_QUANTITIES.items()
    }
    return {quantity: grid for quantity, grid in grids.items() if grid is not None}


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
    the soils and coordination numbers with the water table (plot_petro_grid, SECTION_FIGURE) and
    the rock physics stacked (plot_rock_physics_grids, ROCK_PHYSICS_FIGURE), as the windows' columns
    and smoothed along the line (smoothed_name). Those from before removed."""
    soils = {SECTION_FIGURE: product.soils, smoothed_name(SECTION_FIGURE): product.soils_smoothed}
    rock_physics = {
        ROCK_PHYSICS_FIGURE: product.rock_physics,
        smoothed_name(ROCK_PHYSICS_FIGURE): product.rock_physics_smoothed,
    }
    for name in (*soils, *rock_physics):
        (run_folder / name).unlink(missing_ok=True)
    figures = [
        *((name, plot_petro_grid(grid)) for name, grid in soils.items() if grid is not None),
        *((name, plot_rock_physics_grids(grids)) for name, grids in rock_physics.items() if grids),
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
