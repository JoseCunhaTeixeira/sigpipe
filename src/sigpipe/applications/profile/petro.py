"""The petrophysical inversion of a window, then of a profile.

A window's: a Silex model predicts the soils, their coordination numbers and the water table from
the window's fundamental mode, over the elastic column it was trained on; the curve that
prediction gives back, and its rock physics with depth, are saved beside it (MODEL_FILE,
MODELED_CURVE_FILE, ROCK_PHYSICS_FILE) with its report (save_soil_report: the measures of
sigpipe.algorithms.measures.soil of its soil column against the curve picked there, against
sigpipe's limits, a SoilReport), so that the profile's views only read files. A run's soil columns
from before their objects saved their own files (PetroInversion_Model_0000.csv) read as none.

A profile's: each window in a worker process, a window that fails kept to itself (the profile's
products: products.py). Stoppable: see stopping.py.

The profile's petrophysical views, from its windows' petrophysical inversions: the soils and their
coordination numbers, the rock physics with depth (shear modulus and shear velocity), and the picked
curves against those the models give back. Builders take a run folder and window folders of it
(`units`); each needs two inverted windows, the least a section has, and returns None with fewer.
What the profile shows of them, the run's products (products.py): its sections
(PetroSections) and the Silex model's coverage of its curves with their comparison
(PetroComparison), each figure drawn from them; the grids' math is sigpipe.algorithms.grounds.sections's.
"""

import logging
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import ClassVar

import matplotlib.pyplot as plt
from pydantic import Field

from sigpipe.algorithms.dispersion.sections import grids_of
from sigpipe.algorithms.forward.dispersion.petro import soil_dispersion
from sigpipe.algorithms.grounds.rock_physics import rock_physics
from sigpipe.algorithms.grounds.sections.petro import (
    ROCK_PHYSICS_FIELDS,
    petro_grid,
    rock_physics_grid,
)
from sigpipe.algorithms.grounds.sections.smoothing import smoothed_name
from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    check_silex_installed,
    check_silex_model,
    range_gaps,
)
from sigpipe.algorithms.measures.soil import measure_petro, measure_soil
from sigpipe.applications.profile.folder import (
    STAGE_FILES,
    ProfileProduct,
    Stage,
    product_inputs,
    set_aside,
    window_folders,
)
from sigpipe.applications.profile.inversion import (
    SECTION_ELEVATION_COUNT,
    SECTION_POSITION_COUNT,
    WAVELENGTH_SUFFIX,
    check_curves,
    save_comparison_figures,
)
from sigpipe.applications.profile.manifest import PetroOutcome, window_length
from sigpipe.applications.profile.picking import load_mode_0
from sigpipe.figures.grounds import plot_petro_grid, plot_rock_physics_grids
from sigpipe.figures.inversion import plot_petro_window
from sigpipe.figures.style import save_figure
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    DispersionCurves,
    known_position,
    mode_name,
)
from sigpipe.objects.dispersion.sections import ComparisonGrids, DispersionSection
from sigpipe.objects.grounds.petro_model import PetroGrid, PetroModel, PetroSection
from sigpipe.objects.grounds.rock_physics import RockPhysicsColumn
from sigpipe.objects.grounds.sections import RockPhysicsGrid, RockPhysicsQuantity
from sigpipe.objects.inversion.silex import RangeGap, SilexCard
from sigpipe.objects.measures.limits import SoilLimits
from sigpipe.objects.measures.report import PetroMeasures, report_path
from sigpipe.running.scheduling import start_worker
from sigpipe.running.stopping import commit, finished, staging, undo
from sigpipe.running.tasks import Stopped
from sigpipe.running.workers import one_thread_each

logger = logging.getLogger(__name__)

MODEL_FILE = "PetroInversion_Model_0000.json"
MODELED_CURVE_FILE = "PetroInversion_DispersionCurves_0000.json"
ROCK_PHYSICS_FILE = "PetroInversion_RockPhysics_0000.hdf5"
# The window's figure: the curves, the soil column (draw_petro_figure).
WINDOW_FIGURE = "PetroInversion_Window_0000.png"


def load_petro_model(folder: Path) -> PetroModel | None:
    """The petrophysical model of window folder `folder`; None when it has none."""
    path = folder / MODEL_FILE
    return PetroModel.load(path) if path.exists() else None


def load_rock_physics(folder: Path) -> RockPhysicsColumn | None:
    """The rock physics of window folder `folder`'s soil column; None when it has none."""
    path = folder / ROCK_PHYSICS_FILE
    return RockPhysicsColumn.load(path) if path.exists() else None


def load_modeled_curve(folder: Path) -> DispersionCurve | None:
    """The curve the model of window folder `folder` gives back; None when it has none."""
    path = folder / MODELED_CURVE_FILE
    return DispersionCurves.load(path).curves[0] if path.exists() else None


def invert_window_petro(
    folder: Path, model_folder: Path, staging_folder: Path | None = None
) -> PetroModel:
    """Invert the fundamental mode picked in window folder `folder` with the Silex model in folder
    `model_folder` (a site's own, or a bundled one's: bundled_silex_model_folder), and write its files
    beside it, or in `staging_folder` (see sigpipe.running.stopping): the model
    (over the elastic column the Silex model was trained on), the curve it gives back and its rock
    physics (both as the model's training computed its curves), and its report
    (save_soil_report). Raises ValueError when the Silex model is refused (check_silex_model),
    when the curve falls outside the range the model was trained on, or the column it predicts
    carries no fundamental mode at the picked frequencies."""
    out = staging_folder or folder
    card = check_silex_model(model_folder)
    observed = load_mode_0(folder)
    # Silex's optional libraries (keras) imported when it runs.
    from sigpipe.algorithms.inversion.dispersion.petro.silex import inversion_silex

    result = inversion_silex(
        dispersion_curves=(observed,),
        position=known_position(observed),
        model_folder=model_folder,
    )
    out.mkdir(parents=True, exist_ok=True)
    result.save(out / MODEL_FILE)
    # As the model's training computed its curves: its rock physics and depth steps.
    generation = card.generation
    modeled = soil_dispersion(
        result,
        observed.frequencies_hz,
        depth_step_m=generation.depth_step_m,
        min_depth_step_m=generation.min_depth_step_m,
        constants=generation.rock_physics,
    )
    if modeled is None:
        raise ValueError(
            "The model's soil column has no fundamental mode at the picked frequencies."
        )
    DispersionCurves(curves=(modeled,)).save(out / MODELED_CURVE_FILE)
    # Computed once: the sections read it back.
    rock_physics(
        result, depth_step_m=generation.depth_step_m, constants=generation.rock_physics
    ).save(out / ROCK_PHYSICS_FILE)
    save_soil_report(folder, card, staging_folder)
    draw_petro_figure(folder, staging_folder)
    return result


def draw_petro_figure(folder: Path, staging_folder: Path | None = None) -> None:
    """Draw the figure of the petrophysical inversion saved in window folder `folder` (or in
    `staging_folder`, the picks staying in `folder`) from its files alone: the
    picked curve against the one the soil column gives back, and the column (WINDOW_FIGURE). A
    figure that fails is logged and left out: it must not lose the inversion."""
    out = staging_folder or folder
    figure = None
    try:
        model = load_petro_model(out)
        if model is None:
            return
        figure = plot_petro_window(load_mode_0(folder), load_modeled_curve(out), model)
        save_figure(figure, out / WINDOW_FIGURE)
    except Exception:  # a figure must not lose the inversion
        logger.exception("Could not draw %s in %s", WINDOW_FIGURE, out)
    finally:
        if figure is not None:
            plt.close(figure)


def save_soil_report(folder: Path, card: SilexCard, staging_folder: Path | None = None) -> None:
    """The soil column the Silex model of `card` made of window folder `folder`'s pick (saved
    there, or in `staging_folder`) measured at sigpipe's limits: its report
    beside it. One that cannot be measured has none, logged."""
    out = staging_folder or folder
    limits = SoilLimits()
    try:
        petro = _measure(folder, out, card, limits)
    except ValueError:
        logger.warning("The soil column of %s was not measured", folder.name, exc_info=True)
        report_path(out / MODEL_FILE).unlink(missing_ok=True)
        return
    measure_soil(petro, limits).save(report_path(out / MODEL_FILE))


def _measure(folder: Path, out: Path, card: SilexCard, limits: SoilLimits) -> PetroMeasures:
    """The soil column in folder `out`, made by the Silex model of `card` of window folder
    `folder`'s pick, measured at `limits`; ValueError without a soil column in `out` or a mode 0
    picked in `folder`."""
    column = load_petro_model(out)
    if column is None:
        raise ValueError(f"{folder.name} holds no petrophysical model")
    modeled, rock_physics = load_modeled_curve(out), load_rock_physics(out)
    return measure_petro(column, load_mode_0(folder), modeled, rock_physics, card, limits)


# Called with (windows done, windows to invert, the outcome of the one just done).
type OnWindow = Callable[[int, int, PetroOutcome], None]


def invert_profile_petro(
    run_folder: Path,
    units: Sequence[str],
    model_folder: Path,
    workers: int,
    on_window: OnWindow | None = None,
    stop: threading.Event | None = None,
) -> tuple[PetroOutcome, ...]:
    """Each window folder of `units` inverted with the Silex model in folder `model_folder`
    (invert_window_petro), in up to `workers` processes, in the order given. A window's files are
    replaced only once its inversion succeeded, of the curve it holds then (check_curves: one
    whose curve changed fails, CurvesChanged): one that fails keeps those it had. Before any
    window works: ValueError when the Silex model is refused (check_silex_model),
    ModuleNotFoundError where the silex extra is not installed (check_silex_installed).

    `stop`, once set, stops them at once: the windows not finished keep what they had, and
    Stopped is raised with the outcomes of those that finished. The workers start in the run's
    folder (start_worker): folders given relative are read from where the caller stands."""
    run_folder, model_folder = run_folder.resolve(), model_folder.resolve()
    check_silex_model(model_folder)
    check_silex_installed()
    outcomes: dict[str, PetroOutcome] = {}
    one_thread_each()  # the workers are the cores the profile takes (TensorFlow's pools among them)
    with ProcessPoolExecutor(
        max_workers=max(1, min(workers, len(units))),
        initializer=start_worker,
        initargs=(run_folder,),
    ) as executor:
        futures: dict[Future[tuple[PetroModel, DispersionCurve, float]], str] = {
            executor.submit(
                _invert_timed, run_folder / unit, model_folder, staging(run_folder / unit)
            ): unit
            for unit in units
        }
        try:
            for future in finished(executor, futures, stop):
                unit = futures.pop(future)
                try:
                    model, inverted, duration_s = future.result()
                    check_curves(run_folder / unit, (0,), (inverted,))
                    # Its new results replace all its old ones, set aside.
                    aside = set_aside(run_folder / unit, "petro_inversion")
                    commit(run_folder / unit, replacing=STAGE_FILES["petro_inversion"])
                    outcome = PetroOutcome(
                        unit=unit, model=model, duration_s=duration_s, aside=aside
                    )
                except Exception as error:
                    undo(run_folder / unit, created=False)
                    outcome = PetroOutcome(
                        unit=unit,
                        model=None,
                        error_type=type(error).__name__,
                        message=str(error),
                        traceback="".join(traceback.format_exception(error)),
                        refused=isinstance(error, ValueError),
                    )
                outcomes[unit] = outcome
                if on_window is not None:
                    on_window(len(outcomes), len(units), outcome)
        except Stopped:
            for unit in futures.values():
                undo(run_folder / unit, created=False)
            raise Stopped(tuple(outcomes[unit] for unit in units if unit in outcomes)) from None
    return tuple(outcomes[unit] for unit in units)


def _invert_timed(
    folder: Path, model_folder: Path, staging_folder: Path
) -> tuple[PetroModel, DispersionCurve, float]:
    """Runs in a worker: one window's inversion into `staging_folder`, the curve it inverted (read
    as it starts) and its duration in seconds."""
    start = time.perf_counter()
    inverted = load_mode_0(folder)
    model = invert_window_petro(folder, model_folder, staging_folder)
    return model, inverted, time.perf_counter() - start


class PetroSections(ProfileProduct):
    """The profile's soils and coordination numbers (`petro_grid` of
    sigpipe.algorithms.grounds.sections.petro) and each rock-physics quantity two windows hold (its
    `rock_physics_grid`), as the windows' columns and smoothed along the profile over a fraction of
    a window's length; none with fewer than two soil columns."""

    FILE: ClassVar[str] = "PetroInversion_Sections_0000.hdf5"
    STAGE: ClassVar[Stage] = "petro_inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("petro_inversion",)

    soils: PetroGrid | None = None
    soils_smoothed: PetroGrid | None = None
    rock_physics: dict[RockPhysicsQuantity, RockPhysicsGrid] = Field(default_factory=dict)
    rock_physics_smoothed: dict[RockPhysicsQuantity, RockPhysicsGrid] = Field(default_factory=dict)


class PetroComparison(ProfileProduct):
    """The Silex model the windows' soil columns were inverted with, what it was trained on
    (`card`, which names it; None while no model is known), how each window's picked fundamental
    mode falls outside its range (`range_gaps` of
    sigpipe.algorithms.inversion.dispersion.petro.catalog, by window; none when it covers it), and
    those modes against the curves the soil columns give back (`comparison_grids` of
    sigpipe.applications.profile.petro; None with fewer than two)."""

    FILE: ClassVar[str] = "PetroInversion_Comparison_0000.hdf5"
    STAGE: ClassVar[Stage] = "petro_inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("picking", "petro_inversion")

    card: SilexCard | None = None
    coverage: dict[str, tuple[RangeGap, ...]] = Field(default_factory=dict)
    comparison: ComparisonGrids | None = None


# The figures of the profile a petrophysical run saves: the views not smoothed laterally and by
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
    window_length_m: float | None = None,
) -> dict[RockPhysicsQuantity, RockPhysicsGrid]:
    """Each quantity's (ROCK_PHYSICS_FIELDS) grid of the rock physics the window folders of `units`
    hold (rock_physics_grid), each window's soil column and its rock physics read once; the
    quantities two windows hold, none otherwise."""
    models: list[PetroModel] = []
    rock_physics_columns: list[RockPhysicsColumn] = []
    for unit in units:
        model = load_petro_model(run_folder / unit)
        physics = None if model is None else load_rock_physics(run_folder / unit)
        if model is not None and physics is not None:
            models.append(model)
            rock_physics_columns.append(physics)
    grids: dict[RockPhysicsQuantity, RockPhysicsGrid | None] = {
        quantity: rock_physics_grid(
            models,
            rock_physics_columns,
            quantity,
            lateral_smoothing,
            window_length_m,
            SECTION_ELEVATION_COUNT,
            SECTION_POSITION_COUNT,
        )
        for quantity in ROCK_PHYSICS_FIELDS
    }
    return {quantity: grid for quantity, grid in grids.items() if grid is not None}


def petro_sections(run_folder: Path) -> PetroSections:
    """Run `run_folder`'s sections, of the soil columns its windows hold now, smoothed over its
    window length."""
    made_of = product_inputs(run_folder, PetroSections)
    units = window_folders(run_folder)
    length_m = window_length(run_folder)
    section = petro_models(run_folder, units)
    return PetroSections(
        soils=None
        if section is None
        else petro_grid(section, False, length_m, SECTION_ELEVATION_COUNT, SECTION_POSITION_COUNT),
        soils_smoothed=None
        if section is None
        else petro_grid(section, True, length_m, SECTION_ELEVATION_COUNT, SECTION_POSITION_COUNT),
        rock_physics=rock_physics_grids(run_folder, units, False, length_m),
        rock_physics_smoothed=rock_physics_grids(run_folder, units, True, length_m),
        made_of=made_of,
    )


def save_petro_figures(run_folder: Path, product: PetroSections) -> None:
    """The figures of `product`, at run folder `run_folder`'s root:
    the soils and coordination numbers with the water table (plot_petro_grid, SECTION_FIGURE) and
    the rock physics stacked (plot_rock_physics_grids, ROCK_PHYSICS_FIGURE), as the windows' columns
    and smoothed along the profile (smoothed_name). Those from before removed."""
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
    """The fundamental modes picked along the profile against the curves the models give back,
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
        # The forward model's curve stands where the pick does, under its receivers.
        predicted.append(modeled.replace(acquisition=picked.acquisition, position=picked.position))
    if len(observed) < 2:
        return None
    return grids_of(
        DispersionSection(curves=tuple(observed)),
        DispersionSection(curves=tuple(predicted)),
    )


def silex_model_coverage(run_folder: Path, card: SilexCard) -> dict[str, tuple[RangeGap, ...]]:
    """How the mode 0 picked in each window of run `run_folder` falls outside the range the Silex
    model of `card` was trained on (range_gaps), by window: none where the model covers it; a
    window without mode 0 left out."""
    coverage: dict[str, tuple[RangeGap, ...]] = {}
    for unit in window_folders(run_folder):
        try:
            curve = load_mode_0(run_folder / unit)
        except ValueError:
            continue
        coverage[unit] = range_gaps(card, curve)
    return coverage


def petro_comparison(run_folder: Path, card: SilexCard) -> PetroComparison:
    """Run `run_folder`'s comparison with the Silex model `card` is of (check_silex_model), of the
    curves and soil columns its windows hold now: each window's coverage
    (silex_model_coverage) though it holds no soil column (its inversion refused, say)."""
    made_of = product_inputs(run_folder, PetroComparison)
    return PetroComparison(
        card=card,
        coverage=silex_model_coverage(run_folder, card),
        comparison=comparison_grids(run_folder, window_folders(run_folder)),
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
