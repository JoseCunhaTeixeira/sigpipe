"""The petrophysical inversion of a window, then of a line.

A window's: a Silex model predicts the soils, their coordination numbers and the water table from
the window's fundamental mode, over the elastic column it was trained on; the curve that
prediction gives back, and its rock physics with depth, are saved beside it (MODEL_FILE,
MODELED_CURVE_FILE, ROCK_PHYSICS_FILE) with its report (save_soil_report: the measures of
sigpipe.algorithms.measures.soil of its soil column against the curve picked there, against
sigpipe's limits, a SoilReport), so that the line's views only read files. A run's soil columns from
before their objects saved their own files (PetroInversion_Model_0000.csv) read as none.

A line's: each window in a worker process, a window that fails kept to itself (the line's
products: products.py). Stoppable: see stopping.py."""

import logging
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt

from sigpipe.algorithms.forward.dispersion.petro import soil_dispersion
from sigpipe.algorithms.grounds.rock_physics import rock_physics
from sigpipe.algorithms.inversion.dispersion.petro.catalog import CARD_FILE, bundled_silex_model_dir
from sigpipe.algorithms.measures.soil import measure_petro, measure_soil
from sigpipe.applications.line.folder import STAGE_FILES, set_aside
from sigpipe.applications.line.manifest import PetroOutcome
from sigpipe.applications.line.picking import load_mode_0
from sigpipe.figures.inversion import plot_petro_window
from sigpipe.figures.style import save_figure
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionCurves
from sigpipe.objects.grounds.petro_model import PetroModel
from sigpipe.objects.grounds.rock_physics import RockPhysicsProfile
from sigpipe.objects.inversion.silex import SilexCard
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


def load_rock_physics(folder: Path) -> RockPhysicsProfile | None:
    """The rock physics of window folder `folder`'s soil column; None when it has none."""
    path = folder / ROCK_PHYSICS_FILE
    return RockPhysicsProfile.load(path) if path.exists() else None


def load_modeled_curve(folder: Path) -> DispersionCurve | None:
    """The curve the model of window folder `folder` gives back; None when it has none."""
    path = folder / MODELED_CURVE_FILE
    return DispersionCurves.load(path).curves[0] if path.exists() else None


def invert_window_petro(
    folder: Path, model_name: str, output_folder: Path | None = None
) -> PetroModel:
    """Invert the fundamental mode picked in window folder `folder` with the bundled Silex model
    `model_name`, and write its files beside it, or in `output_folder` (a staging folder: see
    sigpipe.running.stopping): the model (over the elastic column the Silex model was trained on),
    the curve it gives back and its rock physics (both as the model's training computed its
    curves), and its report (save_soil_report). Raises ValueError when the curve falls outside
    the range the model was trained on, or the column it predicts carries no fundamental mode at
    the picked frequencies."""
    out = output_folder or folder
    observed = load_mode_0(folder)
    model_dir = bundled_silex_model_dir(model_name)
    # Silex's optional libraries (keras) imported when it runs.
    from sigpipe.algorithms.inversion.dispersion.petro.silex import inversion_silex

    result = inversion_silex(
        dispersion_curves=(observed,),
        position=observed.acquisition.mid_position,
        model_dir=model_dir,
    )
    out.mkdir(parents=True, exist_ok=True)
    result.save(out / MODEL_FILE)
    # As the model's training computed its curves: its rock physics and depth steps.
    generation = SilexCard.load(model_dir / CARD_FILE).generation
    modeled = soil_dispersion(
        result,
        observed.frequencies,
        depth_step=generation.depth_step,
        min_depth_step=generation.min_depth_step,
        constants=generation.rock_physics,
    )
    if modeled is None:
        raise ValueError(
            "the soil column the model predicts carries no fundamental mode at the picked "
            "frequencies"
        )
    DispersionCurves(curves=(modeled,)).save(out / MODELED_CURVE_FILE)
    # Computed once: the sections read it back.
    rock_physics(result, depth_step=generation.depth_step, constants=generation.rock_physics).save(
        out / ROCK_PHYSICS_FILE
    )
    save_soil_report(folder, model_name, output_folder)
    draw_petro_figure(folder, output_folder)
    return result


def draw_petro_figure(folder: Path, output_folder: Path | None = None) -> None:
    """Draw the figure of the petrophysical inversion saved in window folder `folder` (or in
    `output_folder`, a staging folder, the picks staying in `folder`) from its files alone: the
    picked curve against the one the soil column gives back, and the column (WINDOW_FIGURE). A
    figure that fails is logged and left out: it must not lose the inversion."""
    out = output_folder or folder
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


def save_soil_report(folder: Path, silex_model: str, output_folder: Path | None = None) -> None:
    """The soil column Silex model `silex_model` made of window folder `folder`'s pick (saved
    there, or in `output_folder`, a staging folder) measured at sigpipe's limits: its report
    beside it. One that cannot be measured has none, logged."""
    out = output_folder or folder
    limits = SoilLimits()
    try:
        petro = _measure(folder, out, silex_model, limits)
    except ValueError:
        logger.warning("The soil column of %s was not measured", folder.name, exc_info=True)
        report_path(out / MODEL_FILE).unlink(missing_ok=True)
        return
    measure_soil(petro, limits).save(report_path(out / MODEL_FILE))


def _measure(folder: Path, out: Path, silex_model: str, limits: SoilLimits) -> PetroMeasures:
    """The soil column in folder `out`, made by Silex model `silex_model` of window folder
    `folder`'s pick, measured at `limits`; ValueError without a soil column in `out` or a mode 0
    picked in `folder`."""
    column = load_petro_model(out)
    if column is None:
        raise ValueError(f"{folder.name} holds no petrophysical model")
    modelled, rock_physics = load_modeled_curve(out), load_rock_physics(out)
    return measure_petro(column, load_mode_0(folder), modelled, rock_physics, silex_model, limits)


# Called with (windows done, windows to invert, the outcome of the one just done).
type OnWindow = Callable[[int, int, PetroOutcome], None]


def invert_line_petro(
    run_folder: Path,
    units: Sequence[str],
    model_name: str,
    workers: int,
    on_window: OnWindow | None = None,
    stop: threading.Event | None = None,
) -> tuple[PetroOutcome, ...]:
    """Each window folder of `units` inverted with the bundled Silex model `model_name`, in up to
    `workers` processes, in the order given. A window's files are replaced only once its
    inversion succeeded: one that fails keeps those it had.

    `stop`, once set, stops them at once: the windows not finished keep what they had, and
    Stopped is raised with the outcomes of those that finished."""
    outcomes: dict[str, PetroOutcome] = {}
    one_thread_each()  # the workers are the cores the line takes (TensorFlow's pools among them)
    with ProcessPoolExecutor(
        max_workers=max(1, min(workers, len(units))),
        initializer=start_worker,
        initargs=(run_folder,),
    ) as executor:
        futures: dict[Future[tuple[PetroModel, float]], str] = {
            executor.submit(
                _invert_timed, run_folder / unit, model_name, staging(run_folder / unit)
            ): unit
            for unit in units
        }
        try:
            for future in finished(executor, futures, stop):
                unit = futures.pop(future)
                try:
                    model, duration = future.result()
                    # Its new results replace all its old ones, set aside.
                    aside = set_aside(run_folder / unit, "petro_inversion")
                    commit(run_folder / unit, replacing=STAGE_FILES["petro_inversion"])
                    outcome = PetroOutcome(unit=unit, model=model, duration=duration, aside=aside)
                except Exception as error:
                    undo(run_folder / unit, created=False)
                    outcome = PetroOutcome(
                        unit=unit,
                        model=None,
                        error_type=type(error).__name__,
                        message=str(error),
                        traceback="".join(traceback.format_exception(error)),
                    )
                outcomes[unit] = outcome
                if on_window is not None:
                    on_window(len(outcomes), len(units), outcome)
        except Stopped:
            for unit in futures.values():
                undo(run_folder / unit, created=False)
            raise Stopped(tuple(outcomes[unit] for unit in units if unit in outcomes)) from None
    return tuple(outcomes[unit] for unit in units)


def _invert_timed(folder: Path, model_name: str, output_folder: Path) -> tuple[PetroModel, float]:
    """Runs in a worker: one window's inversion into `output_folder`, and its duration in
    seconds."""
    start = time.perf_counter()
    model = invert_window_petro(folder, model_name, output_folder)
    return model, time.perf_counter() - start
