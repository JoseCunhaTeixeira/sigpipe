"""One window's petrophysical inversion, on a window folder of a run. A Silex model predicts
the soils, their coordination numbers and the water table from the window's fundamental mode,
over the elastic column it was trained on; the curve that prediction gives back, and its rock
physics with depth, are saved beside it (sigpipe.dataio.petro_model.files) with its report
(measuring's save_soil_report), so that the line's views only read files."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt

from sigpipe.algorithms.forward.rock_physics import rock_physics, soil_dispersion
from sigpipe.algorithms.inversion.petro.catalog import CARD_FILE, bundled_silex_model_dir
from sigpipe.algorithms.registries import DISPERSION_CURVE_INVERSION_METHODS
from sigpipe.dataio.dispersion.picks import load_mode_0
from sigpipe.dataio.petro_model.files import (
    MODEL_FILE,
    MODELED_CURVE_FILE,
    ROCK_PHYSICS_FILE,
    load_modeled_curve,
    load_petro_model,
)
from sigpipe.dataio.petro_model.measuring import save_soil_report
from sigpipe.dataio.petro_model.window_plotting import plot_petro_window
from sigpipe.dataio.plot_config import save_figure
from sigpipe.objects.dispersion import DispersionCurves
from sigpipe.objects.petro_model import PetroModel
from sigpipe.objects.silex import SilexCard

logger = logging.getLogger(__name__)

# The window's figure: the curves, the soil column (draw_petro_figure).
WINDOW_FIGURE = "PetroInversion_Window_0000.png"


def invert_window_petro(
    folder: Path, model_name: str, output_folder: Path | None = None
) -> PetroModel:
    """Invert the fundamental mode picked in window folder `folder` with the bundled Silex model
    `model_name`, and write its files beside it, or in `output_folder` (a staging folder: see
    sigpipe.runs.stopping): the model (over the elastic column the Silex model was trained on),
    the curve it gives back and its rock physics (both as the model's training computed its
    curves), and its report (save_soil_report). Raises ValueError when the curve falls outside
    the range the model was trained on, or the column it predicts carries no fundamental mode at
    the picked frequencies."""
    out = output_folder or folder
    observed = load_mode_0(folder)
    model_dir = bundled_silex_model_dir(model_name)
    # The registry's silex, which imports its optional libraries when it runs, gives a PetroModel.
    result: PetroModel = DISPERSION_CURVE_INVERSION_METHODS["silex"](  # pyright: ignore[reportAssignmentType]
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
