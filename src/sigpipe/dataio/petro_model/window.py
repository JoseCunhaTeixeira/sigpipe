"""One window's petrophysical inversion, on a window folder of a run. A Silex model predicts
the soils, their N values and the water table from the window's fundamental mode; the curve
that prediction gives back, and its rock physics with depth (the Hertz-Mindlin shear modulus
and Vs), are saved beside it (sigpipe.dataio.petro_model.files) with its report (measuring's
save_soil_report), so that the line's views only read files."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt

from sigpipe.algorithms.inversion.rayleigh.petro.forward import fwd_petro_phase, parse_under_layers
from sigpipe.algorithms.inversion.rayleigh.petro.rock_physics import rock_physics
from sigpipe.algorithms.inversion.rayleigh.petro.silex_catalog import (
    bundled_silex_model_dir,
    load_silex_card,
)
from sigpipe.algorithms.inversion.registry import DISPERSION_CURVE_INVERSION_METHODS
from sigpipe.base.dispersion_curve import DispersionCurves
from sigpipe.base.petro_model import PetroModel
from sigpipe.dataio.dispersion.saving import save_dispersion_curves
from sigpipe.dataio.petro_model.files import (
    MODEL_FILE,
    MODELED_CURVE_FILE,
    fundamental_curve,
    load_modeled_curve,
    load_petro_model,
    save_profile,
)
from sigpipe.dataio.petro_model.measuring import save_soil_report
from sigpipe.dataio.petro_model.saving import save_petro_model
from sigpipe.dataio.petro_model.window_plotting import plot_petro_window
from sigpipe.dataio.plot_config import save_figure

logger = logging.getLogger(__name__)

# The window's figure: the curves, the soil column (draw_petro_figure).
WINDOW_FIGURE = "PetroInversion_Window_0000.png"


def invert_window_petro(
    folder: Path, model_name: str, output_folder: Path | None = None
) -> PetroModel:
    """Invert the fundamental mode picked in window folder `folder` with the bundled Silex model
    `model_name`, and write its files beside it, or in `output_folder` (a staging folder: see
    sigpipe.runs.stopping): the model, the curve it gives back, its rock-physics profiles, and
    its report (save_soil_report). Raises ValueError when the curve falls outside the range the
    model was trained on."""
    out = output_folder or folder
    observed = fundamental_curve(folder)
    model_dir = bundled_silex_model_dir(model_name)
    # The registry's silex, which imports its optional libraries when it runs, gives a PetroModel.
    result: PetroModel = DISPERSION_CURVE_INVERSION_METHODS["silex"](  # pyright: ignore[reportAssignmentType]
        dispersion_curves=DispersionCurves(dispersion_curves=(observed,)),
        position=observed.acquisition.mid_position,
        model_dir=model_dir,
    )
    out.mkdir(parents=True, exist_ok=True)
    save_petro_model(result, out / MODEL_FILE)

    under_layers = parse_under_layers(load_silex_card(model_dir).under_layers)
    modeled = fwd_petro_phase(result, mode=0, fs=observed.fs, under_layers=under_layers)
    save_dispersion_curves(
        DispersionCurves(dispersion_curves=(modeled,)), path=out / MODELED_CURVE_FILE
    )

    # The rock physics of the forward model above, computed once: the sections read it back.
    profile = rock_physics(result)
    save_profile(out, "shear_modulus", result.position, profile.dz, profile.muHMs)
    save_profile(out, "vs", result.position, profile.dz, profile.VSs)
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
        figure = plot_petro_window(fundamental_curve(folder), load_modeled_curve(out), model)
        save_figure(figure, out / WINDOW_FIGURE)
    except Exception:  # a figure must not lose the inversion
        logger.exception("Could not draw %s in %s", WINDOW_FIGURE, out)
    finally:
        if figure is not None:
            plt.close(figure)
