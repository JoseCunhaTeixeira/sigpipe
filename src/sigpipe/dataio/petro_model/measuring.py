"""A window's petrophysical inversion measured in its folder: sigpipe.algorithms.measures.soil's
measures of its soil column against the curve picked there, and its report beside it (those
measures against sigpipe's limits: SoilReport)."""

import logging
from pathlib import Path

from sigpipe.algorithms.measures.soil import measure_petro, measure_soil
from sigpipe.dataio.dispersion.picks import load_mode_0
from sigpipe.dataio.petro_model.files import (
    MODEL_FILE,
    load_modeled_curve,
    load_petro_model,
    load_rock_physics,
)
from sigpipe.dataio.run.reports import report_path
from sigpipe.objects.limits import SoilLimits
from sigpipe.objects.report import PetroMeasures

logger = logging.getLogger(__name__)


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
