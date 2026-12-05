"""What a window's petrophysical inversion gives, measured: the fit of the curve its soil column
gives back to the pick, by band as the seismic models', and the model with depth; its report
beside it (those measures against sigpipe's limits: SoilReport)."""

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sigpipe.algorithms.inversion.measuring import fit_by_band
from sigpipe.algorithms.quality.soil import PetroMeasures, SoilLimits, measure_soil
from sigpipe.dataio.petro_model.files import (
    MODEL_FILE,
    fundamental_curve,
    load_modeled_curve,
    load_petro_model,
    load_profile,
)
from sigpipe.dataio.run.reports import report_path, save_report

logger = logging.getLogger(__name__)


def save_soil_report(folder: Path, silex_model: str, output_folder: Path | None = None) -> None:
    """The soil column Silex model `silex_model` made of window folder `folder`'s pick (saved
    there, or in `output_folder`, a staging folder) measured at sigpipe's limits: its report
    beside it. One that cannot be measured has none, logged."""
    out = output_folder or folder
    limits = SoilLimits()
    try:
        petro = measure_petro(folder, silex_model, (), limits.n_bands, output_folder)
    except ValueError:
        logger.warning("The soil column of %s was not measured", folder.name, exc_info=True)
        report_path(out / MODEL_FILE).unlink(missing_ok=True)
        return
    save_report(out / MODEL_FILE, measure_soil(petro, limits))


def measure_petro(
    folder: Path,
    silex_model: str,
    depths: Sequence[float],
    n_bands: int = 3,
    output_folder: Path | None = None,
) -> PetroMeasures:
    """The petrophysical inversion of window folder `folder` (saved there, or in `output_folder`,
    a staging folder, the pick staying in `folder`), made with Silex model `silex_model`,
    measured: its fit in `n_bands` bands of the pick's points, and the Vs of its rock physics
    at `depths` (those within the soil column)."""
    out = output_folder or folder
    model = load_petro_model(out)
    if model is None:
        raise ValueError(f"{folder.name} holds no petrophysical model")
    fit = fit_by_band("petro", fundamental_curve(folder), load_modeled_curve(out), n_bands)
    vs_at_depths: tuple[tuple[float, float], ...] = ()
    if (profile := load_profile(out, "vs")) is not None:
        elevations, values = profile
        found = np.asarray(model.position.z - elevations, dtype=float)  # increasing
        vs_at_depths = tuple(
            (float(depth), round(float(np.interp(depth, found, values)), 1))
            for depth in depths
            if found[0] <= depth <= found[-1]
        )
    return PetroMeasures(
        silex_model=silex_model,
        fit=fit,
        soils=tuple(str(soil) for soil in model.soils),
        thicknesses_m=tuple(float(thickness) for thickness in model.thicknesses),
        ns=tuple(int(n) for n in model.Ns),
        water_table_m=float(model.water_table_depth),
        vs_at_depths=vs_at_depths,
    )
