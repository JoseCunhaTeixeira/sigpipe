"""A window's inversion measured from its files: what sigpipe.algorithms.inversion.measuring
measures of the models saved in its folder, and its report beside them (those measures against
sigpipe's limits: ModelReport)."""

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sigpipe.algorithms.inversion.measuring import (
    MODELS,
    USEFUL_REFERENCE,
    InversionMeasures,
    acceptance_rates,
    bound_shares,
    convergence_depths,
    effective_sample_size,
    fit_by_band,
    free_bound_shares,
    interface_shares,
    lag1_autocorrelation,
    mode_checks,
    parameter_steps,
    split_rhat,
    useful_depth,
    vs_at,
    vs_spread,
)
from sigpipe.algorithms.inversion.rayleigh.seismic.parameters import InversionParameters
from sigpipe.algorithms.quality.model import ModelLimits, measure_model, model_depth
from sigpipe.base.dispersion_curve import DispersionCurve
from sigpipe.dataio.dispersion.loading import load_dispersion_curves
from sigpipe.dataio.dispersion.picks import CURVES_FILE
from sigpipe.dataio.inversion.files import (
    LOG_FILE,
    PARAMETERS_FILE,
    SAMPLES_FILE,
    VP_VS_RATIO,
    load_parameters,
    load_profiles,
    load_samples,
)
from sigpipe.dataio.run.reports import report_path, save_report
from sigpipe.dataio.velocity_model.loading import load_velocity_models

logger = logging.getLogger(__name__)


def save_model_report(folder: Path, output_folder: Path | None = None) -> None:
    """The inversion saved in window folder `folder` (or in `output_folder`, a staging folder,
    beside the curves `folder` keeps) measured as it ran, at sigpipe's limits: its report beside
    its samples. One that cannot be measured (no M0 picked to measure it against, a file
    missing) has none, logged."""
    out = output_folder or folder
    limits = ModelLimits()
    try:
        ran = load_parameters(out / PARAMETERS_FILE).parameters
        measures = measure_inversion(
            folder,
            ran,
            n_bands=limits.n_bands,
            bound_edge=limits.bound_edge,
            max_uncertainty=limits.useful_uncertainty,
            output_folder=output_folder,
        )
    except OSError, ValueError:
        logger.warning("The inversion of %s was not measured", folder.name, exc_info=True)
        report_path(out / SAMPLES_FILE).unlink(missing_ok=True)
        return
    report = measure_model(measures, limits, model_depth(ran), ran.layering == "free")
    save_report(out / SAMPLES_FILE, report)


def measure_inversion(
    folder: Path,
    parameters: InversionParameters,
    depths: Sequence[float] = (),
    n_bands: int = 3,
    bound_edge: float = 0.02,
    max_uncertainty: float = 0.25,
    output_folder: Path | None = None,
) -> InversionMeasures:
    """The measures of the inversion saved in window folder `folder` (or in `output_folder`, a
    staging folder, beside the curves `folder` keeps), inverted with
    `parameters`: the fits over `n_bands` bands of the picked curve's wavelengths, the share of
    each parameter's samples within `bound_edge` of its prior's range from each bound, the
    useful depth where the kept models' relative uncertainty of Vs, U(z) = (P90 - P10) / (2 P50),
    gets above `max_uncertainty` (useful_depth), where they put interfaces, and the monitored
    model's Vs at `depths`."""
    picked = _picked_m0(folder)
    out = output_folder or folder
    fits = tuple(fit_by_band(model, picked, _forward(out, model), n_bands) for model in MODELS)
    ran_file = out / PARAMETERS_FILE
    window = load_parameters(ran_file) if ran_file.exists() else None
    # As the chains ran: the free layering's bounds as found from the curves.
    fs, vs = np.asarray(picked.fs, dtype=float), np.asarray(picked.vs, dtype=float)
    ran = window.parameters if window is not None else parameters.resolved(fs, vs)
    samples, n_chains = load_samples(out / SAMPLES_FILE)
    profiles = load_profiles(out / SAMPLES_FILE)
    spread = vs_spread(profiles, ran.bottom)
    watched = watched_series(folder, ran.bottom)
    at_depths = profiles.at(np.asarray([depth_of(name) for name in watched]))
    series = {name: at_depths[:, j] for j, name in enumerate(watched)}
    # The convergence of what was sampled: a value fixed has none to measure.
    fixed = ran.fixed()
    series |= {name: values for name, values in samples.items() if name not in fixed}
    chains = {
        name: profiles.per_chain(np.asarray(values, dtype=float)) for name, values in series.items()
    }
    per_chain = profiles.vs.shape[0] // n_chains
    monitored = load_velocity_models([out / f"SeismicInversion_Model_0000_{MODELS[0]}.csv"])[0][0]
    median = load_velocity_models([out / "SeismicInversion_Model_0000_median.csv"])[0][0]
    acceptance = (
        window.acceptance
        if window is not None and window.acceptance
        else acceptance_rates((out / LOG_FILE).read_text(encoding="utf-8"))
        if (out / LOG_FILE).exists()
        else ()
    )
    return InversionMeasures(
        fits=fits,
        rhat={name: split_rhat(values) for name, values in chains.items()},
        watched=watched,
        ess={name: effective_sample_size(values) for name, values in chains.items()},
        autocorrelation={name: lag1_autocorrelation(values) for name, values in chains.items()},
        acceptance=acceptance,
        steps=dict(window.steps) if window is not None and window.steps else parameter_steps(ran),
        samples_per_chain=per_chain,
        at_bounds=(
            bound_shares(samples, ran, bound_edge)
            if ran.layering == "fixed"
            else free_bound_shares(profiles, ran, bound_edge)
        ),
        useful_depth_m=useful_depth(spread, profiles, max_uncertainty),
        useful_reference=USEFUL_REFERENCE,
        percentiles={name: _percentiles(values) for name, values in series.items()},
        depth_max_m=ran.bottom,
        vs_at_depths=tuple(
            (float(depth), value)
            for depth, value in zip(
                depths, vs_at(monitored.thicknesses, monitored.vs_s, depths), strict=True
            )
        ),
        vs_layers=tuple(round(float(value), 1) for value in median.vs_s),
        interfaces_m=tuple(round(float(depth), 2) for depth in np.cumsum(median.thicknesses[:-1])),
        interfaces=interface_shares(profiles, ran.bottom),
        modes=mode_checks(
            list(median.thicknesses), list(median.vs_s), _picked(folder), VP_VS_RATIO
        ),
    )


def _percentiles(values: np.ndarray) -> tuple[float, float, float]:
    """`values`' 10th, 50th and 90th percentiles, to 3 decimals."""
    low, median, high = (round(float(one), 3) for one in np.percentile(values, [10, 50, 90]))
    return low, median, high


def _picked_m0(folder: Path) -> DispersionCurve:
    """The fundamental mode among window folder `folder`'s picked curves; ValueError when none
    is."""
    found = next((curve for curve in _picked(folder) if curve.mode.number == 0), None)
    if found is None:
        raise ValueError(f"No M0 picked in {folder.name}")
    return found


def watched_series(folder: Path, bottom: float) -> tuple[str, ...]:
    """The series of Vs at depths the chains' agreement is judged on ("vs@2.5m", ...): at
    convergence_depths of window folder `folder`'s picked M0, over models `bottom` m deep."""
    return tuple(f"vs@{depth:g}m" for depth in convergence_depths(_picked_m0(folder), bottom))


def depth_of(name: str) -> float:
    """The depth of a series of Vs at a depth (watched_series'): "vs@2.5m" is 2.5."""
    return float(name.removeprefix("vs@").removesuffix("m"))


def _picked(folder: Path) -> tuple[DispersionCurve, ...]:
    """Every curve picked in window folder `folder`, by mode."""
    path = folder / CURVES_FILE
    if not path.exists():
        return ()
    return tuple(sorted(load_dispersion_curves([path])[0], key=lambda one: one.mode.number))


def _forward(folder: Path, model: str) -> DispersionCurve | None:
    path = folder / f"SeismicInversion_DispersionCurves_0000_{model}.csv"
    if not path.exists():  # the forward model found no mode of this model at all
        return None
    return load_dispersion_curves([path])[0][0]
