"""A window's inversion measured: what sigpipe.algorithms.inversion.measuring measures of its
result against the curves picked in its folder, and its report beside it (those measures against
sigpipe's limits: ModelReport)."""

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sigpipe.algorithms.inversion.measuring import (
    MODELS,
    USEFUL_REFERENCE,
    InversionMeasures,
    bound_shares,
    convergence_depths,
    effective_sample_size,
    fit_by_band,
    free_bound_shares,
    interface_shares,
    lag1_autocorrelation,
    mode_checks,
    sampled_values,
    split_rhat,
    useful_depth,
    vs_at,
)
from sigpipe.algorithms.quality.model import ModelLimits, measure_model, model_depth
from sigpipe.dataio.dispersion.picks import load_curves
from sigpipe.dataio.inversion.files import RESULT_FILE
from sigpipe.dataio.run.reports import report_path, save_report
from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.objects.inversion import FixedLayers, FreeLayers, InversionResult, ModelName

logger = logging.getLogger(__name__)


def save_model_report(
    folder: Path, result: InversionResult, output_folder: Path | None = None
) -> None:
    """`result`, the inversion of window folder `folder`, measured as it ran, at sigpipe's limits:
    its report beside it (or in `output_folder`, a staging folder). One that cannot be measured
    (no mode 0 picked in `folder` to measure it against) has none, logged."""
    out = output_folder or folder
    limits = ModelLimits()
    try:
        measures = measure_inversion(
            folder,
            result,
            n_bands=limits.n_bands,
            bound_edge=limits.bound_edge,
            max_uncertainty=limits.useful_uncertainty,
        )
    except OSError, ValueError:
        logger.warning("The inversion of %s was not measured", folder.name, exc_info=True)
        report_path(out / RESULT_FILE).unlink(missing_ok=True)
        return
    ran = result.prior
    report = measure_model(measures, limits, model_depth(ran), isinstance(ran, FreeLayers))
    save_report(out / RESULT_FILE, report)


def measure_inversion(
    folder: Path,
    result: InversionResult,
    depths: Sequence[float] = (),
    n_bands: int = 3,
    bound_edge: float = 0.02,
    max_uncertainty: float = 0.25,
) -> InversionMeasures:
    """The measures of `result`, the inversion of window folder `folder`, against the curves
    picked there: the fits over `n_bands` bands of the picked mode 0's wavelengths, the share of
    each parameter's samples within `bound_edge` of its prior's range from each bound, the
    useful depth where the kept models' relative uncertainty of Vs, U(z) = (P90 - P10) / (2 P50),
    gets above `max_uncertainty` (useful_depth), where they put interfaces, and the monitored
    model's Vs at `depths`."""
    picked = _picked_mode_0(folder)
    fits = tuple(
        fit_by_band(model, picked, _forward(result, model, picked), n_bands) for model in MODELS
    )
    ran, kept_models = result.prior, result.kept_models
    spread = result.shear_velocity_spread
    watched = watched_series(folder, ran.bottom)
    at_depths = kept_models.at(np.asarray([depth_of(name) for name in watched]))
    series = {name: at_depths[:, j] for j, name in enumerate(watched)}
    # The convergence of what was sampled: a value fixed has none to measure.
    fixed = ran.fixed_values()
    samples = sampled_values(kept_models, ran)
    series |= {name: values for name, values in samples.items() if name not in fixed}
    chains = {name: kept_models.per_chain(np.asarray(values)) for name, values in series.items()}
    per_chain = kept_models.misfits.size // kept_models.chain_count
    monitored, median = result.model(MODELS[0]), result.median
    return InversionMeasures(
        fits=fits,
        rhat={name: split_rhat(values) for name, values in chains.items()},
        watched=watched,
        ess={name: effective_sample_size(values) for name, values in chains.items()},
        autocorrelation={name: lag1_autocorrelation(values) for name, values in chains.items()},
        acceptance=result.acceptance_rates,
        steps=dict(result.steps),
        samples_per_chain=per_chain,
        at_bounds=(
            bound_shares(samples, ran, bound_edge)
            if isinstance(ran, FixedLayers)
            else free_bound_shares(kept_models, ran, bound_edge)
        ),
        useful_depth_m=useful_depth(spread, kept_models, max_uncertainty),
        useful_reference=USEFUL_REFERENCE,
        percentiles={name: _percentiles(values) for name, values in series.items()},
        depth_max_m=ran.bottom,
        vs_at_depths=tuple(
            (float(depth), value)
            for depth, value in zip(
                depths,
                vs_at(monitored.thicknesses.tolist(), monitored.shear_velocities.tolist(), depths),
                strict=True,
            )
        ),
        vs_layers=tuple(round(float(value), 1) for value in median.shear_velocities),
        interfaces_m=tuple(round(float(depth), 2) for depth in np.cumsum(median.thicknesses[:-1])),
        interfaces=interface_shares(kept_models, ran.bottom),
        mode_checks=mode_checks(median, _picked(folder)),
    )


def _percentiles(values: np.ndarray) -> tuple[float, float, float]:
    """`values`' 10th, 50th and 90th percentiles, to 3 decimals."""
    low, median, high = (round(float(one), 3) for one in np.percentile(values, [10, 50, 90]))
    return low, median, high


def _picked_mode_0(folder: Path) -> DispersionCurve:
    """The fundamental mode among window folder `folder`'s picked curves; ValueError when none
    is."""
    found = next((curve for curve in _picked(folder) if curve.mode == 0), None)
    if found is None:
        raise ValueError(f"No curve of mode 0 picked in {folder.name}")
    return found


def watched_series(folder: Path, bottom: float) -> tuple[str, ...]:
    """The series of Vs at depths the chains' agreement is judged on ("vs@2.5m", ...): at
    convergence_depths of window folder `folder`'s picked mode 0, over models `bottom` m deep."""
    return tuple(f"vs@{depth:g}m" for depth in convergence_depths(_picked_mode_0(folder), bottom))


def depth_of(name: str) -> float:
    """The depth of a series of Vs at a depth (watched_series'): "vs@2.5m" is 2.5."""
    return float(name.removeprefix("vs@").removesuffix("m"))


def _picked(folder: Path) -> tuple[DispersionCurve, ...]:
    """Every curve picked in window folder `folder`, by mode number."""
    return tuple(sorted(load_curves(folder), key=lambda one: one.mode))


def _forward(
    result: InversionResult, model: ModelName, picked: DispersionCurve
) -> DispersionCurve | None:
    """Model `model`'s curve of `picked`'s kind (its wave, velocity type and mode); None where
    the model holds none."""
    kind = (picked.wave_type, picked.velocity_type, picked.mode)
    return next(
        (
            curve
            for curve in result.predicted_curves[model]
            if (curve.wave_type, curve.velocity_type, curve.mode) == kind
        ),
        None,
    )
