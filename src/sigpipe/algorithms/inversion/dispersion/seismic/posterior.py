"""The kept models of a seismic inversion summarised: the values each model sampled
(sampled_values), the spread of their shear velocities with depth
(shear_velocity_spread) and of their curves (dispersion_spread), and the curve a model
predicts for a picked one (predicted_curve)."""

import warnings

import numpy as np

from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.inversion.inversion import (
    AnyPrior,
    DispersionSpread,
    FixedLayers,
    InversionResult,
    KeptModels,
    ModelName,
    ShearVelocitySpread,
)


def predicted_curve(
    result: InversionResult, observed: DispersionCurve, model: ModelName
) -> DispersionCurve | None:
    """The curve `model` of inversion `result` predicts for `observed` (its wave's mode, its
    velocity type), at `observed`'s position (the forward model knows none); None when its model
    holds no such mode, or it did not invert that curve."""
    kind = (observed.wave_type, observed.velocity_type, observed.mode)
    predicted = next(
        (
            curve
            for curve in result.predicted_curves[model]
            if (curve.wave_type, curve.velocity_type, curve.mode) == kind
        ),
        None,
    )
    if predicted is None:
        return None
    return predicted.replace(acquisition=observed.acquisition, velocity_stds=None)


# The kept models' spread, at each depth (ShearVelocitySpread) and along the picked curves: their
# 10th, 50th and 90th percentiles.
SPREAD_PERCENTILES = (10.0, 50.0, 90.0)

SHEAR_VELOCITY_SPREAD_DEPTH_STEP = 0.05  # m between the depths of a ShearVelocitySpread


def sampled_values(kept_models: KeptModels, prior: AnyPrior) -> dict[str, np.ndarray]:
    """The kept models' values by the names the chains' series give them (one value per model,
    chain after chain): each layer's Vs and thickness when the layers are given (vs1, ...,
    thick1, ..., from the top, a value fixed included), the number of layers when the data chose
    them (layers); the noise factor (noise)."""
    values: dict[str, np.ndarray]
    if isinstance(prior, FixedLayers):
        layer_count = len(prior.layers)
        thicknesses = np.diff(kept_models.interface_depths, axis=1, prepend=0.0)
        values = {
            f"vs{place}": kept_models.shear_velocities[:, place - 1]
            for place in range(1, layer_count + 1)
        }
        values |= {f"thick{place}": thicknesses[:, place - 1] for place in range(1, layer_count)}
    else:
        values = {"layers": kept_models.layer_counts.astype(float)}
    return values | {"noise": kept_models.noise_factors}


def shear_velocity_spread(
    kept_models: KeptModels,
    bottom: float,
    depth_step: float = SHEAR_VELOCITY_SPREAD_DEPTH_STEP,
) -> ShearVelocitySpread:
    """`kept_models`' shear velocities in cells `depth_step` thick down to `bottom` (m), at each
    cell's middle, as their SPREAD_PERCENTILES."""
    depths = (np.arange(max(int(np.ceil(bottom / depth_step)), 1)) + 0.5) * depth_step
    low, median, high = np.percentile(kept_models.at(depths), SPREAD_PERCENTILES, axis=0)
    return ShearVelocitySpread(
        depths=depths,
        low_shear_velocities=low,
        median_shear_velocities=median,
        high_shear_velocities=high,
    )


def dispersion_spread(curve: DispersionCurve, velocities: np.ndarray) -> DispersionSpread:
    """The kept models' `velocities` at `curve`'s frequencies (a row per model, a column per
    frequency, NaN where a model's mode does not exist) as their SPREAD_PERCENTILES: NaN at a
    frequency no model reaches."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a frequency no model reaches
        low, median, high = np.nanpercentile(velocities, SPREAD_PERCENTILES, axis=0)
    return DispersionSpread(
        wave_type=curve.wave_type,
        velocity_type=curve.velocity_type,
        mode=curve.mode,
        frequencies=curve.frequencies,
        low_velocities=low,
        median_velocities=median,
        high_velocities=high,
    )
