"""The kept models of a seismic inversion summarised: the values each model sampled
(sampled_values), the spread of their shear velocities with depth
(shear_velocity_spread) and of their curves (dispersion_spread), and the curve a model
predicts for a picked one (predicted_curve)."""

import warnings

import numpy as np

from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.grounds.velocity_model import cell_count
from sigpipe.objects.inversion.chains import (
    LAYER_COUNT,
    NOISE_FACTOR,
    layer_shear_velocity_series,
    layer_thickness_series,
)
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
    return predicted.replace(
        acquisition=observed.acquisition, position=observed.position, velocity_stds_m_per_s=None
    )


# The kept models' spread, at each depth (ShearVelocitySpread) and along the picked curves: their
# 10th, 50th and 90th percentiles.
SPREAD_PERCENTILES = (10.0, 50.0, 90.0)

SHEAR_VELOCITY_SPREAD_DEPTH_STEP_M = 0.05  # m between the depths of a ShearVelocitySpread


def sampled_values(kept_models: KeptModels, prior: AnyPrior) -> dict[str, np.ndarray]:
    """The kept models' values by the names the chains' series give them (one value per model,
    chain after chain): each layer's Vs and thickness when the layers are given
    (layer_shear_velocity_series, layer_thickness_series, from the top, a value fixed included),
    the number of layers when the data chose them (LAYER_COUNT); the noise factor
    (NOISE_FACTOR)."""
    values: dict[str, np.ndarray]
    if isinstance(prior, FixedLayers):
        layer_count = len(prior.layers)
        thicknesses_m = np.diff(kept_models.interface_depths_m, axis=1, prepend=0.0)
        values = {
            layer_shear_velocity_series(place): kept_models.shear_velocities_m_per_s[:, place - 1]
            for place in range(1, layer_count + 1)
        }
        values |= {
            layer_thickness_series(place): thicknesses_m[:, place - 1]
            for place in range(1, layer_count)
        }
    else:
        values = {LAYER_COUNT: kept_models.layer_counts.astype(float)}
    return values | {NOISE_FACTOR: kept_models.noise_factors}


def shear_velocity_spread(
    kept_models: KeptModels,
    bottom_depth_m: float,
    depth_step_m: float = SHEAR_VELOCITY_SPREAD_DEPTH_STEP_M,
) -> ShearVelocitySpread:
    """`kept_models`' shear velocities in cells `depth_step_m` thick down to `bottom_depth_m` (m),
    at each cell's middle, as their SPREAD_PERCENTILES."""
    depths_m = (np.arange(max(cell_count(bottom_depth_m, depth_step_m), 1)) + 0.5) * depth_step_m
    low, median, high = np.percentile(kept_models.at(depths_m), SPREAD_PERCENTILES, axis=0)
    return ShearVelocitySpread(
        depths_m=depths_m,
        low_shear_velocities_m_per_s=low,
        median_shear_velocities_m_per_s=median,
        high_shear_velocities_m_per_s=high,
    )


def dispersion_spread(curve: DispersionCurve, velocities_m_per_s: np.ndarray) -> DispersionSpread:
    """The kept models' `velocities_m_per_s` at `curve`'s frequencies (a row per model, a column per
    frequency, NaN where a model's mode does not exist) as their SPREAD_PERCENTILES: NaN at a
    frequency no model reaches."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a frequency no model reaches
        low, median, high = np.nanpercentile(velocities_m_per_s, SPREAD_PERCENTILES, axis=0)
    return DispersionSpread(
        wave_type=curve.wave_type,
        velocity_type=curve.velocity_type,
        mode=curve.mode,
        frequencies_hz=curve.frequencies_hz,
        low_velocities_m_per_s=low,
        median_velocities_m_per_s=median,
        high_velocities_m_per_s=high,
    )
