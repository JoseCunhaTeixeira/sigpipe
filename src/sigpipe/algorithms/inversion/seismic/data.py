"""What both samplers of the Rayleigh-wave inversion share: the picked curves, the forward model
(surf96's root search on a layered model, in sigpipe-core) and the likelihood's noise factor. The
samplers, in sigpipe-core, compute the forward model and the likelihood; these functions give the
kept models' curves.

The picks' uncertainties are scaled by a noise factor sampled with the model (hierarchical
Bayes, Bodin et al. 2012). An array's resolving power, which sets them, is the width of the
image's peak, not the error of its maximum: taken as they are, they weigh the data well below
what they tell. The factor's prior is uniform in its logarithm within NOISE_BOUNDS: the picks'
own uncertainties at most, a third of them at least. Down to a hundredth, the factor goes to
0.02-0.08 on a real line: the models' curves hug the picks, their 10th to 90th percentiles 3 % as
wide as the uncertainties, and the chains crawl on so sharp a posterior. A third widens that band
to about 13 % of the uncertainties, still inside them.
"""

from collections.abc import Sequence

import numpy as np
import sigpipe_core

from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.objects.model import Array, Model
from sigpipe.objects.velocity_model import VelocityModel

NOISE_BOUNDS = (1 / 3, 1.0)
# A curve is inverted on at most this many points, evenly spaced in the logarithm of wavelength.
# Neighbouring picks of an image are not independent measurements (the image's resolution
# spreads each over its neighbours): a dense curve, taken point by point, would weigh far more
# than it tells, and the chains crawl on so sharp a posterior. Each point averages the picks of
# its wavelength band, with their mean uncertainty (errors that go together do not average out).
MAX_POINTS = 30
# A pick without an uncertainty gets this share of its velocity, before the noise factor.
FALLBACK_UNCERTAINTY = 0.1
# The half-space's thickness given to the forward model, which treats the last layer as a
# half-space whatever its thickness.
HALF_SPACE_M = 1_000.0


class Curve(Model):
    """A picked curve, by increasing period as the forward model takes it; `order` puts its values
    back in the picked curve's order."""

    mode: int
    periods: Array  # s, increasing
    observed: Array  # m/s, along `periods`
    sigma: Array  # m/s, the picks' uncertainties, before the noise factor
    order: Array  # the picked curve's order, from `periods`'


def curves_of(
    dispersion_curves: Sequence[DispersionCurve], max_points: int | None = MAX_POINTS
) -> tuple[Curve, ...]:
    """The picked curves as the samplers take them, one per mode, by mode: each on at most
    `max_points` points (None: every pick), in the picked order when it is not resampled.
    Rayleigh waves' phase velocities only, the forward model's: ValueError for a curve of Love
    waves or of group velocities."""
    for curve in dispersion_curves:
        if curve.wave_type != "rayleigh" or curve.velocity_type != "phase":
            raise ValueError(
                "The seismic inversion inverts Rayleigh waves' phase velocities, those its "
                f"forward model gives: a curve of {curve.wave_type} waves' {curve.velocity_type} "
                "velocities is not inverted"
            )
    curves: list[Curve] = []
    for curve in sorted(dispersion_curves, key=lambda one: one.mode):
        fs = curve.frequencies
        vs = curve.velocities
        sigma = (
            curve.velocity_stds if curve.velocity_stds is not None else FALLBACK_UNCERTAINTY * vs
        )
        if max_points is not None and fs.size > max_points:
            fs, vs, sigma = _by_wavelength(fs, vs, sigma, max_points)
        by_period = np.argsort(1 / fs)
        curves.append(
            Curve(
                mode=curve.mode,
                periods=(1 / fs)[by_period],
                observed=vs[by_period],
                sigma=np.maximum(sigma[by_period], 1e-3),
                order=np.argsort(by_period),
            )
        )
    return tuple(curves)


def _by_wavelength(
    fs: np.ndarray, vs: np.ndarray, sigma: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The picks averaged in `count` bands evenly spaced in the logarithm of wavelength (the
    empty bands left out): each band's mean frequency, velocity and uncertainty."""
    wavelength = np.log(vs / fs)
    edges = np.linspace(wavelength.min(), wavelength.max(), count + 1)
    band = np.clip(np.searchsorted(edges, wavelength, side="right") - 1, 0, count - 1)
    used = np.unique(band)

    def mean(values: np.ndarray) -> np.ndarray:
        return np.array([values[band == b].mean() for b in used])

    return mean(fs), mean(vs), mean(sigma)


def phase_velocities(curves: Sequence[Curve], model: VelocityModel) -> list[np.ndarray] | None:
    """Each curve's phase velocities (m/s, by increasing period) for `model`, or None where the
    fundamental mode or a curve's own does not exist over its periods: the samplers' roots
    (sigpipe_core's located_curves), located from the period before, the count's below the
    half-space's Vs at a low Vp/Vs such as the inversion's 1.77; a high one with a deep Vs drop
    folds branches back, a pair they can skip."""
    layers = (
        model.thicknesses,
        model.compressional_velocities,
        model.shear_velocities,
        model.densities,
    )
    predicted: list[np.ndarray] = []
    for curve in curves:
        located = sigpipe_core.located_curves(
            curve.periods, *layers, curve.mode, wave_type="rayleigh", velocity_type="phase"
        )
        if np.isnan(located[[0, curve.mode]]).any():
            return None
        predicted.append(located[curve.mode])
    return predicted
