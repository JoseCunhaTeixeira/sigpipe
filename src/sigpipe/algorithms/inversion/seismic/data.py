"""What both samplers of the seismic inversion share: the picked curves, one of each wave,
velocity type and mode, each predicted as its own kind by the forward model (surf96's root search
on a layered model, in sigpipe-core: its predicted_velocities), and the likelihood's noise factor.
The samplers, in sigpipe-core, compute the forward model and the likelihood.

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

from sigpipe.objects.dispersion import DispersionCurve, VelocityType, WaveType, mode_name
from sigpipe.objects.model import Array, Model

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
    """A picked curve, by increasing period as the forward model takes it: mode `mode` of
    `wave_type` waves, its `velocity_type` velocities; `order` puts its values back in the picked
    curve's order."""

    wave_type: WaveType
    velocity_type: VelocityType
    mode: int
    periods: Array  # s, increasing
    velocities: Array  # m/s, along `periods`
    velocity_stds: Array  # m/s, the picks' uncertainties, before the noise factor
    order: Array  # the picked curve's order, from `periods`'


# A curve as sigpipe-core takes it: its wave and velocity type, its mode, its periods, velocities
# and their uncertainties.
type CoreCurve = tuple[WaveType, VelocityType, int, np.ndarray, np.ndarray, np.ndarray]


def curves_of(
    dispersion_curves: Sequence[DispersionCurve], max_points: int | None = MAX_POINTS
) -> tuple[Curve, ...]:
    """The picked curves as the samplers take them, in their order: each on at most `max_points`
    points (None: every pick), in the picked order when it is not resampled. One curve of each
    wave, velocity type and mode: ValueError naming the kinds given twice."""
    kinds: list[tuple[WaveType, VelocityType, int]] = [
        (curve.wave_type, curve.velocity_type, curve.mode) for curve in dispersion_curves
    ]
    if twice := [kind for index, kind in enumerate(kinds) if kind in kinds[:index]]:
        given = ", ".join(
            f"{mode_name(wave_type, mode)} {velocity_type}"
            for wave_type, velocity_type, mode in dict.fromkeys(twice)
        )
        raise ValueError(
            "An inversion takes one curve of each wave, velocity type and mode; given twice: "
            f"{given} velocities"
        )
    curves: list[Curve] = []
    for curve in dispersion_curves:
        frequencies = curve.frequencies
        velocities = curve.velocities
        velocity_stds = (
            curve.velocity_stds
            if curve.velocity_stds is not None
            else FALLBACK_UNCERTAINTY * velocities
        )
        if max_points is not None and frequencies.size > max_points:
            frequencies, velocities, velocity_stds = _by_wavelength(
                frequencies, velocities, velocity_stds, max_points
            )
        by_period = np.argsort(1 / frequencies)
        curves.append(
            Curve(
                wave_type=curve.wave_type,
                velocity_type=curve.velocity_type,
                mode=curve.mode,
                periods=(1 / frequencies)[by_period],
                velocities=velocities[by_period],
                velocity_stds=np.maximum(velocity_stds[by_period], 1e-3),
                order=np.argsort(by_period),
            )
        )
    return tuple(curves)


def core_curves(curves: Sequence[Curve]) -> list[CoreCurve]:
    """`curves` as sigpipe-core takes them."""
    return [
        (
            curve.wave_type,
            curve.velocity_type,
            curve.mode,
            np.ascontiguousarray(curve.periods, dtype=np.float64),
            np.ascontiguousarray(curve.velocities, dtype=np.float64),
            np.ascontiguousarray(curve.velocity_stds, dtype=np.float64),
        )
        for curve in curves
    ]


def _by_wavelength(
    frequencies: np.ndarray, velocities: np.ndarray, velocity_stds: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The picks averaged in `count` bands evenly spaced in the logarithm of wavelength (the
    empty bands left out): each band's mean frequency, velocity and uncertainty."""
    log_wavelengths = np.log(velocities / frequencies)
    edges = np.linspace(log_wavelengths.min(), log_wavelengths.max(), count + 1)
    bands = np.clip(np.searchsorted(edges, log_wavelengths, side="right") - 1, 0, count - 1)
    used = np.unique(bands)

    def mean(values: np.ndarray) -> np.ndarray:
        return np.array([values[bands == band].mean() for band in used])

    return mean(frequencies), mean(velocities), mean(velocity_stds)
