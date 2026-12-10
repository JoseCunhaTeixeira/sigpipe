"""What both samplers of the seismic inversion share: the picked curves, one of each wave,
velocity type and mode, each predicted as its own kind by the forward model (surf96's root search
on a layered model, in sigpipe-core: its predicted_velocities_m_per_s), and the likelihood's noise
factor. The samplers, in sigpipe-core, compute the forward model and the likelihood.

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

from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    VelocityType,
    WaveType,
    mode_name,
)
from sigpipe.objects.inversion.inversion import one_curve_of_each_kind
from sigpipe.objects.model import Array, Model

NOISE_BOUNDS = (1 / 3, 1.0)
# A curve is inverted on at most this many points, evenly spaced in the logarithm of wavelength.
# Neighbouring picks of an image are not independent measurements (the image's resolution
# spreads each over its neighbours): a dense curve, taken point by point, would weigh far more
# than it tells, and the chains crawl on so sharp a posterior. Each point averages the picks of
# its wavelength band, with their mean uncertainty (errors that go together do not average out).
MAX_POINT_COUNT = 30


class Curve(Model):
    """A picked curve, by increasing period as the forward model takes it: mode `mode` of
    `wave_type` waves, its `velocity_type` velocities; `order` puts its values back in the picked
    curve's order."""

    wave_type: WaveType
    velocity_type: VelocityType
    mode: int
    periods_s: Array  # s, increasing
    velocities_m_per_s: Array  # m/s, along `periods_s`
    velocity_stds_m_per_s: Array  # m/s, the picks' uncertainties, before the noise factor
    order: Array  # the picked curve's order, from `periods_s`'


# A curve as sigpipe-core takes it: its wave and velocity type, its mode, its periods, velocities
# and their uncertainties.
type CoreCurve = tuple[WaveType, VelocityType, int, np.ndarray, np.ndarray, np.ndarray]


def curves_of(
    dispersion_curves: Sequence[DispersionCurve], max_point_count: int | None = MAX_POINT_COUNT
) -> tuple[Curve, ...]:
    """The picked curves as the samplers take them, in their order: each on at most
    `max_point_count` points (None: every pick), in the picked order when it is not resampled. One
    curve of each wave, velocity type and mode: ValueError naming the kinds given twice. Each pick
    weighs by its own uncertainty: ValueError for a curve without them, or with one not above 0
    (`uncertainties`)."""
    one_curve_of_each_kind(dispersion_curves)
    curves: list[Curve] = []
    for curve in dispersion_curves:
        frequencies_hz = curve.frequencies_hz
        velocities_m_per_s = curve.velocities_m_per_s
        velocity_stds_m_per_s = uncertainties(curve)
        if max_point_count is not None and frequencies_hz.size > max_point_count:
            frequencies_hz, velocities_m_per_s, velocity_stds_m_per_s = _by_wavelength(
                frequencies_hz, velocities_m_per_s, velocity_stds_m_per_s, max_point_count
            )
        by_period = np.argsort(1 / frequencies_hz)
        curves.append(
            Curve(
                wave_type=curve.wave_type,
                velocity_type=curve.velocity_type,
                mode=curve.mode,
                periods_s=(1 / frequencies_hz)[by_period],
                velocities_m_per_s=velocities_m_per_s[by_period],
                velocity_stds_m_per_s=velocity_stds_m_per_s[by_period],
                order=np.argsort(by_period),
            )
        )
    return tuple(curves)


def uncertainties(curve: DispersionCurve) -> np.ndarray:
    """`curve`'s picks' uncertainties (m/s), each finite and above 0. ValueError, saying how to give
    them, for a curve without them (a group curve, one made by code) or with one that is not: no
    weight is made up."""
    stds_m_per_s = curve.velocity_stds_m_per_s
    if stds_m_per_s is None or not np.all(np.isfinite(stds_m_per_s) & (stds_m_per_s > 0)):
        kind = f"{mode_name(curve.wave_type, curve.mode)}, {curve.velocity_type} velocities"
        what = (
            "no uncertainties"
            if stds_m_per_s is None
            else "an uncertainty that is not finite and above 0"
        )
        raise ValueError(
            f"The curve of {kind} has {what}: each pick weighs by its own. Give its "
            "velocity_stds_m_per_s (m/s, finite and above 0 at every pick): sigpipe's pickers give "
            "a phase curve its image's (lorentzian_uncertainty, from the image's acquisition), "
            "and a curve picked or made otherwise needs its own."
        )
    return stds_m_per_s


def core_curves(curves: Sequence[Curve]) -> list[CoreCurve]:
    """`curves` as sigpipe-core takes them."""
    return [
        (
            curve.wave_type,
            curve.velocity_type,
            curve.mode,
            np.ascontiguousarray(curve.periods_s, dtype=np.float64),
            np.ascontiguousarray(curve.velocities_m_per_s, dtype=np.float64),
            np.ascontiguousarray(curve.velocity_stds_m_per_s, dtype=np.float64),
        )
        for curve in curves
    ]


def _by_wavelength(
    frequencies_hz: np.ndarray,
    velocities_m_per_s: np.ndarray,
    velocity_stds_m_per_s: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The picks averaged in `count` bands evenly spaced in the logarithm of wavelength (the
    empty bands left out): each band's mean frequency, velocity and uncertainty."""
    log_wavelengths = np.log(velocities_m_per_s / frequencies_hz)
    edges = np.linspace(log_wavelengths.min(), log_wavelengths.max(), count + 1)
    bands = np.clip(np.searchsorted(edges, log_wavelengths, side="right") - 1, 0, count - 1)
    used = np.unique(bands)

    def mean(values: np.ndarray) -> np.ndarray:
        return np.array([values[bands == band].mean() for band in used])

    return mean(frequencies_hz), mean(velocities_m_per_s), mean(velocity_stds_m_per_s)
