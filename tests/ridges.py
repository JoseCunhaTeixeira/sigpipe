"""A dispersion image's ridge read as a person reads a mode 0, against a mode's true curve."""

import numpy as np

# How far (a fraction of its velocity) an elastic run's image may put its ridge off the column's
# mode 0 by sigpipe's dispersion forward, exact there (Q's effect is PACo's): what each geometry
# reaches, measured, in docs/specfem2d.md's Validation (axisymmetric within 1 %; plane strain
# within 1 % but at the two frequencies where a sidelobe clears the picker's floor).
MODE_0_TOLERANCE = 0.02


def slowest_peaks_m_per_s(
    energies: np.ndarray, velocities_m_per_s: np.ndarray, trace_count: int
) -> np.ndarray:
    """The slowest interior peak along velocity of each frequency's row of the image `energies`
    (frequencies, `velocities_m_per_s`) above the noise floor 2/√trace_count, a person's mode 0
    (m/s); NaN where a row holds none."""
    image = np.asarray(energies)
    peak = (
        (image[:, 1:-1] > image[:, :-2])
        & (image[:, 1:-1] >= image[:, 2:])
        & (image[:, 1:-1] > 2 / trace_count**0.5)
    )
    return np.where(
        peak.any(axis=1), np.asarray(velocities_m_per_s)[peak.argmax(axis=1) + 1], np.nan
    )


def ridge_deviations(
    energies: np.ndarray,
    velocities_m_per_s: np.ndarray,
    trace_count: int,
    true_velocities_m_per_s: np.ndarray,
) -> np.ndarray:
    """How far (a fraction of the truth) the ridge of the image `energies` of `trace_count`
    traces is from `true_velocities_m_per_s` (m/s, NaN where there is none to compare) at each
    frequency that holds one; NaN where the image holds no ridge."""
    held = np.isfinite(true_velocities_m_per_s)
    slowest_m_per_s = slowest_peaks_m_per_s(energies, velocities_m_per_s, trace_count)
    return np.abs(slowest_m_per_s[held] / true_velocities_m_per_s[held] - 1)


def ridge_error(
    energies: np.ndarray,
    velocities_m_per_s: np.ndarray,
    trace_count: int,
    true_velocities_m_per_s: np.ndarray,
    tolerance: float,
) -> float:
    """The fraction of the frequencies where `true_velocities_m_per_s` (m/s, NaN elsewhere) hold at
    which the image `energies` (frequencies, `velocities_m_per_s`) of `trace_count` traces misses
    it: its slowest interior peak along velocity above the noise floor 2/√trace_count, a person's
    mode 0 there, more than `tolerance` (a fraction) off the truth or none (the yardstick's ridge
    error)."""
    deviations = ridge_deviations(
        energies, velocities_m_per_s, trace_count, true_velocities_m_per_s
    )
    return float(1.0 - (deviations <= tolerance).mean())
