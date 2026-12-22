"""Picking a curve again along it: inside a corridor around its picks, as a lasso drawn along it
picks."""

import numpy as np

from sigpipe.algorithms.dispersion.picking.lasso import pick_lasso
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage


def pick_corridor(
    image: DispersionImage, curve: DispersionCurve, half_width: float
) -> DispersionCurve:
    """`curve`'s mode picked again on `image` as a lasso drawn along it picks (pick_lasso): at
    each frequency, the brightest peak of the image's column within `half_width` times the
    velocity of the curve's picks there (picked_frequencies_hz, picked_velocities_m_per_s, in
    frequency order), from half a column before its first pick to half a column past its last. A
    tracked curve, made smooth by its peaks' neighbours' medians (pick_modes), so follows the
    image's own peaks, its bumps and steps. ValueError for a curve without its picks, and as
    pick_lasso's."""
    if curve.picked_frequencies_hz is None or curve.picked_velocities_m_per_s is None:
        raise ValueError("A corridor runs along a curve's picks: this curve has none.")
    half_column_hz = float(np.min(np.diff(image.frequencies_hz))) / 2
    picked_hz = curve.picked_frequencies_hz.astype(float)
    picked_m_per_s = curve.picked_velocities_m_per_s.astype(float)
    frequencies_hz = np.concatenate(
        [[picked_hz[0] - half_column_hz], picked_hz, [picked_hz[-1] + half_column_hz]]
    )
    velocities_m_per_s = np.concatenate([picked_m_per_s[:1], picked_m_per_s, picked_m_per_s[-1:]])
    upper = [
        (float(frequency_hz), float(velocity_m_per_s) * (1 + half_width))
        for frequency_hz, velocity_m_per_s in zip(frequencies_hz, velocities_m_per_s, strict=True)
    ]
    lower = [
        (float(frequency_hz), float(velocity_m_per_s) * (1 - half_width))
        for frequency_hz, velocity_m_per_s in zip(frequencies_hz, velocities_m_per_s, strict=True)
    ]
    return pick_lasso(image, [*upper, *reversed(lower)], curve.mode)
