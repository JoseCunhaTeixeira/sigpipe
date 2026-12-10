"""A free layering's bounds left out, found from the picks."""

import numpy as np

from sigpipe.objects.inversion.inversion import (
    FASTEST_PICK_FACTOR,
    LONGEST_WAVELENGTH_DIVISOR,
    SHORTEST_WAVELENGTH_DIVISOR,
    SLOWEST_PICK_FRACTION,
    FreeLayers,
)

# Picks too few or too alike still leave a space to sample: the deepest interface at least this
# many times the shallowest, the least Vs at least 1 m/s, the greatest 1 m/s above it.
DEPTH_SPAN_FACTOR = 1.5


def resolve_free_layers(
    layers: FreeLayers, frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray
) -> FreeLayers:
    """`layers` with each bound it leaves out found from the picks of every curve (frequencies Hz,
    velocities m/s): its Vs from SLOWEST_PICK_FRACTION of the slowest pick to FASTEST_PICK_FACTOR
    times the fastest (to the m/s), its interfaces from the shortest wavelength over
    SHORTEST_WAVELENGTH_DIVISOR to the longest over LONGEST_WAVELENGTH_DIVISOR (to the cm)."""
    wavelengths_m = velocities_m_per_s / frequencies_hz
    min_shear_velocity_m_per_s = (
        layers.min_shear_velocity_m_per_s
        if layers.min_shear_velocity_m_per_s is not None
        else round(SLOWEST_PICK_FRACTION * float(np.min(velocities_m_per_s)))
    )
    max_shear_velocity_m_per_s = (
        layers.max_shear_velocity_m_per_s
        if layers.max_shear_velocity_m_per_s is not None
        else round(FASTEST_PICK_FACTOR * float(np.max(velocities_m_per_s)))
    )
    min_depth_m = (
        layers.min_depth_m
        if layers.min_depth_m is not None
        else round(float(np.min(wavelengths_m)) / SHORTEST_WAVELENGTH_DIVISOR, 2)
    )
    max_depth_m = (
        layers.max_depth_m
        if layers.max_depth_m is not None
        else round(float(np.max(wavelengths_m)) / LONGEST_WAVELENGTH_DIVISOR, 2)
    )
    return layers.replace(
        min_shear_velocity_m_per_s=max(1.0, min_shear_velocity_m_per_s),
        max_shear_velocity_m_per_s=max(
            max_shear_velocity_m_per_s, min_shear_velocity_m_per_s + 1.0
        ),
        min_depth_m=min_depth_m,
        max_depth_m=max(max_depth_m, DEPTH_SPAN_FACTOR * min_depth_m),
    )
