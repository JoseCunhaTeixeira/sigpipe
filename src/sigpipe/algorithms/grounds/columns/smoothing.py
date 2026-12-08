"""A column smoothed with depth: its layers' values a continuous profile, their boundaries
softened to the average of the two layers, interpolated by a shape-preserving PCHIP spline (within
the local values' range: unlike a natural cubic spline, it cannot ring past nearby points on
sharp, close contrasts)."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from sigpipe.objects.grounds.velocity_model import VelocityModel


def smoothed_column(column: VelocityModel, depth_step: float, max_depth: float) -> VelocityModel:
    """`column` as layers `depth_step` (m) thick: its profile from its surface to its last
    layer's middle, carried flat from there down to `max_depth` (m) when shallower. Its half-space
    must be drawn (a thickness above 0): its middle is one of the profile's points."""
    if column.thicknesses[-1] == 0:
        raise ValueError("a column is smoothed with its half-space drawn (a thickness above 0)")
    depths = _transition_depths(column)
    layers = {
        "shear_velocities": column.shear_velocities,
        "compressional_velocities": column.compressional_velocities,
        "densities": column.densities,
        "shear_velocity_stds": column.shear_velocity_stds,
    }
    profiles = {
        name: _transition_values(column, values)
        for name, values in layers.items()
        if values is not None
    }
    if depths[-1] < max_depth:
        extra_depths = np.append(
            np.arange(depths[-1] + depth_step, max_depth, depth_step), max_depth
        )
        depths = np.concatenate((depths, extra_depths))
        profiles = {
            name: np.concatenate((profile, np.full(extra_depths.size, profile[-1])))
            for name, profile in profiles.items()
        }
    smooth_depths = np.arange(depths[0], depths[-1], depth_step)
    return VelocityModel(
        thicknesses=np.full(smooth_depths.size, depth_step),
        position=column.position,
        **{
            name: PchipInterpolator(depths, profile)(smooth_depths)
            for name, profile in profiles.items()
        },
    )


def _transition_depths(column: VelocityModel) -> np.ndarray:
    """The depths of the layers' middles and of the midpoints of their boundaries, from the
    surface down."""
    depths = [0.0]
    for i, thickness in enumerate(column.thicknesses.tolist()):
        depths.append(depths[-1] + thickness / 2)
        if i == column.layer_count - 1:
            break
        depths.append(depths[-1] + thickness / 2)
    return np.array(depths)


def _transition_values(column: VelocityModel, values: np.ndarray) -> np.ndarray:
    """`values` at the layers' middles, each boundary the average of its two layers."""
    listed = values.tolist()
    profile = [listed[0]]
    for i in range(column.layer_count):
        profile.append(listed[i])
        if i == column.layer_count - 1:
            break
        profile.append((listed[i] + listed[i + 1]) / 2)
    return np.array(profile)
