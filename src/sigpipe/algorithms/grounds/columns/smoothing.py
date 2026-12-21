"""A column smoothed with depth: its layers' values continuous down it, their boundaries
softened to the average of the two layers, interpolated by a shape-preserving PCHIP spline (within
the local values' range: unlike a natural cubic spline, it cannot ring past nearby points on
sharp, close contrasts)."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from sigpipe.objects.coordinate import POSITION_MARGIN_M
from sigpipe.objects.grounds.velocity_model import VelocityModel, cell_count


def smoothed_column(
    column: VelocityModel, depth_step_m: float, max_depth_m: float
) -> VelocityModel:
    """`column` as layers `depth_step_m` (m) thick: its values from its surface to its last
    layer's middle, carried flat from there down to `max_depth_m` (m) when shallower. Its half-space
    must be drawn (a thickness above 0): its middle is one of the points they pass through."""
    if column.thicknesses_m[-1] <= 0:
        raise ValueError("a column is smoothed with its half-space drawn (a thickness above 0)")
    depths_m = _transition_depths(column)
    layers = {
        "shear_velocities_m_per_s": column.shear_velocities_m_per_s,
        "compressional_velocities_m_per_s": column.compressional_velocities_m_per_s,
        "densities_kg_per_m3": column.densities_kg_per_m3,
        "shear_velocity_stds_m_per_s": column.shear_velocity_stds_m_per_s,
    }
    transitions = {
        name: _transition_values(column, values)
        for name, values in layers.items()
        if values is not None
    }
    if depths_m[-1] < max_depth_m - POSITION_MARGIN_M:
        steps_m = np.arange(depths_m[-1] + depth_step_m, max_depth_m, depth_step_m)
        # The steps short of the bottom by more than float noise, then the bottom, once.
        extra_depths_m = np.append(steps_m[steps_m < max_depth_m - POSITION_MARGIN_M], max_depth_m)
        depths_m = np.concatenate((depths_m, extra_depths_m))
        transitions = {
            name: np.concatenate((values, np.full(extra_depths_m.size, values[-1])))
            for name, values in transitions.items()
        }
    # The cells from the surface down to the bottom, counted with a margin (not np.arange's
    # floats, which may take one past it).
    smooth_depths_m = depths_m[0] + depth_step_m * np.arange(
        cell_count(depths_m[-1] - depths_m[0], depth_step_m)
    )
    return VelocityModel(
        thicknesses_m=np.full(smooth_depths_m.size, depth_step_m),
        position=column.position,
        **{
            name: PchipInterpolator(depths_m, values)(smooth_depths_m)
            for name, values in transitions.items()
        },
    )


def _transition_depths(column: VelocityModel) -> np.ndarray:
    """The depths of the layers' middles and of the midpoints of their boundaries, from the
    surface down."""
    depths_m = [0.0]
    for i, thickness_m in enumerate(column.thicknesses_m.tolist()):
        depths_m.append(depths_m[-1] + thickness_m / 2)
        if i == column.layer_count - 1:
            break
        depths_m.append(depths_m[-1] + thickness_m / 2)
    return np.array(depths_m)


def _transition_values(column: VelocityModel, values: np.ndarray) -> np.ndarray:
    """`values` at the layers' middles, each boundary the average of its two layers."""
    listed = values.tolist()
    transitions = [listed[0]]
    for i in range(column.layer_count):
        transitions.append(listed[i])
        if i == column.layer_count - 1:
            break
        transitions.append((listed[i] + listed[i + 1]) / 2)
    return np.array(transitions)
