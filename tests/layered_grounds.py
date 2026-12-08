"""The tests' grounds: a column of elastic layers written as tuples at a position along a line
(layered), a column's layers back as tuples (layers_of), and a line whose ground varies over a
span (varying)."""

import numpy as np

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.ground import LateralChange, LineGround, Variation
from sigpipe.objects.grounds.velocity_model import VelocityModel

# A column's thicknesses, shear and compressional velocities and densities.
type Layers = tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]


def layered(
    thicknesses: tuple[float, ...] | np.ndarray,
    shear_velocities: tuple[float, ...] | np.ndarray,
    compressional_velocities: tuple[float, ...] | np.ndarray,
    densities: tuple[float, ...] | np.ndarray,
    position: float = 0.0,
) -> VelocityModel:
    """A column of these layers (the half-space last) at `position` (m along a line), at
    elevation 0, with no spread."""
    return VelocityModel(
        thicknesses=np.array(thicknesses, dtype=float),
        shear_velocities=np.array(shear_velocities, dtype=float),
        compressional_velocities=np.array(compressional_velocities, dtype=float),
        densities=np.array(densities, dtype=float),
        shear_velocity_stds=np.zeros(len(thicknesses)),
        position=Coordinate(x=position, y=0.0, z=0.0),
    )


def layers_of(column: VelocityModel) -> Layers:
    """`column`'s thicknesses, shear and compressional velocities and densities, as tuples."""
    return (
        tuple(column.thicknesses.tolist()),
        tuple(column.shear_velocities.tolist()),
        tuple(column.compressional_velocities.tolist()),
        tuple(column.densities.tolist()),
    )


def varying(ground: VelocityModel, span: tuple[float, float]) -> LineGround:
    """A line whose `ground` varies over `span` (m), the same beyond: each layer's thickness and
    velocities within e^±0.2 of its own, over wavelengths of 13 to 40 m."""
    curves = tuple(
        (0.2, ((13.0 + 9.0 * i, 0.7 * i, 0.6), (40.0, 1.3 + i, 0.4)))
        for i in range(ground.layer_count)
    )
    variation = Variation(span=span, thickness_curves=curves[:-1], velocity_curves=curves)
    return LineGround(
        change=LateralChange.VARYING,
        left=ground,
        right=ground,
        change_start=span[0],
        change_end=span[1],
        variation=variation,
    )
