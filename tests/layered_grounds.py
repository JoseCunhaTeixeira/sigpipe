"""The tests' grounds: a column of elastic layers written as tuples at a position along a line
(layered), a column of shear velocities whose compressional ones follow by a ratio and whose
densities are not known, as the inversion's (ratio_column), a column's layers back as tuples
(layers_of), a line whose ground varies over a
span (varying), and two columns of three layers, a soft and a stiff one, as given and as a grid's
columns give them back (SOFT, STIFF; SOFT_ON_GRID, STIFF_ON_GRID)."""

import numpy as np

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.ground import LateralChange, LineGround, Variation
from sigpipe.objects.grounds.velocity_model import HALF_SPACE_THICKNESS, VelocityModel

# A column's thicknesses, shear and compressional velocities and densities.
type Layers = tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]


def layered(
    thicknesses: tuple[float, ...] | np.ndarray,
    shear_velocities: tuple[float, ...] | np.ndarray,
    compressional_velocities: tuple[float, ...] | np.ndarray,
    densities: tuple[float, ...] | np.ndarray | None,
    position: float = 0.0,
) -> VelocityModel:
    """A column of these layers (the half-space last; densities None when not known) at
    `position` (m along a line), at elevation 0, with no spread."""
    return VelocityModel(
        thicknesses=np.array(thicknesses, dtype=float),
        shear_velocities=np.array(shear_velocities, dtype=float),
        compressional_velocities=np.array(compressional_velocities, dtype=float),
        densities=None if densities is None else np.array(densities, dtype=float),
        shear_velocity_stds=np.zeros(len(thicknesses)),
        position=Coordinate(x=position, y=0.0, z=0.0),
    )


def ratio_column(
    thicknesses: tuple[float, ...] | np.ndarray,
    shear_velocities: tuple[float, ...] | np.ndarray,
    compressional_to_shear_ratio: float,
    *,
    position: Coordinate,
) -> VelocityModel:
    """A column of these layers (the half-space last) under `position`, its compressional
    velocities `compressional_to_shear_ratio` times its shear velocities, its densities not known,
    with no spread: an inversion's."""
    shear_velocities = np.array(shear_velocities, dtype=float)
    return VelocityModel(
        thicknesses=np.array(thicknesses, dtype=float),
        shear_velocities=shear_velocities,
        compressional_velocities=compressional_to_shear_ratio * shear_velocities,
        position=position,
    )


def layers_of(column: VelocityModel) -> Layers:
    """`column`'s thicknesses, shear and compressional velocities and densities, as tuples."""
    assert column.densities is not None  # the tests' columns hold theirs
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


SOFT = layered((2.0, 4.0, 10.0), (150.0, 250.0, 600.0), (400.0, 600.0, 1_400.0), (1_700.0, 1_800.0, 2_000.0))  # fmt: skip
STIFF = layered((3.0, 5.0, 10.0), (300.0, 450.0, 900.0), (700.0, 1_000.0, 1_900.0), (1_800.0, 1_900.0, 2_100.0))  # fmt: skip
# The same grounds as a grid's columns give them back: their half-space HALF_SPACE_THICKNESS thick.
SOFT_ON_GRID = SOFT.replace(thicknesses=np.array([2.0, 4.0, HALF_SPACE_THICKNESS]))
STIFF_ON_GRID = STIFF.replace(thicknesses=np.array([3.0, 5.0, HALF_SPACE_THICKNESS]))
