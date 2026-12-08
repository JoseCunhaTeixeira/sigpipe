"""The tests' grounds: a column of elastic layers written as tuples at a position along a line
(layered), a column of shear velocities whose compressional ones follow by a ratio and whose
densities are not known, as the inversion's (ratio_column), a column's layers back as tuples
(layers_of), a line whose ground varies over a
span (varying), and two columns of three layers, a soft and a stiff one, as given and as a grid's
columns give them back (SOFT, STIFF; SOFT_ON_GRID, STIFF_ON_GRID), the grounds that change
abruptly along a line (ABRUPT_GROUNDS) and the substratum of the bundled Silex model's soil columns
(SUBSTRATUM)."""

import numpy as np

from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.ground import AnyGround, LateralChange, LineGround, Variation
from sigpipe.objects.grounds.velocity_model import (
    HALF_SPACE_THICKNESS_M,
    VelocityModel,
    VelocitySection,
)

# The substratum of the bundled Grand Est Silex model's soil columns: 5 m at a Vs of 1_000 m/s over a
# half-space at 2_000 m/s (not drawn), its spread not known; at the origin, the column it lies under
# placing it.
SUBSTRATUM = VelocityModel(
    thicknesses_m=np.array([5.0, 0.0]),
    shear_velocities_m_per_s=np.array([1_000.0, 2_000.0]),
    compressional_velocities_m_per_s=np.array([2_000.0, 4_000.0]),
    densities_kg_per_m3=np.array([2_000.0, 2_500.0]),
    position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
)

# A column's thicknesses, shear and compressional velocities and densities.
type Layers = tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]


def layered(
    thicknesses_m: tuple[float, ...] | np.ndarray,
    shear_velocities_m_per_s: tuple[float, ...] | np.ndarray,
    compressional_velocities_m_per_s: tuple[float, ...] | np.ndarray,
    densities_kg_per_m3: tuple[float, ...] | np.ndarray | None,
    position_m: float = 0.0,
) -> VelocityModel:
    """A column of these layers (the half-space last; densities None when not known) at
    `position_m` (m along a line), at elevation 0, with no spread."""
    return VelocityModel(
        thicknesses_m=np.array(thicknesses_m, dtype=float),
        shear_velocities_m_per_s=np.array(shear_velocities_m_per_s, dtype=float),
        compressional_velocities_m_per_s=np.array(compressional_velocities_m_per_s, dtype=float),
        densities_kg_per_m3=None
        if densities_kg_per_m3 is None
        else np.array(densities_kg_per_m3, dtype=float),
        shear_velocity_stds_m_per_s=np.zeros(len(thicknesses_m)),
        position=Coordinate(x_m=position_m, y_m=0.0, z_m=0.0),
    )


def ratio_column(
    thicknesses_m: tuple[float, ...] | np.ndarray,
    shear_velocities_m_per_s: tuple[float, ...] | np.ndarray,
    compressional_to_shear_ratio: float,
    *,
    position: Coordinate,
) -> VelocityModel:
    """A column of these layers (the half-space last) under `position`, its compressional
    velocities `compressional_to_shear_ratio` times its shear velocities, its densities not known,
    with no spread: an inversion's."""
    shear_velocities_m_per_s = np.array(shear_velocities_m_per_s, dtype=float)
    return VelocityModel(
        thicknesses_m=np.array(thicknesses_m, dtype=float),
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        compressional_velocities_m_per_s=compressional_to_shear_ratio * shear_velocities_m_per_s,
        position=position,
    )


def layers_of(column: VelocityModel) -> Layers:
    """`column`'s thicknesses, shear and compressional velocities and densities, as tuples."""
    assert column.densities_kg_per_m3 is not None  # the tests' columns hold theirs
    return (
        tuple(column.thicknesses_m.tolist()),
        tuple(column.shear_velocities_m_per_s.tolist()),
        tuple(column.compressional_velocities_m_per_s.tolist()),
        tuple(column.densities_kg_per_m3.tolist()),
    )


def varying(ground: VelocityModel, span_m: tuple[float, float]) -> LineGround:
    """A line whose `ground` varies over `span_m` (m), the same beyond: each layer's thickness and
    velocities within e^±0.2 of its own, over wavelengths of 13 to 40 m."""
    curves = tuple(
        (0.2, ((13.0 + 9.0 * i, 0.7 * i, 0.6), (40.0, 1.3 + i, 0.4)))
        for i in range(ground.layer_count)
    )
    variation = Variation(span_m=span_m, thickness_curves=curves[:-1], velocity_curves=curves)
    return LineGround(
        change=LateralChange.VARYING,
        left=ground,
        right=ground,
        change_start_m=span_m[0],
        change_end_m=span_m[1],
        variation=variation,
    )


SOFT = layered((2.0, 4.0, 10.0), (150.0, 250.0, 600.0), (400.0, 600.0, 1_400.0), (1_700.0, 1_800.0, 2_000.0))  # fmt: skip
STIFF = layered((3.0, 5.0, 10.0), (300.0, 450.0, 900.0), (700.0, 1_000.0, 1_900.0), (1_800.0, 1_900.0, 2_100.0))  # fmt: skip
# The same grounds as a grid's columns give them back: their half-space HALF_SPACE_THICKNESS_M
# thick.
SOFT_ON_GRID = SOFT.replace(thicknesses_m=np.array([2.0, 4.0, HALF_SPACE_THICKNESS_M]))
STIFF_ON_GRID = STIFF.replace(thicknesses_m=np.array([3.0, 5.0, HALF_SPACE_THICKNESS_M]))

# Grounds that change abruptly along a line, by what they are: a fault, a channel, a grid whose
# columns differ and a section whose surface is not level (its two columns alike, one a metre
# lower).
ABRUPT_GROUNDS: dict[str, AnyGround] = {
    "a fault": LineGround(
        change=LateralChange.FAULT, left=SOFT, right=STIFF, change_start_m=10.0, change_end_m=10.0
    ),
    "a channel": LineGround(
        change=LateralChange.CHANNEL, left=SOFT, right=STIFF, change_start_m=10.0, change_end_m=20.0
    ),
    "a grid of columns that differ": ground_grid(
        VelocitySection(
            models=(SOFT, STIFF.replace(position=Coordinate(x_m=10.0, y_m=0.0, z_m=0.0)))
        ),
        np.arange(11.0),
        0.5,
        10.0,
    ),
    "a surface that is not level": VelocitySection(
        models=(SOFT, SOFT.replace(position=Coordinate(x_m=10.0, y_m=0.0, z_m=-1.0)))
    ),
}
