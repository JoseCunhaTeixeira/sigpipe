"""A grid (VelocityGrid) read as a raster: its cells filled where a column holds none
(`filled_cells`), the cell at any point (`cell_properties`) and the lowest elevation at which its
cells change (`deepest_change`). A cell holds the ground from its elevation (its top) down one step:
the first of a column reaches up to the ground."""

import numpy as np

from sigpipe.objects.grounds.velocity_model import PROPERTY_MARGIN_FRACTION, VelocityGrid, steps_at


def filled_cells(grid: VelocityGrid) -> np.ndarray:
    """The grid's cells (3, positions, elevations: shear and compressional velocities and
    density), a cell outside its column's ground and floor, or empty, that of the nearest cell
    of its column above it (below the ground's first, the first below); ValueError where the grid
    holds no compressional velocities or densities, or a column holds no cell."""
    if grid.compressional_velocities_m_per_s is None or grid.densities_kg_per_m3 is None:
        raise ValueError(
            "A full-wave mesh reads a grid of shear and compressional velocities and densities"
        )
    cells = np.stack(
        (
            grid.shear_velocities_m_per_s,
            grid.compressional_velocities_m_per_s,
            grid.densities_kg_per_m3,
        )
    ).astype(float)
    cells[:, grid.outside()] = np.nan
    held = np.isfinite(cells[0])
    if not held.any(axis=1).all():
        raise ValueError("The grid holds a column of no cell")
    rows = np.arange(cells.shape[2])
    above = np.maximum.accumulate(np.where(held, rows, -1), axis=1)
    below = np.flip(np.minimum.accumulate(np.flip(np.where(held, rows, rows.size), 1), 1), 1)
    nearest = np.where(above >= 0, above, np.minimum(below, rows.size - 1))
    return np.take_along_axis(cells, nearest[None], axis=2)


def deepest_change(grid: VelocityGrid) -> float:
    """The lowest elevation (m) at which a cell of `grid` differs from the one above it (by more
    than PROPERTY_MARGIN_FRACTION); the ground's lowest elevation where none does."""
    cells = filled_cells(grid)
    same = np.isclose(cells[:, :, 1:], cells[:, :, :-1], rtol=PROPERTY_MARGIN_FRACTION, atol=0.0)
    changes = (~same).any(axis=(0, 1))  # per elevation below the first
    deepest_m = float(grid.ground_elevations_m.min())
    if changes.any():
        deepest_m = min(deepest_m, float(grid.elevations_m[1:][changes].min()))
    return deepest_m


def cell_properties(grid: VelocityGrid, points_m: np.ndarray) -> np.ndarray:
    """The shear and compressional velocities (m/s) and the density (kg/m³) of the cell of `grid`
    that holds each of `points_m` (n, 2: x along the profile, elevation; m): (3, n). The cell is
    the nearest column's (the first of a tie) whose top is the first at or above the point, the
    column's first cell above the ground and its last below the floor."""
    cells = filled_cells(grid)
    order = np.argsort(grid.positions_m, kind="stable")
    positions_m = grid.positions_m[order]
    x_m, z_m = points_m.T
    above = np.clip(np.searchsorted(positions_m, x_m), 1, max(positions_m.size - 1, 1))
    left = np.maximum(above - 1, 0)
    right = np.minimum(above, positions_m.size - 1)
    columns = order[np.where(x_m - positions_m[left] <= positions_m[right] - x_m, left, right)]
    step_m = float(grid.elevations_m[0] - grid.elevations_m[1])
    rows = np.clip(
        steps_at(grid.elevations_m[0] - z_m, step_m),
        0,
        grid.elevations_m.size - 1,
    )
    return cells[:, columns, rows]
