"""A drawing's picture (sigpipe.objects.grounds.drawing's Drawing): its grid of cells, as sigpipe's
ground_grid's (each sample holds the cell under it).

- What holds a point: the first shape holding it, else the layer it lies in (under as many
  interfaces as lie at or above it: a point on an interface lies under it), else the background.
- A cell is its centre's: an elastic material's values, a soil's (columns.soil_values: its column's
  rock physics), the background's cell there. One whose top lies above the surface is air (NaN);
  one under it that nothing holds is empty, and a drawing with an empty cell gives no grid. The
  grid's ground is the surface's elevation at each of its positions.
- The water table lies under the surface and is no steeper than MAX_WATER_TABLE_SLOPE_RATIO
  anywhere (the rock physics takes each column hydrostatic, as a gently sloping table is)."""

from pathlib import Path

import numpy as np

from sigpipe.algorithms.grounds.drawing.columns import (
    BACKGROUND,
    owner_materials,
    soil_values,
    water_table_needed,
)
from sigpipe.algorithms.grounds.drawing.interfaces import (
    axes,
    drawn_points_m,
    holds_points,
    interface_depths_m,
    surface_depths_m,
)
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.objects.grounds.drawing import Drawing
from sigpipe.objects.grounds.petro_model import Soil
from sigpipe.objects.grounds.velocity_model import Elastic, VelocityGrid, VelocitySection

# The water table's steepest slope (1 in 4).
MAX_WATER_TABLE_SLOPE_RATIO = 0.25
# A slope this much over MAX_WATER_TABLE_SLOPE_RATIO is still drawn: its float error.
WATER_TABLE_SLOPE_MARGIN = 1e-9


def background_ground(drawing: Drawing, folder: Path) -> VelocityGrid | VelocitySection | None:
    """The drawing's background, its file read in `folder` where its path is relative; None
    without one."""
    file = drawing.background
    if file is None:
        return None
    return file.replace(path=(folder / file.path).resolve()).read()


def background_cells(
    drawing: Drawing, ground: VelocityGrid | VelocitySection | None
) -> np.ndarray | None:
    """The background `ground` (background_ground's) on the drawing's grid, as painted's cells;
    None without one. ValueError for a background without densities: the cells' waves follow
    them."""
    if ground is None:
        return None
    positions_m, _ = axes(drawing)
    grid = ground_grid(ground, positions_m, drawing.cell_m[1], drawing.depth_m)
    assert grid.compressional_velocities_m_per_s is not None  # ground_grid samples them
    if grid.densities_kg_per_m3 is None:
        raise ValueError("the background holds no densities, and the cells need them")
    return np.stack(
        (
            grid.shear_velocities_m_per_s,
            grid.compressional_velocities_m_per_s,
            grid.densities_kg_per_m3,
        )
    )


def owners(drawing: Drawing, positions_m: np.ndarray, depths_m: np.ndarray) -> np.ndarray:
    """What holds each point at `positions_m` (m along the line) and `depths_m` (m down; the two
    broadcast together), in the model's frame (the module says how): the shape's index, else the
    number of shapes plus the layer's, else the background's (columns.BACKGROUND)."""
    x_m, z_m = np.broadcast_arrays(np.asarray(positions_m, float), np.asarray(depths_m, float))
    if drawing.background is not None:
        found = np.full(x_m.shape, BACKGROUND)
    else:
        unique_m, column_of = np.unique(x_m, return_inverse=True)
        interfaces_m = interface_depths_m(drawing, unique_m)[:, column_of.reshape(x_m.shape)]
        found = len(drawing.shapes) + (interfaces_m <= z_m).sum(axis=0)
    for index in reversed(range(len(drawing.shapes))):  # the first shape on top
        found[holds_points(drawing.shapes[index], drawing, x_m, z_m)] = index
    return found


def cell_owners(drawing: Drawing) -> np.ndarray:
    """What holds each cell of the drawing's grid (positions, elevations): owners' at its centre."""
    positions_m, elevations_m = axes(drawing)
    return owners(drawing, positions_m[:, None], (drawing.cell_m[1] / 2 - elevations_m)[None, :])


def painted(drawing: Drawing, under: np.ndarray | None) -> np.ndarray:
    """The drawing's cells (3, positions, elevations: each sample's shear and compressional
    velocities and density): its centre's (the module says how), `under`'s (background_cells';
    None: no background) where the background holds it, NaN above the surface and in the soils
    while the drawing has no water table (not known yet: water_table_needed). ValueError where the
    water table is too steep or not under the surface (check_water_table)."""
    check_water_table(drawing)
    positions_m, elevations_m = axes(drawing)
    centers_m = drawing.cell_m[1] / 2 - elevations_m
    cells = (
        np.full((3, positions_m.size, elevations_m.size), np.nan) if under is None else under.copy()
    )
    owner = cell_owners(drawing)
    soil = np.zeros(owner.shape, dtype=bool)
    for index, material in enumerate(owner_materials(drawing)):
        match material:
            case Elastic():
                cells[:, owner == index] = [
                    [material.shear_velocity_m_per_s],
                    [material.compressional_velocity_m_per_s],
                    [material.density_kg_per_m3],
                ]
            case Soil():
                soil |= owner == index
    if drawing.water_table is None:
        cells[:, soil] = np.nan
    elif soil.any():
        x_m, z_m = np.broadcast_arrays(positions_m[:, None], centers_m[None, :])
        cells[:, soil] = soil_values(drawing, x_m[soil], z_m[soil])
    cells[:, _air(drawing)] = np.nan
    return cells


def check_water_table(drawing: Drawing) -> None:
    """ValueError where the water table of `drawing` slopes more than MAX_WATER_TABLE_SLOPE_RATIO
    (the rock physics takes each column hydrostatic, as a gently sloping table is) or is not under
    the surface; nothing where it has none."""
    if drawing.water_table is None:
        return
    positions_m, depths_m = drawn_points_m(drawing.water_table, drawing).T
    slopes = np.abs(np.diff(depths_m) / np.diff(positions_m))
    steepest = int(np.argmax(slopes))
    if slopes[steepest] > MAX_WATER_TABLE_SLOPE_RATIO + WATER_TABLE_SLOPE_MARGIN:
        raise ValueError(
            f"A water table slopes 1 in 4 at most (the rock physics takes each column "
            f"hydrostatic, as a gently sloping table is), got {slopes[steepest]:.2g} at "
            f"x = {positions_m[steepest]:g} m"
        )
    if (above := np.flatnonzero(depths_m <= surface_depths_m(drawing, positions_m))).size:
        raise ValueError(
            f"The water table must lie under the surface, got it at or above it at "
            f"x = {positions_m[above[0]]:g} m"
        )


def empty_cells(drawing: Drawing, cells: np.ndarray) -> str | None:
    """What `cells` (painted's) leave empty under the surface: the soils' while the drawing has no
    water table (water_table_needed's sentence), else the cells nothing holds, their count and
    extent; None where none is."""
    if (needed := water_table_needed(drawing)) is not None:
        return needed
    empty = np.isnan(cells[0]) & ~_air(drawing)
    if not empty.any():
        return None
    positions_m, elevations_m = axes(drawing)
    across, down = np.nonzero(empty)
    empty_positions_m, empty_depths_m = positions_m[across], -elevations_m[down]
    return (
        f"{int(empty.sum()):_} cells hold no ground (x {empty_positions_m.min():g} to "
        f"{empty_positions_m.max():g} m, depth {empty_depths_m.min():g} to "
        f"{empty_depths_m.max():g} m): the background holds none there; a shape over them fills "
        f"them"
    )


def cells_grid(drawing: Drawing, cells: np.ndarray) -> VelocityGrid:
    """`cells` (painted's) as the drawing's grid, as sigpipe's ground_grid makes a ground's, with
    no spread (None: a truth has none). ValueError where a cell is empty (empty_cells)."""
    if (empty := empty_cells(drawing, cells)) is not None:
        raise ValueError(empty)
    positions_m, elevations_m = axes(drawing)
    shear_velocities_m_per_s, compressional_velocities_m_per_s, densities_kg_per_m3 = cells
    return VelocityGrid(
        positions_m=positions_m,
        elevations_m=elevations_m,
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        ground_elevations_m=0.0 - surface_depths_m(drawing, positions_m),
        floor_elevations_m=np.full(positions_m.size, elevations_m[-1]),
        compressional_velocities_m_per_s=compressional_velocities_m_per_s,
        densities_kg_per_m3=densities_kg_per_m3,
    )


def _air(drawing: Drawing) -> np.ndarray:
    """Whether each sample of the drawing's grid (positions, elevations) lies above its surface
    (a sample on it holds ground)."""
    positions_m, elevations_m = axes(drawing)
    return -elevations_m[None, :] < surface_depths_m(drawing, positions_m)[:, None]
