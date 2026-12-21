"""A drawing (sigpipe.objects.grounds.drawing's Drawing) as a ground: its picture's grid and its
exact columns (a DrawnGround)."""

from pathlib import Path

import numpy as np

from sigpipe.algorithms.grounds.drawing.columns import column_positions_m, drawn_columns
from sigpipe.algorithms.grounds.drawing.picture import (
    background_cells,
    background_ground,
    cells_grid,
    painted,
)
from sigpipe.objects.grounds.drawing import Drawing, DrawnGround
from sigpipe.objects.grounds.velocity_model import VelocityGrid, VelocitySection


def drawn_ground(drawing: Drawing, folder: Path) -> DrawnGround:
    """`drawing` as a ground: the grid it paints (cells_grid's refusal) and its columns, every
    one of column_positions_m's exact (drawn_columns'), its background's file read in `folder`."""
    background = background_ground(drawing, folder)
    return painted_ground(
        drawing, background, painted(drawing, background_cells(drawing, background))
    )


def painted_ground(
    drawing: Drawing, background: VelocityGrid | VelocitySection | None, cells: np.ndarray
) -> DrawnGround:
    """`drawing` as a ground from its `cells` already painted (painted's) over its `background`
    (background_ground's): drawn_ground's, for one who checked the cells first (empty_cells)."""
    grid = cells_grid(drawing, cells)
    positions_m = column_positions_m(drawing)
    backgrounds = [None if background is None else background.column(x_m) for x_m in positions_m.tolist()]  # fmt: skip
    columns = drawn_columns(drawing, positions_m, backgrounds)
    return DrawnGround(drawing=drawing, grid=grid, columns=VelocitySection(models=columns))
