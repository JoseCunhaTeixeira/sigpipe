"""A drawing (sigpipe.objects.grounds.drawing's Drawing) as a ground: its picture's grid and its
exact columns (a DrawnGround)."""

from pathlib import Path

from sigpipe.algorithms.grounds.drawing.columns import column_positions_m, drawn_column
from sigpipe.algorithms.grounds.drawing.picture import (
    background_cells,
    background_ground,
    cells_grid,
    painted,
)
from sigpipe.objects.grounds.drawing import Drawing, DrawnGround
from sigpipe.objects.grounds.velocity_model import VelocitySection


def drawn_ground(drawing: Drawing, folder: Path) -> DrawnGround:
    """`drawing` as a ground: the grid it paints (cells_grid's refusal) and its columns, every
    one of column_positions_m's exact (drawn_column's), its background's file read in `folder`."""
    background = background_ground(drawing, folder)
    grid = cells_grid(drawing, painted(drawing, background_cells(drawing, background)))
    columns = tuple(
        drawn_column(
            drawing, position_m, None if background is None else background.column(position_m)
        )
        for position_m in column_positions_m(drawing).tolist()
    )
    return DrawnGround(drawing=drawing, grid=grid, columns=VelocitySection(models=columns))
