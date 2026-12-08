"""The place on a ground's surface at a position along the line (surface_coordinate)."""

import numpy as np
import pytest
from layered_grounds import SOFT

from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.algorithms.grounds.surface import surface_coordinate
from sigpipe.objects.coordinate import Coordinate


def test_a_columns_surface_is_its_own_everywhere() -> None:
    raised = SOFT.replace(position=SOFT.position.replace(z_m=0.5))

    assert surface_coordinate(raised, 3.0) == Coordinate(x_m=3.0, y_m=0.0, z_m=0.5)
    assert surface_coordinate(raised, -20.0) == Coordinate(x_m=-20.0, y_m=0.0, z_m=0.5)


def test_a_grids_surface_stands_at_each_position_where_its_columns_put_it() -> None:
    # Two layers under a surface falling a twentieth along the line from 1 m down.
    positions_m = np.arange(-20.0, 41.0)
    grid = ground_grid(SOFT, positions_m, 0.25, 20.0)
    surface_m = -1.0 - 0.05 * positions_m
    shear_velocities_m_per_s = np.where(
        grid.elevations_m[None, :] > surface_m[:, None], np.nan, grid.shear_velocities_m_per_s
    )
    sloping = grid.replace(
        shear_velocities_m_per_s=shear_velocities_m_per_s, ground_elevations_m=surface_m
    )

    for position_m in (-20.0, 0.0, 12.0, 40.0):
        place = surface_coordinate(sloping, position_m)
        assert (place.x_m, place.y_m) == (position_m, 0.0)
        assert place.z_m == pytest.approx(-1.0 - 0.05 * position_m)
