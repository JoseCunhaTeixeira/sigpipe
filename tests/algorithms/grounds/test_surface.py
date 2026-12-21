"""The place at a depth below a ground's surface at a position along the profile
(coordinate_at_depth), and how deep a place lies below it (depth_below_surface)."""

import numpy as np
import pytest
from layered_grounds import SOFT

from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.algorithms.grounds.surface import coordinate_at_depth, depth_below_surface
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.velocity_model import VelocityGrid


def _sloping() -> VelocityGrid:
    """Two layers under a surface falling a twentieth along the profile from 1 m down."""
    positions_m = np.arange(-20.0, 41.0)
    grid = ground_grid(SOFT, positions_m, 0.25, 20.0)
    surface_m = -1.0 - 0.05 * positions_m
    shear_velocities_m_per_s = np.where(
        grid.elevations_m[None, :] > surface_m[:, None], np.nan, grid.shear_velocities_m_per_s
    )
    return grid.replace(
        shear_velocities_m_per_s=shear_velocities_m_per_s, ground_elevations_m=surface_m
    )


def test_a_columns_surface_is_its_own_everywhere() -> None:
    raised = SOFT.replace(position=SOFT.position.replace(z_m=0.5))

    assert coordinate_at_depth(raised, 3.0, 0.0) == Coordinate(x_m=3.0, y_m=0.0, z_m=0.5)
    assert coordinate_at_depth(raised, -20.0, 0.0) == Coordinate(x_m=-20.0, y_m=0.0, z_m=0.5)
    assert coordinate_at_depth(raised, 3.0, 2.0) == Coordinate(x_m=3.0, y_m=0.0, z_m=-1.5)


def test_a_grids_surface_stands_at_each_position_where_its_columns_put_it() -> None:
    sloping = _sloping()

    for position_m in (-20.0, 0.0, 12.0, 40.0):
        place = coordinate_at_depth(sloping, position_m, 0.0)
        assert (place.x_m, place.y_m) == (position_m, 0.0)
        assert place.z_m == pytest.approx(-1.0 - 0.05 * position_m)
        buried = coordinate_at_depth(sloping, position_m, 3.5)
        assert buried.z_m == pytest.approx(-1.0 - 0.05 * position_m - 3.5)


@pytest.mark.parametrize("depth_m", [0.0, 0.1, 0.3, 1.7, 12.25])
def test_a_place_set_at_a_depth_gives_it_back(depth_m: float) -> None:
    sloping = _sloping()
    for position_m in (-20.0, 0.37, 12.0, 40.0):
        place = coordinate_at_depth(sloping, position_m, depth_m)
        found_m = depth_below_surface(sloping, place)
        assert found_m == depth_m and str(found_m) == str(depth_m)  # no -0.0


def test_a_place_above_the_surface_is_refused_in_a_sentence() -> None:
    above = Coordinate(x_m=12.0, y_m=0.0, z_m=0.5)
    with pytest.raises(ValueError, match=r"^A place at x = 12 m stands 2.1 m above the ground"):
        depth_below_surface(_sloping(), above)
