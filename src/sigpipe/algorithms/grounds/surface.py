"""A ground's surface: the place on it at a position along the line."""

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.ground import Ground


def surface_coordinate(ground: Ground, position_m: float) -> Coordinate:
    """The place on `ground`'s surface at `position_m` (m along the line)."""
    return Coordinate(x_m=position_m, y_m=0.0, z_m=ground.column(position_m).position.z_m)
