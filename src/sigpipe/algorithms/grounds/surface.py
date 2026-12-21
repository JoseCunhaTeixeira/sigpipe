"""A ground's surface: the place at a depth below it at a position along the profile
(coordinate_at_depth), and how deep a place lies below it (depth_below_surface)."""

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.ground import Ground

# A place's depth (m) is rounded to this many decimals: a place set at a depth gives it back,
# whatever the rounding of its elevation.
_DEPTH_DECIMAL_COUNT = 9


def coordinate_at_depth(ground: Ground, position_m: float, depth_m: float) -> Coordinate:
    """The place `depth_m` (m) below `ground`'s surface at `position_m` (m along the profile); 0:
    on it."""
    return Coordinate(x_m=position_m, y_m=0.0, z_m=ground.column(position_m).position.z_m - depth_m)


def depth_below_surface(ground: Ground, place: Coordinate) -> float:
    """How deep (m) `place` lies below `ground`'s surface at its x (0: on it). ValueError where it
    lies above the surface."""
    surface_m = ground.column(place.x_m).position.z_m
    depth_m = round(surface_m - place.z_m, _DEPTH_DECIMAL_COUNT) + 0.0  # no -0.0
    if depth_m < 0:
        raise ValueError(
            f"A place at x = {place.x_m:g} m stands {-depth_m:g} m above the ground's surface "
            f"(its elevation {place.z_m:g} m, the surface's {surface_m:g} m): a shot or a "
            "receiver stands on the surface or below it"
        )
    return depth_m
