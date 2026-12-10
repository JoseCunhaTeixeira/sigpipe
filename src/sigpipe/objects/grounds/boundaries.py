"""What a full-wave mesh follows of a ground over a span of a line: the ground's surface and the
boundaries inside it, as curves (BoundaryCurve, Boundaries), in m along the line and elevation, as
sigpipe.algorithms.grounds.regions gives them."""

from typing import Annotated

from sigpipe.objects.model import Array, Model, array_schema


class BoundaryCurve(Model):
    """A line through `points_m` (n, 2: x along the line, elevation; m), straight between its
    points or `smooth` (a spline through them), open or `closed` (its last point joined to its
    first)."""

    points_m: Annotated[Array, array_schema(2)]
    smooth: bool = False
    closed: bool = False


class Boundaries(Model):
    """The ground's boundaries over a span, which a mesh of it follows:

    - `surface`, from the span's start to its end: a cliff is a vertical piece of it;
    - `curves`, every boundary inside the ground that parts its regions, from one side of the
      span to the other where it crosses it, closed where it encloses one;
    - `verticals_m` (v, 2: x, elevation): lines straight down from their top elevation (on the
      surface) to the bottom of the ground, where it changes across them (a fault, a channel's
      sides, a step between a section's columns);
    - `deepest_elevation_m`: the lowest elevation at which the ground changes, whether a mesh
      follows it or not (a grid's lowest change of value)."""

    surface: BoundaryCurve
    curves: tuple[BoundaryCurve, ...]
    verticals_m: Annotated[Array, array_schema(2)]
    deepest_elevation_m: float
