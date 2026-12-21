"""What a full-wave mesh follows of a ground over a span of a profile: the ground's surface and the
interfaces inside it (Boundary, Boundaries), in m along the profile and elevation, as
sigpipe.algorithms.grounds.regions gives them; and what one sees of a drawing's interfaces
(VisiblePieces, sigpipe.algorithms.grounds.drawing.pieces')."""

from typing import Annotated

from sigpipe.objects.model import Array, Model, array_schema

# Two vertices of a line this close (m) are one, and a vertex this close to the straight line
# between its neighbours is on it; two of a section's columns whose depths and elevations differ by
# less are one ground: what a mesh keeps apart is more than the kernel that cuts it tells apart.
VERTEX_TOLERANCE_M = 1e-6


class Boundary(Model):
    """A line through `points_m` (n, 2: x along the profile, elevation; m), straight between its
    points or `smooth` (a spline through them), open or `closed` (its last point joined to its
    first)."""

    points_m: Annotated[Array, array_schema(2)]
    smooth: bool = False
    closed: bool = False


class Boundaries(Model):
    """The ground's boundaries over a span, which a mesh of it follows:

    - `surface`, from the span's start to its end: a cliff is a vertical piece of it;
    - `interfaces`, every boundary inside the ground that parts its regions, from one side of the
      span to the other where it crosses it, closed where it encloses one;
    - `verticals_m` (v, 2: x, elevation): lines straight down from their top elevation (on the
      surface) to the bottom of the ground, where it changes across them (a fault, a channel's
      sides, a step between a section's columns);
    - `deepest_elevation_m`: the lowest elevation at which the ground changes, whether a mesh
      follows it or not (a grid's lowest change of value)."""

    surface: Boundary
    interfaces: tuple[Boundary, ...]
    verticals_m: Annotated[Array, array_schema(2)]
    deepest_elevation_m: float


class VisiblePieces(Model):
    """What one sees of a drawing's interfaces, each as pieces:

    - `surface`, whole, from the drawing's span's start to its end;
    - `interfaces` and `shapes`: each interface's pieces, each shape's (a shape's whole outline
      one closed piece), the points where a piece ends on another interface points of both;
    - `bottom`: the stretches of the model's bottom where a shape holds it;
    - `start_elevations_m`, `end_elevations_m`: from the top, where pieces end on the model's
      start and end sides (and the bottom's corner a stretch reaches), what lies there going on
      past them."""

    surface: Boundary
    interfaces: tuple[tuple[Boundary, ...], ...]
    shapes: tuple[tuple[Boundary, ...], ...]
    bottom: tuple[Boundary, ...]
    start_elevations_m: tuple[float, ...]
    end_elevations_m: tuple[float, ...]
