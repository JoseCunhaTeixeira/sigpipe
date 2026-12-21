"""A drawing's interfaces as drawn (sigpipe.objects.grounds.drawing's Drawing), which are the
ground's own: each sampled every INTERFACE_SAMPLE_STEP_IN_CELLS of a cell's smaller side through
its points; the depths of the interfaces between layers at any position; where a shape holds a
point and a vertical.

- An interface across the section (between two layers, the surface, the water table) runs from
  the span's start to its end, flat past its points: straight, its polyline; smooth, the monotone
  cubic through them (PCHIP, sampled).
- An interface between two layers lies under the surface and under the one over it: where it is
  drawn higher, on that one (the layer between pinched out).
- A shape's outline, the interface around it, is closed (its first point not repeated): an
  outline's polygon, or the closed centripetal Catmull-Rom spline through its points (sampled); a
  circle's, an ellipse's or a rectangle's, turned by its angle (clockwise as drawn, depth down).
- A shape holds a point where the vertical through it crosses its outline an odd number of times
  at or above it (even-odd): its top and left edges in it, its bottom and right ones not. It counts
  in the model's frame only: past a side it is read at that side from inside the frame (the end
  columns; at the end side, as just before it), and under the model's bottom it holds nothing."""

import math
from itertools import pairwise

import numpy as np
from scipy.interpolate import PchipInterpolator

from sigpipe.objects.grounds.drawing import (
    AnyShape,
    Circle,
    Drawing,
    Ellipse,
    Interface,
    Outline,
    Point,
    Rectangle,
)
from sigpipe.objects.grounds.velocity_model import steps_at

# An interface's samples apart, at most, in cells (the smaller side of one).
INTERFACE_SAMPLE_STEP_IN_CELLS = 0.1
# The crossings of this many of an outline's edges by verticals are found at once, at most.
_CROSSING_BLOCK_SIZE = 1 << 20


def sample_step_m(drawing: Drawing) -> float:
    """The drawing's interfaces' samples apart, at most (m)."""
    return INTERFACE_SAMPLE_STEP_IN_CELLS * min(drawing.cell_m)


def axis_counts(drawing: Drawing) -> tuple[int, int]:
    """How many positions and elevations the drawing's grid has (axes), counted without building
    them: a drawing too big to paint is told so before anything is made."""
    (start_m, end_m), (across_m, down_m) = drawing.span_m, drawing.cell_m
    return int(steps_at(end_m - start_m, across_m)) + 1, round(drawing.depth_m / down_m)


def axes(drawing: Drawing) -> tuple[np.ndarray, np.ndarray]:
    """The positions of the drawing's grid (m: a cell apart from the span's start, to its end at
    most) and its elevations (m: from 0 down, a cell apart, as sigpipe's ground_grid's)."""
    (start_m, _), (across_m, down_m) = drawing.span_m, drawing.cell_m
    position_count, elevation_count = axis_counts(drawing)
    return start_m + across_m * np.arange(position_count), -down_m * np.arange(elevation_count)


def drawn_points_m(item: AnyShape | Interface, drawing: Drawing) -> np.ndarray:
    """`item`'s points as drawn (n, 2: x and depth; m), through its own and sampled every sample
    step at most where it is smooth: an interface across the span (from its start to its end, flat
    past its points; straight, its corners alone), or a shape's outline, closed (its first point
    not repeated)."""
    step_m = sample_step_m(drawing)
    match item:
        case Interface():
            start_m, end_m = drawing.span_m
            given_m = np.array(item.points_m)
            inside_m = given_m[(given_m[:, 0] > start_m) & (given_m[:, 0] < end_m), 0]
            positions_m = np.array([start_m, *inside_m, end_m])
            if item.smooth and len(item.points_m) > 1:
                positions_m = along(positions_m, step_m)
            return np.column_stack((positions_m, drawn_depths_m(item, positions_m)))
        case Outline(smooth=True):
            return _catmull_rom(np.array(item.points_m), step_m)
        case Outline():
            return np.array(item.points_m, dtype=float)
        case Circle() | Ellipse():
            a_m, b_m = (item.radius_m,) * 2 if isinstance(item, Circle) else item.radii_m
            angle_degrees = 0.0 if isinstance(item, Circle) else item.angle_degrees
            count = max(16, math.ceil(2 * math.pi * max(a_m, b_m) / step_m))
            turns = np.linspace(0.0, 2 * math.pi, count, endpoint=False)
            return _placed(
                np.column_stack((a_m * np.cos(turns), b_m * np.sin(turns))),
                item.center_m,
                angle_degrees,
            )
        case Rectangle():
            half_width_m, half_height_m = item.size_m[0] / 2, item.size_m[1] / 2
            corners_m = np.array(
                [
                    (-half_width_m, -half_height_m),
                    (half_width_m, -half_height_m),
                    (half_width_m, half_height_m),
                    (-half_width_m, half_height_m),
                ]
            )
            return _placed(corners_m, item.center_m, item.angle_degrees)


def drawn_depths_m(interface: Interface, positions_m: np.ndarray) -> np.ndarray:
    """The depth (m) of `interface` as drawn at `positions_m` (m): flat past its points."""
    given_m = np.array(interface.points_m)
    if not interface.smooth or len(given_m) < 2:
        return np.interp(positions_m, given_m[:, 0], given_m[:, 1])
    inside_m = np.clip(positions_m, given_m[0, 0], given_m[-1, 0])
    smooth_m = PchipInterpolator(given_m[:, 0], given_m[:, 1])(inside_m)
    return np.where(positions_m >= given_m[-1, 0], given_m[-1, 1], smooth_m)  # its last point's


def surface_depths_m(drawing: Drawing, positions_m: np.ndarray) -> np.ndarray:
    """The depth (m) of the drawing's surface at `positions_m` (m): 0 where it has none."""
    if drawing.surface is None:
        return np.zeros(np.shape(positions_m))
    return drawn_depths_m(drawing.surface, positions_m)


def interface_depths_m(drawing: Drawing, positions_m: np.ndarray) -> np.ndarray:
    """Where each interface lies at `positions_m` (m) (interfaces, positions; m down): its drawn
    depth, or the surface's or the one over it's where it is drawn higher."""
    above_m = surface_depths_m(drawing, positions_m)
    found = np.empty((len(drawing.interfaces), np.size(positions_m)))
    for number, interface in enumerate(drawing.interfaces):
        above_m = np.maximum(drawn_depths_m(interface, positions_m), above_m)
        found[number] = above_m
    return found


def holds_points(
    shape: AnyShape, drawing: Drawing, positions_m: np.ndarray, depths_m: np.ndarray
) -> np.ndarray:
    """Whether `shape`, drawn on `drawing`, holds each point at `positions_m` (m along the profile)
    and `depths_m` (m down; the two broadcast together), in the model's frame (the module says
    how): booleans, their broadcast shape."""
    return outline_holds(drawn_points_m(shape, drawing), drawing, positions_m, depths_m)


def outline_holds(
    outline_m: np.ndarray, drawing: Drawing, positions_m: np.ndarray, depths_m: np.ndarray
) -> np.ndarray:
    """holds_points' for the closed outline `outline_m` (points, 2: x and depth; m)."""
    x_m, z_m = np.broadcast_arrays(np.asarray(positions_m, float), np.asarray(depths_m, float))
    unique_m, column_of = np.unique(x_m, return_inverse=True)
    crossings_m = outline_crossings_m(outline_m, drawing, unique_m)[column_of.reshape(x_m.shape)]
    above = (crossings_m <= z_m[..., None]).sum(axis=-1)
    return (above % 2 == 1) & (z_m < drawing.depth_m)


def shape_intervals_m(shape: AnyShape, drawing: Drawing, position_m: float) -> np.ndarray:
    """Where `shape`, drawn on `drawing`, holds the vertical at `position_m` (m along the profile;
    past a side, at that side): (intervals, 2: their top and bottom depths, m), from the top."""
    crossings_m = outline_crossings_m(
        drawn_points_m(shape, drawing), drawing, np.array([position_m])
    )
    found = crossings_m[0][np.isfinite(crossings_m[0])]
    return found.reshape(-1, 2)


def outline_crossings_m(
    outline_m: np.ndarray, drawing: Drawing, positions_m: np.ndarray
) -> np.ndarray:
    """Where the verticals at `positions_m` (m along the profile; past a side, at that side) cross
    the closed outline `outline_m` (points, 2: x and depth; m): (positions, crossings) depths (m),
    each row from the top, inf past its own."""
    start_m, end_m = drawing.span_m
    positions_m = np.clip(np.asarray(positions_m, dtype=float), start_m, end_m)
    x0_m, z0_m = outline_m.T
    x1_m, z1_m = np.roll(outline_m, -1, axis=0).T
    # A vertical beside the outline crosses none of its edges (each crossed has an end either side).
    beside = np.flatnonzero((positions_m >= x0_m.min()) & (positions_m <= x0_m.max()))
    edges, columns = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]
    block_size = max(1, _CROSSING_BLOCK_SIZE // max(len(outline_m), 1))
    for first in range(0, beside.size, block_size):
        block = beside[first : first + block_size]
        x_m = positions_m[None, block]
        # The end side read from inside the frame, as just before it; elsewhere as just after.
        crossed = np.where(
            x_m >= end_m,
            (x0_m[:, None] < x_m) != (x1_m[:, None] < x_m),
            (x0_m[:, None] > x_m) != (x1_m[:, None] > x_m),
        )
        edge, column = np.nonzero(crossed)
        edges.append(edge)
        columns.append(block[column])
    edge, column = np.concatenate(edges), np.concatenate(columns)
    depths_m = z0_m[edge] + (positions_m[column] - x0_m[edge]) * (
        (z1_m[edge] - z0_m[edge]) / (x1_m[edge] - x0_m[edge])
    )
    order = np.lexsort((depths_m, column))
    counts = np.bincount(column, minlength=positions_m.size)
    found = np.full((positions_m.size, int(counts.max(initial=0))), np.inf)
    ranks = np.arange(order.size) - np.repeat(np.cumsum(counts) - counts, counts)
    found[column[order], ranks] = depths_m[order]
    return found


def along(ends_m: np.ndarray, step_m: float) -> np.ndarray:
    """Positions from ends_m[0] to ends_m[-1], through each of `ends_m` (increasing), `step_m`
    apart at most."""
    pieces = [
        np.linspace(a_m, b_m, max(1, math.ceil((b_m - a_m) / step_m)), endpoint=False)
        for a_m, b_m in pairwise(ends_m)
    ]
    return np.concatenate([*pieces, ends_m[-1:]])


def _catmull_rom(points_m: np.ndarray, step_m: float) -> np.ndarray:
    """The closed centripetal Catmull-Rom spline through `points_m` (n, 2), from the first: each
    piece sampled finely, then again evenly along its length, `step_m` apart at most (its first
    point not repeated at its end)."""
    point_count = len(points_m)
    found: list[np.ndarray] = []
    for i in range(point_count):
        p0, p1, p2, p3 = (points_m[(i + shift) % point_count] for shift in (-1, 0, 1, 2))
        t1 = math.dist(p0, p1) ** 0.5
        t2 = t1 + math.dist(p1, p2) ** 0.5
        t3 = t2 + math.dist(p2, p3) ** 0.5
        parameters = np.linspace(t1, t2, max(2, math.ceil(4 * math.dist(p1, p2) / step_m)) + 1)[
            :, None
        ]
        a1 = _blend(p0, p1, 0.0, t1, parameters)
        a2 = _blend(p1, p2, t1, t2, parameters)
        a3 = _blend(p2, p3, t2, t3, parameters)
        b1 = _blend(a1, a2, 0.0, t2, parameters)
        b2 = _blend(a2, a3, t1, t3, parameters)
        fine_m = _blend(b1, b2, t1, t2, parameters)
        along_m = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(fine_m, axis=0).T))))
        even_m = np.linspace(0.0, along_m[-1], math.ceil(along_m[-1] / step_m), endpoint=False)
        found.append(
            np.column_stack([np.interp(even_m, along_m, fine_m[:, column]) for column in (0, 1)])
        )
    return np.vstack(found)


def _blend(
    a: np.ndarray, b: np.ndarray, ta: float, tb: float, parameters: np.ndarray
) -> np.ndarray:
    """Barry and Goldman's step: from `a` at `ta` to `b` at `tb` (later), at the parameters
    parameters."""
    return ((tb - parameters) * a + (parameters - ta) * b) / (tb - ta)


def _placed(shape_m: np.ndarray, center_m: Point, angle_degrees: float) -> np.ndarray:
    """`shape_m`'s points (around 0) turned by `angle_degrees` (clockwise as drawn, depth down)
    and moved to `center_m`."""
    turn = math.radians(angle_degrees)
    cos, sin = math.cos(turn), math.sin(turn)
    x_m, z_m = shape_m.T
    return np.column_stack(
        (center_m[0] + x_m * cos - z_m * sin, center_m[1] + x_m * sin + z_m * cos)
    )
