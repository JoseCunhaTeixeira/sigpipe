"""A drawn ground (DrawnGround) as a full-wave mesh follows it (sigpipe.algorithms.grounds.regions'
for a drawing): its boundaries, the region each point lies in and the material a region holds.

- The boundaries: the pieces one sees of its interfaces over the span asked (pieces.visible_pieces:
  none between two parts of one material), carried flat past the drawing's sides where the span
  asked runs past them (what lies at a side goes on past it: the end columns), the bottom's
  stretches under a shape, the water table across the span asked, and the surface (the line at
  elevation 0 where it has none).
- A point's region: what holds it (picture.owners': the first shape holding it, else its layer)
  as the first shape or layer of its material (columns.first_owners': a shape's index, or the
  number of shapes plus a layer's), parts of one material one region; else the background (the
  number of shapes).
- A region's material: an elastic one's values; a soil's rock physics at the point (soil_values),
  read SOIL_DEPTH_STEP_M toward its element's center, the rock physics jumping at the water table
  and between soils from one of its samples to the next (a point on one takes the value on its
  element's side), the grid's cell where no soil lies near its columns; the background's, the
  grid's cell there."""

from itertools import chain

import numpy as np

from sigpipe.algorithms.grounds.drawing.columns import (
    BACKGROUND,
    first_owners,
    owner_materials,
    soil_values,
)
from sigpipe.algorithms.grounds.drawing.interfaces import drawn_points_m
from sigpipe.algorithms.grounds.drawing.picture import owners
from sigpipe.algorithms.grounds.drawing.pieces import thinned, visible_pieces
from sigpipe.algorithms.grounds.rasters import cell_properties, deepest_change
from sigpipe.objects.grounds.boundaries import Boundaries, Boundary
from sigpipe.objects.grounds.drawing import DrawnGround, Interface
from sigpipe.objects.grounds.petro_model import Soil
from sigpipe.objects.grounds.rock_physics import SOIL_DEPTH_STEP_M
from sigpipe.objects.grounds.velocity_model import Elastic


def boundaries(ground: DrawnGround, start_m: float, end_m: float) -> Boundaries:
    """The boundaries of the drawn `ground` over `start_m` to `end_m` (m along the profile), the
    module says which. Its deepest change: the lowest of its interfaces, the model's bottom under a
    soil half-space (its values change all the way down), the background's grid's lowest change."""
    drawing = ground.drawing
    pieces = visible_pieces(drawing, start_m, end_m)
    (span_start_m, span_end_m), depth_m = drawing.span_m, drawing.depth_m
    interfaces = [*chain(*pieces.interfaces, *pieces.shapes), *pieces.bottom]
    if start_m < span_start_m:
        interfaces += [_flat(start_m, span_start_m, elevation_m) for elevation_m in pieces.start_elevations_m]  # fmt: skip
    if end_m > span_end_m:
        interfaces += [
            _flat(span_end_m, end_m, elevation_m) for elevation_m in pieces.end_elevations_m
        ]
    if drawing.water_table is not None:
        interfaces.append(_across(drawing.water_table, ground, start_m, end_m))
    if drawing.surface is None:  # the line at elevation 0, through the points shapes end on
        pins_m = pieces.surface.points_m[1:-1]
        pins_m = pins_m[(pins_m[:, 0] > start_m) & (pins_m[:, 0] < end_m)]
        surface = Boundary(points_m=np.vstack(([[start_m, 0.0]], pins_m, [[end_m, 0.0]])))
    else:
        surface = pieces.surface.replace(points_m=_carried(pieces.surface.points_m, start_m, end_m))
    deepest_m = min(float(interface.points_m[:, 1].min()) for interface in (surface, *interfaces))
    if drawing.background is not None:
        deepest_m = min(deepest_m, deepest_change(ground.grid))
    elif isinstance(drawing.layers[-1].material, Soil):
        deepest_m = min(deepest_m, -depth_m)
    return Boundaries(
        surface=surface,
        interfaces=tuple(interfaces),
        verticals_m=np.zeros((0, 2)),
        deepest_elevation_m=deepest_m,
    )


def region_indices(ground: DrawnGround, points_m: np.ndarray) -> np.ndarray:
    """The region of the drawn `ground` each of `points_m` (n, 2: x along the profile, elevation; m)
    lies in (the module says which)."""
    drawing = ground.drawing
    found = owners(drawing, points_m[:, 0], -points_m[:, 1])
    regions = np.full(found.shape, len(drawing.shapes))
    held = found != BACKGROUND
    regions[held] = first_owners(drawing)[found[held]]
    return regions


def region_properties(
    ground: DrawnGround, region: int, points_m: np.ndarray, centers_m: np.ndarray
) -> np.ndarray:
    """The shear and compressional velocities (m/s) and the density (kg/m³) of `region` of the
    drawn `ground` at `points_m` (n, 2: x along the profile, elevation; m), each in the element
    whose center is `centers_m` (n, 2): (3, n), the module says how."""
    drawing = ground.drawing
    if drawing.background is not None and region == len(drawing.shapes):
        return cell_properties(ground.grid, points_m)
    match owner_materials(drawing)[region]:
        case Elastic() as elastic:
            values = [
                elastic.shear_velocity_m_per_s,
                elastic.compressional_velocity_m_per_s,
                elastic.density_kg_per_m3,
            ]
            return np.tile(np.array(values)[:, None], (1, points_m.shape[0]))
        case Soil():
            depths_m = -points_m[:, 1]
            inward_m = np.sign(-centers_m[:, 1] - depths_m) * SOIL_DEPTH_STEP_M
            found = soil_values(drawing, points_m[:, 0], depths_m + inward_m)
            none = np.isnan(found[0])  # no soil near the point's columns: the grid's cell there
            found[:, none] = cell_properties(ground.grid, points_m[none])
            return found


def _flat(start_m: float, end_m: float, elevation_m: float) -> Boundary:
    """The line at `elevation_m` (m) from `start_m` to `end_m` (m along the profile, the one before
    the other): past a side of the drawing."""
    return Boundary(points_m=np.array([[start_m, elevation_m], [end_m, elevation_m]]))


def _carried(points_m: np.ndarray, start_m: float, end_m: float) -> np.ndarray:
    """`points_m` (n, 2: x along the profile, elevation; m, by x) from `start_m` to `end_m`: cut
    there, flat past its ends."""
    x_m, elevations_m = points_m.T
    inside = (x_m > start_m) & (x_m < end_m)
    return np.vstack(
        (
            [[start_m, np.interp(start_m, x_m, elevations_m)]],
            points_m[inside],
            [[end_m, np.interp(end_m, x_m, elevations_m)]],
        )
    )


def _across(interface: Interface, ground: DrawnGround, start_m: float, end_m: float) -> Boundary:  # fmt: skip
    """`interface` (the water table) as drawn from `start_m` to `end_m` (m along the profile), flat
    past its points; a smooth one MAX_SPLINE_POINT_COUNT points at most (its ends among them)."""
    drawn_m = drawn_points_m(interface, ground.drawing)
    points_m = _carried(np.column_stack((drawn_m[:, 0], 0.0 - drawn_m[:, 1])), start_m, end_m)
    smooth = interface.smooth and len(interface.points_m) > 1
    if smooth:
        ends = np.zeros(len(points_m), dtype=bool)
        ends[[0, -1]] = True
        points_m = thinned(points_m, ends)
    return Boundary(points_m=points_m, smooth=smooth)
