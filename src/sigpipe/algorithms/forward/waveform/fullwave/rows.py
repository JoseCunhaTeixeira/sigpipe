"""The elements of a shot's mesh in rows (mesh.section_mesh's meshing "rows"): they stand in
straight columns, their rows along the ground's boundaries, each boundary a line of the mesh (its
nodes on it, no element across it), as the free-form mesh follows them.

The domain (r, z in m, where mesh.mesh_layout says it lies) is cut into blocks by the lines straight
down where the ground changes across one (a fault, a channel's side, a step between a section's
columns, a cliff, a boundary's piece running straight down). Across a block run the surface, each
boundary inside the ground, the PML's top and the bottom, from side to side and one under the
other; between two of them lies a band, one region of the ground.

- The columns stand at the domain's sides, where the PML begins, on each line straight down and at
  each corner of a boundary, and between, each as wide as the strictest band allows where it
  stands: the longest edge the slowest S wave allows there (the layout's size_per_velocity_s times
  Vs) or a constraint (a point and the size there, growing away from it), a row's edge as long as
  its slope makes it, and along a bent boundary `turn_element_count` a full turn of it (its radius
  of curvature at each of its points). A size grows from a smaller one by `growth` an element at
  most.
- A band holds as many rows as its strictest column needs, the same fractions of its height in
  each column; under the PML's top, rows alike.
- A line straight down is shared by the blocks either side: each piece of it between two lines of
  either block holds as many nodes as both blocks' bands need there, a band as many rows as its
  pieces, raised until the blocks agree; a band's rows run across its block from their fractions at
  one end to those at the other.

The sizes are read at fractions of each band's height in each column: mesh makes the elements again
finer where they miss a slower point. A closed boundary (a drawn shape seen whole), one that folds
back, and boundaries that meet, cross or end inside the ground are not followed in rows:
ValueError, the free-form mesh follows them."""

from itertools import pairwise
from typing import Annotated

import numpy as np

from sigpipe.algorithms.grounds.regions import region_indices, region_properties
from sigpipe.objects.forward.mesh import MeshLayout
from sigpipe.objects.grounds.boundaries import VERTEX_TOLERANCE_M
from sigpipe.objects.grounds.drawing import ModeledGround
from sigpipe.objects.model import Array, Model, array_schema

# A band is read at this many fractions of its height at least, at one every half of its narrowest
# column's width where it is taller (_MAX_FRACTION_COUNT at most). The columns' sizes are read at
# _PROBE_COUNT positions first, then a quarter of the least size probed apart (_MIN_POSITION_COUNT
# positions at least, _MAX_POSITION_COUNT at most).
_FRACTION_COUNT = 33
_MAX_FRACTION_COUNT = 1_025
_PROBE_COUNT = 65
_MIN_POSITION_COUNT = 257
_MAX_POSITION_COUNT = 8_193
# A count of elements this little above a whole number is that number (a rounding's worth).
_COUNT_MARGIN = 1e-9
# The bands' counts are raised across the lines straight down until they agree, in this many
# sweeps at most (a raise travels from block to block to a side of the domain).
_MAX_SWEEP_COUNT = 1_000
_FREE_FORM = 'Set Meshing to Free-form (meshing "free"), which follows any boundary.'


class _Lines(Model):
    """The ground's profiles over a mesh's domain, r (m) from the shot at `shot_position_m` (m along
    the profile): the pieces of its surface and of its boundaries (`surface`, `pieces`: each (k, 2:
    r, z in m), r increasing), where they change across a line straight down (`breaks_m`, r), where
    one turns (`corners_m`, r), the widest a column may be where a smooth one bends (`bends_m`,
    (n, 2): r and the width, m), the PML's top and the bottom (`pml_top_m`, `bottom_m`)."""

    shot_position_m: float
    surface: tuple[Annotated[Array, array_schema(2)], ...]
    pieces: tuple[Annotated[Array, array_schema(2)], ...]
    breaks_m: Array
    corners_m: Array
    bends_m: Annotated[Array, array_schema(2)]
    pml_top_m: float
    bottom_m: float


class _Limits(Model):
    """What limits the elements' sizes: the `ground` (read at the shot's position plus r), the
    longest edge for each m/s of the slowest S wave (`size_per_velocity_s`, s), the constraints'
    points (`constraint_points_m`, (n, 2): r, z in m) and sizes there (`constraint_sizes_m`, m),
    each growing by `slope` (m a m) away from its point."""

    ground: ModeledGround
    shot_position_m: float
    size_per_velocity_s: float
    constraint_points_m: Annotated[Array, array_schema(2)]
    constraint_sizes_m: Array
    slope: float


class _Block(Model):
    """A block of the domain between two lines straight down (or its sides): its columns' r
    (`columns_m`, c: m), the lines across it at them (`elevations_m`, (lines, c): z in m, the
    surface first and the bottom last), and for each band (between two lines) the fractions of its
    height it is read at (`fractions`) and how many elements it needs from its top down to each
    (`cumulative_counts`): the most any of its columns and the constraints need."""

    columns_m: Array
    elevations_m: Annotated[Array, array_schema(2)]
    fractions: tuple[Array, ...]
    cumulative_counts: tuple[Array, ...]


class _Shared(Model):
    """A line straight down shared by two blocks, from the higher one's surface to the bottom: the
    ends of its pieces (`elevations_m`, z in m, down: the lines of either block there), the band
    of the block left of it and of the one right of it each piece lies in (`left_bands`,
    `right_bands`: -1 above the block's surface), and for each piece the elevations it is read at
    (`samples_m`, down) and how many elements it needs from its top down to each
    (`cumulative_counts`): the most either band there needs."""

    elevations_m: Array
    left_bands: Array
    right_bands: Array
    samples_m: tuple[Array, ...]
    cumulative_counts: tuple[Array, ...]


def row_elements(
    ground: ModeledGround,
    shot_position_m: float,
    layout: MeshLayout,
    constraints: list[tuple[np.ndarray, float]],
    *,
    growth: float,
    turn_element_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The elements in rows of the mesh of `ground` around the shot at `shot_position_m` (m along
    the profile), where `layout` says it lies: their nodes' positions (n, 2: r, z in m), their nodes
    (m, 4: counterclockwise from the lower left) and the region of the ground each lies in (m).
    Each is as small as the slowest S wave there and the `constraints` (points (r, z in m) and the
    size there, the source's first) need, the sizes growing by `growth` an element at most, a bent
    boundary followed by `turn_element_count` columns a full turn of it. ValueError where the
    ground's boundaries are not ones rows follow (the module says which)."""
    lines = _lines(layout, shot_position_m, turn_element_count)
    limits = _Limits(
        ground=ground,
        shot_position_m=shot_position_m,
        size_per_velocity_s=layout.size_per_velocity_s,
        constraint_points_m=np.array([point_m for point_m, _ in constraints]).reshape(-1, 2),
        constraint_sizes_m=np.array([size_m for _, size_m in constraints]),
        slope=growth - 1.0,
    )
    ends_m = np.array([layout.left_m, *lines.breaks_m.tolist(), layout.right_m])
    turns_m = _distinct(
        np.array(
            [
                layout.left_pml_m,
                layout.right_pml_m,
                *lines.corners_m.tolist(),
            ]
        ),
        layout.left_m,
        layout.right_m,
    )[1:-1]
    fixed_m = np.union1d(
        ends_m,
        turns_m[np.abs(turns_m[:, None] - ends_m).min(axis=1) > VERTEX_TOLERANCE_M],
    )
    probe_m = np.union1d(np.linspace(layout.left_m, layout.right_m, _PROBE_COUNT), ends_m)
    step_m = 0.25 * _column_sizes(lines, limits, probe_m, ends_m).min()
    count = int(
        np.clip(
            np.ceil((layout.right_m - layout.left_m) / step_m) + 1,
            _MIN_POSITION_COUNT,
            _MAX_POSITION_COUNT,
        )
    )
    held_r_m = np.concatenate((limits.constraint_points_m[:, 0], lines.bends_m[:, 0]))
    positions_m = np.unique(
        np.concatenate(
            (
                np.linspace(layout.left_m, layout.right_m, count),
                fixed_m,
                held_r_m[(held_r_m > layout.left_m) & (held_r_m < layout.right_m)],
            )
        )
    )
    sizes_m = _graded(
        np.diff(positions_m), _column_sizes(lines, limits, positions_m, ends_m), limits.slope
    )
    columns_m = _columns(positions_m, sizes_m, fixed_m)
    blocks = [
        _block(lines, limits, columns_m[(columns_m >= start_m) & (columns_m <= end_m)])
        for start_m, end_m in pairwise(ends_m.tolist())
    ]
    shared = [_shared(left, right) for left, right in pairwise(blocks)]
    band_counts, piece_counts = _agreed_counts(blocks, shared)
    return _elements(limits, blocks, shared, band_counts, piece_counts)


def _lines(layout: MeshLayout, shot_position_m: float, turn_element_count: int) -> _Lines:
    """The lines of the ground `layout` holds over its domain, r from the shot at
    `shot_position_m`, a smooth one's bends followed by `turn_element_count` columns a full turn.
    ValueError where a boundary closes over the domain or folds back."""
    bounds = layout.boundaries
    top_m = float(bounds.surface.points_m[:, 1].max())
    surface, breaks_m = _split(bounds.surface.points_m, shot_position_m)
    breaks_m += (bounds.verticals_m[:, 0] - shot_position_m).tolist()
    corners_m = (
        [] if bounds.surface.smooth else [float(r_m) for piece in surface for r_m in piece[:, 0]]
    )
    bends = [_bends(piece, turn_element_count) for piece in surface if bounds.surface.smooth]
    pieces: list[np.ndarray] = []
    for interface in bounds.interfaces:
        if interface.closed:
            r_m, z_m = interface.points_m[:, 0] - shot_position_m, interface.points_m[:, 1]
            if (
                r_m.max() > layout.left_m
                and r_m.min() < layout.right_m
                and z_m.max() > layout.bottom_m
                and z_m.min() < top_m
            ):
                raise ValueError(
                    "Meshing in rows cannot follow a shape that lies entirely inside the ground, "
                    f"around x = {interface.points_m[:, 0].mean():g} m. {_FREE_FORM}"
                )
            continue  # beyond the domain
        split, vertical_m = _split(interface.points_m, shot_position_m)
        pieces += split
        breaks_m += vertical_m
        for piece in split:
            corners_m += (piece[[0, -1], 0] if interface.smooth else piece[:, 0]).tolist()
            if interface.smooth:
                bends.append(_bends(piece, turn_element_count))
    bends_m = np.concatenate([np.zeros((0, 2)), *bends])
    return _Lines(
        shot_position_m=shot_position_m,
        surface=tuple(surface),
        pieces=tuple(pieces),
        breaks_m=_distinct(np.array(breaks_m), layout.left_m, layout.right_m)[1:-1],
        corners_m=_distinct(np.array(corners_m), layout.left_m, layout.right_m)[1:-1],
        bends_m=bends_m[(bends_m[:, 0] > layout.left_m) & (bends_m[:, 0] < layout.right_m)],
        pml_top_m=layout.pml_top_m,
        bottom_m=layout.bottom_m,
    )


def _bends(piece: np.ndarray, turn_element_count: int) -> np.ndarray:
    """The widest a column may be at each inner point of a smooth line's `piece` (k, 2: r, z in m)
    for `turn_element_count` of them to follow a full turn of it: (k - 2, 2) r and the width (m),
    2π times its radius of curvature there (that of the circle through the point and the two
    beside it) over the count, its edge along the line no longer, over its slope; inf where the
    line runs straight."""
    before_m, here_m, after_m = piece[:-2], piece[1:-1], piece[2:]
    back_m, ahead_m = here_m - before_m, after_m - before_m
    crosses_m2 = back_m[:, 0] * ahead_m[:, 1] - back_m[:, 1] * ahead_m[:, 0]
    # The circle through three points: its curvature twice the triangle's area over their product.
    curvatures_per_m = (
        2
        * np.abs(crosses_m2)
        / (
            np.linalg.norm(back_m, axis=1)
            * np.linalg.norm(after_m - here_m, axis=1)
            * np.linalg.norm(ahead_m, axis=1)
        )
    )
    slopes = ahead_m[:, 1] / ahead_m[:, 0]
    with np.errstate(divide="ignore"):
        widths_m = 2 * np.pi / (turn_element_count * curvatures_per_m * np.sqrt(1 + slopes**2))
    return np.column_stack((here_m[:, 0], widths_m))


def _split(points_m: np.ndarray, shot_position_m: float) -> tuple[list[np.ndarray], list[float]]:
    """A profile through `points_m` (k, 2: x along the profile, z; m), r from the shot at
    `shot_position_m`, in pieces whose r increases, cut where it runs straight up or down (the
    second list: the r there). ValueError where it folds back."""
    shifted_m = points_m - np.array([shot_position_m, 0.0])
    kept = [shifted_m[0]]
    for point_m in shifted_m[1:]:
        if np.abs(point_m - kept[-1]).max() > VERTEX_TOLERANCE_M:
            kept.append(point_m)
    found_m = np.array(kept)
    steps_m = np.diff(found_m[:, 0])
    if (steps_m < -VERTEX_TOLERANCE_M).any():
        where_m = found_m[np.flatnonzero(steps_m < -VERTEX_TOLERANCE_M)[0], 0] + shot_position_m
        raise ValueError(
            f"Meshing in rows cannot follow a boundary that folds back at x = {where_m:g} m. "
            f"{_FREE_FORM}"
        )
    pieces: list[np.ndarray] = []
    breaks_m: list[float] = []
    start = 0
    for index in np.flatnonzero(steps_m <= VERTEX_TOLERANCE_M).tolist():
        found_m[index + 1, 0] = found_m[index, 0]  # straight up or down
        pieces.append(found_m[start : index + 1])
        breaks_m.append(float(found_m[index, 0]))
        start = index + 1
    pieces.append(found_m[start:])
    return [piece for piece in pieces if len(piece) > 1], breaks_m


def _distinct(positions_m: np.ndarray, start_m: float, end_m: float) -> np.ndarray:
    """`positions_m` (r, m) between `start_m` and `end_m`, these first and last, sorted, none
    within VERTEX_TOLERANCE_M of the one before."""
    inside_m = positions_m[
        (positions_m > start_m + VERTEX_TOLERANCE_M) & (positions_m < end_m - VERTEX_TOLERANCE_M)
    ]
    kept = [start_m]
    for position_m in np.sort(inside_m).tolist():
        if position_m - kept[-1] > VERTEX_TOLERANCE_M:
            kept.append(position_m)
    return np.array([*kept, end_m])


def _values(
    pieces: tuple[np.ndarray, ...], positions_m: np.ndarray, sides: np.ndarray
) -> np.ndarray:
    """The elevations (pieces, n: z in m) of `pieces` at `positions_m` (n: r in m), NaN where one
    is not; a piece that starts or ends at a position is there from its `sides` (n: 1 from the
    right of it, -1 from the left)."""
    found_m = np.full((len(pieces), len(positions_m)), np.nan)
    for index, piece in enumerate(pieces):
        start_m, end_m = piece[0, 0], piece[-1, 0]
        held = np.where(
            sides > 0,
            (positions_m >= start_m - VERTEX_TOLERANCE_M)
            & (positions_m < end_m - VERTEX_TOLERANCE_M),
            (positions_m > start_m + VERTEX_TOLERANCE_M)
            & (positions_m <= end_m + VERTEX_TOLERANCE_M),
        )
        found_m[index, held] = np.interp(positions_m[held], piece[:, 0], piece[:, 1])
    return found_m


def _across(lines: _Lines, positions_m: np.ndarray, start_m: float, end_m: float) -> np.ndarray:
    """The lines across the block from `start_m` to `end_m` (r, m) at `positions_m` inside it:
    (lines, n) z (m), the surface first, each boundary under it (the PML's top among them, where
    there is a PML) and the bottom last, each read from inside the block where it starts or ends.
    ValueError where boundaries meet, cross or end inside the ground."""
    sides = np.where(positions_m > (start_m + end_m) / 2, -1, 1)
    surface_m = np.nanmax(_values(lines.surface, positions_m, sides), axis=0)
    found_m = _values(lines.pieces, positions_m, sides)
    inside = (
        (found_m < surface_m - VERTEX_TOLERANCE_M)
        & (found_m > lines.bottom_m + VERTEX_TOLERANCE_M)
        & (np.abs(found_m - lines.pml_top_m) > VERTEX_TOLERANCE_M)
    )
    pml_tops_m = np.full(
        (int(lines.pml_top_m > lines.bottom_m + VERTEX_TOLERANCE_M), len(positions_m)),
        lines.pml_top_m,
    )
    candidates_m = np.vstack((np.where(inside, found_m, np.nan), pml_tops_m))
    ordered_m = -np.sort(-candidates_m, axis=0)  # down, NaN last
    joined = np.zeros(ordered_m.shape, dtype=bool)  # where one piece ends and the next starts
    joined[1:] = ordered_m[:-1] - ordered_m[1:] <= VERTEX_TOLERANCE_M
    ordered_m = -np.sort(-np.where(joined, np.nan, ordered_m), axis=0)
    counts = np.isfinite(ordered_m).sum(axis=0)
    if (counts != counts[0]).any():
        where_m = positions_m[np.flatnonzero(counts != counts[0])[0]] + lines.shot_position_m
        raise ValueError(
            "Meshing in rows cannot follow boundaries that meet, cross or end inside the ground, "
            f"near x = {where_m:g} m. {_FREE_FORM}"
        )
    return np.vstack((surface_m, ordered_m[: counts[0]], np.full(len(positions_m), lines.bottom_m)))


def _regions(limits: _Limits, points_m: np.ndarray) -> np.ndarray:
    """The region of the ground each of `points_m` (..., 2: r, z in m) lies in (...)."""
    return region_indices(
        limits.ground, points_m.reshape(-1, 2) + np.array([limits.shot_position_m, 0.0])
    ).reshape(points_m.shape[:-1])


def _material_sizes(
    limits: _Limits, points_m: np.ndarray, centers_m: np.ndarray, regions: np.ndarray
) -> np.ndarray:
    """The longest edge (m) the slowest S wave allows at `points_m` (..., 2: r, z in m) of
    `regions` (...), each read from the side of its `centers_m` (..., 2): size_per_velocity_s times
    Vs there, inf where the ground holds no S wave."""
    shift_m = np.array([limits.shot_position_m, 0.0])
    flat_points_m = points_m.reshape(-1, 2) + shift_m
    flat_centers_m = centers_m.reshape(-1, 2) + shift_m
    flat_regions = regions.reshape(-1)
    sizes_m = np.full(flat_regions.size, np.inf)
    for region in np.unique(flat_regions).tolist():
        held = np.flatnonzero(flat_regions == region)
        velocities_m_per_s = region_properties(
            limits.ground, region, flat_points_m[held], flat_centers_m[held]
        )[0]
        sizes_m[held] = np.where(
            np.isfinite(velocities_m_per_s) & (velocities_m_per_s > 0),
            limits.size_per_velocity_s * velocities_m_per_s,
            np.inf,
        )
    return sizes_m.reshape(regions.shape)


def _column_sizes(
    lines: _Lines, limits: _Limits, positions_m: np.ndarray, ends_m: np.ndarray
) -> np.ndarray:
    """The widest a column may be at `positions_m` (n: r in m, sorted, the blocks' `ends_m` among
    them): the least each band of the blocks there allows, over the slope of its lines, and the
    constraints' and the bends' where they are (n: m), not yet graded between."""
    sizes_m = np.full(len(positions_m), np.inf)
    fractions = np.linspace(0.0, 1.0, _FRACTION_COUNT)
    for start_m, end_m in pairwise(ends_m.tolist()):
        held = np.flatnonzero((positions_m >= start_m) & (positions_m <= end_m))
        r_m = positions_m[held]
        elevations_m = _across(lines, r_m, start_m, end_m)
        heights_m = elevations_m[:-1] - elevations_m[1:]
        middles_m = elevations_m[:-1] - heights_m / 2
        z_m = elevations_m[:-1, None] - fractions[:, None] * heights_m[:, None]  # (bands, f, n)
        regions = _regions(limits, np.stack(np.broadcast_arrays(r_m, middles_m), axis=-1))
        found_m = _material_sizes(
            limits,
            np.stack(np.broadcast_arrays(r_m, z_m), axis=-1),
            np.stack(
                np.broadcast_arrays(r_m, np.broadcast_to(middles_m[:, None], z_m.shape)), axis=-1
            ),
            np.broadcast_to(regions[:, None], z_m.shape),
        )
        slopes = _slopes(r_m, elevations_m)
        widths_m = found_m.min(axis=1) / np.sqrt(1 + np.maximum(slopes[:-1], slopes[1:]) ** 2)
        sizes_m[held] = np.minimum(sizes_m[held], widths_m.min(axis=0))
    # The constraints' sizes and the bends' widths at the positions where they are, or the nearest
    # after (row_elements grades them from there).
    points_r_m = np.concatenate((limits.constraint_points_m[:, 0], lines.bends_m[:, 0]))
    held_r_m = np.clip(points_r_m, positions_m[0], positions_m[-1])
    np.minimum.at(
        sizes_m,
        np.minimum(np.searchsorted(positions_m, held_r_m), len(positions_m) - 1),
        np.concatenate((limits.constraint_sizes_m, lines.bends_m[:, 1]))
        + limits.slope * np.abs(points_r_m - held_r_m),
    )
    return sizes_m


def _slopes(positions_m: np.ndarray, elevations_m: np.ndarray) -> np.ndarray:
    """The steeper slope (lines, n) of each line through `elevations_m` (lines, n: z in m) at
    `positions_m` (n: r in m), of its pieces either side of each."""
    if len(positions_m) < 2:
        return np.zeros(elevations_m.shape)
    slopes = np.abs(np.diff(elevations_m, axis=1) / np.diff(positions_m))
    return np.maximum(
        np.concatenate((slopes[:, :1], slopes), axis=1),
        np.concatenate((slopes, slopes[:, -1:]), axis=1),
    )


def _graded(distances_m: np.ndarray, sizes_m: np.ndarray, slope: float) -> np.ndarray:
    """`sizes_m` (..., n), none larger than either neighbour's plus `slope` times the distance to
    it (`distances_m` (..., n - 1), m): a pass each way along the last axis."""
    graded_m = np.array(sizes_m, dtype=float)
    for index in range(1, graded_m.shape[-1]):
        graded_m[..., index] = np.minimum(
            graded_m[..., index], graded_m[..., index - 1] + slope * distances_m[..., index - 1]
        )
    for index in range(graded_m.shape[-1] - 2, -1, -1):
        graded_m[..., index] = np.minimum(
            graded_m[..., index], graded_m[..., index + 1] + slope * distances_m[..., index]
        )
    return graded_m


def _cumulative_counts(coordinates: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """How many elements of `sizes` (n, linear between `coordinates` (n), sorted, along the span in
    the sizes' unit: m, or fractions of a band) the span needs from its start to each coordinate:
    the integral of f(|s'|) / s, f(rate) = rate / ln(1 + rate), so
    that an element over which the size grows (or shrinks) at a rate is as long as the size at its
    smaller end, no longer (a size larger than the span, the span's)."""
    lengths = np.diff(coordinates)
    limited = np.minimum(sizes, coordinates[-1] - coordinates[0])
    first, second = limited[:-1], limited[1:]
    rates = np.abs(second - first) / lengths
    corrections = np.where(rates > 1e-12, rates / np.log1p(np.maximum(rates, 1e-12)), 1.0)
    changes = second - first
    changing = np.abs(changes) > 1e-12 * first
    means = np.where(
        changing,
        np.log(second / first) / np.where(changing, changes, 1.0),
        2.0 / (first + second),
    )
    return np.concatenate(([0.0], np.cumsum(corrections * lengths * means)))


def _count(cumulative_counts: np.ndarray) -> int:
    """How many elements a span needs (1 at least), from its cumulative counts."""
    return max(1, int(np.ceil(cumulative_counts[-1] - _COUNT_MARGIN)))


def _placed(coordinates: np.ndarray, cumulative_counts: np.ndarray, count: int) -> np.ndarray:
    """The ends (count + 1) of `count` elements over the span of `coordinates` (_cumulative_counts),
    each as many of its sizes long as the next (`cumulative_counts` at `coordinates`), the span's
    ends exactly."""
    if cumulative_counts[-1] <= 0:
        return np.linspace(coordinates[0], coordinates[-1], count + 1)
    placed = np.interp(
        np.linspace(0.0, cumulative_counts[-1], count + 1), cumulative_counts, coordinates
    )
    placed[[0, -1]] = coordinates[[0, -1]]
    return placed


def _columns(positions_m: np.ndarray, sizes_m: np.ndarray, fixed_m: np.ndarray) -> np.ndarray:
    """The columns' r (m): each of `fixed_m` (sorted, among `positions_m`), and between two of
    them as few as `sizes_m` (at `positions_m`) allow."""
    columns_m = [fixed_m[:1]]
    for start_m, end_m in pairwise(fixed_m.tolist()):
        held = (positions_m >= start_m) & (positions_m <= end_m)
        cumulative = _cumulative_counts(positions_m[held], sizes_m[held])
        columns_m.append(_placed(positions_m[held], cumulative, _count(cumulative))[1:])
    return np.concatenate(columns_m)


def _block(lines: _Lines, limits: _Limits, columns_m: np.ndarray) -> _Block:
    """The block whose columns stand at `columns_m` (r in m, its ends first and last)."""
    start_m, end_m = float(columns_m[0]), float(columns_m[-1])
    elevations_m = _across(lines, columns_m, start_m, end_m)
    heights_m = elevations_m[:-1] - elevations_m[1:]
    middles_m = elevations_m[:-1] - heights_m / 2
    # A column's band is read as that of the band's elements beside it: the region of its elements
    # to its right (to its left, the last column).
    between_m = (columns_m[:-1] + columns_m[1:]) / 2
    across_m = _across(lines, between_m, start_m, end_m)
    regions = _regions(
        limits,
        np.stack(np.broadcast_arrays(between_m, (across_m[:-1] + across_m[1:]) / 2), axis=-1),
    )[:, np.minimum(np.arange(len(columns_m)), len(columns_m) - 2)]
    spacings_m = np.diff(columns_m)
    widths_m = np.minimum(np.append(spacings_m, np.inf), np.insert(spacings_m, 0, np.inf))
    # The constraints, read in the block where they are, at its nearest end where they are not.
    held_r_m = np.clip(limits.constraint_points_m[:, 0], start_m, end_m)
    held_m = _across(lines, held_r_m, start_m, end_m)
    held_z_m = limits.constraint_points_m[:, 1]
    fractions: list[np.ndarray] = []
    for band in range(len(heights_m)):
        count = int(
            np.clip(
                np.ceil(2 * (heights_m[band] / widths_m).max()) + 1,
                _FRACTION_COUNT,
                _MAX_FRACTION_COUNT,
            )
        )
        tops_m, bottoms_m = held_m[band], held_m[band + 1]
        inside = (held_z_m < tops_m) & (held_z_m > bottoms_m)
        tips = (tops_m - held_z_m)[inside] / (tops_m - bottoms_m)[inside]
        fractions.append(np.union1d(np.linspace(0.0, 1.0, count), tips))
    # The sizes down each column, through every band, graded along it.
    lengths = [len(band_fractions) for band_fractions in fractions]
    z_m = np.concatenate(
        [
            elevations_m[band][:, None] - band_fractions * heights_m[band][:, None]
            for band, band_fractions in enumerate(fractions)
        ],
        axis=1,
    )
    sizes_m = _material_sizes(
        limits,
        np.stack(np.broadcast_arrays(columns_m[:, None], z_m), axis=-1),
        np.stack(
            np.broadcast_arrays(columns_m[:, None], np.repeat(middles_m.T, lengths, axis=1)),
            axis=-1,
        ),
        np.repeat(regions.T, lengths, axis=1),
    )
    graded_m = _graded(np.abs(np.diff(z_m, axis=1)), sizes_m, limits.slope)
    cumulative_counts: list[np.ndarray] = []
    first = 0
    for band, band_fractions in enumerate(fractions):
        relative = (
            graded_m[:, first : first + len(band_fractions)] / heights_m[band][:, None]
        ).min(axis=0)
        first += len(band_fractions)
        held_tops_m = held_m[band][:, None]
        held_heights_m = (held_m[band] - held_m[band + 1])[:, None]
        cones_m = limits.constraint_sizes_m[:, None] + limits.slope * np.hypot(
            (held_r_m - limits.constraint_points_m[:, 0])[:, None],
            held_tops_m - band_fractions * held_heights_m - held_z_m[:, None],
        )
        relative = np.minimum(relative, (cones_m / held_heights_m).min(axis=0))
        if (elevations_m[band] <= lines.pml_top_m + VERTEX_TOLERANCE_M).all():
            relative = np.full(len(relative), relative.min())  # rows alike in the PML
        cumulative_counts.append(_cumulative_counts(band_fractions, relative))
    return _Block(
        columns_m=columns_m,
        elevations_m=elevations_m,
        fractions=tuple(fractions),
        cumulative_counts=tuple(cumulative_counts),
    )


def _shared(left: _Block, right: _Block) -> _Shared:
    """The line straight down between the blocks `left` and `right`."""
    left_m, right_m = left.elevations_m[:, -1], right.elevations_m[:, 0]
    elevations_m: list[float] = []
    for elevation_m in np.sort(np.concatenate((left_m, right_m)))[::-1].tolist():
        if not elevations_m or elevations_m[-1] - elevation_m > VERTEX_TOLERANCE_M:
            elevations_m.append(elevation_m)
    bands = np.zeros((2, len(elevations_m) - 1), dtype=np.int64)
    samples_m: list[np.ndarray] = []
    cumulative_counts: list[np.ndarray] = []
    for piece, (top_m, bottom_m) in enumerate(pairwise(elevations_m)):
        middle_m = (top_m + bottom_m) / 2
        read: list[tuple[np.ndarray, np.ndarray]] = []  # each block's elevations and counts there
        for side, (block, lines_m) in enumerate(((left, left_m), (right, right_m))):
            band = int((lines_m > middle_m).sum()) - 1
            bands[side, piece] = band
            if band < 0:
                continue  # above this block's surface
            band_top_m = lines_m[band]
            height_m = band_top_m - lines_m[band + 1]
            fractions = block.fractions[band]
            first, last = (band_top_m - top_m) / height_m, (band_top_m - bottom_m) / height_m
            held = np.concatenate(
                ([first], fractions[(fractions > first) & (fractions < last)], [last])
            )
            read.append(
                (
                    band_top_m - held * height_m,
                    np.interp(held, fractions, block.cumulative_counts[band]),
                )
            )
        # Down the piece, each block's counts at every elevation either reads, the more of the two
        # between each two.
        down_m = np.unique(np.concatenate([elevations for elevations, _ in read]))[::-1]
        down_m[[0, -1]] = top_m, bottom_m
        steps = np.max(
            [np.diff(np.interp(-down_m, -elevations, counts)) for elevations, counts in read],
            axis=0,
        )
        samples_m.append(down_m)
        cumulative_counts.append(np.concatenate(([0.0], np.cumsum(steps))))
    return _Shared(
        elevations_m=np.array(elevations_m),
        left_bands=bands[0],
        right_bands=bands[1],
        samples_m=tuple(samples_m),
        cumulative_counts=tuple(cumulative_counts),
    )


def _agreed_counts(
    blocks: list[_Block], shared: list[_Shared]
) -> tuple[list[list[int]], list[np.ndarray]]:
    """How many rows each band of `blocks` holds and how many elements each piece of the `shared`
    lines between them: as many as each needs, a band as many as its pieces on either line, the
    pieces raised (the one of the longest elements first) until they agree."""
    band_counts = [[_count(counts) for counts in block.cumulative_counts] for block in blocks]
    piece_counts = [
        np.array([_count(counts) for counts in line.cumulative_counts]) for line in shared
    ]
    needs = [np.array([counts[-1] for counts in line.cumulative_counts]) for line in shared]
    for _ in range(_MAX_SWEEP_COUNT):
        raised = False
        for index, block in enumerate(blocks):
            ends = [
                (piece_counts[line], bands, needs[line])
                for line, bands in (
                    (index - 1, shared[index - 1].right_bands if index > 0 else None),
                    (index, shared[index].left_bands if index < len(shared) else None),
                )
                if bands is not None
            ]
            for band in range(len(block.cumulative_counts)):
                count = max(
                    [
                        band_counts[index][band],
                        *(int(counts[bands == band].sum()) for counts, bands, _ in ends),
                    ]
                )
                band_counts[index][band] = count
                for counts, bands, line_needs in ends:
                    held = np.flatnonzero(bands == band)
                    for _ in range(count - int(counts[held].sum())):
                        counts[held[np.argmax(line_needs[held] / counts[held])]] += 1
                        raised = True
        if not raised:
            return band_counts, piece_counts
    raise AssertionError("The bands' counts did not agree across the lines straight down")


def _elements(
    limits: _Limits,
    blocks: list[_Block],
    shared: list[_Shared],
    band_counts: list[list[int]],
    piece_counts: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The elements of `blocks`, their bands holding `band_counts` rows and the `shared` lines'
    pieces `piece_counts` elements: their nodes' positions, nodes and regions (row_elements')."""
    shared_m = [
        np.concatenate(
            [
                line.elevations_m[:1],
                *(
                    _placed(samples_m, counts, count)[1:]
                    for samples_m, counts, count in zip(
                        line.samples_m, line.cumulative_counts, pieces.tolist(), strict=True
                    )
                ),
            ]
        )
        for line, pieces in zip(shared, piece_counts, strict=True)
    ]
    positions_m: list[np.ndarray] = []
    nodes: list[np.ndarray] = []
    node_count = 0
    for index, (block, counts) in enumerate(zip(blocks, band_counts, strict=True)):
        elevations_m = _rows(
            block,
            counts,
            shared_m[index - 1] if index > 0 else None,
            shared_m[index] if index < len(shared) else None,
        )
        numbers = node_count + np.arange(elevations_m.size).reshape(elevations_m.shape)
        node_count += elevations_m.size
        positions_m.append(
            np.column_stack(
                (np.broadcast_to(block.columns_m, elevations_m.shape).ravel(), elevations_m.ravel())
            )
        )
        nodes.append(
            np.stack(
                (numbers[1:, :-1], numbers[1:, 1:], numbers[:-1, 1:], numbers[:-1, :-1]), axis=-1
            ).reshape(-1, 4)
        )
    unique_m, numbering = np.unique(np.concatenate(positions_m), axis=0, return_inverse=True)
    element_nodes = numbering.reshape(-1)[np.concatenate(nodes)]
    return unique_m, element_nodes, _regions(limits, unique_m[element_nodes].mean(axis=1))


def _rows(
    block: _Block, counts: list[int], left_m: np.ndarray | None, right_m: np.ndarray | None
) -> np.ndarray:
    """The elevations (rows + 1, columns: z in m) of the nodes of `block`, its bands holding
    `counts` rows: their fractions at each end those of the shared line there (`left_m`,
    `right_m`: its nodes' elevations, down; None, a side of the domain: the band's own), between
    them each column's fraction of the way from one end to the other."""
    elevations_m = block.elevations_m
    columns_m = block.columns_m
    column_fractions = (columns_m - columns_m[0]) / (columns_m[-1] - columns_m[0])
    stacked: list[np.ndarray] = []
    for band, count in enumerate(counts):
        own = _placed(block.fractions[band], block.cumulative_counts[band], count)
        left, right = (
            own
            if shared_m is None
            else _fractions_in(shared_m, elevations_m[band, column], elevations_m[band + 1, column])
            for shared_m, column in ((left_m, 0), (right_m, -1))
        )
        fractions = (1 - column_fractions) * left[:, None] + column_fractions * right[:, None]
        band_m = elevations_m[band] - fractions * (elevations_m[band] - elevations_m[band + 1])
        band_m[[0, -1]] = elevations_m[band], elevations_m[band + 1]
        stacked.append(band_m if band == 0 else band_m[1:])
    found_m = np.vstack(stacked)
    for shared_m, column in ((left_m, 0), (right_m, -1)):
        if shared_m is not None:
            found_m[:, column] = shared_m[-len(found_m) :]  # from this block's surface down
    return found_m


def _fractions_in(shared_m: np.ndarray, top_m: float, bottom_m: float) -> np.ndarray:
    """The fractions of the way from `top_m` to `bottom_m` (z in m) of the shared line's nodes
    (`shared_m`, down) between them."""
    held_m = shared_m[
        (shared_m <= top_m + VERTEX_TOLERANCE_M) & (shared_m >= bottom_m - VERTEX_TOLERANCE_M)
    ]
    return (top_m - held_m) / (top_m - bottom_m)
