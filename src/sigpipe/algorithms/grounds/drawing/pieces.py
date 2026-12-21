"""What one sees of a drawing's interfaces (sigpipe.objects.grounds.drawing's Drawing) over a
stretch of its span (its window), as pieces (VisiblePieces: Boundary, in m along the profile and
elevation), which a mesh follows and a page draws.

- Every interface is seen in the window alone (past its start, before its end). An interface where
  it lies under the one over it (the surface over the first) and no shape holds it; a shape's
  outline where no shape before it holds it, under the surface and above the model's bottom; the
  surface whole.
- Each interface is read every sample step (interfaces.sample_step_m). A piece ends where its
  interface meets what hides it: a shape's outline, the surface, the interface over it (of the
  surface and the interfaces over it, the one drawn lowest there, the upper of a tie), the window's
  side, the model's bottom; that point is a point of both (a pin in the other), so that a mesh joins
  them, no sliver between.
- A boundary between two parts of one material is not seen (a part is a layer or a shape, what
  picture.owners finds; the background is no material's). Each piece but the surface's is cut at
  its pins into stretches, each between the same two parts all along: those holding the points
  VERTEX_TOLERANCE_M either side of it, square to it, at SIDE_POINT_COUNT of its points at most,
  spread along it. A stretch where more than half of them are two parts of one material is left
  out; the stretches kept next to each other are one piece again (an outline kept whole, closed).
- A straight piece keeps its corners, its pins and its ends; a smooth one MAX_SPLINE_POINT_COUNT
  points at most, its pins and ends among them. An outline seen whole begins at its first pin, if
  it has one: a mesh makes a smooth one a spline closed on its first point, which, a sample of its
  own beside a pin, would leave a sliver between them.
- The bottom's stretches: where a shape holds the model's bottom, of another material than the
  half-space under it (or over the background), between the points where pieces end on it and the
  window's sides. The sides' elevations: where pieces end on the window's sides, and the bottom's
  corner where a stretch reaches one."""

import math
from enum import IntEnum
from itertools import pairwise

import numpy as np

from sigpipe.algorithms.grounds.drawing.columns import BACKGROUND, first_owners
from sigpipe.algorithms.grounds.drawing.interfaces import (
    along,
    drawn_depths_m,
    drawn_points_m,
    outline_holds,
    sample_step_m,
    surface_depths_m,
)
from sigpipe.algorithms.grounds.drawing.picture import owners
from sigpipe.objects.coordinate import POSITION_MARGIN_M
from sigpipe.objects.grounds.boundaries import VERTEX_TOLERANCE_M, Boundary, VisiblePieces
from sigpipe.objects.grounds.drawing import (
    AnyShape,
    Circle,
    Drawing,
    Ellipse,
    Interface,
    Outline,
    Rectangle,
)

# A smooth piece's points, at most.
MAX_SPLINE_POINT_COUNT = 400
# The points of a stretch read for the parts either side of it, at most: what touches it at a point
# (a round on an interface) lies at one of them at most.
SIDE_POINT_COUNT = 9
# A crossing this far past a segment's ends (a fraction of it) still meets it: its float error.
_CROSSING_MARGIN = 1e-9
# Two segments this close to parallel (the sine of their angle) do not cross.
_PARALLEL_SINE = 1e-12

# An interface read: its samples (n, 2: x and depth; m), which of them it is drawn through (kept by
# a straight piece), whether it is closed, whether it is smooth.
type _Read = tuple[np.ndarray, np.ndarray, bool, bool]
# A point on an interface: where along it (a sample's index, plus the fraction of the segment to the
# next), the point (x, depth; m).
type _Spot = tuple[float, np.ndarray]


class _Kind(IntEnum):
    """What a point of a piece is."""

    SAMPLE = 0
    CORNER = 1  # a sample the interface is drawn through
    PIN = 2  # where another interface's piece ends on it
    JUNCTION = 3  # where its own piece ends


type _Entry = tuple[float, np.ndarray, _Kind]
# A piece seen: its entries, and whether it is closed.
type _Run = tuple[list[_Entry], bool]


def visible_pieces(drawing: Drawing, start_m: float, end_m: float) -> VisiblePieces:
    """What one sees of the interfaces of `drawing` from `start_m` to `end_m` (m along the profile,
    its window, within its span) (the module says how)."""
    window_m = (max(start_m, drawing.span_m[0]), min(end_m, drawing.span_m[1]))
    read = [
        _read(drawing.surface, drawing),
        *(_read(interface, drawing) for interface in drawing.interfaces),
        *(_read(shape, drawing) for shape in drawing.shapes),
    ]
    pins: list[list[_Spot]] = [[] for _ in read]
    junctions: list[list[_Spot]] = [[] for _ in read]
    bottom_positions_m: list[float] = []
    hidden: list[np.ndarray] = []
    for index in range(len(read)):
        hiding = _hiding(drawing, read, index, window_m)
        hidden.append(np.any(hiding, axis=0))
        for spot, cover, pin in _junctions(drawing, read, index, hiding, window_m):
            junctions[index].append(spot)
            if pin is not None:
                pins[cover].append(pin)
            elif cover == _bottom_row(read):
                bottom_positions_m.append(float(spot[1][0]))
    seen = [_seen(read[index], hidden[index], junctions[index], pins[index]) for index in range(len(read))]  # fmt: skip
    seen[1:] = _parted(drawing, seen[1:])  # the surface (the first) seen whole
    pieces = [_pieces(runs, read[index][3]) for index, runs in enumerate(seen)]
    first_shape = 1 + len(drawing.interfaces)
    bottom = _bottom(drawing, bottom_positions_m, window_m)
    ends_m = [
        piece.points_m[[0, -1]]
        for interface_pieces in pieces[1:]
        for piece in interface_pieces
        if not piece.closed
    ]
    ends_m = np.vstack([*ends_m, *(stretch.points_m for stretch in bottom), np.zeros((0, 2))])
    return VisiblePieces(
        surface=pieces[0][0],
        interfaces=tuple(pieces[1:first_shape]),
        shapes=tuple(pieces[first_shape:]),
        bottom=bottom,
        start_elevations_m=_elevations_on(ends_m, window_m[0]),
        end_elevations_m=_elevations_on(ends_m, window_m[1]),
    )


def thinned(points_m: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """`points_m` (n, 2) of a smooth line, MAX_SPLINE_POINT_COUNT of them at most: every one
    `kept` says (booleans, n), the rest evenly by index."""
    if len(points_m) <= MAX_SPLINE_POINT_COUNT:
        return points_m
    free = np.flatnonzero(~kept)
    room = max(MAX_SPLINE_POINT_COUNT - int(kept.sum()), 0)
    chosen = kept.copy()
    if room and free.size:
        chosen[free[np.unique(np.round(np.linspace(0, free.size - 1, room)).astype(np.int64))]] = (
            True
        )
    return points_m[chosen]


def _at(positions_m: np.ndarray, points_m: np.ndarray) -> np.ndarray:
    """Whether each of `positions_m` (m) is one of `points_m`, within POSITION_MARGIN_M."""
    near = np.abs(positions_m[:, None] - points_m[None, :]) <= POSITION_MARGIN_M
    return near.any(axis=1)  # pyright: ignore[reportReturnType]


def _read(item: AnyShape | Interface | None, drawing: Drawing) -> _Read:
    """`item`'s interface as drawn (None: the surface of a drawing without one, at 0 m) read every
    sample step: straight, through its corners; smooth, its samples."""
    step_m = sample_step_m(drawing)
    match item:
        case None:
            positions_m = along(np.array(drawing.span_m), step_m)
            corners = _at(positions_m, np.array(drawing.span_m))
            return np.column_stack((positions_m, np.zeros(positions_m.size))), corners, False, False
        case Interface() if item.smooth and len(item.points_m) > 1:
            drawn_m = drawn_points_m(item, drawing)
            return drawn_m, np.ones(len(drawn_m), dtype=bool), False, True
        case Interface():
            drawn_m = drawn_points_m(item, drawing)
            positions_m = along(drawn_m[:, 0], step_m)
            points_m = np.column_stack((positions_m, np.interp(positions_m, *drawn_m.T)))
            return points_m, _at(positions_m, drawn_m[:, 0]), False, False
        case Circle() | Ellipse() | Outline(smooth=True):
            drawn_m = drawn_points_m(item, drawing)
            return drawn_m, np.ones(len(drawn_m), dtype=bool), True, True
        case Outline() | Rectangle():
            corners_m = drawn_points_m(item, drawing)
            edges: list[np.ndarray] = []
            for corner_m, next_m in zip(corners_m, np.roll(corners_m, -1, axis=0), strict=True):
                count = max(1, math.ceil(math.dist(corner_m, next_m) / step_m))
                edges.append(corner_m + (next_m - corner_m) * (np.arange(count) / count)[:, None])
            corners = np.concatenate([np.arange(len(edge)) == 0 for edge in edges])
            return np.vstack(edges), corners, True, False


def _bottom_row(read: list[_Read]) -> int:
    """The row of _hiding's for the model's bottom; the window's start side's and end side's the
    next."""
    return len(read)


def _hiding(
    drawing: Drawing, read: list[_Read], index: int, window_m: tuple[float, float]
) -> np.ndarray:
    """What hides each sample of interface `index` of `read` (the surface, the interfaces, the
    shapes): (interfaces + 3, samples) booleans, a row per interface, then the model's bottom, the
    start and the end of `window_m` (m along the profile), on which an interface ends."""
    points_m, _, _, _ = read[index]
    x_m, depths_m = points_m.T
    bottom = _bottom_row(read)
    hiding = np.zeros((bottom + 3, len(points_m)), dtype=bool)
    hiding[bottom + 1] = x_m <= window_m[0]
    hiding[bottom + 2] = x_m >= window_m[1]
    first_shape = 1 + len(drawing.interfaces)
    if 0 < index < first_shape:  # an interface: under the surface and the interfaces over it
        over_m = np.vstack(
            [
                surface_depths_m(drawing, x_m),
                *(drawn_depths_m(drawing.interfaces[upper], x_m) for upper in range(index - 1)),
            ]
        )
        on = np.flatnonzero(depths_m <= over_m.max(axis=0) + POSITION_MARGIN_M)
        hiding[over_m.argmax(axis=0)[on], on] = True
        shapes = range(first_shape, len(read))
    elif index >= first_shape:  # a shape: under the shapes before it, the surface, the bottom
        hiding[0] = depths_m <= surface_depths_m(drawing, x_m) + POSITION_MARGIN_M
        hiding[bottom] = depths_m >= drawing.depth_m
        shapes = range(first_shape, index)
    else:
        shapes = range(0)
    for shape in shapes:
        hiding[shape] = outline_holds(read[shape][0], drawing, x_m, depths_m)
    return hiding


def _junctions(
    drawing: Drawing,
    read: list[_Read],
    index: int,
    hiding: np.ndarray,
    window_m: tuple[float, float],
) -> list[tuple[_Spot, int, _Spot | None]]:
    """Where interface `index` of `read` turns hidden or seen, on what hides it there (`hiding`'s,
    over `window_m`): the point on the interface, what it lies on (_hiding's row) and, on an
    interface, the point on that interface (its pin). Turning hidden, the first such point after the
    last sample seen; turning seen, the last before the first sample seen. With none found (an
    interface along what hides it), the hidden sample, pinned to the nearest point of the interface
    hiding it."""
    points_m, _, closed, _ = read[index]
    hidden = np.any(hiding, axis=0)
    count = len(points_m)
    following = np.roll(hidden, -1) if closed else hidden[1:]
    found: list[tuple[_Spot, int, _Spot | None]] = []
    for segment in np.flatnonzero(hidden[: following.size] != following).tolist():
        entering = not hidden[segment]
        hidden_sample = (segment + 1) % count if entering else segment
        start_m, end_m = points_m[segment], points_m[(segment + 1) % count]
        covers = np.flatnonzero(hiding[:, hidden_sample]).tolist()
        crossings = [found for cover in covers for found in _crossings(drawing, read, start_m, end_m, cover, window_m)]  # fmt: skip
        if crossings:
            fraction, point_m, cover, pin = (min if entering else max)(crossings, key=lambda found: found[0])  # fmt: skip
        else:
            fraction, point_m, cover = (
                (1.0 if entering else 0.0),
                points_m[hidden_sample],
                covers[0],
            )
            pin = _nearest(read[cover], point_m) if cover < len(read) else None
        found.append(((segment + fraction, point_m), cover, pin))
    return found


def _crossings(
    drawing: Drawing,
    read: list[_Read],
    start_m: np.ndarray,
    end_m: np.ndarray,
    cover: int,
    window_m: tuple[float, float],
) -> list[tuple[float, np.ndarray, int, _Spot | None]]:
    """Where the segment from `start_m` to `end_m` (x, depth; m) crosses `cover` (_hiding's row:
    an interface of `read`, or the model's bottom or a side of `window_m`, exactly): each crossing's
    fraction along the segment, its point, the cover and its pin on an interface (None on the
    bottom and the sides)."""
    step_m = end_m - start_m
    if cover >= len(read):
        bottom = _bottom_row(read)
        axis, value = (1, drawing.depth_m) if cover == bottom else (0, window_m[cover - bottom - 1])
        if abs(step_m[axis]) <= POSITION_MARGIN_M:  # along the cover: no one crossing
            return []
        fraction = float((value - start_m[axis]) / step_m[axis])
        if not -_CROSSING_MARGIN <= fraction <= 1 + _CROSSING_MARGIN:
            return []
        fraction = min(max(fraction, 0.0), 1.0)
        point_m = start_m + fraction * step_m
        point_m[axis] = value  # on it exactly
        return [(fraction, point_m, cover, None)]
    points_m, _, closed, _ = read[cover]
    firsts_m = points_m if closed else points_m[:-1]
    edges_m = (np.roll(points_m, -1, axis=0) if closed else points_m[1:]) - firsts_m
    across = step_m[0] * edges_m[:, 1] - step_m[1] * edges_m[:, 0]
    offsets_m = firsts_m - start_m
    with np.errstate(divide="ignore", invalid="ignore"):
        fractions = (offsets_m[:, 0] * edges_m[:, 1] - offsets_m[:, 1] * edges_m[:, 0]) / across
        edge_fractions = (offsets_m[:, 0] * step_m[1] - offsets_m[:, 1] * step_m[0]) / across
    low, high = -_CROSSING_MARGIN, 1 + _CROSSING_MARGIN
    meeting = (
        (np.abs(across) > _PARALLEL_SINE * np.hypot(*step_m) * np.hypot(*edges_m.T))
        & (fractions >= low) & (fractions <= high)
        & (edge_fractions >= low) & (edge_fractions <= high)
    )  # fmt: skip
    found: list[tuple[float, np.ndarray, int, _Spot | None]] = []
    for edge in np.flatnonzero(meeting).tolist():
        fraction = min(max(float(fractions[edge]), 0.0), 1.0)
        edge_fraction = min(max(float(edge_fractions[edge]), 0.0), 1.0)
        point_m = firsts_m[edge] + edge_fraction * edges_m[edge]
        found.append((fraction, point_m, cover, (edge + edge_fraction, point_m)))
    return found


def _nearest(interface: _Read, point_m: np.ndarray) -> _Spot:
    """The point of `interface` nearest `point_m` (x, depth; m), and where along it."""
    points_m, _, closed, _ = interface
    firsts_m = points_m if closed else points_m[:-1]
    edges_m = (np.roll(points_m, -1, axis=0) if closed else points_m[1:]) - firsts_m
    lengths = np.maximum((edges_m**2).sum(axis=1), np.finfo(float).tiny)
    us = np.clip(((point_m - firsts_m) * edges_m).sum(axis=1) / lengths, 0.0, 1.0)
    nearest_m = firsts_m + us[:, None] * edges_m
    edge = int(np.argmin(np.hypot(*(nearest_m - point_m).T)))
    return edge + float(us[edge]), nearest_m[edge]


def _seen(
    interface: _Read, hidden: np.ndarray, junctions: list[_Spot], pins: list[_Spot]
) -> list[_Run]:
    """The pieces of `interface` seen (`hidden`: each sample's), each from a junction or its start
    to a junction or its end (`junctions`), `pins` among their points: its samples within
    VERTEX_TOLERANCE_M of a junction or a pin are those, and a pin there of a junction the junction.
    Closed and seen whole, it begins at its first pin, if it has one."""
    points_m, corners, closed, _ = interface
    count = len(points_m)
    exact: list[_Entry] = []
    spots = [(spot, _Kind.JUNCTION) for spot in junctions] + [(spot, _Kind.PIN) for spot in pins]
    for (where, point_m), kind in sorted(spots, key=lambda item: item[0][0]):
        if exact and np.hypot(*(exact[-1][1] - point_m)) <= VERTEX_TOLERANCE_M:
            if kind == _Kind.PIN:
                continue  # a point already there
            if exact[-1][2] == _Kind.PIN:
                exact.pop()  # a junction there is the point
        exact.append((where, point_m, kind))
    kept = np.ones(count, dtype=bool)
    for where, point_m, _ in exact:
        for sample in {math.floor(where) % count, math.ceil(where) % count}:
            kept[sample] &= np.hypot(*(points_m[sample] - point_m)) > VERTEX_TOLERANCE_M
    samples: list[_Entry] = [
        (float(sample), points_m[sample], _Kind.CORNER if corners[sample] else _Kind.SAMPLE)
        for sample in np.flatnonzero(kept).tolist()
    ]
    entries = sorted(
        exact + samples, key=lambda entry: entry[0]
    )  # stable: a point before its sample's place
    if closed and not hidden.any():
        first = next((i for i, entry in enumerate(entries) if entry[2] == _Kind.PIN), 0)
        return [(entries[first:] + entries[:first], True)]
    if hidden.all():
        return []
    seen = not hidden[0]
    if closed:  # from its first hidden sample, once round
        first = float(np.flatnonzero(hidden)[0])
        entries = [entry for entry in entries if entry[0] >= first] + [entry for entry in entries if entry[0] < first]  # fmt: skip
        seen = False
    found: list[_Run] = []
    current: list[_Entry] = []
    for entry in entries:
        if entry[2] == _Kind.JUNCTION:
            if seen:
                found.append(([*current, entry], False))
            current = [entry]
            seen = not seen
        elif seen:
            current.append(entry)
    if seen:
        found.append((current, False))
    return found


def _parted(drawing: Drawing, interfaces: list[list[_Run]]) -> list[list[_Run]]:
    """The pieces of each of `interfaces` (interfaces of `drawing`) without their stretches between
    two parts of one material (_one_material, all read at once), each from a pin or an end of its
    piece to the next (_stretches): the stretches of a piece kept next to each other one piece
    (_joined)."""
    cut = [[_stretches(*run) for run in runs] for runs in interfaces]
    ones = iter(_one_material(drawing, [stretch for runs in cut for stretches in runs for stretch in stretches]))  # fmt: skip
    found: list[list[_Run]] = []
    for runs, runs_cut in zip(interfaces, cut, strict=True):
        found.append([])
        for run, stretches in zip(runs, runs_cut, strict=True):
            found[-1] += _joined(run, stretches, [not next(ones) for _ in stretches])
    return found


def _stretches(entries: list[_Entry], closed: bool) -> list[list[_Entry]]:
    """The stretches of the piece through `entries` (`closed` or not), each from a pin or an end
    of it to the next (a closed one's last back to its first entry)."""
    loop = entries + entries[:1] if closed else entries
    cuts = {0, len(loop) - 1} | {i for i, entry in enumerate(entries) if entry[2] == _Kind.PIN}
    return [loop[start : end + 1] for start, end in pairwise(sorted(cuts))]


def _joined(run: _Run, stretches: list[list[_Entry]], kept: list[bool]) -> list[_Run]:
    """The pieces through the `stretches` of the piece `run` (_stretches') `kept`, those next to
    each other one: `run` where all are; a closed one's from the stretch after the first left out,
    once round."""
    if all(kept):
        return [run]
    if run[1]:  # closed
        first = kept.index(False) + 1
        stretches, kept = stretches[first:] + stretches[:first], kept[first:] + kept[:first]
    found: list[_Run] = []
    for stretch, keep, joined in zip(stretches, kept, [False, *kept[:-1]], strict=True):
        if keep and joined:
            found[-1][0].extend(stretch[1:])
        elif keep:
            found.append((stretch, False))
    return found


def _one_material(drawing: Drawing, stretches: list[list[_Entry]]) -> list[bool]:
    """Whether each of `stretches` (each its entries, of interfaces of `drawing`) lies between two
    parts of one material: more than half of SIDE_POINT_COUNT of its inner points at most, spread
    along it (its middle, where it has none), have two parts of one material (_of_one_material)
    VERTEX_TOLERANCE_M either side of it, square to it."""
    if not stretches:
        return []
    sides_m: list[np.ndarray] = []  # each stretch's points either side (2, k, 2: x, depth; m)
    for stretch in stretches:
        points_m = np.array([point_m for _, point_m, _ in stretch])
        if len(points_m) == 2:
            points_m = np.array([points_m[0], points_m.mean(axis=0), points_m[1]])
        inner = np.unique(np.linspace(1, len(points_m) - 2, SIDE_POINT_COUNT).round().astype(np.int64))  # fmt: skip
        along_m = points_m[inner + 1] - points_m[inner - 1]
        across = np.column_stack((-along_m[:, 1], along_m[:, 0])) / np.hypot(*along_m.T)[:, None]
        sides_m.append(points_m[inner] + np.array([[[1.0]], [[-1.0]]]) * VERTEX_TOLERANCE_M * across)  # fmt: skip
    x_m, depths_m = np.moveaxis(np.concatenate(sides_m, axis=1), -1, 0)
    ones = _of_one_material(drawing, *owners(drawing, x_m, depths_m))
    counts = np.cumsum([side_m.shape[1] for side_m in sides_m])[:-1]
    return [2 * int(one.sum()) > one.size for one in np.split(ones, counts)]


def _of_one_material(drawing: Drawing, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Whether each of the parts `first` and the one of `second` beside it (picture.owners') are
    two parts of `drawing` of one material: two, neither the background, whose materials are equal
    (columns.first_owners')."""
    one = (first != second) & (first != BACKGROUND) & (second != BACKGROUND)
    firsts = first_owners(drawing)
    one[one] = firsts[first[one]] == firsts[second[one]]
    return one


def _pieces(runs: list[_Run], smooth: bool) -> tuple[Boundary, ...]:
    """The pieces through `runs` (_piece's), but those of a point."""
    found = [_piece(entries, smooth, closed=closed) for entries, closed in runs]
    return tuple(
        piece
        for piece in found
        if len(piece.points_m) > 1 and np.ptp(piece.points_m, axis=0).max() > VERTEX_TOLERANCE_M
    )


def _piece(entries: list[_Entry], smooth: bool, *, closed: bool) -> Boundary:
    """A piece through `entries`, in m along the profile and elevation: straight, its corners, pins
    and ends; smooth, MAX_SPLINE_POINT_COUNT points at most (thinned), its pins and ends among
    them."""
    points_m = np.array([point_m for _, point_m, _ in entries]).reshape(-1, 2)
    kinds = np.array([kind for _, _, kind in entries], dtype=np.int64)
    must = kinds >= _Kind.PIN
    if not closed and must.size:
        must[[0, -1]] = True
    chosen = thinned(points_m, must) if smooth else points_m[must | (kinds == _Kind.CORNER)]
    return Boundary(
        points_m=np.column_stack((chosen[:, 0], 0.0 - chosen[:, 1])), smooth=smooth, closed=closed
    )


def _bottom(
    drawing: Drawing, positions_m: list[float], window_m: tuple[float, float]
) -> tuple[Boundary, ...]:
    """The stretches of the model's bottom a shape holds (just over it), of another material than
    the ground under it (_of_one_material: the half-space, or the background), between the points
    where pieces end on it (`positions_m`, m along the profile) and the sides of `window_m`: (x,
    elevation; m)."""
    cuts_m: list[float] = []
    for position_m in sorted([*window_m, *positions_m]):
        if not cuts_m or position_m - cuts_m[-1] > VERTEX_TOLERANCE_M:
            cuts_m.append(position_m)
    stretches_m = np.array(list(pairwise(cuts_m))).reshape(-1, 2)
    if not stretches_m.size:
        return ()
    margins_m = np.array([[-POSITION_MARGIN_M], [POSITION_MARGIN_M]])  # just over it, just under
    over, under = owners(drawing, stretches_m.mean(axis=1), drawing.depth_m + margins_m)
    return tuple(
        Boundary(points_m=np.column_stack((ends_m, np.full(2, -drawing.depth_m))))
        for ends_m in stretches_m[(over != under) & ~_of_one_material(drawing, over, under)]
    )


def _elevations_on(ends_m: np.ndarray, side_m: float) -> tuple[float, ...]:
    """The elevations (m) of `ends_m` (n, 2: x, elevation) on the side at `side_m` (m along the
    profile), from the top, each once."""
    found: list[float] = []
    on_side = np.abs(ends_m[:, 0] - side_m) <= VERTEX_TOLERANCE_M
    for elevation_m in sorted(ends_m[on_side, 1].tolist(), reverse=True):
        if not found or found[-1] - elevation_m > VERTEX_TOLERANCE_M:
            found.append(elevation_m)
    return tuple(found)
