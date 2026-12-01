"""The modes of a whole line at once. Each window's image becomes its ridges (segments: a column's
peak followed across frequency, up M0's lobe however steep while the image stays bright, split
where two ridges meet at a knee), then every segment of every window is labelled M0, M1, M2 or
none together, by dynamic programming along the line, as a geophysicist reads the modes from the
neighbouring images: M0 is the slowest ridge, a higher mode needs a slower one under it (here or,
where M0 has no energy, at the neighbours, whose same ridge is that mode) and starts above the
mode below it, the faster wherever two ridges overlap, one ridge keeps its mode from window to
window, and a mode's pieces join across a gap only where the continuation meets them. Nothing is
drawn where the image holds no ridge: a mode's curve keeps its gaps.

Curves a person picked are anchors: their labels never change, and the automatic segment on
their ridge is left to them. The labelling is exact over the labellings kept per window, the
same input giving the same labels; each segment's margin says how much worse the best labelling
giving it another label is: a small margin, a label the images leave open."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from sigpipe.algorithms.picking.dispersion.curve import (
    column_peaks,
    max_resolvable_wavelength,
    receiver_spacings,
    refined_peaks,
)
from sigpipe.base.dispersion_image import DispersionImage

# A curve picked by hand: its frequencies (Hz) and velocities (m/s), by mode number.
type HandCurves = Mapping[int, tuple[np.ndarray, np.ndarray]]


class LineRules(BaseModel):
    """How the ridges are found and labelled: in units of the image (its noise floor, its
    receivers' spacing and aperture) and of velocity ratios, the same on every line."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_strength: float = Field(
        default=0.1, gt=0, le=1, description="A peak's least height, from the floor (0) to 1."
    )
    min_share: float = Field(
        default=0.25, gt=0, le=1, description="A peak's least height over its column's highest."
    )
    vmin: float = Field(default=30.0, ge=0, description="m/s: under it, artefacts.")
    min_spacings: float = Field(
        default=2.0,
        gt=0,
        description="Shortest wavelength, in receiver spacings: λmin, under it the ridge may be its "
        "alias.",
    )
    max_lengths: float | None = Field(
        default=None,
        gt=0,
        description="Longest wavelength, in window lengths; null: no limit (G3 notes the points "
        "past three, beyond the window's reach).",
    )
    split: float = Field(
        default=0.08, ge=0, description="A peak within this |Δ ln v| of a stronger one: its lobe."
    )
    link: float = Field(
        default=0.04, gt=0, description="Largest |Δ ln v| between a ridge's neighbouring points."
    )
    link_slope: float = Field(
        default=2.0, gt=0, description="... or |d ln v / d ln f| between them, if larger."
    )
    bridge: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description="Neighbouring columns' peaks, the later slower, are one ridge however steep "
        "when the image stays this share of the stronger's height between them (a lobe).",
    )
    max_gap_hz: float = Field(default=2.0, ge=0, description="Widest gap a ridge is followed over.")
    knee: float = Field(
        default=1.5,
        gt=0,
        description="A segment is split where its log-log slope changes this much (two ridges "
        "met: a mode's steep branch running into another's flat one; one mode's pieces join).",
    )
    knee_span: float = Field(
        default=0.1, gt=0, description="The ln f each side of a point its slopes are measured over."
    )
    min_points: int = Field(default=5, ge=2, description="Fewest points of a segment.")
    constant_rise: float = Field(
        default=0.8, gt=0, description="A segment rising this steeply with f (log-log): artefact."
    )
    modes: int = Field(default=3, ge=1, description="Modes labelled: M0 up to M<modes-1>.")
    most_segments: int = Field(default=8, ge=1, description="Strongest segments labelled a window.")
    states: int = Field(default=64, ge=1, description="Labellings kept a window.")
    label_cost: float = Field(default=1.0, ge=0, description="Each segment given a mode.")
    unexplained: float = Field(
        default=1.0, ge=0, description="Each unit of height left unlabelled."
    )
    missing_lower: float = Field(
        default=0.1,
        ge=0,
        description="Each point of a higher mode with no slower mode under it (one faded there).",
    )
    below_cutoff: float = Field(
        default=1.0,
        ge=0,
        description="Each point of a higher mode under the lowest frequency of the mode below it, "
        "or without it: a mode starts above the one below, M0 from the lowest frequencies.",
    )
    lateral: float = Field(
        default=1.0, ge=0, description="Each shared point of one ridge labelled differently."
    )
    jump: float = Field(
        default=1.0, ge=0, description="Each shared point of one mode on two different ridges."
    )
    match: float = Field(
        default=0.1, gt=0, description="Median |Δ ln v| of two neighbours' segments: one ridge."
    )
    jumped: float = Field(
        default=0.25, gt=0, description="Median |Δ ln v| of two neighbours' segments: two ridges."
    )
    join_rise: float = Field(
        default=0.15,
        ge=0,
        description="A mode's next piece starts at most this much faster (ln): a small bump.",
    )
    join_fall: float = Field(
        default=0.3, ge=0, description="... and at most this much slower (ln) than the last ended."
    )
    min_shared: int = Field(
        default=3, ge=1, description="Points two segments share to be compared."
    )
    overlap_share: float = Field(
        default=0.25,
        gt=0,
        le=1,
        description="Two segments of a window overlap (two modes) when they share this share of "
        "the shorter's points; less, they may be pieces of one.",
    )


@dataclass(frozen=True, slots=True)
class Segment:
    """A ridge of one image: a peak followed across frequency, its height at each point."""

    fs: np.ndarray  # Hz, increasing
    vs: np.ndarray  # m/s
    strength: np.ndarray  # from the floor (0) to a plane wave's (1)

    @property
    def energy(self) -> float:
        return float(self.strength.sum())

    @property
    def velocity(self) -> float:
        return float(np.median(self.vs))


@dataclass(frozen=True)
class WindowSegments:
    """A window's segments, along the line at `xmid`, its curves picked by hand, and the
    verdicts a review gave on its pieces."""

    xmid: float
    segments: tuple[Segment, ...]
    hand: HandCurves = field(default_factory=dict)
    verdicts: tuple[Verdict, ...] = ()


@dataclass(frozen=True)
class Verdict:
    """What a review said of one piece of a window (a segment: its band, Hz, and its median
    velocity, m/s): the labels it may take, -1 none (not a ridge, or no mode)."""

    fmin: float
    fmax: float
    velocity: float
    labels: frozenset[int]


@dataclass(frozen=True)
class WindowLabels:
    """A window's labels: each automatic segment's mode number or None, and its margin (None:
    no labelling kept gives it another label); the segments on its hand curves' ridges left out."""

    xmid: float
    segments: tuple[Segment, ...]
    labels: tuple[int | None, ...]
    margins: tuple[float | None, ...]
    hand: HandCurves = field(default_factory=dict)


def segments_of(image: DispersionImage, rules: LineRules) -> list[Segment]:
    """The ridges of `image`: each column's peaks, from its floor 1/√N (N its receivers) up,
    from λmin (`min_spacings` receiver spacings) up in wavelength (to `max_lengths` window lengths
    when given) and above `vmin`, each linked to the ridge it continues across frequency."""
    fs = np.asarray(image.fs, dtype=np.float64)
    vs = np.asarray(image.vs, dtype=np.float64)
    floor = 1 / math.sqrt(len(image.acquisition.receivers))
    heights = np.clip((np.asarray(image.fv_map, dtype=np.float64) - floor) / (1 - floor), 0, 1)
    spacings = receiver_spacings(image.acquisition)
    aperture = max_resolvable_wavelength(image.acquisition)
    v, f = vs[None, :], fs[:, None]
    allowed = (v >= rules.vmin) & (f > 0)
    if spacings:
        allowed &= v >= rules.min_spacings * min(spacings) * f
    if aperture and rules.max_lengths is not None:
        allowed &= v <= rules.max_lengths * aperture * f
    held = np.where(allowed, heights, 0.0)
    highest = held.max(axis=1, keepdims=True)
    peaks = (
        column_peaks(heights)
        & allowed
        & (heights >= rules.min_strength)
        & (heights >= rules.min_share * highest)
    )
    return _linked(fs, vs, heights, _lobes(peaks, heights, vs, rules.split), rules)


def _lobes(peaks: np.ndarray, heights: np.ndarray, vs: np.ndarray, split: float) -> np.ndarray:
    """`peaks` without those within `split` (|Δ ln v|) of a stronger one in their column: maxima
    of one lobe, not two ridges."""
    kept = peaks.copy()
    log_v = np.log(np.maximum(vs, 1e-9))
    for row in np.flatnonzero(peaks.sum(axis=1) > 1):
        cells = [int(one) for one in np.flatnonzero(peaks[row])]
        held: list[int] = []
        for cell in sorted(cells, key=lambda one: (-heights[row, one], one)):
            if any(abs(log_v[cell] - log_v[other]) <= split for other in held):
                kept[row, cell] = False
            else:
                held.append(cell)
    return kept


def _linked(
    fs: np.ndarray, vs: np.ndarray, heights: np.ndarray, peaks: np.ndarray, rules: LineRules
) -> list[Segment]:
    """The peaks linked column by column, from the lowest frequency: each to the open ridge whose
    last point it continues best (within `link`, or `link_slope` in log-log; from the column
    before, slower, however steep, when the image stays bright between them: M0's lobe rising at
    the lowest frequencies), the strongest first; a ridge left more than `max_gap_hz` without a
    point ends."""
    open_: list[list[tuple[int, float, float]]] = []  # each: (row, velocity, height) points
    done: list[list[tuple[int, float, float]]] = []
    for row in range(fs.size):
        cells = np.flatnonzero(peaks[row])
        if cells.size:
            velocities = refined_peaks(heights, vs, np.full(cells.size, row), cells)
            order = sorted(
                range(cells.size), key=lambda i: (-heights[row, cells[i]], velocities[i])
            )
            taken: set[int] = set()
            for i in order:
                velocity, height = float(velocities[i]), float(heights[row, cells[i]])
                best, distance = None, math.inf
                for k, ridge in enumerate(open_):
                    last_row, last_v, last_height = ridge[-1]
                    if k in taken or last_row == row:
                        continue
                    step = abs(math.log(velocity / last_v))
                    reach = max(
                        rules.link, rules.link_slope * abs(math.log(fs[row] / fs[last_row]))
                    )
                    bridged = (
                        last_row == row - 1
                        and velocity < last_v
                        and _bright_between(
                            heights[last_row : row + 1],
                            vs,
                            (velocity, last_v),
                            rules.bridge * max(height, last_height),
                        )
                    )
                    if (step <= reach or bridged) and step < distance:
                        best, distance = k, step
                if best is None:
                    open_.append([(row, velocity, height)])
                    taken.add(len(open_) - 1)
                else:
                    open_[best].append((row, velocity, height))
                    taken.add(best)
        still: list[list[tuple[int, float, float]]] = []
        for ridge in open_:
            (done if fs[row] - fs[ridge[-1][0]] > rules.max_gap_hz else still).append(ridge)
        open_ = still
    segments: list[Segment] = []
    for ridge in sorted(done + open_, key=lambda one: (one[0][0], one[0][1])):
        if len(ridge) < rules.min_points:
            continue
        rows = np.array([point[0] for point in ridge])
        whole = Segment(
            fs=fs[rows],
            vs=np.array([point[1] for point in ridge]),
            strength=np.array([point[2] for point in ridge]),
        )
        segments += [one for one in _split(whole, rules) if _rise(one) < rules.constant_rise]
    return segments


def _split(segment: Segment, rules: LineRules) -> list[Segment]:
    """`segment` split at its sharpest knee, where its log-log slope (over `knee_span` of ln f
    each side) changes more than `knee`, and each piece again: two ridges met there; each piece
    at least `min_points`."""
    lf, lv = np.log(segment.fs), np.log(segment.vs)
    best, at = rules.knee, None
    for j in range(rules.min_points - 1, lf.size - rules.min_points + 1):
        before = np.flatnonzero(lf <= lf[j] - rules.knee_span)
        after = np.flatnonzero(lf >= lf[j] + rules.knee_span)
        if before.size == 0 or after.size == 0:
            continue
        i, k = int(before[-1]), int(after[0])
        change = abs((lv[j] - lv[i]) / (lf[j] - lf[i]) - (lv[k] - lv[j]) / (lf[k] - lf[j]))
        if change > best:
            best, at = change, j
    if at is None:
        return [segment]
    pieces = (slice(0, at + 1), slice(at + 1, None))
    return [
        piece
        for part in pieces
        for piece in _split(
            Segment(fs=segment.fs[part], vs=segment.vs[part], strength=segment.strength[part]),
            rules,
        )
    ]


def _bright_between(
    columns: np.ndarray, vs: np.ndarray, between: tuple[float, float], least: float
) -> bool:
    """Whether, at every velocity `between` two points of neighbouring `columns` (heights,
    [2, n_v]), one of them reaches `least`: one ridge passing between the columns, without a
    trough."""
    low, high = sorted(between)
    cells = (vs >= low) & (vs <= high)
    return not cells.any() or float(columns[:, cells].max(axis=0).min()) >= least


def _rise(segment: Segment) -> float:
    """The segment's log-log slope of velocity against frequency."""
    if segment.fs.size < 3 or segment.fs[-1] <= segment.fs[0]:
        return 0.0
    return float(np.polyfit(np.log(segment.fs), np.log(segment.vs), 1)[0])


def label_line(windows: Sequence[WindowSegments], rules: LineRules) -> list[WindowLabels]:
    """Every automatic segment of `windows` (in their order along the line) labelled at once: the
    labelling of least cost over the line, each window's `states` best labellings by its own
    costs kept, its neighbours' costs between them; each segment's margin from the costs of the
    best labelling giving it another label."""
    prepared = [_prepared(window, rules) for window in windows]
    states = [_states(one, rules) for one in prepared]
    nodes = [np.array([cost for _, cost in found]) for found in states]
    labels = [np.array([list(one) for one, _ in found], dtype=int) for found in states]
    transitions = [
        _transitions(a, b, la, lb, rules)
        for (a, b), (la, lb) in zip(pairwise(prepared), pairwise(labels), strict=True)
    ]
    forward = [nodes[0]]
    for step, node in zip(transitions, nodes[1:], strict=True):
        forward.append(node + np.min(forward[-1][:, None] + step, axis=0))
    backward = [np.zeros_like(nodes[-1])]
    for step, node in zip(reversed(transitions), reversed(nodes[1:]), strict=True):
        backward.insert(0, np.min(step + (node + backward[0])[None, :], axis=1))
    totals = [f + b for f, b in zip(forward, backward, strict=True)]
    if not totals:
        return []
    # The best labelling, read forward from the first window: each window's best state after
    # the one before (the lowest on a tie).
    path = [int(np.argmin(totals[0]))]
    optimum = float(totals[0][path[0]])
    for i, step in enumerate(transitions):
        path.append(int(np.argmin(step[path[-1]] + nodes[i + 1] + backward[i + 1])))
    found: list[WindowLabels] = []
    for i, one in enumerate(prepared):
        chosen = labels[i][path[i]] if labels[i].size else np.zeros(0, dtype=int)
        margins: list[float | None] = []
        for j in range(len(one.automatic)):
            other = labels[i][:, j] != chosen[j]
            margins.append(float(totals[i][other].min() - optimum) if other.any() else None)
        found.append(
            WindowLabels(
                xmid=one.xmid,
                segments=one.automatic,
                labels=tuple(int(label) if label >= 0 else None for label in chosen),
                margins=tuple(margins),
                hand=one.hand,
            )
        )
    return found


def mode_points(labelled: WindowLabels) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Each mode's points in a window: its segments' frequencies and velocities, by frequency;
    where two of its pieces meet at a frequency, the stronger point."""
    found: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for label in sorted({one for one in labelled.labels if one is not None}):
        chosen = [
            s for s, one in zip(labelled.segments, labelled.labels, strict=True) if one == label
        ]
        fs = np.concatenate([segment.fs for segment in chosen])
        vs = np.concatenate([segment.vs for segment in chosen])
        strength = np.concatenate([segment.strength for segment in chosen])
        order = np.lexsort((-strength, fs))
        fs, vs = fs[order], vs[order]
        first = np.concatenate(([True], np.diff(fs) > 0))
        found[label] = (fs[first], vs[first])
    return found


@dataclass(frozen=True)
class _Prepared:
    """A window as the labelling sees it: its automatic segments (the strongest labelled, the
    others left), and its hand curves as segments of fixed labels."""

    xmid: float
    automatic: tuple[Segment, ...]
    labelled: tuple[int, ...]  # the automatic segments the labelling labels, by index
    fixed: tuple[tuple[Segment, int], ...]
    hand: HandCurves
    allowed: tuple[frozenset[int] | None, ...] = ()  # by automatic segment: a review's labels


def _prepared(window: WindowSegments, rules: LineRules) -> _Prepared:
    fixed = tuple(
        (Segment(fs=np.asarray(fs, float), vs=np.asarray(vs, float), strength=np.ones(len(fs))), n)
        for n, (fs, vs) in sorted(window.hand.items())
    )
    automatic = tuple(
        piece for segment in window.segments for piece in _around(segment, fixed, rules)
    )
    strongest = sorted(range(len(automatic)), key=lambda i: (-automatic[i].energy, i))
    labelled = tuple(sorted(strongest[: rules.most_segments]))
    allowed = tuple(_allowed(segment, window.verdicts, rules) for segment in automatic)
    return _Prepared(window.xmid, automatic, labelled, fixed, window.hand, allowed)


def _allowed(
    segment: Segment, verdicts: Sequence[Verdict], rules: LineRules
) -> frozenset[int] | None:
    """The labels a review let `segment` take: those of the verdicts on its piece (most of its
    points within their band, at their velocity); None, any."""
    found: frozenset[int] | None = None
    for verdict in verdicts:
        within = (segment.fs >= verdict.fmin) & (segment.fs <= verdict.fmax)
        if within.sum() < max(rules.min_shared, 0.5 * segment.fs.size):
            continue
        gap = abs(float(np.median(np.log(segment.vs[within]))) - math.log(verdict.velocity))
        if gap <= rules.match:
            found = verdict.labels if found is None else found & verdict.labels
    return found


def _around(
    segment: Segment, fixed: Sequence[tuple[Segment, int]], rules: LineRules
) -> list[Segment]:
    """`segment` without its points on a hand curve's ridge, within that curve's band (the
    person's), each piece left of at least `min_points`."""
    keep = np.ones(segment.fs.size, dtype=bool)
    for hand, _ in fixed:
        if _compared(segment, hand, rules)[1]:
            keep &= (segment.fs < hand.fs[0]) | (segment.fs > hand.fs[-1])
    if keep.all():
        return [segment]
    pieces: list[Segment] = []
    edges = np.flatnonzero(np.diff(np.concatenate(([0], keep.astype(int), [0]))))
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        if end - start >= rules.min_points:
            part = slice(int(start), int(end))
            pieces.append(
                Segment(fs=segment.fs[part], vs=segment.vs[part], strength=segment.strength[part])
            )
    return pieces


def _compared(a: Segment, b: Segment, rules: LineRules) -> tuple[int, bool, bool]:
    """What two segments share: the points of `a` within `b`'s band, and whether they are one
    ridge (their median |Δ ln v| within `match`) or two (`jumped` or more)."""
    within = (a.fs >= b.fs[0]) & (a.fs <= b.fs[-1])
    shared = int(within.sum())
    if shared < rules.min_shared:
        return shared, False, False
    other = np.interp(np.log(a.fs[within]), np.log(b.fs), np.log(b.vs))
    gap = float(np.median(np.abs(np.log(a.vs[within]) - other)))
    return shared, gap <= rules.match, gap >= rules.jumped


def _states(window: _Prepared, rules: LineRules) -> list[tuple[tuple[int, ...], float]]:
    """The window's `states` best labellings of its automatic segments (-1: none) and their own
    cost, by cost then labels: every labelling that orders the modes by velocity where segments
    overlap, gives overlapping segments different modes, and joins a mode's pieces only where
    the continuation meets them; the fixed labels of its hand curves held, and a review's labels
    while some labelling keeps them all (else they are set aside)."""
    segments = window.automatic
    chosen = window.labelled
    found: list[tuple[tuple[int, ...], float]] = []
    reviewed = bool(window.allowed)

    def extend(at: int, labels: list[int]) -> None:
        if at == len(chosen):
            full = [-1] * len(segments)
            for i, label in zip(chosen, labels, strict=True):
                full[i] = label
            if not _on_slower_ridge(window, full, rules):
                found.append((tuple(full), _cost(window, full, rules)))
            return
        segment = segments[chosen[at]]
        allowed = window.allowed[chosen[at]] if reviewed else None
        for label in range(-1, rules.modes):
            if allowed is not None and label not in allowed:
                continue
            if label >= 0 and not _fits(window, segment, label, chosen[:at], labels, rules):
                continue
            extend(at + 1, [*labels, label])

    extend(0, [])
    if not found and reviewed:
        reviewed = False
        extend(0, [])
    found.sort(key=lambda one: (one[1], one[0]))
    return found[: rules.states]


def _fits(
    window: _Prepared,
    segment: Segment,
    label: int,
    before: Sequence[int],
    labels: Sequence[int],
    rules: LineRules,
) -> bool:
    """Whether `segment` can take `label` beside the segments labelled before it and the hand
    curves: modes ordered by velocity wherever two ridges overlap, a mode's pieces apart and
    joined."""
    others = [(window.automatic[i], one) for i, one in zip(before, labels, strict=True) if one >= 0]
    pieces: list[Segment] = []
    for other, theirs in [*others, *window.fixed]:
        if _exclusive(segment, other, rules):
            if theirs == label or (label < theirs) != _slower(segment, other):
                return False
        elif theirs == label:
            pieces.append(other)
        elif not _ordered(segment, label, other, theirs, rules):
            return False
    # A mode's pieces joined to their neighbours in frequency only, each pair once.
    below = [piece for piece in pieces if piece.fs[0] < segment.fs[0]]
    above = [piece for piece in pieces if piece.fs[0] > segment.fs[0]]
    if below and not _joins(max(below, key=lambda piece: piece.fs[0]), segment, rules):
        return False
    return not above or _joins(segment, min(above, key=lambda piece: piece.fs[0]), rules)


def _exclusive(a: Segment, b: Segment, rules: LineRules) -> bool:
    """Whether two segments of a window share enough of their band to be two modes: at least
    `overlap_share` of the shorter's points (and `min_shared`); less, they may be pieces of one
    mode meeting where the ridge broke."""
    shared = min(
        int(((a.fs >= b.fs[0]) & (a.fs <= b.fs[-1])).sum()),
        int(((b.fs >= a.fs[0]) & (b.fs <= a.fs[-1])).sum()),
    )
    return shared >= max(rules.min_shared, rules.overlap_share * min(a.fs.size, b.fs.size))


def _two_ridges(a: Segment, b: Segment, rules: LineRules) -> bool:
    """Whether two segments of a window overlap, however little (`min_shared` points), on two
    ridges: apart there by more than `match`."""
    shared, same, _ = _compared(a, b, rules)
    return shared >= rules.min_shared and _compared(b, a, rules)[0] >= rules.min_shared and not same


def _on_slower_ridge(window: _Prepared, labels: Sequence[int], rules: LineRules) -> bool:
    """Whether a segment of a higher mode runs on a slower mode's ridge: within `match` of it,
    the slower mode followed across its pieces, or of where it ends or starts, just past them (a
    piece of the same ridge it breaks into, which two modes cannot share)."""
    modes: dict[int, list[Segment]] = {}
    for segment, label in zip(window.automatic, labels, strict=True):
        if label >= 0:
            modes.setdefault(label, []).append(segment)
    for segment, label in window.fixed:
        modes.setdefault(label, []).append(segment)
    for segment, label in zip(window.automatic, labels, strict=True):
        for lower in range(label):
            pieces = modes.get(lower)
            if not pieces:
                continue
            fs = np.concatenate([piece.fs for piece in pieces])
            order = np.argsort(fs)
            fs = fs[order]
            vs = np.concatenate([piece.vs for piece in pieces])[order]
            # Just past the slower mode's end or before its start, at its velocity there: on.
            if segment.fs[0] > fs[-1] and abs(math.log(segment.vs[0] / vs[-1])) <= rules.match:
                return True
            if segment.fs[-1] < fs[0] and abs(math.log(segment.vs[-1] / vs[0])) <= rules.match:
                return True
            within = (segment.fs >= fs[0]) & (segment.fs <= fs[-1])
            if within.sum() < rules.min_shared:
                continue
            there = np.interp(np.log(segment.fs[within]), np.log(fs), np.log(vs))
            if float(np.median(np.abs(np.log(segment.vs[within]) - there))) <= rules.match:
                return True
    return False


def _ordered(a: Segment, label_a: int, b: Segment, label_b: int, rules: LineRules) -> bool:
    """Whether two segments of different modes keep their order: the higher mode the faster
    where they overlap on two ridges, however little; apart in frequency, the higher mode at
    least as fast as the lower one could be there: ending below the lower one's start, faster
    than it starts (the lower mode rising toward the lowest frequencies, by `join_rise` at most
    where it bumps); starting past its end, no slower than it could have fallen to (`join_fall`,
    as across a mode's gap)."""
    high, low = (a, b) if label_a > label_b else (b, a)
    if _two_ridges(a, b, rules):
        return _slower(low, high)
    if high.fs[-1] < low.fs[0]:
        return math.log(float(high.vs[-1]) / float(low.vs[0])) >= -rules.join_rise
    if high.fs[0] > low.fs[-1]:
        return math.log(float(high.vs[0]) / float(low.vs[-1])) >= -rules.join_fall
    return True


def _slower(a: Segment, b: Segment) -> bool:
    """Whether `a` is slower than `b` where they overlap (their medians, apart)."""
    within = (a.fs >= b.fs[0]) & (a.fs <= b.fs[-1])
    if within.sum() == 0:
        return a.velocity < b.velocity
    other = np.interp(a.fs[within], b.fs, b.vs)
    return float(np.median(a.vs[within] - other)) < 0


def _joins(low: Segment, high: Segment, rules: LineRules) -> bool:
    """Whether `high` (the piece starting at the higher frequency) continues `low` as one mode:
    its first point at most `join_rise` faster and `join_fall` slower (ln) than `low` there (its
    last point, past its end)."""
    there = float(np.interp(float(high.fs[0]), low.fs, low.vs))
    step = math.log(float(high.vs[0]) / there)
    return -rules.join_fall <= step <= rules.join_rise


def _cost(window: _Prepared, labels: Sequence[int], rules: LineRules) -> float:
    """A labelling's own cost: each segment given a mode, the height left unlabelled, and each
    point of a higher mode with no slower mode under it (labelled or by hand): little where one
    faded, much under the lowest frequency of the mode below it. M0 is the slowest ridge, the
    modes are numbered from it, none skipped, each starting above the one below (a higher
    cutoff)."""
    cost = 0.0
    modes = [(s, label) for s, label in zip(window.automatic, labels, strict=True) if label >= 0]
    modes += list(window.fixed)
    for segment, label in zip(window.automatic, labels, strict=True):
        if label < 0:
            if any(segment is window.automatic[i] for i in window.labelled):
                cost += rules.unexplained * segment.energy
            continue
        cost += rules.label_cost
        if label > 0:
            slower = np.zeros(segment.fs.size, dtype=bool)
            starts: list[float] = []
            for other, theirs in modes:
                if theirs < label:
                    slower |= (segment.fs >= other.fs[0]) & (segment.fs <= other.fs[-1])
                if theirs == label - 1:
                    starts.append(float(other.fs[0]))
            early = segment.fs < min(starts) if starts else np.ones(segment.fs.size, dtype=bool)
            cost += rules.below_cutoff * float(early.sum())
            cost += rules.missing_lower * float((~slower & ~early).sum())
    return cost


def _taken_out(window: _Prepared, i: int) -> bool:
    """Whether a review took automatic segment `i` out (no mode): no ridge its neighbours'
    labels are compared with."""
    return bool(window.allowed) and window.allowed[i] == frozenset({-1})


def _transitions(
    a: _Prepared, b: _Prepared, la: np.ndarray, lb: np.ndarray, rules: LineRules
) -> np.ndarray:
    """[states of a, states of b]: the cost between neighbouring windows' labellings: one ridge
    labelled differently (each point shared), one mode on two different ridges."""
    cost = np.zeros((max(la.shape[0], 1), max(lb.shape[0], 1)))
    left = [
        (s, la[:, i] if la.size else np.zeros(0, int))
        for i, s in enumerate(a.automatic)
        if not _taken_out(a, i)
    ]
    left += [(s, np.full(max(la.shape[0], 1), n)) for s, n in a.fixed]
    right = [
        (s, lb[:, i] if lb.size else np.zeros(0, int))
        for i, s in enumerate(b.automatic)
        if not _taken_out(b, i)
    ]
    right += [(s, np.full(max(lb.shape[0], 1), n)) for s, n in b.fixed]
    for s, x in left:
        for t, y in right:
            if x.size == 0 or y.size == 0:
                continue
            shared, same, apart = _compared(s, t, rules)
            if same:
                cost += rules.lateral * shared * (x[:, None] != y[None, :])
            elif apart:
                cost += rules.jump * shared * ((x[:, None] == y[None, :]) & (x[:, None] >= 0))
    return cost
