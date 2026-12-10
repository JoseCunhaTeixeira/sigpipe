"""The modes of a whole line at once. Each window's image becomes its ridges (segments: a column's
peak followed across frequency, up mode 0's lobe however steep while the image stays bright, split
where two ridges meet at a knee), then every segment of every window is labelled mode 0, mode 1,
mode 2 or none together, by dynamic programming along the line, as a geophysicist reads the modes
from the neighbouring images: mode 0 is the slowest ridge, a higher mode needs a slower one under it
(here or, where mode 0 has no energy, at the neighbours, whose same ridge is that mode) and starts
above the mode below it, the faster wherever two ridges overlap, one ridge keeps its mode from
window to window, and a mode's pieces join across a gap only where the continuation meets them.
Nothing is drawn where the image holds no ridge: a mode's curve keeps its gaps.

Anchors, curves the labelling is given, keep their labels, and the automatic segment on their
ridge is left to them. The labelling is exact over the labellings kept per window, the
same input giving the same labels; each segment's margin says how much worse the best labelling
giving it another label is: a small margin, a label the images leave open."""

import math
from collections.abc import Mapping, Sequence
from itertools import pairwise

import numpy as np
from pydantic import Field

from sigpipe.algorithms.dispersion.picking.peaks import (
    column_peaks,
    curve_from_picks,
    refined_peaks,
    resample_runs,
)
from sigpipe.algorithms.dispersion.resolution import (
    max_resolvable_wavelength,
    noise_floor,
    receiver_spacings,
)
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    DispersionImage,
    WaveType,
    mode_name,
)
from sigpipe.objects.dispersion.picking import LineRules
from sigpipe.objects.model import Array, Model


def mode_curves(
    image: DispersionImage,
    labels: WindowLabels,
    wavelength_step_m: float,
    band_hz: tuple[float | None, float | None] = (None, None),
    low_ends_hz: Mapping[int, float] | None = None,
) -> list[DispersionCurve]:
    """The automatic curves of `image` from its `labels`: each mode its points
    within `band_hz` (Hz, a bound None: none), a higher mode's within the band of a slower one too
    (where the labels compare it with one: past it, nothing tells its mode), each mode from its
    `low_ends_hz` frequency up (by mode number, a review's: where its ridge holds), resampled over
    wavelength every `wavelength_step_m` metres piece by piece, each point's uncertainty from the
    window length that imaged it; none for a mode of its anchors."""
    points = mode_points(labels)
    spans = {
        number: (float(frequencies_hz.min()), float(frequencies_hz.max()))
        for number, (frequencies_hz, _) in points.items()
    }
    spans.update(
        {
            number: (float(np.min(frequencies_hz)), float(np.max(frequencies_hz)))
            for number, (frequencies_hz, _) in labels.anchors.items()
        }
    )
    curves: list[DispersionCurve] = []
    for number, (frequencies_hz, velocities_m_per_s) in points.items():
        if number in labels.anchors:
            continue
        low_hz, high_hz = band_hz
        if low_ends_hz and number in low_ends_hz:
            low_hz = max(low_ends_hz[number], low_hz) if low_hz is not None else low_ends_hz[number]
        keep = (
            np.zeros(frequencies_hz.size, dtype=bool)
            if number > 0
            else np.ones(frequencies_hz.size, dtype=bool)
        )
        for lower in range(number):
            if lower in spans:
                keep |= (frequencies_hz >= spans[lower][0]) & (frequencies_hz <= spans[lower][1])
        if low_hz is not None:
            keep &= frequencies_hz >= low_hz
        if high_hz is not None:
            keep &= frequencies_hz <= high_hz
        frequencies_hz, velocities_m_per_s = frequencies_hz[keep], velocities_m_per_s[keep]
        if frequencies_hz.size < 2:
            continue
        rows = np.argmin(np.abs(image.frequencies_hz[None, :] - frequencies_hz[:, None]), axis=1)
        curve = curve_from_picks(image, frequencies_hz, velocities_m_per_s, number)
        resampled = resample_runs(curve, rows, step_m=wavelength_step_m)
        if resampled.frequencies_hz.size >= 2:
            curves.append(resampled)
    return curves


# Curves the labelling is given, its anchors: each one's frequencies (Hz) and velocities (m/s),
# by mode number.
type AnchorCurves = Mapping[int, tuple[np.ndarray, np.ndarray]]


class Segment(Model):
    """A ridge of one image: a peak followed across frequency, its height at each point."""

    frequencies_hz: Array  # Hz, increasing
    velocities_m_per_s: Array  # m/s
    strengths: Array  # each point's, from the floor (0) to a plane wave's (1)

    @property
    def energy(self) -> float:
        return float(self.strengths.sum())

    @property
    def velocity_m_per_s(self) -> float:
        return float(np.median(self.velocities_m_per_s))


class WindowSegments(Model):
    """A window's segments, along the line at `xmid_m`, its anchors, and the verdicts a review
    gave on its pieces."""

    xmid_m: float
    segments: tuple[Segment, ...]
    anchors: AnchorCurves = Field(default_factory=dict)
    verdicts: tuple[Verdict, ...] = ()


class Verdict(Model):
    """What a review said of one piece of a window (a segment: its band, Hz, and its median
    velocity, m/s): the labels it may take, -1 none (not a ridge, or no mode)."""

    min_frequency_hz: float
    max_frequency_hz: float
    velocity_m_per_s: float
    labels: frozenset[int]


class WindowLabels(Model):
    """A window's labels: each automatic segment's mode number or None, and its margin (None:
    no labelling kept gives it another label); the segments on its anchors' ridges left out."""

    xmid_m: float
    segments: tuple[Segment, ...]
    labels: tuple[int | None, ...]
    margins: tuple[float | None, ...]
    anchors: AnchorCurves = Field(default_factory=dict)


class ModeSaid(Model):
    """What a window's labels say of one mode: the band its pieces span (Hz), and their least
    margin (how much worse the best labelling giving one of them another mode is; None: no
    labelling kept gives one another)."""

    min_frequency_hz: float
    max_frequency_hz: float
    margin: float | None = None


class LabelsSaid(Model):
    """What a window's labels say, as a record of its pick keeps them (labels_said): each mode's,
    by mode name, and its anchors' modes, by name."""

    modes: dict[str, ModeSaid]
    anchors: tuple[str, ...]


def labels_said(labels: WindowLabels, *, wave_type: WaveType) -> LabelsSaid:
    """What `labels`, a window's of `wave_type` waves, say: each mode's band (to the mHz) and its
    least margin (to 0.01), and its anchors' modes."""
    pieces: dict[int, list[tuple[Segment, float | None]]] = {}
    for segment, label, margin in zip(labels.segments, labels.labels, labels.margins, strict=True):
        if label is not None:
            pieces.setdefault(label, []).append((segment, margin))
    modes: dict[str, ModeSaid] = {}
    for mode, held in pieces.items():
        margins = [margin for _, margin in held if margin is not None]
        modes[mode_name(wave_type, mode)] = ModeSaid(
            min_frequency_hz=round(min(float(one.frequencies_hz[0]) for one, _ in held), 3),
            max_frequency_hz=round(max(float(one.frequencies_hz[-1]) for one, _ in held), 3),
            margin=round(min(margins), 2) if margins else None,
        )
    anchors = tuple(mode_name(wave_type, mode) for mode in sorted(labels.anchors))
    return LabelsSaid(modes=modes, anchors=anchors)


def segments_of(image: DispersionImage, rules: LineRules) -> list[Segment]:
    """The ridges of `image`: each column's peaks, from its noise floor (noise_floor) up,
    from λmin (`min_wavelength_in_spacings` receiver spacings) up in wavelength (to
    `max_wavelength_in_window_lengths` window lengths when given) and above `min_velocity_m_per_s`,
    each linked to the ridge it continues across frequency."""
    frequencies_hz = image.frequencies_hz
    velocities_m_per_s = image.velocities_m_per_s
    floor = noise_floor(image)
    heights = np.clip((np.asarray(image.energies, dtype=float) - floor) / (1 - floor), 0, 1)
    spacings_m = receiver_spacings(image.acquisition)
    aperture = max_resolvable_wavelength(image.acquisition)
    grid_velocities_m_per_s, grid_frequencies_hz = (
        velocities_m_per_s[None, :],
        frequencies_hz[:, None],
    )
    allowed = (grid_velocities_m_per_s >= rules.min_velocity_m_per_s) & (grid_frequencies_hz > 0)
    if spacings_m:
        allowed &= (
            grid_velocities_m_per_s
            >= rules.min_wavelength_in_spacings * min(spacings_m) * grid_frequencies_hz
        )
    if aperture and rules.max_wavelength_in_window_lengths is not None:
        allowed &= (
            grid_velocities_m_per_s
            <= rules.max_wavelength_in_window_lengths * aperture * grid_frequencies_hz
        )
    held = np.where(allowed, heights, 0.0)
    highest = held.max(axis=1, keepdims=True)
    peaks = (
        column_peaks(heights)
        & allowed
        & (heights >= rules.min_strength)
        & (heights >= rules.min_fraction * highest)
    )
    return _linked(
        frequencies_hz,
        velocities_m_per_s,
        heights,
        _lobes(peaks, heights, velocities_m_per_s, rules.split),
        rules,
    )


def _lobes(
    peaks: np.ndarray, heights: np.ndarray, velocities_m_per_s: np.ndarray, split: float
) -> np.ndarray:
    """`peaks` without those within `split` (|Δ ln v|) of a stronger one in their column: maxima
    of one lobe, not two ridges."""
    kept = peaks.copy()
    log_velocities = np.log(np.maximum(velocities_m_per_s, 1e-9))
    for row in np.flatnonzero(peaks.sum(axis=1) > 1):
        cells = [int(one) for one in np.flatnonzero(peaks[row])]
        held: list[int] = []
        for cell in sorted(cells, key=lambda one: (-heights[row, one], one)):
            if any(abs(log_velocities[cell] - log_velocities[other]) <= split for other in held):
                kept[row, cell] = False
            else:
                held.append(cell)
    return kept


def _linked(
    frequencies_hz: np.ndarray,
    velocities_m_per_s: np.ndarray,
    heights: np.ndarray,
    peaks: np.ndarray,
    rules: LineRules,
) -> list[Segment]:
    """The peaks linked column by column, from the lowest frequency: each to the open ridge whose
    last point it continues best (within `link`, or `link_slope` in log-log; from the column
    before, slower, however steep, when the image stays bright between them: mode 0's lobe rising at
    the lowest frequencies), the strongest first; a ridge left more than `max_frequency_gap_hz`
    without a point ends."""
    open_: list[list[tuple[int, float, float]]] = []  # each: (row, velocity, height) points
    done: list[list[tuple[int, float, float]]] = []
    for row in range(frequencies_hz.size):
        cells = np.flatnonzero(peaks[row])
        if cells.size:
            peak_velocities_m_per_s = refined_peaks(
                heights, velocities_m_per_s, np.full(cells.size, row), cells
            )
            order = sorted(
                range(cells.size),
                key=lambda i: (-heights[row, cells[i]], peak_velocities_m_per_s[i]),
            )
            taken: set[int] = set()
            for i in order:
                velocity_m_per_s, height = (
                    float(peak_velocities_m_per_s[i]),
                    float(heights[row, cells[i]]),
                )
                best, best_step = None, math.inf
                for ridge_index, ridge in enumerate(open_):
                    last_row, last_velocity_m_per_s, last_height = ridge[-1]
                    if ridge_index in taken or last_row == row:
                        continue
                    step = abs(math.log(velocity_m_per_s / last_velocity_m_per_s))
                    reach = max(
                        rules.link,
                        rules.link_slope
                        * abs(math.log(frequencies_hz[row] / frequencies_hz[last_row])),
                    )
                    bridged = (
                        last_row == row - 1
                        and velocity_m_per_s < last_velocity_m_per_s
                        and _bright_between(
                            heights[last_row : row + 1],
                            velocities_m_per_s,
                            (velocity_m_per_s, last_velocity_m_per_s),
                            rules.bridge * max(height, last_height),
                        )
                    )
                    if (step <= reach or bridged) and step < best_step:
                        best, best_step = ridge_index, step
                if best is None:
                    open_.append([(row, velocity_m_per_s, height)])
                    taken.add(len(open_) - 1)
                else:
                    open_[best].append((row, velocity_m_per_s, height))
                    taken.add(best)
        still: list[list[tuple[int, float, float]]] = []
        for ridge in open_:
            (
                done
                if frequencies_hz[row] - frequencies_hz[ridge[-1][0]] > rules.max_frequency_gap_hz
                else still
            ).append(ridge)
        open_ = still
    segments: list[Segment] = []
    for ridge in sorted(done + open_, key=lambda one: (one[0][0], one[0][1])):
        if len(ridge) < rules.min_point_count:
            continue
        rows = np.array([point[0] for point in ridge])
        whole = Segment(
            frequencies_hz=frequencies_hz[rows],
            velocities_m_per_s=np.array([point[1] for point in ridge]),
            strengths=np.array([point[2] for point in ridge]),
        )
        segments += [one for one in _split(whole, rules) if _rise(one) < rules.constant_rise]
    return segments


def _split(segment: Segment, rules: LineRules) -> list[Segment]:
    """`segment` split at its sharpest knee, where its log-log slope (over `knee_span` of ln f
    each side) changes more than `knee`, and each piece again: two ridges met there; each piece
    at least `min_point_count`."""
    log_frequencies, log_velocities = (
        np.log(segment.frequencies_hz),
        np.log(segment.velocities_m_per_s),
    )
    best, at = rules.knee, None
    for j in range(rules.min_point_count - 1, log_frequencies.size - rules.min_point_count + 1):
        before = np.flatnonzero(log_frequencies <= log_frequencies[j] - rules.knee_span)
        after = np.flatnonzero(log_frequencies >= log_frequencies[j] + rules.knee_span)
        if before.size == 0 or after.size == 0:
            continue
        last_before, first_after = int(before[-1]), int(after[0])
        change = abs(
            (log_velocities[j] - log_velocities[last_before])
            / (log_frequencies[j] - log_frequencies[last_before])
            - (log_velocities[first_after] - log_velocities[j])
            / (log_frequencies[first_after] - log_frequencies[j])
        )
        if change > best:
            best, at = change, j
    if at is None:
        return [segment]
    pieces = (slice(0, at + 1), slice(at + 1, None))
    return [
        piece
        for part in pieces
        for piece in _split(
            Segment(
                frequencies_hz=segment.frequencies_hz[part],
                velocities_m_per_s=segment.velocities_m_per_s[part],
                strengths=segment.strengths[part],
            ),
            rules,
        )
    ]


def _bright_between(
    columns: np.ndarray,
    velocities_m_per_s: np.ndarray,
    between_m_per_s: tuple[float, float],
    least: float,
) -> bool:
    """Whether, at every velocity `between_m_per_s` two points of neighbouring `columns` (heights,
    [2, velocity]), one of them reaches `least`: one ridge passing between the columns, without a
    trough."""
    low_m_per_s, high_m_per_s = sorted(between_m_per_s)
    cells = (velocities_m_per_s >= low_m_per_s) & (velocities_m_per_s <= high_m_per_s)
    return not cells.any() or float(columns[:, cells].max(axis=0).min()) >= least


def _rise(segment: Segment) -> float:
    """The segment's log-log slope of velocity against frequency."""
    if segment.frequencies_hz.size < 3 or segment.frequencies_hz[-1] <= segment.frequencies_hz[0]:
        return 0.0
    return float(
        np.polyfit(np.log(segment.frequencies_hz), np.log(segment.velocities_m_per_s), 1)[0]
    )


def label_line(windows: Sequence[WindowSegments], rules: LineRules) -> list[WindowLabels]:
    """Every automatic segment of `windows` (in their order along the line) labelled at once: the
    labelling of least cost over the line, each window's `state_count` best labellings by its own
    costs kept, its neighbours' costs between them; each segment's margin from the costs of the
    best labelling giving it another label."""
    prepared = [_prepared(window, rules) for window in windows]
    states = [_states(one, rules) for one in prepared]
    nodes = [np.array([cost for _, cost in found]) for found in states]
    labels = [np.array([list(one) for one, _ in found], dtype=int) for found in states]
    transitions = [
        _transitions(left_window, right_window, left_labellings, right_labellings, rules)
        for (left_window, right_window), (left_labellings, right_labellings) in zip(
            pairwise(prepared), pairwise(labels), strict=True
        )
    ]
    forward = [nodes[0]]
    for step, node in zip(transitions, nodes[1:], strict=True):
        forward.append(node + np.min(forward[-1][:, None] + step, axis=0))
    backward = [np.zeros_like(nodes[-1])]
    for step, node in zip(reversed(transitions), reversed(nodes[1:]), strict=True):
        backward.insert(0, np.min(step + (node + backward[0])[None, :], axis=1))
    totals = [
        forward_costs + backward_costs
        for forward_costs, backward_costs in zip(forward, backward, strict=True)
    ]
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
                xmid_m=one.xmid_m,
                segments=one.automatic,
                labels=tuple(int(label) if label >= 0 else None for label in chosen),
                margins=tuple(margins),
                anchors=one.anchors,
            )
        )
    return found


def mode_points(labelled: WindowLabels) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Each mode's points in a window: its segments' frequencies and velocities, by frequency;
    where two of its pieces meet at a frequency, the stronger point."""
    found: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for label in sorted({one for one in labelled.labels if one is not None}):
        chosen = [
            segment
            for segment, one in zip(labelled.segments, labelled.labels, strict=True)
            if one == label
        ]
        frequencies_hz = np.concatenate([segment.frequencies_hz for segment in chosen])
        velocities_m_per_s = np.concatenate([segment.velocities_m_per_s for segment in chosen])
        strengths = np.concatenate([segment.strengths for segment in chosen])
        order = np.lexsort((-strengths, frequencies_hz))
        frequencies_hz, velocities_m_per_s = frequencies_hz[order], velocities_m_per_s[order]
        first = np.concatenate(([True], np.diff(frequencies_hz) > 0))
        found[label] = (frequencies_hz[first], velocities_m_per_s[first])
    return found


class _Prepared(Model):
    """A window as the labelling sees it: its automatic segments (the strongest labelled, the
    others left), and its anchors as segments of fixed labels."""

    xmid_m: float
    automatic: tuple[Segment, ...]
    labelled: tuple[int, ...]  # the automatic segments the labelling labels, by index
    fixed: tuple[tuple[Segment, int], ...]
    anchors: AnchorCurves
    allowed: tuple[frozenset[int] | None, ...] = ()  # by automatic segment: a review's labels


def _prepared(window: WindowSegments, rules: LineRules) -> _Prepared:
    fixed = tuple(
        (
            Segment(
                frequencies_hz=np.asarray(frequencies_hz, float),
                velocities_m_per_s=np.asarray(velocities_m_per_s, float),
                strengths=np.ones(len(frequencies_hz)),
            ),
            mode,
        )
        for mode, (frequencies_hz, velocities_m_per_s) in sorted(window.anchors.items())
    )
    automatic = tuple(
        piece for segment in window.segments for piece in _around(segment, fixed, rules)
    )
    strongest = sorted(range(len(automatic)), key=lambda i: (-automatic[i].energy, i))
    labelled = tuple(sorted(strongest[: rules.max_segment_count]))
    allowed = tuple(_allowed(segment, window.verdicts, rules) for segment in automatic)
    return _Prepared(
        xmid_m=window.xmid_m,
        automatic=automatic,
        labelled=labelled,
        fixed=fixed,
        anchors=window.anchors,
        allowed=allowed,
    )


def _allowed(
    segment: Segment, verdicts: Sequence[Verdict], rules: LineRules
) -> frozenset[int] | None:
    """The labels a review let `segment` take: those of the verdicts on its piece (most of its
    points within their band, at their velocity); None, any."""
    found: frozenset[int] | None = None
    for verdict in verdicts:
        within = (segment.frequencies_hz >= verdict.min_frequency_hz) & (
            segment.frequencies_hz <= verdict.max_frequency_hz
        )
        if within.sum() < max(rules.min_shared_point_count, 0.5 * segment.frequencies_hz.size):
            continue
        gap = abs(
            float(np.median(np.log(segment.velocities_m_per_s[within])))
            - math.log(verdict.velocity_m_per_s)
        )
        if gap <= rules.match:
            found = verdict.labels if found is None else found & verdict.labels
    return found


def _around(
    segment: Segment, fixed: Sequence[tuple[Segment, int]], rules: LineRules
) -> list[Segment]:
    """`segment` without its points on an anchor's ridge, within that anchor's band, each piece
    left of at least `min_point_count`."""
    keep = np.ones(segment.frequencies_hz.size, dtype=bool)
    for anchor, _ in fixed:
        if _compared(segment, anchor, rules)[1]:
            keep &= (segment.frequencies_hz < anchor.frequencies_hz[0]) | (
                segment.frequencies_hz > anchor.frequencies_hz[-1]
            )
    if keep.all():
        return [segment]
    pieces: list[Segment] = []
    edges = np.flatnonzero(np.diff(np.concatenate(([0], keep.astype(int), [0]))))
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        if end - start >= rules.min_point_count:
            part = slice(int(start), int(end))
            pieces.append(
                Segment(
                    frequencies_hz=segment.frequencies_hz[part],
                    velocities_m_per_s=segment.velocities_m_per_s[part],
                    strengths=segment.strengths[part],
                )
            )
    return pieces


def _compared(segment: Segment, other: Segment, rules: LineRules) -> tuple[int, bool, bool]:
    """What two segments share: the points of `segment` within `other`'s band, and whether they
    are one ridge (their median |Δ ln v| within `match`) or two (`jumped` or more)."""
    within = (segment.frequencies_hz >= other.frequencies_hz[0]) & (
        segment.frequencies_hz <= other.frequencies_hz[-1]
    )
    shared = int(within.sum())
    if shared < rules.min_shared_point_count:
        return shared, False, False
    other_log_velocities = np.interp(
        np.log(segment.frequencies_hz[within]),
        np.log(other.frequencies_hz),
        np.log(other.velocities_m_per_s),
    )
    gap = float(
        np.median(np.abs(np.log(segment.velocities_m_per_s[within]) - other_log_velocities))
    )
    return shared, gap <= rules.match, gap >= rules.jumped


def _states(window: _Prepared, rules: LineRules) -> list[tuple[tuple[int, ...], float]]:
    """The window's `state_count` best labellings of its automatic segments (-1: none) and their
    own cost, by cost then labels: every labelling that orders the modes by velocity where segments
    overlap, gives overlapping segments different modes, and joins a mode's pieces only where
    the continuation meets them; the fixed labels of its anchors held, and a review's labels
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
        for label in range(-1, rules.mode_count):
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
    return found[: rules.state_count]


def _fits(
    window: _Prepared,
    segment: Segment,
    label: int,
    before: Sequence[int],
    labels: Sequence[int],
    rules: LineRules,
) -> bool:
    """Whether `segment` can take `label` beside the segments labelled before it and the
    anchors: modes ordered by velocity wherever two ridges overlap, a mode's pieces apart and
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
    below = [piece for piece in pieces if piece.frequencies_hz[0] < segment.frequencies_hz[0]]
    above = [piece for piece in pieces if piece.frequencies_hz[0] > segment.frequencies_hz[0]]
    if below and not _joins(max(below, key=lambda piece: piece.frequencies_hz[0]), segment, rules):
        return False
    return not above or _joins(
        segment, min(above, key=lambda piece: piece.frequencies_hz[0]), rules
    )


def _exclusive(a: Segment, b: Segment, rules: LineRules) -> bool:
    """Whether two segments of a window share enough of their band to be two modes: at least
    `overlap_fraction` of the shorter's points (and `min_shared_point_count`); less, they may be
    pieces of one mode meeting where the ridge broke."""
    shared = min(
        int(
            (
                (a.frequencies_hz >= b.frequencies_hz[0])
                & (a.frequencies_hz <= b.frequencies_hz[-1])
            ).sum()
        ),
        int(
            (
                (b.frequencies_hz >= a.frequencies_hz[0])
                & (b.frequencies_hz <= a.frequencies_hz[-1])
            ).sum()
        ),
    )
    return shared >= max(
        rules.min_shared_point_count,
        rules.overlap_fraction * min(a.frequencies_hz.size, b.frequencies_hz.size),
    )


def _two_ridges(a: Segment, b: Segment, rules: LineRules) -> bool:
    """Whether two segments of a window overlap, however little (`min_shared_point_count`
    points), on two ridges: apart there by more than `match`."""
    shared, same, _ = _compared(a, b, rules)
    return (
        shared >= rules.min_shared_point_count
        and _compared(b, a, rules)[0] >= rules.min_shared_point_count
        and not same
    )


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
            frequencies_hz = np.concatenate([piece.frequencies_hz for piece in pieces])
            order = np.argsort(frequencies_hz)
            frequencies_hz = frequencies_hz[order]
            velocities_m_per_s = np.concatenate([piece.velocities_m_per_s for piece in pieces])[
                order
            ]
            # Just past the slower mode's end or before its start, at its velocity there: on.
            if (
                segment.frequencies_hz[0] > frequencies_hz[-1]
                and abs(math.log(segment.velocities_m_per_s[0] / velocities_m_per_s[-1]))
                <= rules.match
            ):
                return True
            if (
                segment.frequencies_hz[-1] < frequencies_hz[0]
                and abs(math.log(segment.velocities_m_per_s[-1] / velocities_m_per_s[0]))
                <= rules.match
            ):
                return True
            within = (segment.frequencies_hz >= frequencies_hz[0]) & (
                segment.frequencies_hz <= frequencies_hz[-1]
            )
            if within.sum() < rules.min_shared_point_count:
                continue
            there = np.interp(
                np.log(segment.frequencies_hz[within]),
                np.log(frequencies_hz),
                np.log(velocities_m_per_s),
            )
            if (
                float(np.median(np.abs(np.log(segment.velocities_m_per_s[within]) - there)))
                <= rules.match
            ):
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
    if high.frequencies_hz[-1] < low.frequencies_hz[0]:
        return (
            math.log(float(high.velocities_m_per_s[-1]) / float(low.velocities_m_per_s[0]))
            >= -rules.join_rise
        )
    if high.frequencies_hz[0] > low.frequencies_hz[-1]:
        return (
            math.log(float(high.velocities_m_per_s[0]) / float(low.velocities_m_per_s[-1]))
            >= -rules.join_fall
        )
    return True


def _slower(segment: Segment, other: Segment) -> bool:
    """Whether `segment` is slower than `other` where they overlap (their medians, apart)."""
    within = (segment.frequencies_hz >= other.frequencies_hz[0]) & (
        segment.frequencies_hz <= other.frequencies_hz[-1]
    )
    if within.sum() == 0:
        return segment.velocity_m_per_s < other.velocity_m_per_s
    other_velocities_m_per_s = np.interp(
        segment.frequencies_hz[within], other.frequencies_hz, other.velocities_m_per_s
    )
    return float(np.median(segment.velocities_m_per_s[within] - other_velocities_m_per_s)) < 0


def _joins(low: Segment, high: Segment, rules: LineRules) -> bool:
    """Whether `high` (the piece starting at the higher frequency) continues `low` as one mode:
    its first point at most `join_rise` faster and `join_fall` slower (ln) than `low` there (its
    last point, past its end)."""
    there_m_per_s = float(
        np.interp(float(high.frequencies_hz[0]), low.frequencies_hz, low.velocities_m_per_s)
    )
    step = math.log(float(high.velocities_m_per_s[0]) / there_m_per_s)
    return -rules.join_fall <= step <= rules.join_rise


def _cost(window: _Prepared, labels: Sequence[int], rules: LineRules) -> float:
    """A labelling's own cost: each segment given a mode, the height left unlabelled, and each
    point of a higher mode with no slower mode under it (labelled or an anchor): little where one
    faded, much under the lowest frequency of the mode below it. Mode 0 is the slowest ridge, the
    modes are numbered from it, none skipped, each starting above the one below (a higher
    cutoff)."""
    cost = 0.0
    modes = [
        (segment, label)
        for segment, label in zip(window.automatic, labels, strict=True)
        if label >= 0
    ]
    modes += list(window.fixed)
    for segment, label in zip(window.automatic, labels, strict=True):
        if label < 0:
            if any(segment is window.automatic[i] for i in window.labelled):
                cost += rules.unexplained_cost * segment.energy
            continue
        cost += rules.label_cost
        if label > 0:
            slower = np.zeros(segment.frequencies_hz.size, dtype=bool)
            starts: list[float] = []
            for other, theirs in modes:
                if theirs < label:
                    slower |= (segment.frequencies_hz >= other.frequencies_hz[0]) & (
                        segment.frequencies_hz <= other.frequencies_hz[-1]
                    )
                if theirs == label - 1:
                    starts.append(float(other.frequencies_hz[0]))
            early = (
                segment.frequencies_hz < min(starts)
                if starts
                else np.ones(segment.frequencies_hz.size, dtype=bool)
            )
            cost += rules.below_cutoff_cost * float(early.sum())
            cost += rules.missing_lower_cost * float((~slower & ~early).sum())
    return cost


def _taken_out(window: _Prepared, segment_index: int) -> bool:
    """Whether a review took automatic segment `segment_index` out (no mode): no ridge its
    neighbours' labels are compared with."""
    return bool(window.allowed) and window.allowed[segment_index] == frozenset({-1})


def _transitions(
    left_window: _Prepared,
    right_window: _Prepared,
    left_labellings: np.ndarray,
    right_labellings: np.ndarray,
    rules: LineRules,
) -> np.ndarray:
    """[states of the left window, states of the right window]: the cost between neighbouring
    windows' labellings: one ridge labelled differently (each point shared), one mode on two
    different ridges."""
    cost = np.zeros((max(left_labellings.shape[0], 1), max(right_labellings.shape[0], 1)))
    left = [
        (segment, left_labellings[:, i] if left_labellings.size else np.zeros(0, int))
        for i, segment in enumerate(left_window.automatic)
        if not _taken_out(left_window, i)
    ]
    left += [
        (segment, np.full(max(left_labellings.shape[0], 1), label))
        for segment, label in left_window.fixed
    ]
    right = [
        (segment, right_labellings[:, i] if right_labellings.size else np.zeros(0, int))
        for i, segment in enumerate(right_window.automatic)
        if not _taken_out(right_window, i)
    ]
    right += [
        (segment, np.full(max(right_labellings.shape[0], 1), label))
        for segment, label in right_window.fixed
    ]
    for left_segment, left_labels in left:
        for right_segment, right_labels in right:
            if left_labels.size == 0 or right_labels.size == 0:
                continue
            shared, same, apart = _compared(left_segment, right_segment, rules)
            if same:
                cost += (
                    rules.lateral_cost * shared * (left_labels[:, None] != right_labels[None, :])
                )
            elif apart:
                cost += (
                    rules.jump_cost
                    * shared
                    * (
                        (left_labels[:, None] == right_labels[None, :])
                        & (left_labels[:, None] >= 0)
                    )
                )
    return cost
