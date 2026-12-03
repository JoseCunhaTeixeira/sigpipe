"""The yardstick of step 1: at the windows of a synthetic line, the best image the data allow,
scored by the truth (scoring.ridge_error), and code's choices scored against it.

A line's windows are compared at the xmids every length of the ladder holds (those of its longest
length), so that no length is favoured by the number of its windows, every `sample`-th of them:
- each length's image at each xmid, with every shot off the window out to the line's reach (G1's
  rule, quality.snr_reach) and PAC's stacking; the best single length the one whose mean error
  is the least (the shorter on a tie);
- at that length, each xmid's nearest and farthest shot searched over a grid of the window's
  length (NEARER, FARTHER), with PAC's stacking and with the other (images.ACTIVE_STACKINGS): each
  xmid's best range for each stacking. A passive line has no shot: its lengths alone.

Code's choices (code_score): the length choose_line_length takes from the same images' readings,
then at each xmid the range nearest_shot and farthest_shot set; scored against the best length
(scoring.length_ratio) and against each xmid's best range at that length, PAC's stacking.

The images' band is the wavelet's (a passive line's, its field's) and their velocities cover the
true M0 under the line's windows with room: the harness's grid, the same for every image of a
line and for both readings, not a setting a step chooses (step 5 chooses the band and the grid)."""

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from sigpipe.base.acquisition import LinearAcquisition
from sigpipe.base.coordinate import Coordinate
from sigpipe.base.stream import Stream
from sigpipe.masw.images import ACTIVE_STACKINGS, Stacking, WindowImage, window_image
from sigpipe.masw.profiles import Profile, load_profile
from sigpipe.masw.quality.measures import SignalLimits
from sigpipe.masw.quality.signal import snr_reach, trace_snrs
from sigpipe.masw.reading import (
    RidgeReading,
    choose_line_length,
    farthest_shot,
    nearest_shot,
    read_ridge,
)
from sigpipe.masw.windows.building import build_windows, with_shot_range
from sigpipe.masw.windows.models import MASWParameters, MASWWindow
from sigpipe.masw.workspace import Folders
from sigpipe.synthetic import scoring
from sigpipe.synthetic.lines import LineSpec, SyntheticLine, make_line, write_profile

LADDER = (5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47)
# The nearest and farthest shot searched, times the window's length (m); None: no nearest, and
# the line's reach for the farthest.
NEARER: tuple[float | None, ...] = (None, 0.25, 0.5, 1.0, 2.0)
FARTHER: tuple[float | None, ...] = (1.0, 2.0, 4.0, None)
# An image's velocities, and their room about the true M0 under the line's windows.
VELOCITIES = 400
ROOM = (0.6, 1.8)


@dataclass(frozen=True, slots=True)
class ShotChoice:
    """A window's shot range (m from its middle; None: no bound) and stacking, and its error."""

    xmid: float
    distance_min: float | None
    distance_max: float | None
    stacking: Stacking
    error: float


@dataclass(frozen=True, slots=True)
class LineYardstick:
    """A line's yardstick: its `lengths`, the `xmids` compared (every `sampled`-th of those every
    length holds), each length's `errors` and `readings` there (every shot to the line's reach,
    PAC's stacking), the `best_length`, and at it each xmid's best `ranges` for each stacking
    (empty for a passive line)."""

    spec: LineSpec
    lengths: tuple[int, ...]
    xmids: tuple[float, ...]
    errors: dict[int, list[float]]
    readings: dict[int, list[RidgeReading]]
    best_length: int
    ranges: dict[str, list[ShotChoice]]
    sampled: int


@dataclass(frozen=True, slots=True)
class CodeScore:
    """Code's choices on a line: its `length`, its error over the best length's
    (`length_ratio`), and at each xmid its range's error over the best range's at that length
    (`range_ratios`, PAC's stacking; empty for a passive line); the errors themselves beside,
    code's and the best's (`length_errors`, `range_errors`), for a bar that allows points too."""

    length: int
    length_ratio: float
    range_ratios: list[float]
    length_errors: tuple[float, float]
    range_errors: list[tuple[float, float]]


@dataclass(frozen=True)
class _Line:
    """A line made and written, with what its images share."""

    line: SyntheticLine
    profile: Profile
    passive: bool
    band: tuple[float, float]
    velocities: tuple[float, float, int]
    reach: float | None
    measured: dict[str, tuple[np.ndarray, np.ndarray]]  # each record's offsets and SNRs


def _streams(line: SyntheticLine) -> dict[str, Stream]:
    """Each shot record as a stream from its shot, every receiver of the line."""
    receivers = tuple(Coordinate(x=float(x), y=0.0, z=0.0) for x in line.receiver_x)
    rate = line.spec.sampling_hz
    return {
        name: Stream(
            xt=xt,
            ts=np.arange(xt.shape[1]) / rate,
            sampling_freq=rate,
            acquisition=LinearAcquisition(
                source=Coordinate(x=float(line.sources[name]), y=0.0, z=0.0), receivers=receivers
            ),
        )
        for name, xt in line.records.items()
        if name in line.sources
    }


@lru_cache(maxsize=2)
def _prepared(spec: LineSpec, scratch: Path) -> _Line:
    line = make_line(spec)
    name = hashlib.sha1(repr(spec).encode()).hexdigest()[:12]
    folder = scratch / f"yardstick-{name}"
    write_profile(line, folder / "input" / "line")
    profile = load_profile(
        "line", Folders(input_dir=folder / "input", output_dir=folder / "output", workers=1)
    )
    passive = spec.field is not None
    band = spec.field.band if spec.field is not None else (spec.wavelet.fmin, spec.wavelet.fmax)
    span = float(line.receiver_x[-1] - line.receiver_x[0])
    limits = SignalLimits()
    measured = {
        name: found
        for name, stream in _streams(line).items()
        if (found := trace_snrs(stream, limits.vg_min, limits.vg_max, limits.pad_s)) is not None
    }
    reach = None if passive else snr_reach(list(measured.values()), limits.reach_snr_db, span / 15)
    shortest = min(length for length in LADDER if length <= spec.receivers // 2)
    x = line.receiver_x
    probe = np.linspace(band[0], band[1], 6)
    under = np.concatenate(
        [
            line.truth.m0_under(float(x[i]), float(x[i + shortest - 1]), probe)
            for i in range(x.size - shortest + 1)
        ]
    )
    found = under[np.isfinite(under)]
    velocities = (ROOM[0] * float(found.min()), ROOM[1] * float(found.max()), VELOCITIES)
    return _Line(line, profile, passive, band, velocities, reach, measured)


def _key(xmid: float) -> float:
    return round(xmid, 6)


def _windows(line: _Line, length: int) -> dict[float, MASWWindow]:
    """The line's windows of `length` receivers by xmid, every shot off them out to the line's
    reach."""
    built = build_windows(line.profile, MASWParameters(length=length))
    if line.reach is not None:
        built = [with_shot_range(w, line.profile, None, line.reach) for w in built]
    return {_key(w.xmid): w for w in built}


def _image(line: _Line, window: MASWWindow, stacking: Stacking | None = None) -> WindowImage | None:
    return window_image(
        line.line.records,
        line.line.receiver_x,
        window,
        line.line.spec.sampling_hz,
        line.band,
        line.velocities,
        stacking,
        passive=line.passive,
    )


def _error(line: _Line, window: MASWWindow, image: WindowImage | None) -> float:
    if image is None:
        return 1.0
    x = line.line.receiver_x[np.array(window.receiver_indices)]
    truth = line.line.truth.m0_under(float(x[0]), float(x[-1]), image.fs)
    error = scoring.ridge_error(image, truth, image.fs)
    return 1.0 if math.isnan(error) else error


def _ranges(window_m: float, reach: float | None) -> list[tuple[float | None, float | None]]:
    """The shot ranges searched for a window `window_m` long: each nearest under each farthest."""
    pairs = []
    for near in NEARER:
        for far in FARTHER:
            low = None if near is None else near * window_m
            high = reach if far is None else far * window_m
            if low is None or high is None or low < high:
                pairs.append((low, high))
    return pairs


def _best_range(line: _Line, window: MASWWindow, length: int, stacking: Stacking) -> ShotChoice:
    window_m = (length - 1) * line.line.spec.spacing_m
    best: ShotChoice | None = None
    for low, high in _ranges(window_m, line.reach):
        ranged = with_shot_range(window, line.profile, low, high)
        error = _error(line, ranged, _image(line, ranged, stacking))
        if best is None or error < best.error:
            best = ShotChoice(window.xmid, low, high, stacking, error)
    assert best is not None
    return best


def yardstick(spec: LineSpec, scratch: Path, sample: int = 1) -> LineYardstick:
    """The yardstick of the line `spec` makes (written under `scratch`), every `sample`-th of the
    xmids every length holds (the module says how)."""
    line = _prepared(spec, scratch)
    lengths = tuple(length for length in LADDER if length <= spec.receivers // 2)
    by_length = {length: _windows(line, length) for length in lengths}
    xmids = tuple(sorted(by_length[lengths[-1]]))[::sample]
    errors: dict[int, list[float]] = {}
    readings: dict[int, list[RidgeReading]] = {}
    for length in lengths:
        images = [_image(line, by_length[length][x]) for x in xmids]
        errors[length] = [
            _error(line, by_length[length][x], im) for x, im in zip(xmids, images, strict=True)
        ]
        readings[length] = [read_ridge(im) for im in images]
    means = {length: float(np.mean(errors[length])) for length in lengths}
    best = min(lengths, key=lambda length: (means[length], length))
    ranges: dict[str, list[ShotChoice]] = {}
    if not line.passive:
        for stacking in ACTIVE_STACKINGS:
            ranges[stacking] = [
                _best_range(line, by_length[best][x], best, stacking) for x in xmids
            ]
    return LineYardstick(spec, lengths, xmids, errors, readings, best, ranges, sample)


def _window_measured(line: _Line, window: MASWWindow) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each of the window's records' offsets and SNRs at the window's receivers alone."""
    indices = np.array(window.receiver_indices)
    return [
        (line.measured[p.name][0][indices], line.measured[p.name][1][indices])
        for p in window.selected_files
        if p.name in line.measured
    ]


def code_score(spec: LineSpec, stick: LineYardstick, scratch: Path) -> CodeScore:
    """Code's choices on the line `spec` makes, scored against its yardstick `stick` (the module
    says how)."""
    line = _prepared(spec, scratch)
    length = choose_line_length(stick.readings)
    means = {n: float(np.mean(stick.errors[n])) for n in stick.lengths}
    ratio = scoring.length_ratio(means, length)
    length_errors = (means[length], means[stick.best_length])
    if line.passive:
        return CodeScore(length, ratio, [], length_errors, [])
    windows = _windows(line, length)
    span = float(line.line.receiver_x[-1] - line.line.receiver_x[0])
    fixed = ACTIVE_STACKINGS[0]
    ratios: list[float] = []
    errors: list[tuple[float, float]] = []
    for i, x in enumerate(stick.xmids):
        window = windows[x]
        reading = stick.readings[length][i]
        far = farthest_shot(_window_measured(line, window), SignalLimits().reach_snr_db, span / 15)
        ranged = with_shot_range(window, line.profile, nearest_shot(reading), far)
        error = _error(line, ranged, _image(line, ranged))
        best = (
            stick.ranges[fixed][i].error
            if length == stick.best_length
            else _best_range(line, window, length, fixed).error
        )
        ratios.append(_ratio(error, best))
        errors.append((error, best))
    return CodeScore(length, ratio, ratios, length_errors, errors)


def _ratio(error: float, best: float) -> float:
    """`error` over `best`: 1 where both are 0, infinite where only `best` is."""
    if best == 0.0:
        return 1.0 if error == 0.0 else math.inf
    return error / best


def summary(
    scores: Sequence[CodeScore], within: float = 1.2, points: float | None = None
) -> dict[str, float]:
    """The shares of lines whose length, and of xmids whose range, lie within `within` times the
    best's error, or (`points` given) within `points` of it."""

    def kept(code: float, best: float) -> bool:
        close = points is not None and code - best <= points
        return close or _ratio(code, best) <= within

    lengths = [kept(*s.length_errors) for s in scores]
    ranges = [kept(*pair) for s in scores for pair in s.range_errors]
    return {
        "lines_within": float(np.mean(lengths)) if lengths else math.nan,
        "xmids_within": float(np.mean(ranges)) if ranges else math.nan,
    }
