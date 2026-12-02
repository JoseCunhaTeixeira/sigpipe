"""The Rayleigh waves of the synthetic grounds: each mode's phase and group velocities at the
frequencies asked, and its slowness along a line. The velocities are surf96's (from
sigpipe-core), called as sigpipe's forward model calls it with a finer search for the roots.

A path's slowness is its integral of 1/c over its length, divided by that length: 1/c is the
ground's at each point of the line's lattice (the multiples of a step, a metre by default) and
linear between them, each ground taken as the one of the whole line (local 1D). A path's travel
time, its length times its slowness, is then that integral, so travel times add up along a line:
from a to c, the time from a to b and then from b to c. One cumulative integral along the line
(SlownessAlong) gives every path's slowness in two reads; the shots, the passive records and the
truth all read it."""

import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import sigpipe_core
from sigpipe_core import DispersionError

if TYPE_CHECKING:  # grounds imports GRID and phase_velocities from here: no cycle at run time
    from sigpipe.synthetic.grounds import Ground, LineGround

# The frequencies (Hz) every ground's fundamental mode must exist at.
GRID = np.arange(1.0, 120.5, 0.5)
GRID.flags.writeable = False  # one array that every module shares
# The step (km/s) the roots of the period equation are bracketed by. sigpipe's 0.005 skips roots
# lying closer than that, as a soft layer's modes do at high frequencies: a higher mode then comes
# back as the fundamental one, or a mode is cut short. 0.0002 does not, at 2 to 3 times the time.
_DC = 0.0002
# The curves kept (a ground's, a mode's, at some frequencies), the least recently used dropped
# first: a long run's memory does not grow.
_CURVES = 2048
# A path shorter than this (m) has the slowness where it lies.
_POINT_M = 1e-6
# A position this close to a lattice point (in steps) is that point: the floats' rounding of
# k * spacing / step does not move a path's end off the lattice.
_SNAP = 1e-9


class CacheInfo(NamedTuple):
    """What the curves' cache holds and has done, as functools' caches say it."""

    hits: int
    misses: int
    maxsize: int
    currsize: int


class _Curves:
    """The curves computed, by ground, mode and a digest of their frequencies, which says them
    exactly: the frequencies themselves are not kept, and are hashed once a call. The least
    recently used curve is dropped first past `maxsize`."""

    def __init__(self, maxsize: int) -> None:
        self._kept: OrderedDict[tuple[Ground, int, bytes], np.ndarray] = OrderedDict()
        self._maxsize = maxsize
        self._hits = 0
        self._misses = 0

    def get(self, ground: Ground, mode: int, fs: np.ndarray, digest: bytes) -> np.ndarray:
        """The curve of `phase_velocities` (read-only) at the frequencies `fs` (checked), whose
        digest is `digest`."""
        key = (ground, mode, digest)
        curve = self._kept.get(key)
        if curve is not None:
            self._kept.move_to_end(key)
            self._hits += 1
            return curve
        self._misses += 1
        curve = _computed(ground, mode, fs)
        curve.setflags(write=False)
        self._kept[key] = curve
        if len(self._kept) > self._maxsize:
            self._kept.popitem(last=False)
        return curve

    def cache_clear(self) -> None:
        self._kept.clear()
        self._hits = self._misses = 0

    def cache_info(self) -> CacheInfo:
        return CacheInfo(self._hits, self._misses, self._maxsize, len(self._kept))


_curves = _Curves(_CURVES)


def phase_velocities(ground: Ground, mode: int, fs: np.ndarray) -> np.ndarray:
    """The phase velocities (m/s) of Rayleigh mode `mode` (0: the fundamental) of `ground` at the
    frequencies `fs` (Hz, positive and increasing): NaN where the mode does not exist (a higher
    mode under its cut-off frequency), and where the fundamental mode is not found (by a search
    at that frequency alone, where surf96 loses it on the way: see _computed). These are
    elastic: a record's modes travel at shots.attenuated_velocities of them."""
    frequencies = _checked(fs)
    return _curves.get(ground, mode, frequencies, _digest(frequencies)).copy()


def _checked(fs: np.ndarray) -> np.ndarray:
    """The frequencies `fs` as a contiguous float64 array; ValueError unless they are 1D,
    positive and increasing."""
    frequencies = np.ascontiguousarray(fs, dtype=np.float64)
    if frequencies.ndim != 1 or not (frequencies > 0).all() or not (np.diff(frequencies) > 0).all():
        raise ValueError("The frequencies must be a 1D array of positive, increasing values")
    return frequencies


def _digest(frequencies: np.ndarray) -> bytes:
    """A digest of the frequencies' values (a contiguous float64 array), which keys their curves."""
    return hashlib.blake2b(frequencies, digest_size=16).digest()


def _computed(ground: Ground, mode: int, fs: np.ndarray) -> np.ndarray:
    """The curve of `phase_velocities`, computed. surf96 follows each mode from one period to the
    next, starting near the root before: where two modes nearly meet it can step onto the next
    one and lose the fundamental mode further on, and then refuses the whole call although
    every period alone finds it (the search from the slowest velocity up, whose first root is
    the fundamental mode). A refused call is so computed period by period; a period alone that
    it refuses has no mode."""
    thickness, vp, vs, rho = (  # m to km, m/s to km/s and kg/m^3 to g/cm^3
        np.array(column, dtype=np.float64) / 1000.0
        for column in (ground.thickness, ground.vp, ground.vs, ground.rho)
    )

    def curve(frequencies: np.ndarray) -> np.ndarray:
        periods = np.ascontiguousarray(1.0 / frequencies[::-1])  # s, increasing
        found, velocity = sigpipe_core.phase_dispersion(
            periods, thickness, vp, vs, rho, mode, dc=_DC
        )
        by_period = np.full(frequencies.size, np.nan)  # the mode exists at the periods found
        by_period[np.searchsorted(periods, found)] = velocity * 1000.0
        return by_period[::-1].copy()

    try:
        return curve(fs)
    except DispersionError:  # lost on the way, or no fundamental mode at all
        if fs.size == 1:
            return np.full(1, np.nan)
    return np.concatenate([_computed(ground, mode, fs[i : i + 1]) for i in range(fs.size)])


def group_velocities(ground: Ground, mode: int, fs: np.ndarray) -> np.ndarray:
    """The group velocities (m/s) of Rayleigh mode `mode` of `ground` at the frequencies `fs` (at
    least two): U = c / (1 - (f / c) dc/df) from the phase velocities c, dc/df by central
    differences on `fs` (one-sided at its two ends). NaN where c, or a neighbour of it, is. These
    are elastic: a record's modes travel at the group velocities of their attenuated phase
    velocities (shots.attenuated_velocities), faster above shots.Q_REFERENCE_HZ."""
    c = phase_velocities(ground, mode, fs)
    f = np.asarray(fs, dtype=np.float64)
    return c / (1.0 - f / c * np.gradient(c, f))


@dataclass(frozen=True, slots=True, eq=False)  # its arrays have no == a dataclass could use
class SlownessAlong:
    """A mode's slowness (s/m) along a line at some frequencies, on the line's lattice: at the
    points x0, x0 + step, ... (m), 1/c of the ground there (points, frequencies; 0 where the mode
    is missing), linear between them; its integral from x0; and the count of points lacking the
    mode before each (one row more). Beyond the points held, 1/c is the end point's (the line's
    ground does not change there: see `slowness_along`), its integral linear."""

    x0: float
    step: float
    slowness: np.ndarray
    integral: np.ndarray
    lacking: np.ndarray

    def mean(self, xa: np.ndarray, xb: np.ndarray) -> np.ndarray:
        """The slowness (s/m; paths, frequencies) of the paths from xa to xb (m, either way
        round): the integral of 1/c over each path divided by its length (a path shorter than
        _POINT_M has the slowness where it lies); NaN where a point the path's 1/c is read from
        lacks the mode. A path's end within _SNAP steps of a lattice point is that point, so a
        path between points of the lattice reads theirs, and none past them."""
        a, b = self._steps(xa), self._steps(xb)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        integral_lo, slowness_lo = self._read(lo)
        integral_hi, _ = self._read(hi)
        span = ((hi - lo) * self.step)[:, None]
        long = span > _POINT_M
        mean = np.where(long, (integral_hi - integral_lo) / np.where(long, span, 1.0), slowness_lo)
        last = self.slowness.shape[0] - 1
        first = np.clip(np.floor(lo).astype(np.int64), 0, last)
        past = np.clip(np.ceil(hi).astype(np.int64), 0, last) + 1
        return np.where(self.lacking[past] - self.lacking[first] > 0, np.nan, mean)

    def _steps(self, x: np.ndarray) -> np.ndarray:
        """The positions x (m) in steps from x0, those within _SNAP of a lattice point on it."""
        steps = (np.asarray(x, dtype=np.float64) - self.x0) / self.step
        nearest = np.rint(steps)
        return np.where(np.abs(steps - nearest) <= _SNAP, nearest, steps)

    def _read(self, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The integral of 1/c from x0 to the positions `steps` (in steps from x0), and 1/c
        there."""
        last = self.slowness.shape[0] - 1
        inside = np.clip(steps, 0, last)
        j = np.clip(np.floor(inside).astype(np.int64), 0, last - 1)
        into = (inside - j)[:, None]  # the share of a step
        here, there = self.slowness[j], self.slowness[j + 1]
        slowness = here + (there - here) * into
        integral = self.integral[j] + (here * into + (there - here) * into**2 / 2) * self.step
        return integral + slowness * ((steps - inside) * self.step)[:, None], slowness


def lattice(span: tuple[float, float], step_m: float) -> np.ndarray:
    """The points (m) `step_m` apart, multiples of it, over `span` (m) and one past it each way:
    the points of a line's lattice a SlownessAlong over that span holds."""
    low, high = span
    return np.arange(math.floor(low / step_m) - 1, math.ceil(high / step_m) + 2) * step_m


def change_span(line: LineGround, xs: np.ndarray) -> tuple[float, float]:
    """The span (m) of the positions xs and of `line`'s change (x0 to x1): beyond it the ground
    does not change. It is the ground at the span's nearer end: `left` before it, and past a
    channel too; `right` past a fault or a gradual change."""
    positions = np.asarray(xs, dtype=np.float64)
    low = min(float(positions.min()), line.x0, line.x1)
    return low, max(float(positions.max()), line.x0, line.x1)


def slowness_along(
    line: LineGround, span: tuple[float, float], mode: int, fs: np.ndarray, step_m: float = 1.0
) -> SlownessAlong:
    """Mode `mode`'s slowness along `line` at the frequencies `fs` (Hz, positive and increasing),
    on the lattice of `step_m` (m) over `span` (m) and one point past it each way: the ground
    `at` gives at each point, the water table in it. A path between positions of the span reads
    it exactly; one reaching beyond reads the ends' grounds there, which is the line's only where
    its ground does not change beyond the span (a span holding the change: `change_span`).
    However far a path reaches, memory holds the span's points only."""
    frequencies = _checked(fs)
    if not (math.isfinite(step_m) and step_m > 0):
        raise ValueError(f"step_m must be finite and > 0, got {step_m}")
    low, high = span
    if not (math.isfinite(low) and math.isfinite(high) and low <= high):
        raise ValueError(f"The span must be finite, from low to high, got {span}")
    digest = _digest(frequencies)
    points = lattice(span, step_m)
    slowness = np.empty((points.size, frequencies.size))
    inverse: dict[Ground, np.ndarray] = {}  # a line's grounds repeat: each curve read once
    for i, x in enumerate(points.tolist()):
        ground = line.at(x)
        row = inverse.get(ground)
        if row is None:
            row = inverse[ground] = 1.0 / _curves.get(ground, mode, frequencies, digest)
        slowness[i] = row
    missing = np.isnan(slowness)
    slowness[missing] = 0.0
    steps = (slowness[1:] + slowness[:-1]) / 2 * step_m
    integral = np.concatenate((np.zeros((1, frequencies.size)), np.cumsum(steps, axis=0)))
    lacking = np.zeros((points.size + 1, frequencies.size), dtype=np.int32)
    np.cumsum(missing, axis=0, dtype=np.int32, out=lacking[1:])
    return SlownessAlong(float(points[0]), step_m, slowness, integral, lacking)


def path_slowness(
    line: LineGround, xa: float, xb: float, mode: int, fs: np.ndarray, step_m: float = 1.0
) -> np.ndarray:
    """The slowness (s/m) of Rayleigh mode `mode` at the frequencies `fs` along the path from `xa`
    to `xb` (m along the line, either way round): the integral of 1/c over the path divided by
    its length, 1/c the ground's at each point of the line's lattice (the multiples of `step_m`)
    and linear between them (the module says why). NaN where a point it reads lacks the mode."""
    if not (math.isfinite(xa) and math.isfinite(xb)):
        raise ValueError(f"A path's ends must be finite, got {xa} and {xb}")
    along = slowness_along(line, (min(xa, xb), max(xa, xb)), mode, fs, step_m)
    return along.mean(np.array([xa], dtype=np.float64), np.array([xb], dtype=np.float64))[0]
