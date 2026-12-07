"""The Rayleigh waves of a ground's columns along a line, as the modal generator reads them: each
mode's phase and group velocities at the frequencies asked, and its phase and group slowness
along a line. The velocities are sigpipe-core's count of the period equation's roots
(`mode_velocities`), a column's modes 0 to 2 from one call, kept in a cache the threads making a
line's shots share. A root at or above the half-space's Vs is dropped: there surf96 continues its
equation past the half-space, and no wave trapped near the surface travels at it.

A path's slowness is its integral of 1/c over its length, divided by that length: 1/c is the
column's at each point of the line's lattice (the multiples of a step, a metre by default) and
linear between them, each column taken as the one of the whole line (local 1D). A path's travel
time, its length times its slowness, is then that integral, so travel times add up along a line:
from a to c, the time from a to b and then from b to c. One cumulative integral along the line
(SlownessAlong) gives every path's slowness in two reads; the shots, the passive records and the
truth all read it. A column whose modes are computed must be elastic, each layer's compressional
velocity above its shear velocity·√2 (a positive Poisson's ratio)."""

import hashlib
import math
import os
import threading
from collections import OrderedDict
from collections.abc import Callable

import numpy as np

from sigpipe.algorithms.forward.dispersion import mode_velocities
from sigpipe.objects.ground import Ground
from sigpipe.objects.model import Array, Model
from sigpipe.objects.velocity_model import VelocityModel

# The frequencies (Hz) at which a drawn ground's fundamental mode must exist, where the modal
# generator knows the modes: a wavelet's band, and a noise field's, lie within it.
GRID = np.arange(1.0, 120.5, 0.5)
GRID.flags.writeable = False  # one array that every module shares
# The modes one computation gives a column at once: mode 0 to mode 2, those a line's records hold.
_MODE_COUNT_AT_ONCE = 3
# The threads the core scans a column's periods on (every core this process may use): the same
# curves whatever their number. A caller making lines in several processes at once may lower it.
THREAD_COUNT = os.process_cpu_count() or 1
# The curves kept (a column's modes at some frequencies), the least recently used dropped first:
# a long run's memory does not grow.
_KEPT_CURVES = 2_048
# A path shorter than this (m) has the slowness where it lies.
_POINT_LENGTH = 1e-6
# A position this close to a lattice point (in steps) is that point: the floats' rounding of
# k * spacing / step does not move a path's end off the lattice.
_SNAP_STEPS = 1e-9

# A column's layers, what its waves depend on (not its position nor its spread): their
# thicknesses, shear and compressional velocities and densities, a value that keys a cache.
type _Layers = tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]


def _layers(column: VelocityModel) -> _Layers:
    """`column`'s layers, as a cache's key."""
    return (
        tuple(column.thicknesses.tolist()),
        tuple(column.shear_velocities.tolist()),
        tuple(column.compressional_velocities.tolist()),
        tuple(column.densities.tolist()),
    )


class CacheInfo(Model):
    """What the curves' cache holds and has done, as functools' caches say it."""

    hits: int
    misses: int
    maxsize: int
    currsize: int


class _Curves:
    """The curves computed, by a column's layers and a digest of their frequencies, which says
    them exactly: the frequencies themselves are not kept, and are hashed once a call. One
    computation gives a column's modes 0 to 2 at once, or up to the mode asked above them. The
    least recently used entry is dropped first past `maxsize`. Threads share it (a line's shots
    made at once): a column's curves are computed once, those asking for them while they are
    wait for them."""

    def __init__(self, maxsize: int) -> None:
        self._kept: OrderedDict[tuple[_Layers, bytes], np.ndarray] = OrderedDict()
        self._maxsize = maxsize
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()  # the entries and the counts
        self._computing: dict[tuple[_Layers, bytes], threading.Lock] = {}

    def get(
        self, column: VelocityModel, mode: int, frequencies: np.ndarray, digest: bytes
    ) -> np.ndarray:
        """Mode `mode`'s curve of `phase_velocities` (read-only) at `frequencies` (checked),
        whose digest is `digest`."""
        key = (_layers(column), digest)
        with self._lock:
            computing = self._computing.setdefault(key, threading.Lock())
        with computing:  # one computation of a column's curves at once
            with self._lock:
                curves = self._kept.get(key)
                if curves is not None and mode < curves.shape[0]:
                    self._kept.move_to_end(key)
                    self._hits += 1
                    return curves[mode]
                self._misses += 1
            curves = _trapped_modes(column, frequencies, max(mode + 1, _MODE_COUNT_AT_ONCE))
            curves.setflags(write=False)
            with self._lock:
                self._kept[key] = curves
                self._kept.move_to_end(key)
                if len(self._kept) > self._maxsize:
                    dropped, _ = self._kept.popitem(last=False)
                    self._computing.pop(dropped, None)
            return curves[mode]

    def cache_clear(self) -> None:
        with self._lock:
            self._kept.clear()
            self._computing.clear()
            self._hits = self._misses = 0

    def cache_info(self) -> CacheInfo:
        return CacheInfo(
            hits=self._hits, misses=self._misses, maxsize=self._maxsize, currsize=len(self._kept)
        )


_curves = _Curves(_KEPT_CURVES)


def _trapped_modes(column: VelocityModel, frequencies: np.ndarray, mode_count: int) -> np.ndarray:
    """The phase velocities (m/s) of Rayleigh modes 0 to `mode_count` - 1 of `column` at
    `frequencies` (Hz), a row a mode, from one count on THREAD_COUNT threads: NaN where a mode
    does not exist, and at or above the half-space's Vs. ValueError for a column that is not
    elastic (_check_column)."""
    _check_column(column)
    curves = mode_velocities(
        column,
        frequencies,
        wave_type="rayleigh",
        velocity_type="phase",
        mode_count=mode_count,
        thread_count=THREAD_COUNT,
    )
    curves[curves >= column.shear_velocities[-1]] = np.nan  # a missing mode (NaN) stays so
    return curves


def cache_info() -> CacheInfo:
    """What the curves' cache holds and has done."""
    return _curves.cache_info()


def cache_clear() -> None:
    """Forget every curve computed."""
    _curves.cache_clear()


def phase_velocities(column: VelocityModel, mode: int, frequencies: np.ndarray) -> np.ndarray:
    """The phase velocities (m/s) of Rayleigh mode `mode` (0: the fundamental) of `column` at
    `frequencies` (Hz, positive and increasing): NaN where the mode does not exist (a higher mode
    under its cut-off frequency), and where its root lies at or above the half-space's Vs. These
    are elastic: a record's modes travel at modal.attenuated_phase_velocities."""
    checked = _checked(frequencies)
    return _curves.get(column, mode, checked, _digest(checked)).copy()


def _checked(frequencies: np.ndarray) -> np.ndarray:
    """`frequencies` as a contiguous float64 array; ValueError unless they are 1D, positive and
    increasing."""
    checked = np.ascontiguousarray(frequencies, dtype=np.float64)
    if checked.ndim != 1 or not (checked > 0).all() or not (np.diff(checked) > 0).all():
        raise ValueError("The frequencies must be a 1D array of positive, increasing values")
    return checked


def _digest(frequencies: np.ndarray) -> bytes:
    """A digest of the frequencies' values (a contiguous float64 array), which keys their curves."""
    return hashlib.blake2b(frequencies, digest_size=16).digest()


def group_velocities(column: VelocityModel, mode: int, frequencies: np.ndarray) -> np.ndarray:
    """The group velocities (m/s) of Rayleigh mode `mode` of `column` at `frequencies` (at least
    two): U = c / (1 - (f / c) dc/df) from the phase velocities c, dc/df by central differences
    on `frequencies` (one-sided at its two ends). NaN where c, or a neighbour of it, is. These are
    elastic: a record's modes are damped by them at the frequencies Q shifts them to
    (modal.wavenumbers), and travel at the group velocities of their attenuated phase velocities
    (modal.attenuated_phase_velocities)."""
    return _grid_group_velocities(phase_velocities(column, mode, frequencies), frequencies)


def _grid_group_velocities(velocities: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """The group velocities (m/s) of the phase velocities `velocities` (m/s; a curve a row, along
    the last axis) at `frequencies` (Hz, two or more): U = c / (1 - (f / c) dc/df), dc/df by
    central differences (one-sided at the two ends), as a record's lattice of frequencies holds
    them. NaN where c, or a neighbour of it, is."""
    if frequencies.size < 2:
        raise ValueError(f"Group velocities need two frequencies or more, got {frequencies.size}")
    return velocities / (
        1.0 - frequencies / velocities * np.gradient(velocities, frequencies, axis=-1)
    )


def _group_slowness(phase_velocities: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """1/U (s/m) of `phase_velocities` (m/s) at `frequencies` (Hz): 1/c where U is not defined
    (NaN, at most 0 or infinite) while c is, as at a mode's first frequency, whose neighbour below
    lacks it; NaN where c is."""
    group = _grid_group_velocities(phase_velocities, frequencies)
    defined = np.isfinite(group) & (group > 0)
    return np.where(defined, 1.0 / np.where(defined, group, 1.0), 1.0 / phase_velocities)


class SlownessAlong(Model):
    """A mode's slowness (s/m) along a line at some frequencies, on the line's lattice: at the
    points first_position, first_position + step, ... (m), the ground's there (points,
    frequencies; 0 where the mode is missing), linear between them; its integral from
    first_position; and the count of points lacking the mode before each (one row more). Beyond
    the points held, the slowness is the end point's (the line's ground does not change there: see
    `slowness_along`), its integral linear. It is the phase slowness 1/c (`slowness_along`) or the
    group slowness 1/U (`group_slowness_along`)."""

    first_position: float
    step: float
    slowness: Array
    integral: Array
    lacking_counts: Array

    def mean(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """The slowness (s/m; paths, frequencies) of the paths from `starts` to `ends` (m, either
        way round): the integral of its slowness (1/c, or 1/U) over each path divided by its
        length (a path shorter than _POINT_LENGTH has the slowness where it lies); NaN where a
        point the path's slowness is read from lacks the mode. A path's end within _SNAP_STEPS of
        a lattice point is that point, so a path between points of the lattice reads theirs, and
        none past them."""
        start_steps, end_steps = self._steps(starts), self._steps(ends)
        low, high = np.minimum(start_steps, end_steps), np.maximum(start_steps, end_steps)
        integral_low, slowness_low = self._read(low)
        integral_high, _ = self._read(high)
        span = ((high - low) * self.step)[:, None]
        long = span > _POINT_LENGTH
        mean = np.where(
            long, (integral_high - integral_low) / np.where(long, span, 1.0), slowness_low
        )
        last = self.slowness.shape[0] - 1
        first = np.clip(np.floor(low).astype(np.int64), 0, last)
        past = np.clip(np.ceil(high).astype(np.int64), 0, last) + 1
        return np.where(self.lacking_counts[past] - self.lacking_counts[first] > 0, np.nan, mean)

    def _steps(self, positions: np.ndarray) -> np.ndarray:
        """`positions` (m) in steps from first_position, those within _SNAP_STEPS of a lattice
        point on it."""
        steps = (np.asarray(positions) - self.first_position) / self.step
        nearest = np.rint(steps)
        return np.where(np.abs(steps - nearest) <= _SNAP_STEPS, nearest, steps)

    def _read(self, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The integral of the slowness from first_position to the positions `steps` (in steps
        from first_position), and the slowness there."""
        last = self.slowness.shape[0] - 1
        inside = np.clip(steps, 0, last)
        j = np.clip(np.floor(inside).astype(np.int64), 0, last - 1)
        into = (inside - j)[:, None]  # the share of a step
        here, there = self.slowness[j], self.slowness[j + 1]
        slowness = here + (there - here) * into
        integral = self.integral[j] + (here * into + (there - here) * into**2 / 2) * self.step
        return integral + slowness * ((steps - inside) * self.step)[:, None], slowness


def lattice(span: tuple[float, float], path_step: float) -> np.ndarray:
    """The points (m) `path_step` apart, multiples of it, over `span` (m) and one past it each
    way: the points of a line's lattice a SlownessAlong over that span holds."""
    low, high = span
    return np.arange(math.floor(low / path_step) - 1, math.ceil(high / path_step) + 2) * path_step


def change_span(ground: Ground, positions: np.ndarray) -> tuple[float, float]:
    """The span (m) of `positions` and of the span `ground` changes within (its `span`): beyond it
    the ground does not change."""
    positions = np.asarray(positions)
    ends = (float(positions.min()), float(positions.max()), *(ground.span or ()))
    return min(ends), max(ends)


def slowness_along(
    ground: Ground,
    span: tuple[float, float],
    mode: int,
    frequencies: np.ndarray,
    path_step: float = 1.0,
) -> SlownessAlong:
    """Mode `mode`'s slowness along `ground` at `frequencies` (Hz, positive and increasing), on
    the lattice of `path_step` (m) over `span` (m) and one point past it each way: the column
    `ground` gives at each point. A path between positions of the span reads it exactly; one
    reaching beyond reads the ends' columns there, which are the ground's only where it does not
    change beyond the span (a span holding its changes: `change_span`). However far a path
    reaches, memory holds the span's points only."""
    return _along(
        ground, span, mode, frequencies, path_step, lambda velocities, _: 1.0 / velocities
    )


def group_slowness_along(
    ground: Ground,
    span: tuple[float, float],
    mode: int,
    frequencies: np.ndarray,
    path_step: float = 1.0,
) -> SlownessAlong:
    """Mode `mode`'s group slowness along `ground`, as `slowness_along` gives its slowness: 1/U of
    the column at each point, U its group velocity at `frequencies` (two at least), and 1/c where
    U is not defined (NaN, at most 0 or infinite) while c is, as at a mode's first frequency;
    missing where the mode is."""
    return _along(ground, span, mode, frequencies, path_step, _group_slowness)


def _along(
    ground: Ground,
    span: tuple[float, float],
    mode: int,
    frequencies: np.ndarray,
    path_step: float,
    row: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> SlownessAlong:
    """The SlownessAlong of `slowness_along`'s lattice whose slowness at each point is `row` of
    the column's phase velocities there and the frequencies (NaN where the mode is missing)."""
    checked = _checked(frequencies)
    if not (math.isfinite(path_step) and path_step > 0):
        raise ValueError(f"path_step must be finite and > 0, got {path_step}")
    low, high = span
    if not (math.isfinite(low) and math.isfinite(high) and low <= high):
        raise ValueError(f"The span must be finite, from low to high, got {span}")
    digest = _digest(checked)
    points = lattice(span, path_step)
    slowness = np.empty((points.size, checked.size))
    inverse: dict[_Layers, np.ndarray] = {}  # a line's columns repeat: each read once
    for i, position in enumerate(points.tolist()):
        column = ground.column(position)
        key = _layers(column)
        values = inverse.get(key)
        if values is None:
            velocities = _curves.get(column, mode, checked, digest)
            values = inverse[key] = row(velocities, checked)
        slowness[i] = values
    missing = np.isnan(slowness)
    slowness[missing] = 0.0
    steps = (slowness[1:] + slowness[:-1]) / 2 * path_step
    integral = np.concatenate((np.zeros((1, checked.size)), np.cumsum(steps, axis=0)))
    lacking_counts = np.zeros((points.size + 1, checked.size), dtype=np.int32)
    np.cumsum(missing, axis=0, dtype=np.int32, out=lacking_counts[1:])
    return SlownessAlong(
        first_position=float(points[0]),
        step=path_step,
        slowness=slowness,
        integral=integral,
        lacking_counts=lacking_counts,
    )


def _check_column(column: VelocityModel) -> None:
    """ValueError unless each of `column`'s layers has a positive Poisson's ratio (its
    compressional velocity above its shear velocity·√2), as an elastic material's (Elastic)."""
    if not np.all(column.compressional_velocities > column.shear_velocities * math.sqrt(2)):
        raise ValueError(
            f"The ground's column at {column.position.x:g} m must have compressional_velocities "
            "above shear_velocities * sqrt(2) in every layer, got "
            f"{column.compressional_velocities.tolist()} and {column.shear_velocities.tolist()}"
        )


def path_slowness(
    ground: Ground,
    start: float,
    end: float,
    mode: int,
    frequencies: np.ndarray,
    path_step: float = 1.0,
) -> np.ndarray:
    """The slowness (s/m) of Rayleigh mode `mode` at `frequencies` along the path from `start` to
    `end` (m along the line, either way round): the integral of 1/c over the path divided by its
    length, 1/c the column's at each point of the line's lattice (the multiples of `path_step`)
    and linear between them (the module says why). NaN where a point it reads lacks the mode."""
    if not (math.isfinite(start) and math.isfinite(end)):
        raise ValueError(f"A path's ends must be finite, got {start} and {end}")
    along = slowness_along(ground, (min(start, end), max(start, end)), mode, frequencies, path_step)
    return along.mean(np.array([start]), np.array([end]))[0]
