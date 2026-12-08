"""The Rayleigh waves of a ground's columns along a line, as the modal generator reads them: each
mode's phase and group velocities and its excitations at the frequencies asked, and along a line
its phase and group slowness and its excitations. The velocities are sigpipe-core's count of the
period equation's roots (`mode_velocities_m_per_s`), a column's modes 0 to 2 from one call, and the
excitations those a vertical force gives them (`vertical_force_excitations`), a mode's from one
call, only the modes asked, both kept in caches the threads making a line's shots share. A root
at or above the half-space's Vs is dropped: there surf96 continues its equation past the
half-space, and no wave trapped near the surface travels at it.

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

from sigpipe.algorithms.forward.dispersion.seismic import (
    mode_velocities,
    vertical_force_excitations,
)
from sigpipe.objects.grounds.ground import Ground
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.model import Array, Model

# The frequencies (Hz) at which a drawn ground's fundamental mode must exist, where the modal
# generator knows the modes: a wavelet's band, and a noise field's, lie within it.
GRID_FREQUENCIES_HZ = np.arange(1.0, 120.5, 0.5)
GRID_FREQUENCIES_HZ.flags.writeable = False  # one array that every module shares
# The modes one count of a column's velocities gives at once: mode 0 to mode 2, those a line's
# records hold.
_MODE_COUNT_AT_ONCE = 3
# The threads the core scans a column's periods on (every core this process may use): the same
# curves whatever their number. A caller making lines in several processes at once may lower it.
THREAD_COUNT = os.process_cpu_count() or 1
# The curves kept (a column's modes at some frequencies), the least recently used dropped first:
# a long run's memory does not grow. The excitations are kept so too.
_KEPT_CURVES = 2_048
# A path shorter than this (m) has the slowness where it lies.
_POINT_LENGTH_M = 1e-6
# A position this close to a lattice point (in steps) is that point: the floats' rounding of
# k * spacing / step does not move a path's end off the lattice.
_SNAP_STEPS = 1e-9

# A column's layers, what its waves depend on (not its position nor its spread): their
# thicknesses, shear and compressional velocities and densities (None: not known), a value that
# keys a cache.
type _Layers = tuple[
    tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...] | None
]


def _layers(column: VelocityModel) -> _Layers:
    """`column`'s layers, as a cache's key."""
    return (
        tuple(column.thicknesses_m.tolist()),
        tuple(column.shear_velocities_m_per_s.tolist()),
        tuple(column.compressional_velocities_m_per_s.tolist()),
        None if column.densities_kg_per_m3 is None else tuple(column.densities_kg_per_m3.tolist()),
    )


class CacheInfo(Model):
    """What the curves' cache holds and has done, as functools' caches say it."""

    hits: int
    misses: int
    maxsize: int
    currsize: int


class _Curves:
    """A column's modes' values computed by `compute` (their velocities, or their excitations), by
    the column's layers and a digest of their frequencies, which says them exactly: the
    frequencies themselves are not kept, and are hashed once a call. A computation gives the
    modes its count gives, the one asked among them (a mode to its row): a column's velocities
    its modes 0 to 2 at once, or up to the mode asked above them, its excitations the mode asked.
    The least recently used column is dropped first past `maxsize`. Threads share it (a line's
    shots made at once): a column's values are computed once, those asking for them while they
    are wait for them."""

    def __init__(
        self,
        maxsize: int,
        compute: Callable[[VelocityModel, np.ndarray, int], dict[int, np.ndarray]],
    ) -> None:
        self._kept: OrderedDict[tuple[_Layers, bytes], dict[int, np.ndarray]] = OrderedDict()
        self._maxsize = maxsize
        self._compute = compute
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()  # the entries and the counts
        self._computing: dict[tuple[_Layers, bytes], threading.Lock] = {}

    def get(
        self, column: VelocityModel, mode: int, frequencies_hz: np.ndarray, digest: bytes
    ) -> np.ndarray:
        """Mode `mode`'s values (read-only) at `frequencies_hz` (checked), whose digest is
        `digest`."""
        key = (_layers(column), digest)
        with self._lock:
            computing = self._computing.setdefault(key, threading.Lock())
        with computing:  # one computation of a column's values at once
            with self._lock:
                rows = self._kept.get(key)
                if rows is not None and mode in rows:
                    self._kept.move_to_end(key)
                    self._hits += 1
                    return rows[mode]
                self._misses += 1
            computed = self._compute(column, frequencies_hz, mode)
            for row in computed.values():
                row.setflags(write=False)
            with self._lock:
                self._kept.setdefault(key, {}).update(computed)
                self._kept.move_to_end(key)
                if len(self._kept) > self._maxsize:
                    dropped, _ = self._kept.popitem(last=False)
                    self._computing.pop(dropped, None)
            return computed[mode]

    def cache_clear(self) -> None:
        with self._lock:
            self._kept.clear()
            self._computing.clear()
            self._hits = self._misses = 0

    def cache_info(self) -> CacheInfo:
        return CacheInfo(
            hits=self._hits, misses=self._misses, maxsize=self._maxsize, currsize=len(self._kept)
        )


def _trapped_modes(
    column: VelocityModel, frequencies_hz: np.ndarray, mode: int
) -> dict[int, np.ndarray]:
    """The phase velocities (m/s) of Rayleigh modes 0 to 2 of `column` at `frequencies_hz` (Hz), or
    up to mode `mode` above them, from one count on THREAD_COUNT threads: NaN where a mode does
    not exist, and at or above the half-space's Vs. ValueError for a column that is not elastic
    (_check_column)."""
    _check_column(column)
    curves = mode_velocities(
        column,
        frequencies_hz,
        wave_type="rayleigh",
        velocity_type="phase",
        mode_count=max(mode + 1, _MODE_COUNT_AT_ONCE),
        thread_count=THREAD_COUNT,
    )
    curves[curves >= column.shear_velocities_m_per_s[-1]] = np.nan  # a missing mode (NaN) stays so
    return dict(enumerate(curves))


def _mode_excitations(
    column: VelocityModel, frequencies_hz: np.ndarray, mode: int
) -> dict[int, np.ndarray]:
    """The excitations (m/N) of Rayleigh mode `mode` of `column` at `frequencies_hz` (Hz), from one
    count on THREAD_COUNT threads: 0 where the mode does not exist, and at or above the
    half-space's Vs. ValueError for a column that is not elastic (_check_column)."""
    _check_column(column)
    return {
        mode: vertical_force_excitations(
            column, frequencies_hz, mode=mode, thread_count=THREAD_COUNT
        )
    }


_curves = _Curves(_KEPT_CURVES, _trapped_modes)
_excitations = _Curves(_KEPT_CURVES, _mode_excitations)


def cache_info() -> CacheInfo:
    """What the curves' cache holds and has done."""
    return _curves.cache_info()


def cache_clear() -> None:
    """Forget every curve and every excitation computed."""
    _curves.cache_clear()
    _excitations.cache_clear()


def phase_velocities(column: VelocityModel, mode: int, frequencies_hz: np.ndarray) -> np.ndarray:
    """The phase velocities (m/s) of Rayleigh mode `mode` (0: the fundamental) of `column` at
    `frequencies_hz` (Hz, positive and increasing): NaN where the mode does not exist (a higher mode
    under its cut-off frequency), and where its root lies at or above the half-space's Vs. These
    are elastic: a record's modes travel at modes.attenuated_phase_velocities_m_per_s."""
    checked = _checked(frequencies_hz)
    return _curves.get(column, mode, checked, _digest(checked)).copy()


def excitations(column: VelocityModel, mode: int, frequencies_hz: np.ndarray) -> np.ndarray:
    """The excitations (m/N) of Rayleigh mode `mode` of `column` at `frequencies_hz` (Hz, positive
    and increasing): the vertical displacement at its surface per unit vertical force there
    (dispersion.vertical_force_excitations), kept as its curves are. 0 where the mode does not
    exist, and where its root lies at or above the half-space's Vs; never NaN. These are elastic:
    a record's are modes.attenuated_excitations of them at the shifted frequencies."""
    checked = _checked(frequencies_hz)
    return _excitations.get(column, mode, checked, _digest(checked)).copy()


def _checked(frequencies_hz: np.ndarray) -> np.ndarray:
    """`frequencies_hz` as a contiguous float64 array; ValueError unless they are 1D, positive and
    increasing."""
    checked = np.ascontiguousarray(frequencies_hz, dtype=np.float64)
    if checked.ndim != 1 or not (checked > 0).all() or not (np.diff(checked) > 0).all():
        raise ValueError("The frequencies must be a 1D array of positive, increasing values")
    return checked


def _digest(frequencies_hz: np.ndarray) -> bytes:
    """A digest of the frequencies' values (a contiguous float64 array), which keys their curves."""
    return hashlib.blake2b(frequencies_hz, digest_size=16).digest()


def group_velocities(column: VelocityModel, mode: int, frequencies_hz: np.ndarray) -> np.ndarray:
    """The group velocities (m/s) of Rayleigh mode `mode` of `column` at `frequencies_hz` (at least
    two): U = c / (1 - (f / c) dc/df) from the phase velocities c, dc/df by central differences
    on `frequencies_hz` (one-sided at its two ends). NaN where c, or a neighbour of it, is. These
    are elastic: a record's modes are damped by them at the frequencies Q shifts them to
    (modes.wavenumbers), and travel at the group velocities of their attenuated phase velocities
    (modes.attenuated_phase_velocities_m_per_s)."""
    return _grid_group_velocities(phase_velocities(column, mode, frequencies_hz), frequencies_hz)


def _grid_group_velocities(
    velocities_m_per_s: np.ndarray, frequencies_hz: np.ndarray
) -> np.ndarray:
    """The group velocities (m/s) of the phase velocities `velocities_m_per_s` (m/s; a curve a row,
    along the last axis) at `frequencies_hz` (Hz, two or more): U = c / (1 - (f / c) dc/df), dc/df
    by central differences (one-sided at the two ends), as a record's lattice of frequencies holds
    them. NaN where c, or a neighbour of it, is."""
    if frequencies_hz.size < 2:
        raise ValueError(
            f"Group velocities need two frequencies or more, got {frequencies_hz.size}"
        )
    return velocities_m_per_s / (
        1.0
        - frequencies_hz
        / velocities_m_per_s
        * np.gradient(velocities_m_per_s, frequencies_hz, axis=-1)
    )


def _group_slowness(phase_velocities_m_per_s: np.ndarray, frequencies_hz: np.ndarray) -> np.ndarray:
    """1/U (s/m) of `phase_velocities_m_per_s` (m/s) at `frequencies_hz` (Hz): 1/c where U is not
    defined (NaN, at most 0 or infinite) while c is, as at a mode's first frequency, whose neighbour
    below lacks it; NaN where c is."""
    group = _grid_group_velocities(phase_velocities_m_per_s, frequencies_hz)
    defined = np.isfinite(group) & (group > 0)
    return np.where(defined, 1.0 / np.where(defined, group, 1.0), 1.0 / phase_velocities_m_per_s)


class SlownessAlong(Model):
    """A mode's slowness (s/m) along a line at some frequencies, on the line's lattice: at the
    points first_position_m, first_position_m + step, ... (m), the ground's there (points,
    frequencies; 0 where the mode is missing), linear between them; its integral from
    first_position_m; and the count of points lacking the mode before each (one row more). Beyond
    the points held, the slowness is the end point's (the line's ground does not change there: see
    `slowness_along`), its integral linear. It is the phase slowness 1/c (`slowness_along`) or the
    group slowness 1/U (`group_slowness_along`)."""

    first_position_m: float
    step_m: float
    slowness_s_per_m: Array
    integral_s: Array
    lacking_counts: Array

    def mean(self, starts_m: np.ndarray, ends_m: np.ndarray) -> np.ndarray:
        """The slowness (s/m; paths, frequencies) of the paths from `starts_m` to `ends_m` (m,
        either way round): the integral of its slowness (1/c, or 1/U) over each path divided by its
        length (a path shorter than _POINT_LENGTH_M has the slowness where it lies); NaN where a
        point the path's slowness is read from lacks the mode. A path's end within _SNAP_STEPS of
        a lattice point is that point, so a path between points of the lattice reads theirs, and
        none past them."""
        start_steps, end_steps = self._steps(starts_m), self._steps(ends_m)
        low, high = np.minimum(start_steps, end_steps), np.maximum(start_steps, end_steps)
        integral_low, slowness_low_s_per_m = self._read(low)
        integral_high, _ = self._read(high)
        span_m = ((high - low) * self.step_m)[:, None]
        long = span_m > _POINT_LENGTH_M
        mean = np.where(
            long, (integral_high - integral_low) / np.where(long, span_m, 1.0), slowness_low_s_per_m
        )
        last = self.slowness_s_per_m.shape[0] - 1
        first = np.clip(np.floor(low).astype(np.int64), 0, last)
        past = np.clip(np.ceil(high).astype(np.int64), 0, last) + 1
        return np.where(self.lacking_counts[past] - self.lacking_counts[first] > 0, np.nan, mean)

    def _steps(self, positions_m: np.ndarray) -> np.ndarray:
        """`positions_m` (m) in steps from first_position_m, those within _SNAP_STEPS of a lattice
        point on it."""
        steps = (np.asarray(positions_m) - self.first_position_m) / self.step_m
        nearest = np.rint(steps)
        return np.where(np.abs(steps - nearest) <= _SNAP_STEPS, nearest, steps)

    def _read(self, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The integral of the slowness from first_position_m to the positions `steps` (in steps
        from first_position_m), and the slowness there."""
        last = self.slowness_s_per_m.shape[0] - 1
        inside = np.clip(steps, 0, last)
        j = np.clip(np.floor(inside).astype(np.int64), 0, last - 1)
        into = (inside - j)[:, None]  # the share of a step
        here, there = self.slowness_s_per_m[j], self.slowness_s_per_m[j + 1]
        slowness_s_per_m = here + (there - here) * into
        integral_s = self.integral_s[j] + (here * into + (there - here) * into**2 / 2) * self.step_m
        return integral_s + slowness_s_per_m * ((steps - inside) * self.step_m)[
            :, None
        ], slowness_s_per_m


class ExcitationsAlong(Model):
    """A mode's excitations (m/N) along a line at some frequencies, on the line's lattice: at the
    points first_position_m, first_position_m + step, ... (m), the ground's there (points,
    frequencies; 0 where the mode is missing), linear between them, and beyond the points held the
    end point's (the line's ground does not change there: see `slowness_along`)."""

    first_position_m: float
    step_m: float
    excitations_m_per_n: Array

    def between(self, starts_m: np.ndarray, ends_m: np.ndarray) -> np.ndarray:
        """The excitations (m/N; paths, frequencies) of the paths from sources at `starts_m` to
        receivers at `ends_m` (m): the geometric mean of the excitations at the two, the same
        either way (reciprocal)."""
        return np.sqrt(self._at(starts_m) * self._at(ends_m))

    def _at(self, positions_m: np.ndarray) -> np.ndarray:
        """The excitations (positions, frequencies) at `positions_m` (m)."""
        last = self.excitations_m_per_n.shape[0] - 1
        steps = np.clip((np.asarray(positions_m) - self.first_position_m) / self.step_m, 0, last)
        below = np.clip(np.floor(steps).astype(np.int64), 0, last - 1)
        here, there = self.excitations_m_per_n[below], self.excitations_m_per_n[below + 1]
        return here + (there - here) * (steps - below)[:, None]


def lattice(span_m: tuple[float, float], path_step_m: float) -> np.ndarray:
    """The points (m) `path_step_m` apart, multiples of it, over `span_m` (m) and one past it each
    way: the points of a line's lattice a SlownessAlong over that span holds."""
    low_m, high_m = span_m
    return (
        np.arange(math.floor(low_m / path_step_m) - 1, math.ceil(high_m / path_step_m) + 2)
        * path_step_m
    )


def change_span(ground: Ground, positions_m: np.ndarray) -> tuple[float, float]:
    """The span (m) of `positions_m` and of the span `ground` changes within (its `span`): beyond it
    the ground does not change."""
    positions_m = np.asarray(positions_m)
    ends_m = (float(positions_m.min()), float(positions_m.max()), *(ground.span_m or ()))
    return min(ends_m), max(ends_m)


def slowness_along(
    ground: Ground,
    span_m: tuple[float, float],
    mode: int,
    frequencies_hz: np.ndarray,
    path_step_m: float = 1.0,
) -> SlownessAlong:
    """Mode `mode`'s slowness along `ground` at `frequencies_hz` (Hz, positive and increasing), on
    the lattice of `path_step_m` (m) over `span_m` (m) and one point past it each way: the column
    `ground` gives at each point. A path between positions of the span reads it exactly; one
    reaching beyond reads the ends' columns there, which are the ground's only where it does not
    change beyond the span (a span holding its changes: `change_span`). However far a path
    reaches, memory holds the span's points only."""
    return _along(
        ground,
        span_m,
        mode,
        frequencies_hz,
        path_step_m,
        lambda velocities_m_per_s, _: 1.0 / velocities_m_per_s,
    )


def group_slowness_along(
    ground: Ground,
    span_m: tuple[float, float],
    mode: int,
    frequencies_hz: np.ndarray,
    path_step_m: float = 1.0,
) -> SlownessAlong:
    """Mode `mode`'s group slowness along `ground`, as `slowness_along` gives its slowness: 1/U of
    the column at each point, U its group velocity at `frequencies_hz` (two at least), and 1/c where
    U is not defined (NaN, at most 0 or infinite) while c is, as at a mode's first frequency;
    missing where the mode is."""
    return _along(ground, span_m, mode, frequencies_hz, path_step_m, _group_slowness)


def excitations_along(
    ground: Ground,
    span_m: tuple[float, float],
    mode: int,
    frequencies_hz: np.ndarray,
    path_step_m: float = 1.0,
) -> ExcitationsAlong:
    """Mode `mode`'s excitations along `ground` at `frequencies_hz` (Hz, positive and increasing),
    on the lattice of `path_step_m` (m) over `span_m` (m) and one point past it each way, as
    `slowness_along` holds its slowness: the excitations of the column `ground` gives at each
    point. A source or a receiver beyond the span reads the ends' columns there, which are the
    ground's only where it does not change beyond the span (a span holding its changes:
    `change_span`)."""
    checked = _checked(frequencies_hz)
    digest = _digest(checked)
    points, values = _lattice_rows(
        ground,
        span_m,
        checked.size,
        path_step_m,
        lambda column: _excitations.get(column, mode, checked, digest),
    )
    return ExcitationsAlong(
        first_position_m=float(points[0]), step_m=path_step_m, excitations_m_per_n=values
    )


def _along(
    ground: Ground,
    span_m: tuple[float, float],
    mode: int,
    frequencies_hz: np.ndarray,
    path_step_m: float,
    row: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> SlownessAlong:
    """The SlownessAlong of `slowness_along`'s lattice whose slowness at each point is `row` of
    the column's phase velocities there and the frequencies (NaN where the mode is missing)."""
    checked = _checked(frequencies_hz)
    digest = _digest(checked)
    points, slowness_s_per_m = _lattice_rows(
        ground,
        span_m,
        checked.size,
        path_step_m,
        lambda column: row(_curves.get(column, mode, checked, digest), checked),
    )
    missing = np.isnan(slowness_s_per_m)
    slowness_s_per_m[missing] = 0.0
    steps_s = (slowness_s_per_m[1:] + slowness_s_per_m[:-1]) / 2 * path_step_m
    integral_s = np.concatenate((np.zeros((1, checked.size)), np.cumsum(steps_s, axis=0)))
    lacking_counts = np.zeros((points.size + 1, checked.size), dtype=np.int32)
    np.cumsum(missing, axis=0, dtype=np.int32, out=lacking_counts[1:])
    return SlownessAlong(
        first_position_m=float(points[0]),
        step_m=path_step_m,
        slowness_s_per_m=slowness_s_per_m,
        integral_s=integral_s,
        lacking_counts=lacking_counts,
    )


def _lattice_rows(
    ground: Ground,
    span_m: tuple[float, float],
    frequency_count: int,
    path_step_m: float,
    row: Callable[[VelocityModel], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """The points (m) of the lattice of `path_step_m` over `span_m` and one past it each way, and at
    each `row` of the column `ground` gives there (points, `frequency_count`), each column's row
    computed once (a line's columns repeat)."""
    if not (math.isfinite(path_step_m) and path_step_m > 0):
        raise ValueError(f"path_step_m must be finite and > 0, got {path_step_m}")
    low_m, high_m = span_m
    if not (math.isfinite(low_m) and math.isfinite(high_m) and low_m <= high_m):
        raise ValueError(f"The span must be finite, from low to high, got {span_m}")
    points = lattice(span_m, path_step_m)
    rows = np.empty((points.size, frequency_count))
    computed: dict[_Layers, np.ndarray] = {}
    for i, position in enumerate(points.tolist()):
        column = ground.column(position)
        key = _layers(column)
        values = computed.get(key)
        if values is None:
            values = computed[key] = row(column)
        rows[i] = values
    return points, rows


def _check_column(column: VelocityModel) -> None:
    """ValueError unless each of `column`'s layers has a positive Poisson's ratio (its
    compressional velocity above its shear velocity·√2), as an elastic material's (Elastic)."""
    if not np.all(
        column.compressional_velocities_m_per_s > column.shear_velocities_m_per_s * math.sqrt(2)
    ):
        raise ValueError(
            f"The ground's column at {column.position.x_m:g} m must have "
            "compressional_velocities_m_per_s "
            "above shear_velocities_m_per_s * sqrt(2) in every layer, got "
            f"{column.compressional_velocities_m_per_s.tolist()} and "
            f"{column.shear_velocities_m_per_s.tolist()}"
        )


def path_slowness(
    ground: Ground,
    start_m: float,
    end_m: float,
    mode: int,
    frequencies_hz: np.ndarray,
    path_step_m: float = 1.0,
) -> np.ndarray:
    """The slowness (s/m) of Rayleigh mode `mode` at `frequencies_hz` along the path from `start_m`
    to `end_m` (m along the line, either way round): the integral of 1/c over the path divided by
    its length, 1/c the column's at each point of the line's lattice (the multiples of
    `path_step_m`) and linear between them (the module says why). NaN where a point it reads lacks
    the mode."""
    if not (math.isfinite(start_m) and math.isfinite(end_m)):
        raise ValueError(f"A path's ends must be finite, got {start_m} and {end_m}")
    along = slowness_along(
        ground, (min(start_m, end_m), max(start_m, end_m)), mode, frequencies_hz, path_step_m
    )
    return along.mean(np.array([start_m]), np.array([end_m]))[0]
