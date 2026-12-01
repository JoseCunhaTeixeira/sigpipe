"""The Rayleigh waves of the synthetic grounds: each mode's phase and group velocities at the
frequencies asked, and the slowness along a path of a line. The velocities are surf96's (from
sigpipe-core), called as sigpipe's forward model calls it with a finer search for the roots."""

import math
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import sigpipe_core
from sigpipe_core import DispersionError

if TYPE_CHECKING:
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


def phase_velocities(ground: Ground, mode: int, fs: np.ndarray) -> np.ndarray:
    """The phase velocities (m/s) of Rayleigh mode `mode` (0: the fundamental) of `ground` at the
    frequencies `fs` (Hz, positive and increasing): NaN where the mode does not exist (a higher
    mode under its cut-off frequency), and everywhere where the fundamental mode is not found."""
    frequencies = np.ascontiguousarray(fs, dtype=np.float64)
    if frequencies.ndim != 1 or not (frequencies > 0).all() or not (np.diff(frequencies) > 0).all():
        raise ValueError("The frequencies must be a 1D array of positive, increasing values")
    return _curve(ground, mode, frequencies.tobytes()).copy()


@lru_cache(maxsize=_CURVES)
def _curve(ground: Ground, mode: int, frequencies: bytes) -> np.ndarray:
    """The curve of `phase_velocities`, its frequencies as the bytes of a float64 array: they and
    the frozen ground are keys the cache can hold."""
    fs = np.frombuffer(frequencies, dtype=np.float64)
    periods = np.ascontiguousarray(1.0 / fs[::-1])  # s, increasing
    thickness, vp, vs, rho = (  # m to km, m/s to km/s and kg/m^3 to g/cm^3
        np.array(column, dtype=np.float64) / 1000.0
        for column in (ground.thickness, ground.vp, ground.vs, ground.rho)
    )
    try:
        found, velocity = sigpipe_core.phase_dispersion(
            periods, thickness, vp, vs, rho, mode, dc=_DC
        )
    except DispersionError:  # no fundamental mode, so no mode at all
        return np.full(fs.size, np.nan)
    by_period = np.full(fs.size, np.nan)  # the periods where the mode exists are the ones found
    by_period[np.searchsorted(periods, found)] = velocity * 1000.0
    return by_period[::-1].copy()


def group_velocities(ground: Ground, mode: int, fs: np.ndarray) -> np.ndarray:
    """The group velocities (m/s) of Rayleigh mode `mode` of `ground` at the frequencies `fs` (at
    least two): U = c / (1 - (f / c) dc/df) from the phase velocities c, dc/df by central
    differences on `fs` (one-sided at its two ends). NaN where c, or a neighbour of it, is."""
    c = phase_velocities(ground, mode, fs)
    f = np.asarray(fs, dtype=np.float64)
    return c / (1.0 - f / c * np.gradient(c, f))


def path_slowness(
    line: LineGround, xa: float, xb: float, mode: int, fs: np.ndarray, step_m: float = 1.0
) -> np.ndarray:
    """The slowness (s/m) of Rayleigh mode `mode` at the frequencies `fs` along the path from `xa`
    to `xb` (m along the line, either way round): the mean of 1 / phase velocity of the grounds
    under the positions from one end to the other, `step_m` apart (a little less where it does
    not divide the path), each ground taken as the one of the whole line (local 1D). NaN where
    any of them lacks the mode."""
    if not step_m > 0:
        raise ValueError(f"step_m must be > 0, got {step_m}")
    start, end = min(xa, xb), max(xa, xb)
    positions = np.linspace(start, end, math.ceil((end - start) / step_m) + 1)
    slowness = [1.0 / phase_velocities(line.at(x), mode, fs) for x in positions.tolist()]
    return np.mean(slowness, axis=0)
