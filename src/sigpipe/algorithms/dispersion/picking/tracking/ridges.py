"""The three stages of malw-pipe's picker (../malw-pipe/docs/picking.md), adapted to Rayleigh waves.

1. `lowest_ridge` finds which ridge to follow. malw-pipe scans down from a ceiling, because
   nothing lies above the A0 Lamb mode; for Rayleigh waves the fundamental mode is the slowest and
   higher modes lie above it, so the scan goes up from a floor. Once a pick is found,
   `followed_ridge` follows its ridge past the pick's ends, so that where the ridge dims a dimmer
   sidelobe or alias under it does not end the pick.
2. `corridor` fences the ridge in, so the tracking cannot wander onto another branch.
3. `track` draws the best smooth curve inside the corridor, by dynamic programming.

Images are [frequency, velocity] arrays; velocities and frequencies are regular grids.
"""

import math

import numpy as np


def lowest_ridge(
    image: np.ndarray,
    start: np.ndarray,
    stop: np.ndarray,
    threshold: float,
    floor: float = 0.0,
) -> np.ndarray:
    """Per frequency, the velocity index of the lowest ridge between `start` and `stop`, included.

    Scans each column up from `start` and stops at the first local maximum that reaches
    `threshold` times the column's maximum in that range and, when one does, `floor`: a faint
    maximum under a ridge that stands above the noise is noise or an alias, not the fundamental
    mode. A column still rising where `stop` cuts it has its ridge above: `stop` is taken
    (malw-pipe's ceiling rule). A column still falling where `start` cuts it has its ridge below:
    `start` is taken. Either way the pick will show as pinned. A column with no local maximum
    above the threshold falls back on its brightest value.
    """
    frequency_count = image.shape[0]
    ridge = np.empty(frequency_count, dtype=int)
    for i in range(frequency_count):
        low, top = int(start[i]), int(stop[i])
        column = image[i, low : top + 1]
        brightest = int(np.argmax(column))
        ridge[i] = low + brightest
        if brightest in (0, column.size - 1):
            continue
        ridge[i] = low + int(_maxima(column, threshold, floor)[0])
    return ridge


def followed_ridge(
    image: np.ndarray,
    velocities_m_per_s: np.ndarray,
    start: np.ndarray,
    stop: np.ndarray,
    threshold: float,
    jump: float,
    stretch: tuple[int, int],
    floor: float = 0.0,
) -> np.ndarray:
    """Per frequency, the velocity index of the ridge to track: `lowest_ridge`, followed past
    `stretch` (its first and last column, a pick's) towards both ends of the band.

    Where the lowest ridge drops further than `jump` (relative) below the ridge followed, a
    maximum within `jump` of that ridge, and brighter than the lower one, continues it: a dimmer
    maximum under a ridge that goes on is its sidelobe or its alias, not the fundamental mode.
    Where the lowest ridge rises further than `jump` above it, onto a brighter ridge (a higher
    mode taking over), a maximum within `jump` of the ridge followed that still reaches `floor`
    continues it, dimmer, under the brighter one. Any other step beyond `jump` ends the following
    (the ridge broke, or a brighter one appeared under it): from there on, the lowest ridge.
    """
    lowest = lowest_ridge(image, start, stop, threshold, floor)
    log_velocities = np.log(velocities_m_per_s)
    reach = math.log1p(jump)
    ridge = lowest.copy()
    for edge, step in ((stretch[1], 1), (stretch[0], -1)):
        previous = int(lowest[edge])
        i = edge + step
        while 0 <= i < lowest.size:
            here = int(lowest[i])
            if log_velocities[here] - log_velocities[previous] > reach:
                low = int(start[i])
                maxima = low + _peaks(image[i, low : int(stop[i]) + 1], floor)
                distances_m = np.abs(log_velocities[maxima] - log_velocities[previous])
                if not (distances_m <= reach).any():
                    break
                here = int(maxima[np.argmin(distances_m)])
            elif log_velocities[previous] - log_velocities[here] > reach:
                low = int(start[i])
                maxima = low + _maxima(image[i, low : int(stop[i]) + 1], threshold, floor)
                distances_m = np.abs(log_velocities[maxima] - log_velocities[previous])
                if not (distances_m <= reach).any():
                    break
                nearest = int(maxima[np.argmin(distances_m)])
                if image[i, nearest] <= image[i, here]:
                    break
                here = nearest
            ridge[i] = here
            previous = here
            i += step
    return ridge


def _peaks(column: np.ndarray, floor: float) -> np.ndarray:
    """The indices of `column`'s inner local maxima that reach `floor`, from the slowest."""
    inner = column[1:-1]
    peaks = (inner >= column[:-2]) & (inner >= column[2:]) & (inner >= floor)
    return np.flatnonzero(peaks) + 1


def _maxima(column: np.ndarray, threshold: float, floor: float = 0.0) -> np.ndarray:
    """The indices of `column`'s inner local maxima that reach `threshold` times its maximum
    and `floor`, from the slowest; those above the threshold alone when none reaches `floor` (a
    column all under the noise keeps its own ridges)."""
    inner = column[1:-1]
    peaks = (inner >= column[:-2]) & (inner >= column[2:])
    above = peaks & (inner >= max(threshold * column.max(), floor))
    if not above.any():
        above = peaks & (inner >= threshold * column.max())
    return np.flatnonzero(above) + 1


def corridor(
    velocities_m_per_s: np.ndarray,
    ridge: np.ndarray,
    start: np.ndarray,
    stop: np.ndarray,
    half_width: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Index bounds, both included, of `ridge` +/- `half_width` times its velocity, kept between
    `start` and `stop`. Always at least two cells wide, so the tracking has a choice."""
    centre_m_per_s = velocities_m_per_s[ridge]
    low = np.searchsorted(velocities_m_per_s, centre_m_per_s * (1 - half_width), side="left")
    high = np.searchsorted(velocities_m_per_s, centre_m_per_s * (1 + half_width), side="right") - 1
    low = np.minimum(np.maximum(low, start), stop - 1)
    high = np.maximum(np.minimum(high, stop), low + 1)
    return low, high


def track(
    image: np.ndarray,
    velocities_m_per_s: np.ndarray,
    frequencies_hz: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    smoothness: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The best smooth path through the corridors, and where it sits on a corridor edge.

    Maximises the image values along the path minus, between neighbouring frequencies,
    `smoothness` times (change of log velocity per Hz)². The penalty is relative, so it means the
    same at 150 and at 800 m/s, and per Hz, so it does not depend on the frequency step. Exact
    dynamic programming (Viterbi), restricted to the corridor cells.
    """
    frequency_count = frequencies_hz.size
    frequency_step_hz = float(frequencies_hz[1] - frequencies_hz[0]) if frequency_count > 1 else 1.0
    log_velocities = np.log(velocities_m_per_s)

    total = image[0, low[0] : high[0] + 1].astype(float)
    backs: list[np.ndarray] = []
    for i in range(1, frequency_count):
        previous = log_velocities[low[i - 1] : high[i - 1] + 1]
        current = log_velocities[low[i] : high[i] + 1]
        penalty = smoothness * ((current[:, None] - previous[None, :]) / frequency_step_hz) ** 2
        candidates = total[None, :] - penalty
        back = np.argmax(candidates, axis=1)
        total = image[i, low[i] : high[i] + 1] + candidates[np.arange(current.size), back]
        backs.append(back)

    path = np.empty(frequency_count, dtype=int)
    cell = int(np.argmax(total))
    path[-1] = low[-1] + cell
    for i in range(frequency_count - 1, 0, -1):
        cell = int(backs[i - 1][cell])
        path[i - 1] = low[i - 1] + cell

    on_edge = (path == low) | (path == high)
    return path, on_edge
