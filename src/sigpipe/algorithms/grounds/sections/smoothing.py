"""A section smoothed along the line: the columns it has (`smoothed_positions`), a window's length
when not known (`default_window`), values smoothed (`smoothed`: each window's value the median of
its and its neighbours', linear between windows, then a Gaussian) and categories (`smoothed_categories`:
the largest signed distance wins, no Gaussian), and a figure's name once smoothed
(`smoothed_name`)."""

import warnings
from typing import cast

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

# A figure smoothed along the line: "_lateralsmooth" before its ".png" (smoothed_name).
SMOOTHED_SUFFIX = "_lateralsmooth"
# Smoothed along the line, a section's columns at most: it is spread over metres, not columns.
VIEW_POSITION_COUNT = 600
# A window's length when not given: MASW windows are commonly about eight steps long.
STEPS_PER_WINDOW = 8
# The smoothing's full width at half height, of a window's length: over the whole of it (what a
# window's model describes) the section blurred; a third keeps what is a few windows wide.
SMOOTHED_SHARE = 1 / 3


def smoothed_positions(window_positions: np.ndarray, at_least: int = 0) -> np.ndarray:
    """The columns of a section smoothed along the line: every half of the windows' smallest step
    (each window two columns at least), `at_least` of them, VIEW_POSITION_COUNT at most."""
    step = (
        max(float(np.min(np.diff(window_positions))) / 2, 1e-6)
        if window_positions.size > 1
        else 1.0
    )
    span = window_positions[-1] - window_positions[0]
    count = min(max(int(np.floor(span / step)) + 1, at_least), VIEW_POSITION_COUNT)
    first, last = float(window_positions[0]), float(window_positions[-1])
    return np.linspace(first, last, max(count, 2))


def default_window(window_positions: np.ndarray) -> float:
    """A window's length when not known: STEPS_PER_WINDOW of the windows' median step."""
    if window_positions.size < 2:
        return 1.0
    return STEPS_PER_WINDOW * float(np.median(np.diff(window_positions)))


def smoothed(
    values: np.ndarray,
    window_positions: np.ndarray,
    positions: np.ndarray,
    window_length: float,
    empty: np.ndarray | None = None,
) -> np.ndarray:
    """`values` (a row per window at `window_positions`, NaN where it has none) along the line at
    `positions`: each window's value the median of its and its two neighbours' (one odd model
    does not spread); between windows, linear from those holding a value; then a Gaussian along
    the line whose full width at half height is SMOOTHED_SHARE of `window_length`, a window's
    length. The cells `empty` (above the ground) left empty, and none of them weighed in."""
    out = _interpolated(values, window_positions, positions, empty)
    step = float(positions[1] - positions[0]) if positions.size > 1 else 1.0
    sigma = SMOOTHED_SHARE * window_length / (2 * np.sqrt(2 * np.log(2))) / step
    weights = (~np.isnan(out)).astype(float)
    total = gaussian_filter1d(np.nan_to_num(out) * weights, sigma, axis=0, mode="nearest")
    weight = gaussian_filter1d(weights, sigma, axis=0, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        result = total / weight
    result[weights == 0] = np.nan
    return result


def _median_of_three(values: np.ndarray) -> np.ndarray:
    """Each window's values (a row each) the median of its and its two neighbours' (the line's
    ends their own twice), NaN left out."""
    padded = np.pad(np.asarray(values, dtype=float), ((1, 1), (0, 0)), mode="edge")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # a row without a value
        return np.nanmedian(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)


def _interpolated(
    values: np.ndarray,
    window_positions: np.ndarray,
    positions: np.ndarray,
    empty: np.ndarray | None,
) -> np.ndarray:
    """`smoothed` before its Gaussian: each window's value the median of its and its two
    neighbours', linear between windows, NaN in the cells `empty`."""
    robust = _median_of_three(values)
    out = np.full((positions.size, robust.shape[1]), np.nan)
    for j in range(robust.shape[1]):
        held = ~np.isnan(robust[:, j])
        if held.any():
            out[:, j] = np.interp(positions, window_positions[held], robust[held, j])
    if empty is not None:
        out[empty] = np.nan
    return out


def smoothed_categories(
    labels: np.ndarray,
    window_positions: np.ndarray,
    positions: np.ndarray,
    depth_step: float,
    empty: np.ndarray | None = None,
) -> np.ndarray:
    """Categories (`labels`, a row per window at `window_positions`, a label per cell
    `depth_step` apart down its column, -1 where it has none) along the line at `positions`, as
    `smoothed` takes values along it before its Gaussian: each category's signed distance to its
    edges (inside it, how far to another; outside, minus how far to it) the median of a window's
    and its neighbours', linear between windows, the largest winning among those the two windows
    around hold there. A boundary deeper in one window than in the next runs straight between
    them, a category one window alone holds does not spread, one two windows hold ends just past
    them, and none shows between two windows that neither holds at that depth. No Gaussian: it
    would blur a thin layer away. -1 in the cells `empty`, and where no window holds a label."""
    labels = np.asarray(labels)
    kinds = np.unique(labels[labels >= 0])
    out = np.full((positions.size, labels.shape[1]), -1, dtype=int)
    if kinds.size == 0:
        return out
    far = labels.shape[1] * depth_step  # farther than any edge of a column
    robust = np.stack(
        [
            _median_of_three(
                np.array([_signed_distance(column, kind, depth_step, far) for column in labels])
            )
            for kind in kinds
        ]
    )  # (kinds, windows, cells)
    for j in range(labels.shape[1]):
        held = ~np.isnan(robust[0, :, j])
        if not held.any():
            continue
        held_positions, values = window_positions[held], robust[:, held, j]
        # Each window's category there: the one it is inside, or the nearest to it.
        own = values.argmax(axis=0)
        if held_positions.size == 1:
            out[:, j] = kinds[own[0]]
            continue
        right = np.clip(np.searchsorted(held_positions, positions), 1, held_positions.size - 1)
        left = right - 1
        span = held_positions[right] - held_positions[left]
        fraction = np.clip((positions - held_positions[left]) / span, 0.0, 1.0)
        between = (
            values[:, left] * (1 - fraction) + values[:, right] * fraction
        )  # (kinds, positions)
        which = np.arange(kinds.size)[:, None]
        allowed = (which == own[left]) | (which == own[right])
        out[:, j] = kinds[np.where(allowed, between, -np.inf).argmax(axis=0)]
    if empty is not None:
        out[empty] = -1
    return out


def _signed_distance(column: np.ndarray, kind: int, depth_step: float, far: float) -> np.ndarray:
    """Down a column of labels (-1: none): inside `kind`, how far (m) to another label, `far`
    without one; elsewhere, minus how far to `kind`, minus `far` without it; NaN where none."""
    inside = column == kind
    other = (column >= 0) & ~inside
    out = np.full(column.shape, np.nan)
    if inside.any():
        out[inside] = _cells_to_false(~other)[inside] * depth_step if other.any() else far
    if other.any():
        out[other] = -_cells_to_false(~inside)[other] * depth_step if inside.any() else -far
    return out


def _cells_to_false(mask: np.ndarray) -> np.ndarray:
    """How many cells from each True cell of `mask` to the nearest False one."""
    # An array: no output array is given.
    return cast(np.ndarray, distance_transform_edt(mask))


def smoothed_name(name: str) -> str:
    """A figure's name smoothed along the line: "_lateralsmooth" before its ".png"."""
    return name.removesuffix(".png") + SMOOTHED_SUFFIX + ".png"
