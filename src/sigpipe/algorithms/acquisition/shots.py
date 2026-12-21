"""Where a profile's shots stand and when each fires: one past each end of the receivers, a given
number of spacings out, or 1 to END_SHOT_SPACING_COUNTS' most (drawn for each end); the interior
shots at each receiver `every`, 2·`every`, ... inside the profile, or, `between`, half-way through
the gap before each such receiver (the end shots then half a spacing less out); each shot at its
trigger error in its record, drawn between two bounds.
Every draw comes from the numpy Generator it is given, so a seed gives the same shots to the last
bit."""

from collections.abc import Sequence

import numpy as np

# The end shots stand this many whole spacings (the least and the most) past the receivers' ends.
END_SHOT_SPACING_COUNTS = (1, 10)


def interior_shot_positions_m(
    receiver_positions_m: Sequence[float], every: int, between: bool
) -> tuple[float, ...]:
    """The interior shots' positions (m along the profile): at each receiver `every`, 2·`every`, ...
    inside the profile, or, `between`, half-way through the gap before each such receiver."""
    last = len(receiver_positions_m) - 1
    if between:
        return tuple(
            (receiver_positions_m[i] + receiver_positions_m[i + 1]) / 2
            for i in range(every - 1, last, every)
        )
    return tuple(receiver_positions_m[i] for i in range(every, last, every))


def shot_positions_m(
    receiver_positions_m: Sequence[float],
    receiver_spacing_m: float,
    every: int | None,
    between: bool,
    end_spacing_count: int | None,
    rng: np.random.Generator,
) -> tuple[float, ...]:
    """The shots' positions (m along the profile) in order: one past each end, `end_spacing_count`
    spacings out (None: whole spacings out drawn from `rng` for each end; half a spacing less
    `between` receivers either way), and the interior shots (interior_shot_positions_m; none where
    `every` is None)."""
    if end_spacing_count is None:
        least, most = END_SHOT_SPACING_COUNTS
        before, after = (int(rng.integers(least, most + 1)) for _ in range(2))
    else:
        before = after = end_spacing_count
    first_m, last_m = float(receiver_positions_m[0]), float(receiver_positions_m[-1])
    if between:
        ends_m = (
            first_m + (0.5 - before) * receiver_spacing_m,
            last_m + (after - 0.5) * receiver_spacing_m,
        )
    else:
        ends_m = (first_m - before * receiver_spacing_m, last_m + after * receiver_spacing_m)
    interior_m = (
        () if every is None else interior_shot_positions_m(receiver_positions_m, every, between)
    )
    return (ends_m[0], *interior_m, ends_m[1])


def trigger_errors_s(
    shot_count: int,
    min_trigger_error_s: float,
    max_trigger_error_s: float,
    rng: np.random.Generator,
) -> tuple[float, ...]:
    """Each of `shot_count` shots' trigger error (s): its time in its record, drawn from `rng`
    between `min_trigger_error_s` and `max_trigger_error_s`."""
    drawn_s = rng.uniform(min_trigger_error_s, max_trigger_error_s, shot_count)
    return tuple(drawn_s.tolist())
