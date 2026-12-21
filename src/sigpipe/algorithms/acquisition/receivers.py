"""Where a profile's receivers stand: a row from x = 0 at a spacing, and the spacing of a row placed
by hand."""

import statistics
from collections.abc import Sequence
from itertools import pairwise


def row_positions_m(receiver_count: int, spacing_m: float) -> tuple[float, ...]:
    """The positions (m along the profile) of `receiver_count` receivers `spacing_m` apart from
    x = 0."""
    return tuple(index * spacing_m for index in range(receiver_count))


def median_spacing_m(positions_m: Sequence[float]) -> float:
    """The median of the gaps (m) between the receivers at `positions_m` (increasing, two at least):
    the unit the profile's shots stand out by."""
    return statistics.median(b_m - a_m for a_m, b_m in pairwise(positions_m))
