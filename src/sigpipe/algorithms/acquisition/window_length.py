"""A window's length along a profile, from its first receiver to its last, and the receivers a
length spans: (receivers - 1) x the profile's receiver spacing, both ways."""

import math

# A length within this fraction of a receiver spacing of a whole number of spacings spans that
# number of them.
WINDOW_LENGTH_MARGIN_FRACTION = 0.1


def window_length_m(receiver_count: int, receiver_spacing_m: float) -> float:
    """The length (m) of a window of `receiver_count` receivers `receiver_spacing_m` apart, from its
    first receiver to its last."""
    return (receiver_count - 1) * receiver_spacing_m


def window_receiver_count(length_m: float, receiver_spacing_m: float) -> int:
    """The receivers a window `length_m` long spans, `receiver_spacing_m` apart (window_length_m's
    inverse). ValueError: a length or a spacing not positive and finite; a length off a whole
    number of spacings by more than WINDOW_LENGTH_MARGIN_FRACTION of one, naming the two nearest
    lengths of at least one spacing, with their receivers."""
    given = (length_m, receiver_spacing_m)
    if not all(math.isfinite(value) and value > 0 for value in given):
        raise ValueError(
            "A window's length and its receiver spacing are positive and finite. "
            f"Got {length_m:g} m and {receiver_spacing_m:g} m."
        )
    spacing_count = length_m / receiver_spacing_m
    nearest = round(spacing_count)
    if nearest >= 1 and abs(spacing_count - nearest) <= WINDOW_LENGTH_MARGIN_FRACTION:
        return nearest + 1
    lower = max(1, math.floor(spacing_count))
    upper = lower + 1
    raise ValueError(
        f"A window of {length_m:g} m is not a whole number of the {receiver_spacing_m:g} m "
        f"receiver spacing: {lower * receiver_spacing_m:g} m ({lower + 1} receivers) or "
        f"{upper * receiver_spacing_m:g} m ({upper + 1} receivers)."
    )
