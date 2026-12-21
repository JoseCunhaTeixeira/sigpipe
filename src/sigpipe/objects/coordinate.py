"""A point (Coordinate), its coordinates finite: a point not known is no point (None)."""

import math
from collections.abc import Sequence
from itertools import pairwise

from sigpipe.objects.model import Finite, Model

type TupleCoordinate = tuple[float, float, float]

POSITION_MARGIN_M = 1e-6
"""How far apart two points or positions may be (m) and be one: a micrometre, far under the
millimetre positions are surveyed to and far over float noise along a profile (1e-12 m a
kilometre), so that positions computed apart, or read back, are one."""


POSITION_DECIMAL_COUNT = 9
"""The decimals of a metre a point computed from others keeps (a middle): a nanometre, a
thousandth of POSITION_MARGIN_M, so that its float noise is gone (0.6, not 0.6000000000000001)
and nothing it is compared with moves."""


class Coordinate(Model):
    """A point (x, y, z), each finite; numbers of any kind read as floats."""

    x_m: Finite
    y_m: Finite
    z_m: Finite

    def to_tuple(self) -> TupleCoordinate:
        return self.x_m, self.y_m, self.z_m

    def __add__(self, other: Coordinate) -> Coordinate:
        return Coordinate(
            x_m=self.x_m + other.x_m, y_m=self.y_m + other.y_m, z_m=self.z_m + other.z_m
        )

    def __sub__(self, other: Coordinate) -> Coordinate:
        return Coordinate(
            x_m=self.x_m - other.x_m, y_m=self.y_m - other.y_m, z_m=self.z_m - other.z_m
        )

    def __mul__(self, scalar: float) -> Coordinate:
        return Coordinate(x_m=self.x_m * scalar, y_m=self.y_m * scalar, z_m=self.z_m * scalar)

    def __rmul__(self, scalar: float) -> Coordinate:
        return self.__mul__(scalar)

    def rounded(self) -> Coordinate:
        """The point to POSITION_DECIMAL_COUNT decimals of a metre: a computed point's float noise
        gone."""
        return Coordinate(
            x_m=round(self.x_m, POSITION_DECIMAL_COUNT),
            y_m=round(self.y_m, POSITION_DECIMAL_COUNT),
            z_m=round(self.z_m, POSITION_DECIMAL_COUNT),
        )

    def norm(self) -> float:
        return math.sqrt(self.x_m**2 + self.y_m**2 + self.z_m**2)

    def distance_to(self, other: Coordinate) -> float:
        return (self - other).norm()

    def __str__(self) -> str:
        return f"Coordinate[{self.x_m:.3f};{self.y_m:.3f};{self.z_m:.3f}]"


def position_order(positions_m: Sequence[float], what: str) -> list[int]:
    """The order of `positions_m` (m along a profile), increasing; ValueError where two are within
    POSITION_MARGIN_M of each other, `what` (a section's models, its curves) holding one a
    position."""
    order = sorted(range(len(positions_m)), key=lambda index: positions_m[index])
    ordered_m = [positions_m[index] for index in order]
    if any(after_m - before_m <= POSITION_MARGIN_M for before_m, after_m in pairwise(ordered_m)):
        raise ValueError(
            f"{what} must have different positions. Got x positions {list(positions_m)}."
        )
    return order


def same_points(points: Sequence[Coordinate], others: Sequence[Coordinate]) -> bool:
    """Whether `points` are `others`, as many and in their order, each within POSITION_MARGIN_M
    of its own."""
    return len(points) == len(others) and all(
        point.distance_to(other) <= POSITION_MARGIN_M
        for point, other in zip(points, others, strict=True)
    )


def coordinates_to_tuples(
    coordinates: Sequence[Coordinate],
) -> tuple[TupleCoordinate, ...]:
    return tuple(coordinate.to_tuple() for coordinate in coordinates)
