"""A point (Coordinate)."""

import math
from collections.abc import Sequence

from sigpipe.objects.model import Model

type TupleCoordinate = tuple[float, float, float]


class Coordinate(Model):
    """A point (x, y, z); numbers of any kind read as floats."""

    x_m: float
    y_m: float
    z_m: float

    @classmethod
    def from_tuple(cls, values: TupleCoordinate) -> Coordinate:
        x_m, y_m, z_m = values
        return cls(x_m=float(x_m), y_m=float(y_m), z_m=float(z_m))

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

    def dot(self, other: Coordinate) -> float:
        return self.x_m * other.x_m + self.y_m * other.y_m + self.z_m * other.z_m

    def cross(self, other: Coordinate) -> Coordinate:
        return Coordinate(
            x_m=self.y_m * other.z_m - self.z_m * other.y_m,
            y_m=self.z_m * other.x_m - self.x_m * other.z_m,
            z_m=self.x_m * other.y_m - self.y_m * other.x_m,
        )

    def norm(self) -> float:
        return math.sqrt(self.x_m**2 + self.y_m**2 + self.z_m**2)

    def distance_to(self, other: Coordinate) -> float:
        return (self - other).norm()

    @property
    def is_unknown(self) -> bool:
        return math.isnan(self.x_m) or math.isnan(self.y_m) or math.isnan(self.z_m)

    def __str__(self) -> str:
        return f"Coordinate[{self.x_m:.3f};{self.y_m:.3f};{self.z_m:.3f}]"


def coordinates_to_tuples(
    coordinates: Sequence[Coordinate],
) -> tuple[TupleCoordinate, ...]:
    return tuple(p.to_tuple() for p in coordinates)


def tuples_to_coordinates(
    coords: Sequence[TupleCoordinate],
) -> tuple[Coordinate, ...]:
    return tuple(Coordinate.from_tuple(t) for t in coords)


UNKNOWN_COORDINATE = Coordinate(x_m=float("nan"), y_m=float("nan"), z_m=float("nan"))
