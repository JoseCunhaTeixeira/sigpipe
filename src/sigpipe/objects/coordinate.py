"""A point (Coordinate)."""

import math
from collections.abc import Sequence

from sigpipe.objects.model import Model

type TupleCoordinate = tuple[float, float, float]


class Coordinate(Model):
    """A point (x, y, z); numbers of any kind read as floats."""

    x: float
    y: float
    z: float

    @classmethod
    def from_tuple(cls, values: TupleCoordinate) -> Coordinate:
        x, y, z = values
        return cls(x=float(x), y=float(y), z=float(z))

    def to_tuple(self) -> TupleCoordinate:
        return self.x, self.y, self.z

    def __add__(self, other: Coordinate) -> Coordinate:
        return Coordinate(x=self.x + other.x, y=self.y + other.y, z=self.z + other.z)

    def __sub__(self, other: Coordinate) -> Coordinate:
        return Coordinate(x=self.x - other.x, y=self.y - other.y, z=self.z - other.z)

    def __mul__(self, scalar: float) -> Coordinate:
        return Coordinate(x=self.x * scalar, y=self.y * scalar, z=self.z * scalar)

    def __rmul__(self, scalar: float) -> Coordinate:
        return self.__mul__(scalar)

    def dot(self, other: Coordinate) -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: Coordinate) -> Coordinate:
        return Coordinate(
            x=self.y * other.z - self.z * other.y,
            y=self.z * other.x - self.x * other.z,
            z=self.x * other.y - self.y * other.x,
        )

    def norm(self) -> float:
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)

    def distance_to(self, other: Coordinate) -> float:
        return (self - other).norm()

    @property
    def is_unknown(self) -> bool:
        return math.isnan(self.x) or math.isnan(self.y) or math.isnan(self.z)

    def __str__(self) -> str:
        return f"Coordinate[{self.x:.3f};{self.y:.3f};{self.z:.3f}]"


def coordinates_to_tuples(
    coordinates: Sequence[Coordinate],
) -> tuple[TupleCoordinate, ...]:
    return tuple(p.to_tuple() for p in coordinates)


def tuples_to_coordinates(
    coords: Sequence[TupleCoordinate],
) -> tuple[Coordinate, ...]:
    return tuple(Coordinate.from_tuple(t) for t in coords)


UNKNOWN_COORDINATE = Coordinate(x=float("nan"), y=float("nan"), z=float("nan"))
