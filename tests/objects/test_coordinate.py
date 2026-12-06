import math

import pytest
from pydantic import ValidationError

from sigpipe.objects.coordinate import (
    UNKNOWN_COORDINATE,
    Coordinate,
    coordinates_to_tuples,
    tuples_to_coordinates,
)


def test_post_init_coerces_to_float() -> None:
    c = Coordinate(x=1, y=2, z=3)  # type: ignore[arg-type]
    assert c.x == 1.0
    assert isinstance(c.x, float)


def test_from_tuple_and_to_tuple_roundtrip() -> None:
    t = (1.0, 2.0, 3.0)
    c = Coordinate.from_tuple(t)
    assert c.to_tuple() == t


def test_add_sub() -> None:
    a = Coordinate(x=1.0, y=2.0, z=3.0)
    b = Coordinate(x=4.0, y=5.0, z=6.0)
    assert a + b == Coordinate(x=5.0, y=7.0, z=9.0)
    assert b - a == Coordinate(x=3.0, y=3.0, z=3.0)


def test_mul_and_rmul() -> None:
    a = Coordinate(x=1.0, y=2.0, z=3.0)
    assert a * 2 == Coordinate(x=2.0, y=4.0, z=6.0)
    assert 2 * a == Coordinate(x=2.0, y=4.0, z=6.0)


def test_dot() -> None:
    a = Coordinate(x=1.0, y=2.0, z=3.0)
    b = Coordinate(x=4.0, y=5.0, z=6.0)
    assert a.dot(b) == 32.0


def test_cross() -> None:
    x = Coordinate(x=1.0, y=0.0, z=0.0)
    y = Coordinate(x=0.0, y=1.0, z=0.0)
    assert x.cross(y) == Coordinate(x=0.0, y=0.0, z=1.0)


def test_norm() -> None:
    a = Coordinate(x=3.0, y=4.0, z=0.0)
    assert a.norm() == pytest.approx(5.0)


def test_distance_to() -> None:
    a = Coordinate(x=0.0, y=0.0, z=0.0)
    b = Coordinate(x=3.0, y=4.0, z=0.0)
    assert a.distance_to(b) == pytest.approx(5.0)


def test_is_unknown() -> None:
    assert UNKNOWN_COORDINATE.is_unknown
    assert not Coordinate(x=0.0, y=0.0, z=0.0).is_unknown
    assert Coordinate(x=math.nan, y=0.0, z=0.0).is_unknown


def test_str() -> None:
    c = Coordinate(x=1.0, y=2.0, z=3.0)
    assert str(c) == "Coordinate[1.000;2.000;3.000]"


def test_coordinates_to_tuples_and_back() -> None:
    coords = (Coordinate(x=1.0, y=2.0, z=3.0), Coordinate(x=4.0, y=5.0, z=6.0))
    tuples = coordinates_to_tuples(coords)
    assert tuples == ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
    assert tuples_to_coordinates(tuples) == coords


def test_coordinates_are_immutable() -> None:
    c = Coordinate(x=1.0, y=2.0, z=3.0)
    with pytest.raises(ValidationError):
        c.x = 5.0  # type: ignore[misc]
