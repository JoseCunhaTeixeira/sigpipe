import math

import pytest
from pydantic import ValidationError

from sigpipe.objects.coordinate import Coordinate, coordinates_to_tuples


def test_post_init_coerces_to_float() -> None:
    c = Coordinate(x_m=1, y_m=2, z_m=3)  # type: ignore[arg-type]
    assert c.x_m == 1.0
    assert isinstance(c.x_m, float)


def test_a_point_is_its_three_numbers() -> None:
    assert Coordinate(x_m=1.0, y_m=2.0, z_m=3.0).to_tuple() == (1.0, 2.0, 3.0)


def test_add_sub() -> None:
    a = Coordinate(x_m=1.0, y_m=2.0, z_m=3.0)
    b = Coordinate(x_m=4.0, y_m=5.0, z_m=6.0)
    assert a + b == Coordinate(x_m=5.0, y_m=7.0, z_m=9.0)
    assert b - a == Coordinate(x_m=3.0, y_m=3.0, z_m=3.0)


def test_mul_and_rmul() -> None:
    a = Coordinate(x_m=1.0, y_m=2.0, z_m=3.0)
    assert a * 2 == Coordinate(x_m=2.0, y_m=4.0, z_m=6.0)
    assert 2 * a == Coordinate(x_m=2.0, y_m=4.0, z_m=6.0)


def test_norm() -> None:
    a = Coordinate(x_m=3.0, y_m=4.0, z_m=0.0)
    assert a.norm() == pytest.approx(5.0)


def test_distance_to() -> None:
    a = Coordinate(x_m=0.0, y_m=0.0, z_m=0.0)
    b = Coordinate(x_m=3.0, y_m=4.0, z_m=0.0)
    assert a.distance_to(b) == pytest.approx(5.0)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_a_point_not_known_is_no_point(value: float) -> None:
    """Not known is None, never a NaN point."""
    with pytest.raises(ValidationError):
        Coordinate(x_m=value, y_m=0.0, z_m=0.0)


def test_str() -> None:
    c = Coordinate(x_m=1.0, y_m=2.0, z_m=3.0)
    assert str(c) == "Coordinate[1.000;2.000;3.000]"


def test_coordinates_to_tuples() -> None:
    coords = (Coordinate(x_m=1.0, y_m=2.0, z_m=3.0), Coordinate(x_m=4.0, y_m=5.0, z_m=6.0))
    assert coordinates_to_tuples(coords) == ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))


def test_coordinates_are_immutable() -> None:
    c = Coordinate(x_m=1.0, y_m=2.0, z_m=3.0)
    with pytest.raises(ValidationError):
        c.x = 5.0  # type: ignore[misc]
