"""sigpipe's base objects on Model: built by keyword, Mode ordered and hashed as its tuple was,
acquisitions compared across their kinds, numbers and arrays converted as before, and a check's
error said as before."""

import numpy as np
import pytest

from sigpipe.base.acquisition import LinearAcquisition, PlanarAcquisition
from sigpipe.base.coordinate import Coordinate
from sigpipe.base.dispersion_curve import Mode
from sigpipe.base.stream import Stream


def test_mode_sorts_and_hashes_as_its_tuple_did() -> None:
    m0, m1, r0 = Mode(wave="M", number=0), Mode(wave="M", number=1), Mode(wave="R", number=0)
    assert sorted([r0, m1, m0]) == [m0, m1, r0]
    assert {m0: "fundamental"}[Mode(wave="M", number=0)] == "fundamental"  # pyright: ignore[reportUnhashable]
    assert len({m0, Mode(wave="M", number=0), m1}) == 2  # pyright: ignore[reportUnhashable]


def test_acquisitions_compare_and_hash_by_their_points() -> None:
    source = Coordinate(x=0.0, y=0.0, z=0.0)
    receivers = tuple(Coordinate(x=float(x), y=0.0, z=0.0) for x in range(1, 5))
    planar = PlanarAcquisition(source=source, receivers=receivers)
    linear = LinearAcquisition(source=source, receivers=receivers)
    assert planar == linear and hash(planar) == hash(linear)


def test_coordinate_takes_numpy_scalars() -> None:
    point = Coordinate(x=np.float32(1.5), y=np.int64(2), z=0)  # pyright: ignore[reportArgumentType]
    assert (point.x, point.y, point.z) == (1.5, 2.0, 0.0)
    assert all(type(value) is float for value in (point.x, point.y, point.z))


def test_stream_arrays_are_float32_and_read_only(linear_acquisition: LinearAcquisition) -> None:
    stream = Stream(
        xt=np.zeros((4, 10), dtype=np.int64),
        ts=np.arange(10, dtype=np.int64),
        sampling_freq=100.0,
        acquisition=linear_acquisition,
    )
    assert stream.xt.dtype == np.float32 and not stream.xt.flags.writeable
    assert stream.ts.dtype == np.float32 and not stream.ts.flags.writeable


def test_a_bad_acquisition_says_why_as_before() -> None:
    with pytest.raises(ValueError) as error:
        LinearAcquisition(
            source=Coordinate(x=0.0, y=0.0, z=0.0),
            receivers=(Coordinate(x=1.0, y=0.0, z=0.0), Coordinate(x=2.0, y=1.0, z=0.0)),
        )
    assert type(error.value) is ValueError
    assert str(error.value) == (
        "LinearAcquisition requires all y coordinates to be equal "
        "(needs x and z as topography), got [0.0, 1.0]"
    )
