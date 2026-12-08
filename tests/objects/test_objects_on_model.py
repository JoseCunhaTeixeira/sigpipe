"""sigpipe's first objects (acquisitions, coordinates, streams) on Model: built by keyword, acquisitions compared across their kinds, numbers and arrays converted as before, and a check's
error saying why."""

import re

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.objects.acquisition.acquisition import LinearAcquisition, PlanarAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Stream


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
        amplitudes=np.zeros((4, 10), dtype=np.int64),
        times=np.arange(10, dtype=np.int64),
        sampling_frequency=100.0,
        acquisition=linear_acquisition,
    )
    assert stream.amplitudes.dtype == np.float32 and not stream.amplitudes.flags.writeable
    assert stream.times.dtype == np.float64 and not stream.times.flags.writeable


def test_a_bad_acquisition_says_why() -> None:
    why = (
        "LinearAcquisition requires all y coordinates to be equal "
        "(needs x and z as topography), got [0.0, 1.0]"
    )
    with pytest.raises(ValidationError, match=re.escape(why)):
        LinearAcquisition(
            source=Coordinate(x=0.0, y=0.0, z=0.0),
            receivers=(Coordinate(x=1.0, y=0.0, z=0.0), Coordinate(x=2.0, y=1.0, z=0.0)),
        )
