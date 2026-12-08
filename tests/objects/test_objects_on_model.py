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
    source = Coordinate(x_m=0.0, y_m=0.0, z_m=0.0)
    receivers = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in range(1, 5))
    planar = PlanarAcquisition(source=source, receivers=receivers)
    linear = LinearAcquisition(source=source, receivers=receivers)
    assert planar == linear and hash(planar) == hash(linear)


def test_coordinate_takes_numpy_scalars() -> None:
    point = Coordinate(x_m=np.float32(1.5), y_m=np.int64(2), z_m=0)  # pyright: ignore[reportArgumentType]
    assert (point.x_m, point.y_m, point.z_m) == (1.5, 2.0, 0.0)
    assert all(type(value) is float for value in (point.x_m, point.y_m, point.z_m))


def test_stream_arrays_are_float32_and_read_only(linear_acquisition: LinearAcquisition) -> None:
    stream = Stream(
        amplitudes=np.zeros((4, 10), dtype=np.int64),
        times_s=np.arange(10, dtype=np.int64),
        sampling_frequency_hz=100.0,
        acquisition=linear_acquisition,
    )
    assert stream.amplitudes.dtype == np.float32 and not stream.amplitudes.flags.writeable
    assert stream.times_s.dtype == np.float64 and not stream.times_s.flags.writeable


def test_a_bad_acquisition_says_why() -> None:
    why = (
        "LinearAcquisition requires all y coordinates to be equal "
        "(needs x and z as topography), got [0.0, 1.0]"
    )
    with pytest.raises(ValidationError, match=re.escape(why)):
        LinearAcquisition(
            source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
            receivers=(
                Coordinate(x_m=1.0, y_m=0.0, z_m=0.0),
                Coordinate(x_m=2.0, y_m=1.0, z_m=0.0),
            ),
        )
