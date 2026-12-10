"""The cross-spectral beamformer: its powers over a grid, scaled from the least to the largest, so
the records' unit leaves its beam as it is."""

import numpy as np
import pytest

from sigpipe.algorithms.beams.beamforming import beamform_cross
from sigpipe.objects.acquisition.acquisition import PlanarAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Stream

# Six receivers round a 20 by 10 m grid.
CORNERS = ((0.0, 0.0), (20.0, 0.0), (0.0, 10.0), (20.0, 10.0), (10.0, 0.0), (10.0, 10.0))


def _beam(amplitudes: np.ndarray) -> np.ndarray:
    """The powers of `amplitudes` (six traces 2 s long at 200 Hz) over the grid, every 2 m."""
    acquisition = PlanarAcquisition(
        source=Coordinate(x_m=10.0, y_m=5.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=x, y_m=y, z_m=0.0) for x, y in CORNERS),
    )
    stream = Stream(
        amplitudes=amplitudes,
        times_s=np.arange(400) / 200.0,
        sampling_frequency_hz=200.0,
        acquisition=acquisition,
    )
    return beamform_cross(
        stream,
        medium_velocity_m_per_s=300.0,
        min_x_m=0.0,
        max_x_m=20.0,
        min_y_m=0.0,
        max_y_m=10.0,
        grid_step_m=2.0,
        min_frequency_hz=5.0,
        max_frequency_hz=40.0,
    ).powers


@pytest.mark.parametrize("unit", [1e-10, 1e10])
def test_the_beam_is_the_same_whatever_the_records_unit(unit: float) -> None:
    # Records in metres per newton peak near 1e-10.
    xt = np.random.default_rng(2).standard_normal((6, 400)).astype(np.float32)
    np.testing.assert_allclose(_beam(xt * np.float32(unit)), _beam(xt), rtol=1e-4, atol=1e-5)


def test_the_beam_of_silent_records_is_dark() -> None:
    assert not _beam(np.zeros((6, 400), dtype=np.float32)).any()
