"""A beam: a beamforming map, its powers at each position of a grid over a plane, written as
HDF5 by Model and read back as it was."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.objects.acquisition.acquisition import LinearAcquisition, PlanarAcquisition
from sigpipe.objects.beams.beam import Beam
from sigpipe.objects.coordinate import Coordinate

SOURCE = Coordinate(x_m=0.0, y_m=0.0, z_m=0.0)
RECEIVERS = (Coordinate(x_m=3.0, y_m=0.0, z_m=0.0), Coordinate(x_m=4.0, y_m=0.0, z_m=0.0))


def _beam(**changes: object) -> Beam:
    values: dict[str, object] = {
        "powers": np.arange(6).reshape(3, 2),
        "x_positions_m": np.array([-1.0, 0.0, 1.0]),
        "y_positions_m": np.array([0.0, 2.0]),
        "acquisition": PlanarAcquisition(source=SOURCE, receivers=RECEIVERS),
    }
    return Beam.model_validate(values | changes)


def test_a_beam_saved_is_read_back_as_it_was(tmp_path: Path) -> None:
    beam = _beam()
    beam.save(tmp_path / "beam.hdf5")
    loaded = Beam.load(tmp_path / "beam.hdf5")
    assert loaded.powers.dtype == np.float32
    np.testing.assert_array_equal(loaded.powers, beam.powers)
    np.testing.assert_array_equal(loaded.x_positions_m, beam.x_positions_m)
    np.testing.assert_array_equal(loaded.y_positions_m, beam.y_positions_m)
    assert isinstance(loaded.acquisition, PlanarAcquisition)
    assert loaded.acquisition == beam.acquisition


def test_a_beam_refuses_powers_not_one_a_position() -> None:
    with pytest.raises(ValidationError, match=r"3 by 2 positions\. Got powers of shape \(2, 3\)"):
        _beam(powers=np.zeros((2, 3)))


def test_a_beam_is_over_a_plane() -> None:
    with pytest.raises(ValidationError, match="PlanarAcquisition"):
        _beam(acquisition=LinearAcquisition(source=SOURCE, receivers=RECEIVERS))
