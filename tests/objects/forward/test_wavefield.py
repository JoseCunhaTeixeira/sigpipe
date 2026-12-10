"""A shot's waves over the section (objects.forward.wavefield): saved as HDF5 and read back as they
were, NaN in the air kept; amplitudes refused off their grid."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.objects.forward.wavefield import Wavefield


def _wavefield() -> Wavefield:
    """Three frames on a grid of 2 rows by 4 columns, the top row's first point in the air."""
    vertical = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
    vertical[:, 0, 0] = np.nan
    return Wavefield(
        positions_m=np.arange(4.0) - 1.5,
        elevations_m=np.array([0.0, -1.0]),
        times_s=np.array([0.01, 0.02, 0.03]),
        vertical_amplitudes=vertical,
        horizontal_amplitudes=-vertical,
        quantity="velocity",
    )


def test_a_wavefield_is_saved_as_hdf5_and_read_back_as_it_was(tmp_path: Path) -> None:
    wavefield = _wavefield()

    wavefield.save(tmp_path / "wavefield.hdf5")

    loaded = Wavefield.load(tmp_path / "wavefield.hdf5")
    assert loaded == wavefield
    assert (
        loaded.vertical_amplitudes.dtype == np.float32
        and np.isnan(loaded.vertical_amplitudes[:, 0, 0]).all()
    )


@pytest.mark.parametrize("name", ["vertical_amplitudes", "horizontal_amplitudes"])
def test_amplitudes_off_their_grid_are_refused(name: str) -> None:
    with pytest.raises(
        ValidationError, match=rf"{name} must be \(frames, rows, columns\), \(3, 2, 4\)"
    ):
        _wavefield().replace(**{name: np.zeros((3, 4, 2), dtype=np.float32)})


def test_a_wavefield_says_the_motion_it_holds() -> None:
    wavefield = _wavefield()

    assert wavefield.quantity == "velocity"
    with pytest.raises(ValidationError, match="quantity"):
        Wavefield.model_validate(wavefield.model_dump(exclude={"quantity"}))
