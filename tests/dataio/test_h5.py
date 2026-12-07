"""A dataset of an HDF5 file read by hand (gero's records), by its key."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from sigpipe.dataio._h5 import dataset


def test_a_dataset_is_read_by_its_key(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "file.hdf5", "w") as file:
        file.create_dataset("signal", data=np.zeros(3))
        assert dataset(file, "signal").shape == (3,)


@pytest.mark.parametrize("key", ["absent", "shots"])
def test_a_missing_dataset_is_named_with_what_the_file_holds(tmp_path: Path, key: str) -> None:
    with h5py.File(tmp_path / "file.hdf5", "w") as file:
        file.create_dataset("signal", data=np.zeros(3))
        file.create_group("shots")
        with pytest.raises(
            ValueError, match=rf"Missing dataset '{key}'\. Available objects: \['shots', 'signal'\]"
        ):
            dataset(file, key)
