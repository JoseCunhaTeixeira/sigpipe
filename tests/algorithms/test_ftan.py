"""FTAN: each trace's energies by frequency and group velocity, an image of its own
(GroupDispersionImage), saved and read as one."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.algorithms.dispersion.registry import DISPERSION_METHODS
from sigpipe.base.stream import Stream
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion import DispersionImage, GroupDispersionImage


def test_ftan_gives_an_image_of_group_velocities(tmp_path: Path) -> None:
    acquisition = LinearAcquisition(
        source=Coordinate(x=0.0, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=5.0 + 2.0 * i, y=0.0, z=0.0) for i in range(3)),
    )
    stream = Stream(
        xt=np.random.default_rng(0).standard_normal((3, 400)),
        ts=np.arange(400) / 200.0,
        sampling_freq=200.0,
        acquisition=acquisition,
    )

    images = DISPERSION_METHODS["group"](
        stream, fmin=5.0, fmax=40.0, vmin=100.0, vmax=600.0, nf=12, nv=20
    )

    assert isinstance(images, list) and len(images) == 3
    image = images[0]
    assert isinstance(image, GroupDispersionImage)
    assert image.energies.shape == (12, 20)
    assert image.group_velocities[[0, -1]].tolist() == [100.0, 600.0]
    image.save(tmp_path / "GroupDispersionImage_0000.hdf5")
    loaded = GroupDispersionImage.load(tmp_path / "GroupDispersionImage_0000.hdf5")
    assert loaded.model_dump_json() == image.model_dump_json()
    with pytest.raises(ValidationError):
        DispersionImage.load(tmp_path / "GroupDispersionImage_0000.hdf5")
