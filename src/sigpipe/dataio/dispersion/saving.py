from pathlib import Path

import h5py

from sigpipe.base.dispersion_image import DispersionImage
from sigpipe.dataio._h5 import acquisition_kind
from sigpipe.objects.coordinate import (
    coordinates_to_tuples,
)


def save_dispersion_image(
    dispersion_image: DispersionImage,
    path: Path,
    **kwargs: object,
) -> None:
    path = path.with_suffix(".hdf5")
    with h5py.File(path, "w") as file:
        file.create_dataset("fv_map", data=dispersion_image.fv_map)
        file.create_dataset("fs", data=dispersion_image.fs)
        file.create_dataset("vs", data=dispersion_image.vs)
        file.create_dataset("type", data=str(dispersion_image.type))
        file.create_dataset("source", data=dispersion_image.acquisition.source.to_tuple())
        file.create_dataset(
            "receivers", data=coordinates_to_tuples(dispersion_image.acquisition.receivers)
        )
        file.create_dataset("acquisition_kind", data=acquisition_kind(dispersion_image.acquisition))
        for key, value in kwargs.items():
            file.create_dataset(key, data=value)
