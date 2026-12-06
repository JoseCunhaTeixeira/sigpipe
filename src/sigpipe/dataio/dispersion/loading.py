from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np

from sigpipe.base.dispersion_image import DispersionImage
from sigpipe.dataio._h5 import acquisition_from_kind, dataset
from sigpipe.objects.coordinate import (
    Coordinate,
    tuples_to_coordinates,
)
from sigpipe.objects.dispersion import VelocityType


def load_dispersion_image(file_paths: Sequence[Path]) -> list[DispersionImage]:
    dispersion_images_out: list[DispersionImage] = []
    for path in file_paths:
        if not path.exists():
            raise FileNotFoundError(path)

        with h5py.File(path, "r") as f:
            fv_map = np.asarray(
                dataset(f, "fv_map")[:],
                dtype=np.float32,
            )

            fs = np.asarray(
                dataset(f, "fs")[:],
                dtype=np.float32,
            )

            vs = np.asarray(
                dataset(f, "vs")[:],
                dtype=np.float32,
            )

            type = dataset(f, "type")[()].decode() if "type" in f else ""

            source = Coordinate.from_tuple(dataset(f, "source")[:])

            receivers = tuples_to_coordinates(dataset(f, "receivers")[:])

            kind = dataset(f, "acquisition_kind")[()].decode() if "acquisition_kind" in f else ""

        acquisition = acquisition_from_kind(
            kind,
            source=source,
            receivers=receivers,
        )

        dispersion_images_out.append(
            DispersionImage(
                fv_map=fv_map,
                fs=fs,
                vs=vs,
                type=VelocityType(type),
                acquisition=acquisition,
            )
        )

    return dispersion_images_out
