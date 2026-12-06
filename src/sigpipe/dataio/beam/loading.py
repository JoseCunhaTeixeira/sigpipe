from collections.abc import Sequence
from pathlib import Path

import h5py

from sigpipe.base.beamforming import Beam
from sigpipe.dataio._h5 import acquisition_from_kind, dataset
from sigpipe.objects.acquisition import PlanarAcquisition
from sigpipe.objects.coordinate import Coordinate, tuples_to_coordinates


def load_beam(
    path: Path,
) -> Beam:
    path = path.with_suffix(".hdf5")

    with h5py.File(path, "r") as file:
        xy_map = dataset(file, "xy_map")[:]
        xs = dataset(file, "xs")[:]
        ys = dataset(file, "ys")[:]

        source = tuple(dataset(file, "source")[:])
        receivers = list(dataset(file, "receivers")[:])

        kind = dataset(file, "acquisition_kind")[()].decode() if "acquisition_kind" in file else ""

    acquisition = acquisition_from_kind(
        kind,
        source=Coordinate.from_tuple(source),
        receivers=tuples_to_coordinates(receivers),
    )

    if not isinstance(acquisition, PlanarAcquisition):
        raise TypeError(
            f"Beam file '{path}' has no/unrecognized acquisition_kind tag "
            f"(got {kind!r}); expected PlanarAcquisition"
        )

    return Beam(
        xy_map=xy_map,
        xs=xs,
        ys=ys,
        acquisition=acquisition,
    )


def load_beams(file_paths: Sequence[Path]) -> list[Beam]:
    return [load_beam(path) for path in file_paths]
