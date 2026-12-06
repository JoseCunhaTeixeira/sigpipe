"""Helpers of the HDF5 files sigpipe writes by hand (streams, beams, dispersion images): a
dataset by its key, and an acquisition named by its class beside its positions."""

import h5py

from sigpipe.objects.acquisition import Acquisition, LinearAcquisition, PlanarAcquisition
from sigpipe.objects.coordinate import Coordinate


def dataset(group: h5py.Group, key: str) -> h5py.Dataset:
    """Fetch `key` as an h5py Dataset, narrowing the Group | Dataset | Datatype union."""
    obj = group[key]
    if not isinstance(obj, h5py.Dataset):
        raise TypeError(f"Expected h5py.Dataset for '{key}', got {type(obj).__name__}")
    return obj


_ACQUISITION_KINDS: dict[str, type[Acquisition]] = {
    "Acquisition": Acquisition,
    "PlanarAcquisition": PlanarAcquisition,
    "LinearAcquisition": LinearAcquisition,
}


def acquisition_kind(acquisition: Acquisition) -> str:
    """Name identifying `acquisition`'s concrete geometry, to persist
    alongside its source/receivers so a loader can reconstruct the same
    subclass later -- the saved positions alone don't say whether they're
    a scattered plane or a profiled line.
    """
    return type(acquisition).__name__


def acquisition_from_kind(
    kind: str,
    source: Coordinate,
    receivers: tuple[Coordinate, ...],
) -> Acquisition:
    """Reconstruct the Acquisition subclass named by `kind` (as produced
    by `acquisition_kind`). Falls back to the geometry-agnostic base class
    for a missing or unrecognized kind (e.g. a file saved without this
    tag) rather than guessing a specific one.
    """
    cls = _ACQUISITION_KINDS.get(kind, Acquisition)
    return cls(source=source, receivers=receivers)
