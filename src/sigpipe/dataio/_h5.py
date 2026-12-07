"""A dataset of an HDF5 file read by hand (gero's records), by its key."""

import h5py


def dataset(group: h5py.Group, key: str) -> h5py.Dataset:
    """The dataset `key` of `group`. Raises ValueError where it holds none."""
    found = group.get(key)
    if not isinstance(found, h5py.Dataset):
        raise ValueError(f"Missing dataset '{key}'. Available objects: {list(group)}")
    return found
