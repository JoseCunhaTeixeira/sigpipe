"""A profile's files: a folder of the input directory holding seismic records, a
receiver_positions.yaml and, for active profiles only, a source_positions.yaml. Every file that is
not .yaml or .json is a record, read by sigpipe's readers, so any format obspy can read is
accepted; positions become sigpipe Coordinates (the objects: sigpipe.objects.profile)."""

from .loading import (
    RECEIVER_POSITIONS_FILE,
    SOURCE_POSITIONS_FILE,
    ProfileError,
    list_profiles,
    load_profile,
)

__all__ = [
    "RECEIVER_POSITIONS_FILE",
    "SOURCE_POSITIONS_FILE",
    "ProfileError",
    "list_profiles",
    "load_profile",
]
