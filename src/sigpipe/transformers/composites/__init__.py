"""Transformers made of others: a virtual source's correlations, and MASW's record preprocessing
and window imaging, built from a preset."""

from .active_shot_correlation import ActiveShotCorrelation
from .bidirectional_correlation import BidirectionalCorrelate
from .imaging import (
    IMAGINGS,
    ActiveImaging,
    PassiveActiveImaging,
    PassiveImaging,
    WindowImaging,
    image_of,
    window_correlations,
    window_imaging,
    window_records,
)
from .preprocessing import (
    PREPROCESSED,
    RecordPreprocessing,
    load_preprocessed,
    load_record,
    muting_on,
    record_folder,
    shot_time_s,
    trigger_shift_s,
    unmuted_record,
)

__all__ = [
    "IMAGINGS",
    "PREPROCESSED",
    "ActiveImaging",
    "ActiveShotCorrelation",
    "BidirectionalCorrelate",
    "PassiveActiveImaging",
    "PassiveImaging",
    "RecordPreprocessing",
    "WindowImaging",
    "image_of",
    "load_preprocessed",
    "load_record",
    "muting_on",
    "record_folder",
    "shot_time_s",
    "trigger_shift_s",
    "unmuted_record",
    "window_correlations",
    "window_imaging",
    "window_records",
]
