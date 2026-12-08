"""A window's segment selection as kept by sigpipe.algorithms.records.processing.selection, saved beside
its figure (`Selection_0000.json`)."""

from sigpipe.objects.model import Model


class Selection(Model):
    """A window's f-k segment selection: each segment's f-k ratio and whether it was kept, in the
    order the window met them (record after record), the threshold they were kept by, whether a
    kept segment of a positive ratio was space-flipped (so that all run one way), and what that
    made of them."""

    threshold: float
    flip_negatives: bool
    ratios: tuple[float, ...]
    kept: tuple[bool, ...]
    segment_count: int
    kept_count: int
    flipped_count: int
    kept_fraction: float  # of the segments, 0 to 1
