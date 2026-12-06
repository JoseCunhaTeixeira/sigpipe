"""A window's segment selection as kept: each segment's f-k ratio, whether it was kept, and the
threshold it was kept by."""

from collections.abc import Sequence

from pydantic import ConfigDict

from sigpipe.objects.model import Model


class SelectionScores(Model):
    """A window's fk segment selection as saved beside its figure: each segment's f-k ratio and
    whether it was kept, in the order the window met them (record after record), the threshold
    they were kept by, and what that made of them."""

    model_config = ConfigDict(extra="ignore")

    threshold: float
    flip: bool  # a kept segment with a positive ratio space-flipped, so that all run one way
    ratios: tuple[float, ...]
    kept: tuple[bool, ...]
    segments: int
    kept_count: int
    flipped_count: int
    kept_share: float  # of the segments, 0 to 1


def selection_scores(
    scores: Sequence[tuple[float, bool]], threshold: float, flip: bool
) -> SelectionScores:
    """The selection's `scores` (each segment's ratio and whether it was kept) as saved."""
    kept_count = sum(1 for _, kept in scores if kept)
    return SelectionScores(
        threshold=threshold,
        flip=flip,
        ratios=tuple(round(float(ratio), 4) for ratio, _ in scores),
        kept=tuple(bool(kept) for _, kept in scores),
        segments=len(scores),
        kept_count=kept_count,
        flipped_count=sum(1 for ratio, kept in scores if kept and flip and ratio > 0),
        kept_share=kept_count / len(scores) if scores else 0.0,
    )
