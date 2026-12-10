"""A window's segment selection as kept by sigpipe.algorithms.records.processing.selection, saved beside
its figure (`Selection_0000.json`)."""

from typing import Self

from pydantic import model_validator

from sigpipe.objects.model import Model


class Selection(Model):
    """A window's f-k segment selection: each segment's f-k ratio and whether it was kept, in the
    order the window met them (record after record), the threshold they were kept by, and whether
    a kept segment of a positive ratio was space-flipped (so that all run one way); what that
    made of them derives (its counts and kept fraction)."""

    threshold: float
    flip_negatives: bool
    ratios: tuple[float, ...]
    kept: tuple[bool, ...]

    @model_validator(mode="after")
    def _one_a_segment(self) -> Self:
        if len(self.kept) != len(self.ratios):
            raise ValueError(
                f"ratios and kept hold one value a segment: {len(self.ratios)} ratios, "
                f"{len(self.kept)} kept"
            )
        return self

    @property
    def segment_count(self) -> int:
        return len(self.ratios)

    @property
    def kept_count(self) -> int:
        return sum(self.kept)

    @property
    def flipped_count(self) -> int:
        """The kept segments space-flipped: of a positive ratio, when it flips negatives."""
        return sum(
            1
            for ratio, kept in zip(self.ratios, self.kept, strict=True)
            if kept and self.flip_negatives and ratio > 0
        )

    @property
    def kept_fraction(self) -> float | None:
        """The fraction of its segments kept, 0 to 1; None without a segment."""
        return self.kept_count / self.segment_count if self.segment_count else None
