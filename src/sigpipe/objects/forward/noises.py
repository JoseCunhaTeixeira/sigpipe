"""What a synthetic profile adds to its records beside its noise: its bad traces, each a kind
(BadKind, applied in BAD_KINDS' order) on a receiver, with what its kind draws (Defect)."""

from typing import Literal, Self

from pydantic import model_validator

from sigpipe.objects.model import Model

# The kinds of bad trace, in the order they are applied.
type BadKind = Literal["ringing", "reversed", "clipped", "dead"]

BAD_KINDS: tuple[BadKind, ...] = ("ringing", "reversed", "clipped", "dead")


class Defect(Model):
    """A bad trace: its kind, its receiver's index (from 0), and what its kind draws (a clipped
    trace's fraction of its peak, a ringing trace's frequency in Hz and strength in its peak);
    what it does not draw, None."""

    kind: BadKind
    receiver_index: int
    fraction: float | None = None
    frequency_hz: float | None = None
    strength: float | None = None

    @model_validator(mode="after")
    def _drawn(self) -> Self:
        if self.kind == "clipped" and self.fraction is None:
            raise ValueError("a clipped trace draws its fraction")
        if self.kind == "ringing" and (self.frequency_hz is None or self.strength is None):
            raise ValueError("a ringing trace draws its frequency_hz and strength")
        return self
