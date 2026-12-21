"""A profile's windows: how they are built (`Windowing`: a length and a step in receivers, a shot
range in m), a window (its receivers and the records it stacks, by name, with their
acquisitions) and what a run leaves out (`Exclusions`)."""

from typing import Self

from pydantic import Field, model_validator

from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.model import Model, NonNegative, Positive


class Windowing(Model):
    """A profile's windows; every field has a default, so a partial override keeps the others."""

    # A window of `receiver_count` receivers, one starting every `receiver_step` receivers, stacks
    # the shots whose distance from its middle lies between `min_distance_m` and `max_distance_m`
    # (m, both bounds excluded). The descriptions say "receivers": a length in metres is an easy
    # mistake.
    receiver_count: int = Field(default=5, ge=3, description="receivers, not metres")
    receiver_step: int = Field(default=1, gt=0, description="receivers between starts")
    # Each may be left out, none (the nearest from 0, the farthest at any distance): no stand-in
    # value (older runs recorded 0 and 1000 m).
    min_distance_m: NonNegative | None = Field(default=None, description="m; null: none")
    max_distance_m: Positive | None = Field(default=None, description="m; null: none")

    @model_validator(mode="after")
    def _a_range(self) -> Self:
        if (
            self.min_distance_m is not None
            and self.max_distance_m is not None
            and self.max_distance_m <= self.min_distance_m
        ):
            raise ValueError(
                f"max_distance_m ({self.max_distance_m:g}) must be greater than "
                f"min_distance_m ({self.min_distance_m:g})"
            )
        return self


class Exclusions(Model):
    """What a run leaves out (its caller decides it): records no window uses, and traces
    (receiver indices, by record file name) that the windows holding them leave out: from that
    record's image in an active window (from all of them when at least half its records
    excluded the trace), from every record of a passive window."""

    records: tuple[str, ...] = ()
    traces: dict[str, tuple[int, ...]] = Field(default_factory=dict)

    def with_traces(self, record: str, traces: tuple[int, ...]) -> Exclusions:
        merged = tuple(sorted({*self.traces.get(record, ()), *traces}))
        return self.replace(traces={**self.traces, record: merged})

    def with_record(self, record: str) -> Exclusions:
        return self.replace(records=tuple(sorted({*self.records, record})))


class Window(Model):
    """A window of a profile: its middle `xmid_m` (m), its receivers (`receiver_indices`, the
    profile's), the records it stacks by their files' names (`records`), each with its acquisition,
    the receivers each record gives it where some of its traces are left out
    (`receiver_indices_by_record`, a tuple a record; None: each gives them all), and its own shot
    range, in m from its middle, where a run sets one window by window (`min_distance_m`,
    `max_distance_m`; None: the profile's bounds, or none)."""

    xmid_m: float
    records: tuple[str, ...]
    receiver_indices: tuple[int, ...]
    acquisitions: tuple[LinearAcquisition, ...]
    receiver_indices_by_record: tuple[tuple[int, ...], ...] | None = None
    min_distance_m: float | None = None
    max_distance_m: float | None = None

    @model_validator(mode="after")
    def _one_a_record(self) -> Self:
        count = len(self.records)
        if len(self.acquisitions) != count:
            raise ValueError(
                f"A window needs one acquisition per record. Got {count} records and "
                f"{len(self.acquisitions)} acquisitions."
            )
        by_record = self.receiver_indices_by_record
        if by_record is not None and len(by_record) != count:
            raise ValueError(
                f"A window needs one tuple of receivers per record. Got {count} records and "
                f"{len(by_record)} tuples."
            )
        return self

    def record_receiver_indices(self, index: int) -> tuple[int, ...]:
        """The receivers record `index` gives the window (the profile's indices), in its
        acquisition's order."""
        by_record = self.receiver_indices_by_record
        return by_record[index] if by_record is not None else self.receiver_indices

    @property
    def nearest_offset_m(self) -> float | None:
        """The distance along the ground from the window's nearest shot to its nearest receiver,
        over its records (m, their offsets_m); None when it has none: a curve's longest
        wavelengths are read against it (the near field)."""
        offsets_m = [float(acquisition.offsets_m.min()) for acquisition in self.acquisitions]
        return min(offsets_m) if offsets_m else None
