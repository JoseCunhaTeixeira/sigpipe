"""A line's windows: how they are built (`Windowing`: a length and a step in receivers, a shot
range in m), a window (its receivers and the records it stacks, by name, with their
acquisitions) and what a run leaves out (`Exclusions`)."""

import math
from typing import Self

from pydantic import Field, model_validator

from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.model import Model


class Windowing(Model):
    """A line's windows; every field has a default, so a partial override keeps the others."""

    # Its docstring is short: it travels as its schema's description with every preset's
    # overrides (sigpipe.algorithms.presets.schemas). A window of `length` receivers, one starting
    # every `step` receivers, stacks the shots whose distance from its middle lies between
    # `min_distance` and `max_distance` (m, both bounds excluded).
    # The descriptions say "receivers": a length in metres is an easy mistake.
    length: int = Field(default=5, ge=3, description="receivers, not metres")
    step: int = Field(default=1, gt=0, description="receivers between starts")
    # Each may be left out, none (the nearest from 0, the farthest at any distance): no stand-in
    # value (older runs recorded 0 and 1000 m).
    min_distance: float | None = Field(default=None, ge=0, description="m; null: none")
    max_distance: float | None = Field(default=None, gt=0, description="m; null: none")

    @model_validator(mode="after")
    def _a_range(self) -> Self:
        if (
            self.min_distance is not None
            and self.max_distance is not None
            and self.max_distance <= self.min_distance
        ):
            raise ValueError(
                f"max_distance ({self.max_distance:g}) must be greater than "
                f"min_distance ({self.min_distance:g})"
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
    """A window of a line: its middle `xmid` (m), its receivers (`receiver_indices`, the
    line's), the records it stacks by their files' names (`records`), each with its acquisition,
    the receivers each record gives it where some of its traces are left out
    (`receiver_indices_by_record`, a tuple a record; None: each gives them all), and its own shot
    range, in m from its middle, where a run sets one window by window (`min_distance`,
    `max_distance`; None: the line's bounds, or none)."""

    xmid: float
    records: tuple[str, ...]
    receiver_indices: tuple[int, ...]
    acquisitions: tuple[LinearAcquisition, ...]
    receiver_indices_by_record: tuple[tuple[int, ...], ...] | None = None
    min_distance: float | None = None
    max_distance: float | None = None

    @model_validator(mode="after")
    def _one_a_record(self) -> Self:
        count = len(self.records)
        if len(self.acquisitions) != count:
            raise ValueError(
                f"A window's acquisitions are one a record: {count} records, "
                f"{len(self.acquisitions)} acquisitions"
            )
        by_record = self.receiver_indices_by_record
        if by_record is not None and len(by_record) != count:
            raise ValueError(
                f"A window's receivers by record are one tuple a record: {count} records, "
                f"{len(by_record)} tuples"
            )
        return self

    @property
    def nearest_offset(self) -> float | None:
        """The distance from the window's nearest shot to its nearest receiver, over its
        records (m); None when it has none: a curve's longest wavelengths are read against it
        (the near field)."""
        distances = [
            math.dist(acquisition.source.to_tuple(), receiver.to_tuple())
            for acquisition in self.acquisitions
            for receiver in acquisition.receivers
        ]
        return round(min(distances), 3) if distances else None
