"""A line's profile: its records, each named by its file in the profile's folder, and its
receivers; how it can be processed. It holds no folder: whoever reads a record's file joins the
profile's folder and the record's name."""

import statistics
from enum import StrEnum
from itertools import pairwise
from typing import Self

from pydantic import model_validator

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.model import Model


class ProfileKind(StrEnum):
    ACTIVE = "active"
    PASSIVE = "passive"


class Record(Model):
    """A record of a profile: its file's `name` in the profile's folder, its traces, its sampling
    frequency (Hz) and its `duration_s` (s, from its first sample to its last); where its shot was
    (`source`; None: a passive record) and the shot's time after its first sample
    (`trigger_time_s`, s, from its file's header, SEG-2's DELAY; None: the file does not say)."""

    name: str
    trace_count: int
    sampling_frequency_hz: float
    duration_s: float
    source: Coordinate | None
    trigger_time_s: float | None


class Profile(Model):
    """Everything processing needs to know about a profile: its records, which share their
    sampling frequency (read_profile refuses others), and its receivers, sorted by x, each with
    its trace: `receivers[i]` is trace `trace_indices[i]` of every record, in whatever order the
    records' files hold their traces."""

    name: str
    kind: ProfileKind
    records: tuple[Record, ...]
    receivers: tuple[Coordinate, ...]
    trace_indices: tuple[int, ...]

    @model_validator(mode="after")
    def _a_trace_each(self) -> Self:
        count = len(self.receivers)
        if sorted(self.trace_indices) != list(range(count)):
            raise ValueError(
                f"trace_indices must hold each trace from 0 to {count - 1} once, one per receiver. "
                f"Got {self.trace_indices}."
            )
        return self

    def record(self, name: str) -> Record:
        """The record whose file is `name`; ValueError naming the records it has when none is."""
        for record in self.records:
            if record.name == name:
                return record
        raise ValueError(
            f"Profile {self.name!r} has no record {name!r}. Its records are {', '.join(record.name for record in self.records)}."
        )

    @property
    def sampling_frequency_hz(self) -> float:
        """Its records' sampling frequency, Hz."""
        return self.records[0].sampling_frequency_hz

    @property
    def nyquist_frequency_hz(self) -> float:
        """Half its sampling frequency, Hz."""
        return self.sampling_frequency_hz / 2

    @property
    def receiver_spacing_m(self) -> float:
        """The median spacing of its receivers along x, m."""
        return statistics.median(b.x_m - a.x_m for a, b in pairwise(self.receivers))
