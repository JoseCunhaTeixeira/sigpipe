"""A line's profile: its records, each named by its file in the profile's folder, and its
receivers; how it can be processed. It holds no folder: whoever reads a record's file joins the
input folder, the profile's name and the record's."""

import statistics
from enum import StrEnum
from itertools import pairwise

from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.model import Model


class ProfileKind(StrEnum):
    ACTIVE = "active"
    PASSIVE = "passive"


class ProcessingMode(StrEnum):
    """How a profile is processed: an active profile as shots (active) or by interferometry on
    its shots (passive-active: each shot's gather cross-correlated with the receiver nearest the
    shot, the correlations stacked); a passive profile as ambient noise."""

    ACTIVE = "active"
    PASSIVE = "passive"
    PASSIVE_ACTIVE = "passive-active"


# The modes each kind of profile can be processed in, its own first.
MODES: dict[ProfileKind, tuple[ProcessingMode, ...]] = {
    ProfileKind.ACTIVE: (ProcessingMode.ACTIVE, ProcessingMode.PASSIVE_ACTIVE),
    ProfileKind.PASSIVE: (ProcessingMode.PASSIVE,),
}


class Record(Model):
    """A record of a profile: its file's `name` in the profile's folder, its traces, its sampling
    frequency (Hz) and its `duration` (s, from its first sample to its last); where its shot was
    (`source`; None: a passive record) and the shot's time after its first sample
    (`trigger_time`, s, from its file's header, SEG-2's DELAY; None: the file does not say).
    The muting moves each record's time origin by its trigger time (presets' trigger), unless a
    t0 is given."""

    name: str
    trace_count: int
    sampling_frequency: float
    duration: float
    source: Coordinate | None
    trigger_time: float | None


class Profile(Model):
    """Everything processing needs to know about a profile: its records, which share their
    sampling frequency (load_profile refuses others), and its receivers."""

    name: str
    kind: ProfileKind
    records: tuple[Record, ...]
    receivers: tuple[Coordinate, ...]

    @property
    def sampling_frequency(self) -> float:
        """Its records' sampling frequency, Hz."""
        return self.records[0].sampling_frequency

    @property
    def nyquist_frequency(self) -> float:
        """Half its sampling frequency, Hz."""
        return self.sampling_frequency / 2

    @property
    def receiver_spacing(self) -> float:
        """The median spacing of its receivers along x, m."""
        return statistics.median(b.x - a.x for a, b in pairwise(self.receivers))

    @property
    def modes(self) -> tuple[ProcessingMode, ...]:
        """How it can be processed (run_processing's mode), its own first."""
        return MODES[self.kind]
