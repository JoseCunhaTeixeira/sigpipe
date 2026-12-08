"""What a run records: its manifest (run.json), each record's and each window's outcome; and what
a window's petrophysical inversion gave."""

from datetime import datetime
from typing import Literal

from sigpipe.objects.model import Model
from sigpipe.objects.petro_model import PetroModel
from sigpipe.objects.profile import Profile
from sigpipe.objects.window import Exclusions
from sigpipe.pipelines.line.processing import LineProcessing


class RunError(ValueError):
    """A run cannot start, or is unknown. Messages say what to fix, for whoever asked."""


class RecordOutcome(Model):
    """One record's processing, done once for every window that uses it."""

    name: str  # the record's file name, e.g. 1.dat
    folder: str  # records/<stem>, inside the run folder: the processed stream and its figure
    status: Literal["succeeded", "failed"]
    duration: float | None = None  # s
    error: str | None = None  # "<type>: <message>"; the traceback is in <folder>/error.log


class InputFile(Model):
    """A file of the profile the run read: its name in the profile's folder, its size and the
    SHA-256 of its content, to tell whether the run's inputs changed since."""

    name: str
    bytes: int
    sha256: str


class WindowOutcome(Model):
    """One window's processing: its image and the units made with it."""

    xmid: float
    folder: str  # xmid_<x>, inside the run folder
    status: Literal["succeeded", "failed"]
    duration: float | None = None  # s
    error: str | None = None  # "<type>: <message>"; the traceback is in <folder>/error.log
    # Its units taken from the cache (caching.py): made before, by the same code, from the same
    # records with the same steps.
    cached: bool = False
    # Its own shot range (m from its middle), where a run sets one window by window; None: the
    # line's windowing, or no bound.
    min_distance: float | None = None
    max_distance: float | None = None


class RunManifest(Model):
    """Everything needed to understand or reproduce a run, written as run.json."""

    run_id: str
    profile: Profile  # as the run read it: its records named, no folder
    processing: LineProcessing  # each step as it ran, a value the data give left to None
    versions: dict[str, str]
    # The records and position files read, as they were when the run started; empty for a
    # run.json written before they were recorded.
    inputs: tuple[InputFile, ...] = ()
    started_at: datetime
    finished_at: datetime
    position_count: int  # windows the line allows, before shot selection
    # In file order; empty for a run whose run.json has no records.
    records: tuple[RecordOutcome, ...] = ()
    windows: tuple[WindowOutcome, ...]  # sorted by xmid
    # What was taken out of the windows: the phase shift done again leaves them out too.
    exclusions: Exclusions = Exclusions()
    # Stopped on request: its windows are those that had finished.
    stopped: bool = False


class PetroOutcome(Model):
    """What the petrophysical inversion of one window folder gave."""

    unit: str
    model: PetroModel | None  # None when it failed
    duration: float | None = None  # s
    error_type: str | None = None
    message: str | None = None
    traceback: str | None = None
    # Where the soil column it replaced was set aside, in the window's folder; None: it had none.
    aside: str | None = None
