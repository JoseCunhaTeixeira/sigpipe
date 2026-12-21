"""What a run records: its manifest (run.json), each record's and each window's outcome; what a
window's seismic and petrophysical inversions gave; and a window's length read from it."""

from datetime import datetime
from pathlib import Path
from typing import Literal

from sigpipe.algorithms.acquisition.window_length import window_length_m
from sigpipe.applications.profile.processing import ProfileProcessing
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.acquisition.window import Exclusions
from sigpipe.objects.grounds.petro_model import PetroModel
from sigpipe.objects.model import Model

MANIFEST_FILE = "run.json"  # in a run's folder


class RecordOutcome(Model):
    """One record's processing, done once for every window that uses it."""

    name: str  # the record's file name, e.g. 1.dat
    folder: str  # records/<stem>, inside the run folder: the processed stream and its figure
    status: Literal["succeeded", "failed"]
    duration_s: float | None = None  # s
    error: str | None = None  # "<type>: <message>"; the traceback in its folder's ERROR_LOG_FILE


class InputFile(Model):
    """A file of the profile the run read: its name in the profile's folder, its size and the
    SHA-256 of its content, to tell whether the run's inputs changed since."""

    name: str
    bytes: int
    sha256: str


class WindowOutcome(Model):
    """One window's processing: its image and the units made with it."""

    xmid_m: float
    folder: str  # xmid_<x>, inside the run folder
    status: Literal["succeeded", "failed"]
    duration_s: float | None = None  # s
    error: str | None = None  # "<type>: <message>"; the traceback in its folder's ERROR_LOG_FILE
    # Its error a ValueError, said by the code that caught it: its data or settings refused (the
    # code's words alone say why), not a failure.
    refused: bool = False
    # Its units taken from the cache (caching.py): made before, by the same code, from the same
    # records with the same steps.
    cached: bool = False
    # Its own shot range (m from its middle), where a run sets one window by window; None: the
    # profile's windowing, or no bound.
    min_distance_m: float | None = None
    max_distance_m: float | None = None


# How a run ended: computed to its end, stopped on request, or failed (its error said); a stopped
# or failed run holds the windows that had finished.
type RunEnd = Literal["completed", "stopped", "failed"]


class RunManifest(Model):
    """Everything needed to understand or reproduce a run, written as run.json: from its start,
    and again as it grows (the records and windows finished so far) and as it ends."""

    run_id: str
    profile: Profile  # as the run read it: its records named, no folder
    processing: ProfileProcessing  # each step as it ran, a value the data give left to None
    versions: dict[str, str]
    # The records and position files read, as they were when the run started; empty for a
    # run.json written before they were recorded.
    inputs: tuple[InputFile, ...] = ()
    started_at: datetime
    finished_at: datetime | None  # None until it ends
    position_count: int  # windows the profile allows, before shot selection
    # In file order; empty for a run whose run.json has no records.
    records: tuple[RecordOutcome, ...] = ()
    windows: tuple[WindowOutcome, ...]  # sorted by xmid
    # What was taken out of the windows: the phase shift done again leaves them out too.
    exclusions: Exclusions = Exclusions()
    # None until it ends: being computed while the profile runner holds its lock (being_computed),
    # else its process was killed, the windows that had finished kept; completed for a run.json
    # written before it was said.
    ended: RunEnd | None = "completed"
    error: str | None = None  # a failed run's: "<type>: <message>"; its traceback in ERROR_LOG_FILE


class InversionOutcome(Model):
    """What the seismic inversion of one window folder gave: done in `duration_s` (its chains',
    files' and report's time in the workers), or failed (`error_type`, `message` and
    `traceback` say why)."""

    unit: str
    duration_s: float | None = None  # s; None when it failed
    error_type: str | None = None
    message: str | None = None
    traceback: str | None = None
    # Its error a ValueError, said by the code that caught it: its data or settings refused (the
    # code's words alone say why), not a failure.
    refused: bool = False
    # Where the results it replaced were set aside, in the window's folder; None: it had none.
    aside: str | None = None


class PetroOutcome(Model):
    """What the petrophysical inversion of one window folder gave."""

    unit: str
    model: PetroModel | None  # None when it failed
    duration_s: float | None = None  # s
    error_type: str | None = None
    message: str | None = None
    traceback: str | None = None
    # Its error a ValueError, said by the code that caught it: its data or settings refused (the
    # code's words alone say why), not a failure.
    refused: bool = False
    # Where the soil column it replaced was set aside, in the window's folder; None: it had none.
    aside: str | None = None


def window_length(run_folder: Path) -> float | None:
    """A window's length along the profile (m), from its first receiver to its last, as run folder
    `run_folder`'s manifest (run.json) says; None without one."""
    path = run_folder / MANIFEST_FILE
    if not path.exists():
        return None
    manifest = RunManifest.load(path)
    return window_length_m(
        manifest.processing.windowing.receiver_count, manifest.profile.receiver_spacing_m
    )
