"""What a run records on disk: its manifest, run.json."""

from datetime import datetime
from typing import Any, Literal

from pydantic import ConfigDict, model_validator

from sigpipe.algorithms.presets import Preset
from sigpipe.objects.model import Model
from sigpipe.objects.profile import Profile
from sigpipe.objects.window import Exclusions

# Stages an older run.json may record and sigpipe does not have: dropped when it is read, so
# that the run still loads (its file keeps them). correlation_window: passive-active's own
# surface-wave mute before correlating (the muting's velocities cut the same). A passive line's
# muting and trigger (no shot for a velocity to count from).
REMOVED_STAGES = frozenset({"correlation_window"})
REMOVED_PASSIVE_STAGES = frozenset({"muting", "trigger"})


class RunError(ValueError):
    """A run cannot start, or is unknown. Messages say what to fix, for whoever asked."""


class RecordOutcome(Model):
    """One record's preprocessing, done once for every window that uses it."""

    model_config = ConfigDict(extra="ignore")

    name: str  # the record's file name, e.g. 1.dat
    folder: str  # records/<stem>, inside the run folder: the preprocessed stream and its figure
    status: Literal["succeeded", "failed"]
    duration_s: float | None = None
    error: str | None = None  # "<type>: <message>"; the traceback is in <folder>/error.log


class InputFile(Model):
    """A file of the profile the run read: its name in the profile's folder, its size and the
    SHA-256 of its content, to tell whether the run's inputs changed since."""

    model_config = ConfigDict(extra="ignore")

    name: str
    bytes: int
    sha256: str


class WindowOutcome(Model):
    model_config = ConfigDict(extra="ignore")

    xmid: float
    folder: str  # xmid_<x>, inside the run folder
    status: Literal["succeeded", "failed"]
    duration_s: float | None = None
    error: str | None = None  # "<type>: <message>"; the traceback is in <folder>/error.log
    # Its image taken from the cache (caching.py): made before, by the same code, from the same
    # records with the same settings.
    cached: bool = False
    # Its own shot range (m from its middle), where a run sets one window by window; None: the
    # line's preset, or no bound.
    min_distance: float | None = None
    max_distance: float | None = None


class RunManifest(Model):
    """Everything needed to understand or reproduce a run, written as run.json."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    profile: Profile  # as the run read it: its records named, no folder
    preset: Preset  # resolved: every value the pipelines received
    versions: dict[str, str]
    # The records and position files read, as they were when the run started; empty for a
    # run.json written before they were recorded.
    inputs: tuple[InputFile, ...] = ()
    started_at: datetime
    finished_at: datetime
    n_positions: int  # windows the line allows, before shot selection
    # In file order; empty for a run whose run.json has no records.
    records: tuple[RecordOutcome, ...] = ()
    windows: tuple[WindowOutcome, ...]  # sorted by xmid
    # What was taken out of the windows: the phase shift done again leaves them out too.
    exclusions: Exclusions = Exclusions()
    # Stopped on request: its windows are those that had finished.
    stopped: bool = False

    @model_validator(mode="before")
    @classmethod
    def _without_removed_stages(cls, data: Any) -> Any:  # noqa: ANN401
        preset = data.get("preset") if isinstance(data, dict) else None
        if not isinstance(preset, dict):
            return data
        removed = REMOVED_STAGES | (
            REMOVED_PASSIVE_STAGES if preset.get("mode") == "passive" else frozenset()
        )
        if removed & preset.keys():
            kept = {name: value for name, value in preset.items() if name not in removed}
            return {**data, "preset": kept}
        return data
