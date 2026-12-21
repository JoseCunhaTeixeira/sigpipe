"""A run's folder, as the profile's runner writes it: its manifest (run.json), each record's folder
under records/, each window's xmid_<x>, and the files of their units, named as Save names them; a
run found by its ID, and the files its windows hold, by the stage that wrote them."""

from __future__ import annotations

import os
import re
import secrets
import shutil
import traceback
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from pathlib import Path
from typing import ClassVar, Literal, TextIO

from pydantic import Field

from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest
from sigpipe.objects.dispersion.dispersion import DispersionImage
from sigpipe.objects.model import Model
from sigpipe.objects.records.selection import Selection
from sigpipe.pipelines.steps.records import SELECTION_STEM
from sigpipe.running.locking import lock_file, unlock_file

# Where a commit sets aside what the outputs replace, in the folder they go to (replaced_folder).
REPLACED_FOLDER = "replaced"


def set_aside(folder: Path, stage: Stage, *, copy: bool = False) -> str | None:
    """The results of `stage` at the top of the unit's `folder` set aside in its
    replaced/<time>_<stage>/, before new results replace them: moved, or copied (`copy`: a curves
    file holds every mode, and one changes). That folder's path in `folder`; None when it holds
    none."""
    files = [
        path
        for pattern in STAGE_FILES[stage]
        for path in sorted(folder.glob(pattern))
        if path.is_file()
    ]
    if not files:
        return None
    aside = replaced_folder(folder, stage)
    aside.mkdir(parents=True)
    for path in files:
        if copy:
            shutil.copy2(path, aside / path.name)
        else:
            shutil.move(path, aside / path.name)
    return aside.relative_to(folder).as_posix()


def replaced_folder(folder: Path, stage: Stage) -> Path:
    """Where results of `stage` replaced now are set aside in `folder`: replaced/<time>_<stage>/."""
    return folder / REPLACED_FOLDER / f"{datetime.now(UTC):%Y%m%d-%H%M%S-%f}_{stage}"


# What a window's folder holds is the work of a stage (the files of each:
# STAGE_FILES).
type Stage = Literal["preprocessing", "phase_shift", "picking", "inversion", "petro_inversion"]


class ProfileProduct(Model):
    """A product of the profile, and the files it was made of with their times (st_mtime_ns): its
    windows' ("<unit>/<file name>") and the run's own (by name). Each kind names its file at the
    run's root (FILE), the stage whose window files give it something to hold (STAGE), the stages
    whose window files it is made of (INPUTS) and the files at the run's root it is made of too
    (RUN_INPUTS); each of its fields has a default, `Kind()` holding nothing. Its file is its
    HDF5 (`Model.save`), as an object of large arrays is."""

    HDF5: ClassVar[bool] = True
    FILE: ClassVar[str]
    STAGE: ClassVar[Stage]
    INPUTS: ClassVar[tuple[Stage, ...]]
    RUN_INPUTS: ClassVar[tuple[str, ...]] = ()

    made_of: dict[str, int] = Field(default_factory=dict)


# A run's lock between programs, in its folder: the profile runner holds it exclusively while it
# computes the run (computing), naming itself in it (RUNNER) for the takers it keeps out; those
# that write a run beside each other (an application's pages and its own tasks) hold it shared.
RUN_LOCK = ".run.lock"
RUNNER = "sigpipe's profile runner"
RECORDS_FOLDER = "records"  # inside the run folder: one folder per processed record
WINDOW_FILE = "window.json"  # the window a window folder's units were made of (Window)
# A record's processed stream, and a window's stacked correlations.
STREAM_FILE = "Stream_0000.hdf5"
# A muted record's stream before its muting, beside its processed one: its records' steps without
# Shift and Mute (what its noise is measured on).
UNMUTED_FILE = "Unmuted_0000.hdf5"
IMAGE_FILE = "DispersionImage_0000.hdf5"  # a window's image
# A stream's spectra beside it (a record's, a window's stacked correlations'), and their figure,
# of its index (spectra_files: TraceSpectra_0001.* beside a window's second stack, Stream_0001).
SPECTRA_FILE = "TraceSpectra_0000.hdf5"
SPECTRA_FIGURE = "TraceSpectra_0000.png"
# A unit's failure in its folder (a window's, a record's): its traceback, or why it did not run.
ERROR_LOG_FILE = "error.log"


def write_error_log(error: Exception, folder: Path) -> str:
    """`error`'s traceback written to `folder`'s ERROR_LOG_FILE (a unit's, or a run's when the run
    itself failed); `error` as an outcome says it: "<type>: <message>"."""
    (folder / ERROR_LOG_FILE).write_text(
        "".join(traceback.format_exception(error)), encoding="utf-8"
    )
    return f"{type(error).__name__}: {error}"


# The figures a run saves, by their names' prefixes: at its root, the picks', the seismic and the
# petrophysical inversions' (sections, comparisons); in a window's folder, its processing's in the
# order its steps make them (the segments selected, the stacked correlations, their spectra, the
# image), then its petrophysical inversion's.
RUN_FIGURE_PREFIXES = ("DispersionPicking_", "SeismicInversion_", "PetroInversion_")
WINDOW_FIGURE_PREFIXES = (
    "Selection_",
    "Stream_",
    "TraceSpectra_",
    "DispersionImage_",
    "PetroInversion_",
)

# What each stage writes in a window's folder, each unit's report among them; the picking
# redraws the image's figure.
STAGE_FILES: dict[Stage, tuple[str, ...]] = {
    "preprocessing": (),  # per record, in records/<record>/: nothing in a window's folder
    "phase_shift": (
        "DispersionImage_*",
        "Stream_*",
        "TraceSpectra_*",
        "Selection_*",
        ERROR_LOG_FILE,
    ),
    "picking": ("DispersionCurves_*",),
    "inversion": ("SeismicInversion_*",),  # a failure: its InversionOutcome's
    "petro_inversion": ("PetroInversion_*",),
}

# Only names shaped like run IDs are looked up, so an ID can never reach outside the output
# folder (e.g. "../x").
_RUN_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}")
_LISTED_RUNS = 5


class RunError(ValueError):
    """A run cannot start, or is unknown. Messages say what to fix, for whoever asked."""


def record_folder(records_folder: Path, name: str) -> Path:
    """Where the record of file name `name` has its processed stream and figure:
    <records_folder>/<its name's stem>."""
    return records_folder / Path(name).stem


# Two windows' xmids are one within it (m): half the centimetre a window's folder holds
# (window_folder), the most an xmid read back from it (xmid_of) is off its window's, and float
# noise over it (an xmid on a half-centimetre reads back half a centimetre off, to the float).
XMID_MARGIN_M = 0.005 + 1e-9


WINDOW_PREFIX = "xmid_"  # a window's folder: xmid_<x> (window_folder)


def window_folder(xmid_m: float) -> str:
    """The folder of the window at `xmid_m` (m) inside a run's folder: xmid_<x>, to the
    centimetre."""
    return f"{WINDOW_PREFIX}{xmid_m:.2f}"


def window_folders(run_folder: Path) -> list[str]:
    """The window folders of run `run_folder`, sorted by position: those its manifest lists, the
    profile runner listing each as it finishes (one it is computing, or one a run whose process was
    killed left unfinished, not); a folder without a manifest (windows a program made its own
    way), those it holds (held_windows)."""
    path = run_folder / MANIFEST_FILE
    if not path.exists():
        return held_windows(run_folder)
    return [window.folder for window in RunManifest.load(path).windows]


def held_windows(folder: Path) -> list[str]:
    """The window folders (xmid_<x>) `folder` holds, sorted by position, whatever its manifest
    says."""
    names = [
        path.name
        for path in folder.iterdir()
        if path.is_dir() and path.name.startswith(WINDOW_PREFIX)
    ]
    return sorted(names, key=xmid_of)


def xmid_of(folder: str) -> float:
    """The position of window folder `folder` (xmid_<x>)."""
    return float(folder.removeprefix(WINDOW_PREFIX))


def new_run_folder(runs_folder: Path) -> tuple[str, Path]:
    """A new run ID, e.g. 20260923-142501-a3f9 (UTC time and a random suffix), and its folder
    in `runs_folder`."""
    while True:
        run_id = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
        folder = runs_folder / run_id
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            continue  # same second and same suffix: draw again
        return run_id, folder


@contextmanager
def computing(run_folder: Path, *, wait: bool = True) -> Generator[None]:
    """Run `run_folder` held by the profile runner while the block computes it: its lock (RUN_LOCK)
    taken exclusively, RUNNER named in it, every other taker kept out until the block ends or
    its process does (a lock, unlike a flag, does not outlive it). Another holding it (an
    application reading or writing the run, a runner computing it) is waited for; not to `wait`,
    BlockingIOError is raised at once: a run that exists may be held for long, a new run's for a
    moment at most, by one asking being_computed."""
    with (run_folder / RUN_LOCK).open("a+", encoding="utf-8") as lock:
        lock_file(lock, wait=wait)
        _name(lock, RUNNER)
        try:
            yield
        finally:
            _name(lock, "")
            unlock_file(lock)


def being_computed(run_folder: Path) -> bool:
    """Whether run `run_folder` is being computed: its lock held by the profile runner
    (computing)."""
    path = run_folder / RUN_LOCK
    if not path.exists():
        return False
    with path.open("a+", encoding="utf-8") as lock:
        try:
            lock_file(lock, shared=True, wait=False)
        except BlockingIOError:
            lock.seek(0)
            return lock.read().strip() == RUNNER
        unlock_file(lock)
    return False


def _name(lock: TextIO, holder: str) -> None:
    """`holder` named in run lock `lock`, for the takers it keeps out."""
    lock.seek(0)
    lock.truncate()
    lock.write(holder)
    lock.flush()


def find_run(run_id: str, processing_folder: Path) -> Path:
    """The folder of run `run_id`, in `<processing_folder>/<profile>/<run_id>/`."""
    matches = (
        sorted(processing_folder.glob(f"*/{run_id}/{MANIFEST_FILE}"))
        if _RUN_ID.fullmatch(run_id)
        else []
    )
    if not matches:
        latest = sorted(
            processing_folder.glob(f"*/*/{MANIFEST_FILE}"), key=lambda path: path.parent.name
        )
        listed = ", ".join(
            f"{path.parent.name} ({path.parent.parent.name})"
            for path in reversed(latest[-_LISTED_RUNS:])
        )
        raise RunError(f"Unknown run '{run_id}'. Latest runs: {listed or 'none'}.")
    return matches[0].parent


def load_manifest(run_id: str, processing_folder: Path) -> RunManifest:
    """The manifest of run `run_id`, in `processing_folder`."""
    return RunManifest.load(find_run(run_id, processing_folder) / MANIFEST_FILE)


def list_runs(processing_folder: Path) -> list[str]:
    """Every run of `processing_folder`, as <profile>/<run_id>, the newest first: those whose
    manifest is written (it is from a run's start: ended, being computed, or whose process was
    killed, its end None while no runner holds its lock) and those being computed."""
    runs = [
        path
        for path in processing_folder.glob("*/*")
        if _RUN_ID.fullmatch(path.name)
        and ((path / MANIFEST_FILE).exists() or being_computed(path))
    ]
    runs.sort(key=lambda run: run.name, reverse=True)
    return [f"{run.parent.name}/{run.name}" for run in runs]


def load_image(folder: Path) -> DispersionImage:
    """The dispersion image a window's pipeline saved in `folder`."""
    return DispersionImage.load(folder / IMAGE_FILE)


def spectra_files(stream: Path) -> tuple[Path, Path]:
    """Where the spectra of the stream in file `stream` are, and their figure: beside it, of its
    index (SPECTRA_FILE and SPECTRA_FIGURE beside Stream_0000.hdf5)."""
    index = stream.stem.split("_")[-1]
    return (
        stream.with_name(SPECTRA_FILE.replace("0000", index)),
        stream.with_name(SPECTRA_FIGURE.replace("0000", index)),
    )


def window_stacks(folder: Path) -> list[Path]:
    """The stacks of correlations window folder `folder` holds, a geometry each, in their order
    (STREAM_FILE first); none in an active window's."""
    return sorted(folder.glob(STREAM_FILE.replace("0000", "[0-9]" * 4)))


def load_selection(folder: Path) -> Selection | None:
    """The selection the SelectionFK step saved in `folder`; None when it saved none."""
    path = folder / f"{SELECTION_STEM}_0000.json"
    return Selection.load(path) if path.exists() else None


def product_inputs(run_folder: Path, kind: type[ProfileProduct]) -> dict[str, int]:
    """The files of run `run_folder` a `kind` is made of, each with its time: its windows' (those
    its INPUTS write, STAGE_FILES) and those of its RUN_INPUTS the run holds, by name."""
    found = window_files(
        run_folder, [pattern for stage in kind.INPUTS for pattern in STAGE_FILES[stage]]
    )
    for name in kind.RUN_INPUTS:
        path = run_folder / name
        if path.is_file():
            found[name] = path.stat().st_mtime_ns
    return found


def window_files(run_folder: Path, patterns: Sequence[str]) -> dict[str, int]:
    """The files of run `run_folder`'s windows whose names match one of `patterns`, by
    "<unit>/<name>", with their times; each window listed once."""
    found: dict[str, int] = {}
    for unit in window_folders(run_folder):
        with os.scandir(run_folder / unit) as entries:
            for entry in entries:
                if entry.is_file() and any(fnmatchcase(entry.name, one) for one in patterns):
                    found[f"{unit}/{entry.name}"] = entry.stat().st_mtime_ns
    return found
