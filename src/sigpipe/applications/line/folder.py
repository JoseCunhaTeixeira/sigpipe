"""A run's folder, as the line's runner writes it: its manifest (run.json), each record's folder
under records/, each window's xmid_<x>, and the files of their units, named as Save names them; a
run found by its ID, and the files its windows hold, by the stage that wrote them."""

from __future__ import annotations

import os
import re
import secrets
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field

from sigpipe.objects.dispersion.dispersion import DispersionImage
from sigpipe.objects.model import Model
from sigpipe.objects.records.selection import Selection
from sigpipe.pipelines.steps.records import SELECTION_STEM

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


class LineProduct(Model):
    """A product of the line, and the window files it was made of ("<unit>/<file name>") with
    their times (st_mtime_ns). Each kind names its file at the run's root (FILE), the stage whose
    window files give it something to hold (STAGE) and the stages whose window files it is made
    of (INPUTS); each of its fields has a default, `Kind()` holding nothing. Its file is its
    HDF5 (`Model.save`), as an object of large arrays is."""

    HDF5: ClassVar[bool] = True
    FILE: ClassVar[str]
    STAGE: ClassVar[Stage]
    INPUTS: ClassVar[tuple[Stage, ...]]

    made_of: dict[str, int] = Field(default_factory=dict)


MANIFEST_FILE = "run.json"
RECORDS_FOLDER = "records"  # inside the run folder: one folder per processed record
WINDOW_FILE = "window.json"  # the window a window folder's units were made of (Window)
# A record's processed stream, and a window's stacked correlations.
STREAM_FILE = "Stream_0000.hdf5"
IMAGE_FILE = "DispersionImage_0000.hdf5"  # a window's image
# A stream's spectra beside it (a record's, a window's stacked correlations'), and their figure.
SPECTRA_FILE = "TraceSpectra_0000.hdf5"
SPECTRA_FIGURE = "TraceSpectra_0000.png"
# A unit's failure in its folder (a window's, a record's): its traceback, or why it did not run.
ERROR_LOG_FILE = "error.log"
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
    "inversion": ("SeismicInversion_*", "inversion_error.log"),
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


def window_folder(xmid_m: float) -> str:
    """The folder of the window at `xmid_m` (m) inside a run's folder: xmid_<x>, to the
    centimetre."""
    return f"xmid_{xmid_m:.2f}"


def window_folders(run_folder: Path) -> list[str]:
    """The window folders of a run, named xmid_<x>, sorted by position."""
    names = [
        path.name
        for path in run_folder.iterdir()
        if path.is_dir() and path.name.startswith("xmid_")
    ]
    return sorted(names, key=xmid_of)


def xmid_of(folder: str) -> float:
    """The position of window folder `folder` (xmid_<x>)."""
    return float(folder.removeprefix("xmid_"))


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


def list_runs(processing_folder: Path) -> list[str]:
    """Every run of `processing_folder`, as <profile>/<run_id>, the newest first."""
    manifests = processing_folder.glob(f"*/*/{MANIFEST_FILE}")
    runs = [path.parent for path in manifests if _RUN_ID.fullmatch(path.parent.name)]
    runs.sort(key=lambda run: run.name, reverse=True)
    return [f"{run.parent.name}/{run.name}" for run in runs]


def load_image(folder: Path) -> DispersionImage:
    """The dispersion image a window's pipeline saved in `folder`."""
    return DispersionImage.load(folder / IMAGE_FILE)


def load_selection(folder: Path) -> Selection | None:
    """The selection the SelectionFK step saved in `folder`; None when it saved none."""
    path = folder / f"{SELECTION_STEM}_0000.json"
    return Selection.load(path) if path.exists() else None


def product_inputs(run_folder: Path, kind: type[LineProduct]) -> dict[str, int]:
    """The files of run `run_folder`'s windows a `kind` is made of (those its INPUTS write,
    STAGE_FILES), each with its time."""
    return window_files(
        run_folder, [pattern for stage in kind.INPUTS for pattern in STAGE_FILES[stage]]
    )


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
