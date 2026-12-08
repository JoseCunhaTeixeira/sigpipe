"""A run's folder, as the line's runner writes it: its manifest (run.json), each record's folder
under records/, each window's xmid_<x>, and the files of their units, named as Save names them."""

import secrets
from datetime import UTC, datetime
from pathlib import Path

MANIFEST_FILE = "run.json"
RECORDS_FOLDER = "records"  # inside the run folder: one folder per processed record
WINDOW_FILE = "window.json"  # the window a window folder's units were made of (Window)
# A record's processed stream, and a window's stacked correlations.
STREAM_FILE = "Stream_0000.hdf5"
IMAGE_FILE = "DispersionImage_0000.hdf5"  # a window's image
# A stream's spectra beside it (a record's, a window's stacked correlations'), and their figure.
SPECTRA_FILE = "TraceSpectra_0000.hdf5"
SPECTRA_FIGURE = "TraceSpectra_0000.png"


def record_folder(records_folder: Path, name: str) -> Path:
    """Where the record of file name `name` has its processed stream and figure:
    <records_folder>/<its name's stem>."""
    return records_folder / Path(name).stem


def window_folder(xmid: float) -> str:
    """The folder of the window at `xmid` (m) inside a run's folder: xmid_<x>, to the
    centimetre."""
    return f"xmid_{xmid:.2f}"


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
