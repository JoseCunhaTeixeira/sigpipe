"""A product of a run's whole line (its pseudo-sections, its sections, its comparisons), saved at
the run's root by the function that changes what it is made of, read by whoever shows it. It
records the window files it was made of and their times (`made_of`): one made of other files than
the run's windows hold now is no product, as a report older than its unit is no report."""

import logging
import os
from collections.abc import Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from typing import ClassVar

from pydantic import Field, ValidationError

from sigpipe.base.model import Model
from sigpipe.dataio.run.finding import window_folders
from sigpipe.dataio.run.history import STAGE_FILES, Stage
from sigpipe.dataio.run.writing import write_atomic

logger = logging.getLogger(__name__)


class LineProduct(Model):
    """A product of the line, and the window files it was made of ("<unit>/<file name>") with
    their times (st_mtime_ns). Each kind names its file at the run's root (FILE), the stage whose
    window files give it something to hold (STAGE) and the stages whose window files it is made
    of (INPUTS); each of its fields has a default, `Kind()` holding nothing."""

    FILE: ClassVar[str]
    STAGE: ClassVar[Stage]
    INPUTS: ClassVar[tuple[Stage, ...]]

    made_of: dict[str, int] = Field(default_factory=dict)


def product_inputs(run_folder: Path, kind: type[LineProduct]) -> dict[str, int]:
    """The files of run `run_folder`'s windows a `kind` is made of (those its INPUTS write,
    STAGE_FILES), each with its time."""
    return _files(run_folder, [pattern for stage in kind.INPUTS for pattern in STAGE_FILES[stage]])


def save_product(run_folder: Path, product: LineProduct) -> Path:
    """`product` saved at run `run_folder`'s root, whole or not at all."""
    path = run_folder / type(product).FILE
    write_atomic(path, product.model_dump_json())
    return path


def load_product[P: LineProduct](run_folder: Path, kind: type[P]) -> P | None:
    """Run `run_folder`'s `kind` as saved, while its windows hold the files it was made of;
    `kind()` when none is saved and no window holds a file of its STAGE (nothing to show); None
    otherwise: not saved since its windows changed, or not read (saved_product)."""
    if not (run_folder / kind.FILE).exists():
        return None if _files(run_folder, STAGE_FILES[kind.STAGE]) else kind()
    product = saved_product(run_folder, kind)
    if product is None or product.made_of != product_inputs(run_folder, kind):
        return None
    return product


def saved_product[P: LineProduct](run_folder: Path, kind: type[P]) -> P | None:
    """Run `run_folder`'s `kind` as saved, its windows changed since or not; None when none is
    saved, or when saved in a form this sigpipe cannot read (logged), as one not saved."""
    path = run_folder / kind.FILE
    if not path.exists():
        return None
    try:
        return kind.model_validate_json(path.read_bytes())
    except ValidationError as error:
        logger.warning("%s cannot be read, read as not saved: %s", path, error)
        return None


def _files(run_folder: Path, patterns: Sequence[str]) -> dict[str, int]:
    """The files of run `run_folder`'s windows whose names match one of `patterns`, by
    "<unit>/<name>", with their times; each window listed once."""
    found: dict[str, int] = {}
    for unit in window_folders(run_folder):
        with os.scandir(run_folder / unit) as entries:
            for entry in entries:
                if entry.is_file() and any(fnmatchcase(entry.name, one) for one in patterns):
                    found[f"{unit}/{entry.name}"] = entry.stat().st_mtime_ns
    return found
