"""Stopping work cleanly, on request (a Stop button, or a caller's own): the caller holds a
threading.Event and sets it. The loops that run tasks in worker processes check it while they
wait; on a stop they kill their workers at once, cancel the tasks queued, keep the tasks that
finished, undo the others and raise Stopped.

Nothing half-written is ever left: a task writes into a staging folder inside the folder its
outputs go to, and its outputs are moved into place only once it finished. Undoing a task removes
its staging folder, and its folder too when the task's call created it; outputs a task replaces
stay as they were until its own are complete, and a commit then sets them aside in the folder's
replaced/ folder rather than deleting them (set_aside): nothing is lost."""

from __future__ import annotations

import shutil
import threading
from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path

from sigpipe.algorithms.tasks import POLL_INTERVAL, Stopped
from sigpipe.objects.products import Stage
from sigpipe.pipelines.line.folder import STAGE_FILES

# A task's outputs while it runs, inside the folder they go to once it finished.
STAGING = ".partial"
# Where a commit sets aside what the outputs replace, in the folder they go to (replaced_folder).
REPLACED_FOLDER = "replaced"


def finished[T](
    executor: ProcessPoolExecutor,
    futures: Iterable[Future[T]],
    stop: threading.Event | None,
    kill: bool = True,
) -> Iterator[Future[T]]:
    """`futures` as they finish. On a stop: the pool's queued tasks cancelled and its workers
    killed at once, the tasks that had just finished yielded, and Stopped raised; or, not to
    `kill` (short tasks that cannot be undone halfway), the running tasks yielded as they
    finish, then Stopped raised."""
    pending = set(futures)
    stopping = False
    while pending:
        if not stopping and stop is not None and stop.is_set():
            if kill:
                executor.kill_workers()
                for future in list(pending):
                    if future.done() and not future.cancelled() and future.exception() is None:
                        yield future
                raise Stopped()
            executor.shutdown(wait=False, cancel_futures=True)
            stopping = True
            pending = {future for future in pending if not future.cancelled()}
            continue
        done, pending = wait(
            pending,
            timeout=POLL_INTERVAL if stop is not None else None,
            return_when=FIRST_COMPLETED,
        )
        yield from done
    if stopping:
        raise Stopped()


def staging(folder: Path) -> Path:
    """A fresh staging folder in `folder` for a task about to run (one a killed process left,
    removed)."""
    path = folder / STAGING
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def commit(folder: Path, replacing: Iterable[str] = (), aside: Stage | None = None) -> str | None:
    """A finished task's outputs moved from `folder`'s staging folder into `folder`, replacing
    those of the same names, and first every file of `folder` matching `replacing` (glob
    patterns: the task's kind of outputs, so that none an older task wrote and this one did
    not is left beside its own): deleted, or, with `aside` (the task's stage), its results set
    aside in the folder's replaced/<time>_<stage>/ (set_aside). Where they were set aside, in
    `folder`; None when nothing was."""
    path = folder / STAGING
    if not path.exists():
        return None
    kept = set_aside(folder, aside) if aside is not None else None
    for pattern in replacing:
        for old in folder.glob(pattern):
            if old.is_file():
                old.unlink()
    for entry in path.iterdir():
        target = folder / entry.name
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        elif target.exists() and entry.is_dir():
            target.unlink()
        entry.replace(target)
    path.rmdir()
    return kept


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


def undo(folder: Path, created: bool) -> None:
    """A task that did not finish, undone: its staging folder removed, and `folder` too when the
    task's call `created` it."""
    shutil.rmtree(folder if created else folder / STAGING, ignore_errors=True)
