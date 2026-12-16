"""A task's outputs committed into their folder (sigpipe.running.stopping): those of the same
names replaced, and first every file the task's patterns match deleted, nothing else touched; and
the tasks of a pool waited on (finished) until a stop ends them."""

import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

from sigpipe.running.stopping import STAGING, commit, finished, staging
from sigpipe.running.tasks import Stopped

# Longer than a stop takes to end a few short tasks, far shorter than a loop that never ends.
STOP_BOUND_S = 30.0


def _unit(tmp_path: Path) -> Path:
    """A unit's folder holding two results of a kind and a file of another."""
    folder = tmp_path / "unit"
    folder.mkdir()
    (folder / "Result_0000.txt").write_text("old", encoding="utf-8")
    (folder / "Result_0001.txt").write_text("older, not written again", encoding="utf-8")
    (folder / "Other_0000.txt").write_text("another kind", encoding="utf-8")
    return folder


def test_new_outputs_replace_every_old_file_of_their_kind(tmp_path: Path) -> None:
    folder = _unit(tmp_path)
    (staging(folder) / "Result_0000.txt").write_text("new", encoding="utf-8")

    commit(folder, replacing=("Result_*",))

    assert (folder / "Result_0000.txt").read_text(encoding="utf-8") == "new"
    assert not (folder / "Result_0001.txt").exists()
    assert (folder / "Other_0000.txt").read_text(encoding="utf-8") == "another kind"
    assert not (folder / STAGING).exists()


def test_nothing_staged_leaves_the_folder_as_it_was(tmp_path: Path) -> None:
    folder = _unit(tmp_path)

    commit(folder, replacing=("Result_*",))

    assert sorted(path.name for path in folder.iterdir()) == [
        "Other_0000.txt",
        "Result_0000.txt",
        "Result_0001.txt",
    ]


def test_a_stop_without_killing_ends_once_the_running_tasks_end() -> None:
    # Stopped before any task began, many queued: the pool cancels them on its own thread.
    stop = threading.Event()
    stop.set()
    executor = ProcessPoolExecutor(max_workers=1)
    futures = [executor.submit(time.sleep, 0.05) for _ in range(8)]
    kept: list[Future[None]] = []
    raised: list[Stopped] = []

    def wait_on_them() -> None:
        try:
            kept.extend(finished(executor, futures, stop, kill=False))
        except Stopped as error:
            raised.append(error)

    waiting = threading.Thread(target=wait_on_them, daemon=True)
    waiting.start()
    waiting.join(STOP_BOUND_S)
    executor.shutdown(wait=True)

    assert not waiting.is_alive() and raised
    # The tasks running when it came ended and kept, every other cancelled.
    assert all(future.done() and not future.cancelled() for future in kept)
    assert {future for future in futures if future.cancelled()} | set(kept) == set(futures)
