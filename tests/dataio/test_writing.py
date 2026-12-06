"""Writing a run safely: a file replaced whole or not at all, and one application writing a run
at a time (an exclusive writer alone, shared writers among themselves)."""

import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from sigpipe.dataio.run.writing import RunBusy, run_lock
from sigpipe.objects.model import write_atomic


def _in_thread(work: Callable[[], object]) -> BaseException | None:
    """What `work` raised in another thread (another writer), or None."""
    raised: list[BaseException] = []

    def run() -> None:
        try:
            work()
        except BaseException as error:
            raised.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(timeout=30)
    return raised[0] if raised else None


def _hold(run: Path, owner: str, shared: bool, wait_s: float = 0.0) -> Callable[[], None]:
    def hold() -> None:
        with run_lock(run, owner, shared=shared, wait_s=wait_s):
            pass

    return hold


def test_a_file_is_replaced_whole_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "run.json"
    write_atomic(path, "old")
    write_atomic(path, "new")
    assert path.read_text(encoding="utf-8") == "new"

    def full_disk(*_: object) -> Path:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "replace", full_disk)
    with pytest.raises(OSError, match="No space left"):
        write_atomic(path, "newer")
    # The old file whole, nothing half-written beside it.
    assert path.read_text(encoding="utf-8") == "new" and sorted(tmp_path.iterdir()) == [path]


def test_a_file_is_written_in_utf8_whatever_the_systems_code_page(tmp_path: Path) -> None:
    # Characters a Windows code page lacks (cp1252 has no λ, no ≈).
    path = tmp_path / "transcript.json"
    text = '{"answer": "λ = 12 m at 25 °C · Vs ≈ 180 m/s"}'

    write_atomic(path, text)

    assert path.read_bytes() == text.encode("utf-8")


def test_one_writer_holds_a_run_exclusively(tmp_path: Path) -> None:
    with run_lock(tmp_path, "tool: pick"):
        refused = _in_thread(_hold(tmp_path, "PAC", shared=True))
        other = _in_thread(_hold(tmp_path, "tool: invert", shared=False))
        # The same thread takes it again freely: a tool calling another.
        with run_lock(tmp_path, "tool: judge"):
            pass

    assert isinstance(refused, RunBusy) and isinstance(other, RunBusy)
    assert str(refused) == (
        f"Run {tmp_path.name} is being written by tool: pick: try again when it ends."
    )
    # Released: free again, the holder's name gone.
    assert _in_thread(_hold(tmp_path, "PAC", shared=True)) is None
    assert (tmp_path / ".run.lock").read_text(encoding="utf-8") == ""


def test_shared_writers_share_a_run_and_keep_an_exclusive_one_out(tmp_path: Path) -> None:
    with run_lock(tmp_path, "PAC", shared=True):
        assert _in_thread(_hold(tmp_path, "PAC", shared=True)) is None
        refused = _in_thread(_hold(tmp_path, "tool: pick", shared=False))

    assert isinstance(refused, RunBusy)
    # Shared writers leave no name: the one refused is told of another writer.
    assert "being written by another writer" in str(refused)


def test_a_writer_waits_for_the_run_up_to_its_limit(tmp_path: Path) -> None:
    held, release = threading.Event(), threading.Event()

    def holder() -> None:
        with run_lock(tmp_path, "PAC", shared=True):
            held.set()
            release.wait(timeout=10)

    thread = threading.Thread(target=holder)
    thread.start()
    assert held.wait(timeout=10)
    threading.Timer(0.3, release.set).start()

    # Released within the wait: taken.
    assert _in_thread(_hold(tmp_path, "tool: pick", shared=False, wait_s=5)) is None
    thread.join(timeout=10)
