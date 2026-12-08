"""A task's outputs committed into their folder (sigpipe.running.stopping): those of the same
names replaced, and first every file the task's patterns match deleted, nothing else touched."""

from pathlib import Path

from sigpipe.running.stopping import STAGING, commit, staging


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
