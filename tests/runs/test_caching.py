"""The windows' images taken from the cache when the same code made them from the same records
with the same settings, byte for byte; made again when any of those differs; the cache kept
within its size, the entries used longest ago removed first."""

import os
from pathlib import Path
from typing import Any

import pytest

from sigpipe.base.workspace import Folders
from sigpipe.dataio.run import find_run
from sigpipe.dataio.run.finding import RECORDS_FOLDER
from sigpipe.objects.window import Window
from sigpipe.runs import run_processing
from sigpipe.runs.caching import Cache, image_key, using
from sigpipe.transformers.composites import record_folder

WINDOWS = {"windowing": {"length": 6, "step": 3}}
IMAGE = "DispersionImage_0000.hdf5"


def _images(run_folder: Path) -> dict[str, bytes]:
    return {path.parent.name: path.read_bytes() for path in run_folder.glob(f"xmid_*/{IMAGE}")}


def test_a_run_made_again_takes_its_images_from_the_cache(
    workspace: Folders, tmp_path: Path
) -> None:
    cache = Cache(folder=tmp_path / "cache", max_bytes=1 << 30)

    with using(cache):
        first = run_processing("shots", "active", WINDOWS, workspace, wave_type="rayleigh")
        again = run_processing("shots", "active", WINDOWS, workspace, wave_type="rayleigh")
    other = {"windowing": WINDOWS["windowing"], "dispersion": {"max_frequency": 40.0}}
    with using(cache):
        changed = run_processing("shots", "active", other, workspace, wave_type="rayleigh")
    outside = run_processing("shots", "active", WINDOWS, workspace, wave_type="rayleigh")

    assert not any(window.cached for window in first.windows)
    assert all(window.cached for window in again.windows) and again.windows
    made = _images(find_run(first.run_id, workspace))
    assert _images(find_run(again.run_id, workspace)) == made
    # Other settings, other images; without a cache, none taken.
    assert not any(window.cached for window in changed.windows)
    assert not any(window.cached for window in outside.windows)
    assert _images(find_run(outside.run_id, workspace)) == made


def test_the_key_holds_the_records_content(workspace: Folders) -> None:
    manifest = run_processing("shots", "active", WINDOWS, workspace, wave_type="rayleigh")
    run_folder = find_run(manifest.run_id, workspace)
    window = Window.load(run_folder / manifest.windows[0].folder / "window.json")
    records = run_folder / RECORDS_FOLDER
    key = image_key(manifest.preset, window, records, {}, wave_type="rayleigh")
    stream = record_folder(records, window.records[0]) / "Stream_0000.hdf5"

    assert image_key(manifest.preset, window, records, {}, wave_type="rayleigh") == key
    # The records' Love waves image to another image.
    assert image_key(manifest.preset, window, records, {}, wave_type="love") != key
    stream.write_bytes(stream.read_bytes() + b"\0")
    assert image_key(manifest.preset, window, records, {}, wave_type="rayleigh") != key


def test_the_cache_keeps_to_its_size_the_oldest_used_going_first(tmp_path: Path) -> None:
    source = tmp_path / "made"
    source.mkdir()
    (source / IMAGE).write_bytes(b"x" * 100)
    cache = Cache(folder=tmp_path / "cache", max_bytes=250)
    for key in ("aa1", "bb2", "cc3"):
        cache.keep(key, source, [IMAGE])
    entries = {key: cache.folder / key for key in ("aa1", "bb2", "cc3")}
    for age, key in enumerate(("bb2", "aa1", "cc3")):
        os.utime(entries[key], (1_000 + age, 1_000 + age))

    cache.trim()

    assert [key for key, entry in entries.items() if entry.exists()] == ["aa1", "cc3"]
    into = tmp_path / "into"
    into.mkdir()
    assert cache.take("cc3", into) and (into / IMAGE).read_bytes() == b"x" * 100
    # An entry trimmed is not there to take, and the folder keeps what it held.
    assert not cache.take("bb2", into)
    assert [path.name for path in into.iterdir()] == [IMAGE]


def test_a_trim_leaves_no_empty_folder(tmp_path: Path) -> None:
    # Each entry a folder of the cache's own, nothing between: an entry trimmed leaves no
    # folder behind it.
    source = tmp_path / "made"
    source.mkdir()
    (source / IMAGE).write_bytes(b"x" * 100)
    cache = Cache(folder=tmp_path / "cache", max_bytes=100)
    for key in ("aa1", "aa2", "bb3"):
        cache.keep(key, source, [IMAGE])
    for age, key in enumerate(("aa1", "bb3", "aa2")):
        os.utime(cache.folder / key, (1_000 + age, 1_000 + age))

    cache.trim()

    # aa1 and bb3 go (the oldest used), aa2 stays.
    assert [path.name for path in cache.folder.iterdir()] == ["aa2"]


def test_a_trim_skips_what_another_process_removes_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Another process (a backend tidying after its conversation) removes an entry's file while
    # this one sizes the cache: that entry is no longer counted, the others are trimmed.
    source = tmp_path / "made"
    source.mkdir()
    (source / IMAGE).write_bytes(b"x" * 100)
    cache = Cache(folder=tmp_path / "cache", max_bytes=0)
    for key in ("aa1", "bb2"):
        cache.keep(key, source, [IMAGE])
    gone = cache.folder / "aa1" / IMAGE
    stat = Path.stat

    def removed(path: Path, **kwargs: Any) -> os.stat_result:  # noqa: ANN401
        if path == gone:
            raise FileNotFoundError(path)
        return stat(path, **kwargs)

    monkeypatch.setattr(Path, "stat", removed)
    cache.trim()
    monkeypatch.undo()

    assert not (cache.folder / "bb2").exists()


def test_a_kept_entry_keeps_its_files_times(tmp_path: Path) -> None:
    # A unit and its report keep their order in time through the cache: the report read as new
    # as its unit when the window is taken from it.
    cache = Cache(folder=tmp_path / "cache", max_bytes=1 << 30)
    made, into = tmp_path / "made", tmp_path / "into"
    made.mkdir()
    into.mkdir()
    names = ("DispersionImage_0000.hdf5", "DispersionImage_Report_0000.json")
    for second, name in enumerate(names, start=1):
        (made / name).write_text(name, encoding="utf-8")
        os.utime(made / name, ns=(second * 1_000_000_000, second * 1_000_000_000))

    cache.keep("key", made, names)
    assert cache.take("key", into)

    assert [(into / name).stat().st_mtime_ns for name in names] == [1_000_000_000, 2_000_000_000]
