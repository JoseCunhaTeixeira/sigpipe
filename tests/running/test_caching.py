"""The windows' images taken from the cache when the same code made them from the same records
with the same settings, byte for byte; made again when any of those differs; the cache kept
within its size, the entries used longest ago removed first."""

import os
from pathlib import Path
from typing import Any

import pytest
from synthetic import profile_processing, run_synthetic_profile, with_step

from sigpipe.applications.profile.folder import (
    IMAGE_FILE,
    RECORDS_FOLDER,
    STREAM_FILE,
    WINDOW_FILE,
    find_run,
    record_folder,
    window_folder,
)
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest
from sigpipe.applications.profile.runner import window_key
from sigpipe.objects.acquisition.window import Window
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.running import caching
from sigpipe.running.caching import Cache, using

ACTIVE = profile_processing("active")


def _images(run_folder: Path) -> dict[str, bytes]:
    return {path.parent.name: path.read_bytes() for path in run_folder.glob(f"xmid_*/{IMAGE_FILE}")}


def test_a_run_made_again_takes_its_images_from_the_cache(
    records_folder: Path, processing_folder: Path, tmp_path: Path
) -> None:
    cache = Cache(folder=tmp_path / "cache", max_bytes=1 << 30)

    with using(cache):
        first = run_synthetic_profile(records_folder, processing_folder, "shots", ACTIVE)
        again = run_synthetic_profile(records_folder, processing_folder, "shots", ACTIVE)
    other = with_step(ACTIVE, DispersionPhaseShift, max_frequency_hz=40.0)
    with using(cache):
        changed = run_synthetic_profile(records_folder, processing_folder, "shots", other)
    outside = run_synthetic_profile(records_folder, processing_folder, "shots", ACTIVE)

    assert not any(window.cached for window in first.windows)
    assert all(window.cached for window in again.windows) and again.windows
    made = _images(find_run(first.run_id, processing_folder))
    assert _images(find_run(again.run_id, processing_folder)) == made
    # Other settings, other images; without a cache, none taken.
    assert not any(window.cached for window in changed.windows)
    assert not any(window.cached for window in outside.windows)
    assert _images(find_run(outside.run_id, processing_folder)) == made


def test_a_run_whose_cache_fails_after_its_windows_keeps_them(
    records_folder: Path,
    processing_folder: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing(_cache: Cache) -> None:
        raise PermissionError("An entry it may not read")

    monkeypatch.setattr(Cache, "trim", failing)

    # Every window finished, then the cache's trim failed: the run kept, failed, with them.
    with using(Cache(folder=tmp_path / "cache", max_bytes=1 << 30)), pytest.raises(PermissionError):
        run_synthetic_profile(records_folder, processing_folder, "shots", ACTIVE)

    (folder,) = (processing_folder / "shots").iterdir()
    manifest = RunManifest.load(folder / MANIFEST_FILE)
    assert manifest.ended == "failed"
    assert manifest.error == "PermissionError: An entry it may not read"
    assert len(manifest.windows) == manifest.position_count


def test_a_run_taken_from_the_cache_counts_its_windows_one_by_one_from_none(
    records_folder: Path, processing_folder: Path, tmp_path: Path
) -> None:
    cache = Cache(folder=tmp_path / "cache", max_bytes=1 << 30)
    seen: list[tuple[int, int]] = []

    with using(cache):
        run_synthetic_profile(records_folder, processing_folder, "shots", ACTIVE)
        again = run_synthetic_profile(
            records_folder,
            processing_folder,
            "shots",
            ACTIVE,
            on_progress=lambda done, total: seen.append((done, total)),
        )

    # Each window counted as it is taken, the windows known from the first count.
    count = len(again.windows)
    assert all(window.cached for window in again.windows) and count > 1
    assert seen[0] == (0, count)
    assert [done for done, _ in seen] == sorted({done for done, _ in seen})
    assert {done for done, _ in seen} == set(range(count + 1))


def test_a_window_given_its_own_steps_is_made_again_the_others_taken_from_the_cache(
    records_folder: Path, processing_folder: Path, tmp_path: Path
) -> None:
    cache = Cache(folder=tmp_path / "cache", max_bytes=1 << 30)
    own = with_step(ACTIVE, DispersionPhaseShift, max_frequency_hz=40.0).windows
    banded = ACTIVE.replace(window_steps={window_folder(5.5): own})

    with using(cache):
        run_synthetic_profile(records_folder, processing_folder, "shots", ACTIVE)
        changed = run_synthetic_profile(records_folder, processing_folder, "shots", banded)

    cached = {window.folder: window.cached for window in changed.windows}
    assert cached == {window_folder(2.5): True, window_folder(5.5): False, window_folder(8.5): True}


def test_the_key_holds_the_windows_steps_and_its_records_content(
    records_folder: Path, processing_folder: Path
) -> None:
    manifest = run_synthetic_profile(records_folder, processing_folder, "shots", ACTIVE)
    run_folder = find_run(manifest.run_id, processing_folder)
    window = Window.load(run_folder / manifest.windows[0].folder / WINDOW_FILE)
    records = run_folder / RECORDS_FOLDER
    steps = manifest.processing.windows
    key = window_key(steps, window, records, {})
    stream = record_folder(records, window.records[0]) / STREAM_FILE

    assert window_key(steps, window, records, {}) == key
    # The records' Love waves image to another image; another window, another one.
    love = with_step(manifest.processing, DispersionPhaseShift, wave_type="love").windows
    assert window_key(love, window, records, {}) != key
    assert window_key(steps, window.replace(xmid_m=window.xmid_m + 1), records, {}) != key
    stream.write_bytes(stream.read_bytes() + b"\0")
    assert window_key(steps, window, records, {}) != key


def test_the_cache_keeps_to_its_size_the_oldest_used_going_first(tmp_path: Path) -> None:
    source = tmp_path / "made"
    source.mkdir()
    (source / IMAGE_FILE).write_bytes(b"x" * 100)
    cache = Cache(folder=tmp_path / "cache", max_bytes=250)
    for key in ("aa1", "bb2", "cc3"):
        cache.keep(key, source, [IMAGE_FILE])
    entries = {key: cache.folder / key for key in ("aa1", "bb2", "cc3")}
    for age, key in enumerate(("bb2", "aa1", "cc3")):
        os.utime(entries[key], (1_000 + age, 1_000 + age))

    cache.trim()

    assert [key for key, entry in entries.items() if entry.exists()] == ["aa1", "cc3"]
    into = tmp_path / "into"
    into.mkdir()
    assert cache.take("cc3", into) and (into / IMAGE_FILE).read_bytes() == b"x" * 100
    # An entry trimmed is not there to take, and the folder keeps what it held.
    assert not cache.take("bb2", into)
    assert [path.name for path in into.iterdir()] == [IMAGE_FILE]


def test_a_trim_leaves_no_empty_folder(tmp_path: Path) -> None:
    # Each entry a folder of the cache's own, nothing between: an entry trimmed leaves no
    # folder behind it.
    source = tmp_path / "made"
    source.mkdir()
    (source / IMAGE_FILE).write_bytes(b"x" * 100)
    cache = Cache(folder=tmp_path / "cache", max_bytes=100)
    for key in ("aa1", "aa2", "bb3"):
        cache.keep(key, source, [IMAGE_FILE])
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
    (source / IMAGE_FILE).write_bytes(b"x" * 100)
    cache = Cache(folder=tmp_path / "cache", max_bytes=0)
    for key in ("aa1", "bb2"):
        cache.keep(key, source, [IMAGE_FILE])
    gone = cache.folder / "aa1" / IMAGE_FILE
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


@pytest.mark.parametrize("library", ["sigpipe-core", "torch"])
def test_the_code_version_changes_with_each_library_that_computes(
    library: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The window images are summed by the compiled core (a beam by torch): another version of
    # either makes other keys, never an image of the old code taken back.
    real = caching.version
    caching.code_version.cache_clear()
    before = caching.code_version()

    def another(name: str) -> str:
        return "9.9.9" if name == library else real(name)

    monkeypatch.setattr(caching, "version", another)
    caching.code_version.cache_clear()
    try:
        assert caching.code_version() != before
    finally:
        caching.code_version.cache_clear()
