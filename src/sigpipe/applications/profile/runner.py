"""The profile's runner: a profile run through a ProfileProcessing into a run's folder, in worker
processes; each record processed once, then each window on its processed records, each measured
as it is made, the windows' units cached."""

import hashlib
import json
import shutil
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import distribution, version
from pathlib import Path

from sigpipe.algorithms.acquisition.windowing import Geometry, apply_exclusions, build_windows
from sigpipe.applications.profile.folder import (
    ERROR_LOG_FILE,
    RECORDS_FOLDER,
    STREAM_FILE,
    WINDOW_FILE,
    computing,
    new_run_folder,
    record_folder,
    window_folder,
    write_error_log,
)
from sigpipe.applications.profile.manifest import (
    MANIFEST_FILE,
    InputFile,
    RecordOutcome,
    RunEnd,
    RunManifest,
    WindowOutcome,
)
from sigpipe.applications.profile.measuring import (
    measure_records,
    measure_window,
    save_before_muting,
)
from sigpipe.applications.profile.processing import (
    ProfileProcessing,
    check_processing,
    count_positions,
    read_record,
    window_records,
)
from sigpipe.io.profile_folder import RECEIVER_POSITIONS_FILE, SOURCE_POSITIONS_FILE
from sigpipe.objects.acquisition.profile import Profile, Record
from sigpipe.objects.acquisition.window import Exclusions, Window
from sigpipe.objects.model import write_atomic
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.running.caching import CACHE, KEY_VERSION, code_version, file_hash
from sigpipe.running.scheduling import start_worker
from sigpipe.running.stopping import STAGING, commit, finished, staging, undo
from sigpipe.running.tasks import ProgressCallback, Stopped, check
from sigpipe.running.workers import one_thread_each


def window_key(
    steps: Pipeline, window: Window, records_folder: Path, hashes: dict[Path, str]
) -> str:
    """The key of `window`'s units made by `steps` on the processed records of
    `records_folder`; `hashes`, the records' hashes by path, those hashed already (a record read
    by several windows hashed once), the others added."""
    streams: dict[str, str] = {}
    for name in window.records:
        stream = record_folder(records_folder, name) / STREAM_FILE
        if stream not in hashes:
            hashes[stream] = file_hash(stream)
        streams[name] = hashes[stream]
    parts = {
        "version": KEY_VERSION,
        "code": code_version(),
        "steps": steps.model_dump(mode="json"),
        "window": window.model_dump(mode="json"),
        "records": streams,
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


# How each mode's windows share their receivers once the exclusions are applied.
GEOMETRIES: dict[str, Geometry] = {
    "active": "per_record",
    "passive-active": "shared",
    "passive": "union",
}


def run_profile(
    processing: ProfileProcessing,
    profile: Profile,
    profile_folder: Path,
    runs_folder: Path,
    *,
    workers: int,
    on_progress: ProgressCallback | None = None,
    packages: Sequence[str] = (),
    stop: threading.Event | None = None,
) -> RunManifest:
    """`profile` (its records' files in `profile_folder`) run through `processing` into a new
    run folder in `runs_folder`, on `workers` processes; its manifest written, which records the
    versions of sigpipe and of `packages` (the application's) and how the run ended.

    `processing` is checked first (check_processing): nothing is written for one that does not
    fit. A record or a window that fails does not stop the run: its error goes to run.json and to
    its folder's ERROR_LOG_FILE, and a window whose record failed fails with it. The run is being
    computed while it runs (computing: its lock held, being_computed says so), and its manifest
    grows with it (write_manifest): written as it starts, once its records are done and as each
    window finishes, its end None until it ends.

    `stop`, once set, stops the run at once (see stopping): a run stopped before any window
    succeeded is removed, and Stopped raised; otherwise the run keeps the windows that finished,
    its manifest says it was stopped, and Stopped carries the manifest. A run that fails itself
    (not one of its units) keeps them too, its manifest saying why, and its error is raised; one
    that fails before any window finished is removed, as nothing is kept, and its error raised.

    Records and windows run in worker processes, which Python 3.14 starts with forkserver: a
    script calling this function needs an `if __name__ == "__main__":` guard. They start in
    the run's folder (start_worker): folders given relative are read from where the caller
    stands.
    """
    profile_folder, runs_folder = profile_folder.resolve(), runs_folder.resolve()
    check_processing(processing, profile)
    windows = build_windows(profile, processing.windowing)
    inputs = input_files(profile, profile_folder)  # as they are when the run starts
    check(stop)
    run_id, run_folder = new_run_folder(runs_folder)
    written = partial(
        write_manifest,
        run_id,
        run_folder,
        profile,
        inputs,
        processing,
        datetime.now(UTC),
        packages=packages,
    )
    records: tuple[RecordOutcome, ...] = ()
    finished: list[WindowOutcome] = []

    def window_finished(outcome: WindowOutcome) -> None:
        finished.append(outcome)
        written(records, tuple(finished))

    # Stopped or failed before any window finished: nothing kept, the run removed.
    nothing_kept = False
    try:
        with computing(run_folder):
            try:
                written(records, ())
                records = preprocess_records(
                    processing, profile, profile_folder, run_folder, workers, stop=stop
                )
                written(records, ())
                outcomes = process_windows(
                    processing,
                    profile,
                    windows,
                    records,
                    run_folder,
                    workers,
                    on_progress=on_progress,
                    on_window_finished=window_finished,
                    stop=stop,
                )
            except Stopped as stopped:
                # What it kept: the windows that had finished (the records' stage keeps none).
                kept = stopped.kept if isinstance(stopped.kept, tuple) else ()
                done = tuple(one for one in kept if isinstance(one, WindowOutcome))
                if not any(window.status == "succeeded" for window in done):
                    nothing_kept = True
                    raise Stopped() from None
                raise Stopped(written(records, done, ended="stopped")) from None
            except RunFailed as failed:
                if failed.kept:
                    error = write_error_log(failed.error, run_folder)
                    written(records, failed.kept, ended="failed", error=error)
                else:
                    nothing_kept = True
                raise failed.error from None
            except Exception as error:  # as it starts, in the records' stage, or once done
                if finished:
                    log = write_error_log(error, run_folder)
                    written(records, tuple(finished), ended="failed", error=log)
                else:
                    nothing_kept = True
                raise
            return written(records, outcomes, ended="completed")
    finally:
        if nothing_kept:  # its lock let go first
            shutil.rmtree(run_folder, ignore_errors=True)


class RunFailed(Exception):
    """The windows' loop failed itself (not one of its windows, whose failure is its outcome):
    `error`, why; `kept`, the outcomes of the windows that had finished."""

    def __init__(self, error: Exception, kept: tuple[WindowOutcome, ...]) -> None:
        super().__init__(f"{type(error).__name__}: {error}")
        self.error = error
        self.kept = kept


def write_manifest(
    run_id: str,
    run_folder: Path,
    profile: Profile,
    inputs: tuple[InputFile, ...],
    processing: ProfileProcessing,
    started_at: datetime,
    records: tuple[RecordOutcome, ...],
    windows: tuple[WindowOutcome, ...],
    exclusions: Exclusions | None = None,
    packages: Sequence[str] = (),
    ended: RunEnd | None = None,
    error: str | None = None,
) -> RunManifest:
    """The run's manifest, run.json, written whole each time (write_atomic: a reader never meets
    half of one): what was processed (`profile`, as the run read it), with what, and how it went,
    with the versions of sigpipe and of `packages` (the application's) and the profile's files it
    read (`inputs`, input_files when it started); the records and `windows` finished so far
    (sorted by xmid) and how it `ended`: None until it ends (being computed, or its process killed
    when no runner holds its lock), stopped or failed with the windows that had finished, failed
    with its `error`."""
    manifest = RunManifest(
        run_id=run_id,
        profile=profile,
        processing=processing,
        versions=package_versions(packages),
        inputs=inputs,
        started_at=started_at,
        finished_at=None if ended is None else datetime.now(UTC),
        position_count=count_positions(profile, processing.windowing),
        records=records,
        windows=tuple(sorted(windows, key=lambda window: window.xmid_m)),
        exclusions=exclusions or Exclusions(),
        ended=ended,
        error=error,
    )
    write_atomic(run_folder / MANIFEST_FILE, manifest.model_dump_json(indent=2))
    return manifest


def input_files(profile: Profile, profile_folder: Path) -> tuple[InputFile, ...]:
    """The files of `profile` a run reads, in `profile_folder`, with their size and SHA-256: its
    records, then its position files."""
    names = [record.name for record in profile.records] + [
        name
        for name in (RECEIVER_POSITIONS_FILE, SOURCE_POSITIONS_FILE)
        if (profile_folder / name).exists()
    ]
    return tuple(_input_file(profile_folder, name) for name in names)


def _input_file(folder: Path, name: str) -> InputFile:
    path = folder / name
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return InputFile(name=name, bytes=path.stat().st_size, sha256=digest.hexdigest())


def preprocess_records(
    processing: ProfileProcessing,
    profile: Profile,
    profile_folder: Path,
    run_folder: Path,
    workers: int,
    stop: threading.Event | None = None,
) -> tuple[RecordOutcome, ...]:
    """Every record of `profile` (its file in `profile_folder`, read as the processing reads it:
    read_record) run through the records' steps once, into <run_folder>/records/<record>/, and
    measured there (measure_records: its report and its spectra).

    `stop`, once set, stops them at once: the records not finished undone, Stopped raised with
    those that finished. The workers start in the run's folder (start_worker): folders given
    relative are read from where the caller stands."""
    profile_folder, run_folder = profile_folder.resolve(), run_folder.resolve()
    outcomes: dict[int, RecordOutcome] = {}
    one_thread_each()  # the workers are the cores the run takes
    with ProcessPoolExecutor(
        max_workers=workers, initializer=start_worker, initargs=(run_folder,)
    ) as executor:
        futures: dict[Future[float], tuple[int, Record, Path, bool]] = {}
        for index, record in enumerate(profile.records):
            folder = record_folder(run_folder / RECORDS_FOLDER, record.name)
            created = not folder.exists()
            folder.mkdir(parents=True)
            future = executor.submit(
                _process_record, processing, record, profile, profile_folder, staging(folder)
            )
            futures[future] = (index, record, folder, created)

        try:
            for future in finished(executor, futures, stop):
                index, record, folder, _ = futures.pop(future)
                commit(folder)
                duration_s, error, _ = _finish(future, folder)
                outcomes[index] = RecordOutcome(
                    name=record.name,
                    folder=f"{RECORDS_FOLDER}/{folder.name}",
                    status="succeeded" if error is None else "failed",
                    duration_s=duration_s,
                    error=error,
                )
        except Stopped:
            for _, _, folder, created in futures.values():
                undo(folder, created)
            raise Stopped(tuple(outcomes[index] for index in sorted(outcomes))) from None
    done = tuple(outcomes[index] for index in sorted(outcomes))
    measure_records(run_folder, processing, profile, done)
    return done


def process_windows(
    processing: ProfileProcessing,
    profile: Profile,
    windows: list[Window],
    records: tuple[RecordOutcome, ...],
    run_folder: Path,
    workers: int,
    *,
    on_progress: ProgressCallback | None = None,
    on_window_finished: Callable[[WindowOutcome], None] | None = None,
    records_folder: Path | None = None,
    exclusions: Exclusions | None = None,
    stop: threading.Event | None = None,
) -> tuple[WindowOutcome, ...]:
    """Each window of `profile` run through `processing`'s windows' steps into `run_folder`, on the processed records of
    `records_folder` (those of `run_folder` by default: trial windows read a run's records),
    without the records and traces of `exclusions`; each window measured as it is made
    (measure_window: its reports beside its units).

    A window that uses a record that failed fails at once, with the record's error. The units the
    cache holds (caching.CACHE, when its caller set one) are taken from it, and those made are kept
    in it. Each window's outcome is told to `on_window_finished` as it finishes (one that failed
    before it ran or came from the cache too), before `on_progress` counts it, which is told first
    that none is done. `stop`, once set, stops them at once: the windows not finished undone (a
    folder this call made, removed), Stopped raised with the outcomes of those that finished; the
    loop failing itself (a window's failure is its outcome), the same, RunFailed raised. The
    workers start in the run's folder (start_worker): folders given relative are read from where
    the caller stands.
    """
    run_folder = run_folder.resolve()
    records_folder = (records_folder or run_folder / RECORDS_FOLDER).resolve()
    exclusions = exclusions or Exclusions()
    cache = CACHE.get()
    hashes: dict[Path, str] = {}  # the records' content, hashed once in the call
    failed = {record.name: record.error for record in records if record.status == "failed"}
    outcomes: list[WindowOutcome] = []

    def add_outcome(outcome: WindowOutcome) -> None:
        outcomes.append(outcome)
        if on_window_finished is not None:
            on_window_finished(outcome)
        if on_progress is not None:
            on_progress(len(outcomes), len(windows))

    if on_progress is not None:  # the windows known before any is taken or made
        on_progress(0, len(windows))
    one_thread_each()  # the workers are the cores the run takes
    with ProcessPoolExecutor(
        max_workers=workers, initializer=start_worker, initargs=(run_folder,)
    ) as executor:
        # Each window's, as built (its own shot range, kept in its outcome: run.json).
        futures: dict[Future[float], tuple[Window, Path, bool, str | None]] = {}
        try:
            for built in windows:
                folder = run_folder / window_folder(built.xmid_m)
                created = not folder.exists()
                folder.mkdir(exist_ok=True)  # exists when the stage is done again
                window = apply_exclusions(built, exclusions, GEOMETRIES[processing.mode])
                if window is None:
                    error = "every record, or all but 2 of its receivers, excluded"
                    add_outcome(_failed(built, folder, error))
                    continue
                window.save(folder / WINDOW_FILE)
                if missing := [name for name in window.records if name in failed]:
                    error = f"record {missing[0]} failed preprocessing: {failed[missing[0]]}"
                    add_outcome(_failed(built, folder, error))
                    continue
                key = (
                    window_key(
                        processing.steps_of_window(folder.name), window, records_folder, hashes
                    )
                    if cache is not None
                    else None
                )
                if cache is not None and key is not None and cache.take(key, staging(folder)):
                    commit(folder)
                    add_outcome(
                        WindowOutcome(
                            xmid_m=window.xmid_m,
                            folder=folder.name,
                            status="succeeded",
                            cached=True,
                            min_distance_m=built.min_distance_m,
                            max_distance_m=built.max_distance_m,
                        )
                    )
                    continue
                future = executor.submit(
                    _process_window,
                    processing,
                    profile,
                    window,
                    records_folder,
                    staging(folder),
                )
                futures[future] = (built, folder, created, key)

            for future in finished(executor, futures, stop):
                built, folder, _, key = futures.pop(future)
                staged = folder / STAGING
                made = (
                    [path.name for path in staged.iterdir() if path.is_file()]
                    if staged.is_dir()
                    else []
                )
                commit(folder)
                duration_s, error, refused = _finish(future, folder)
                if cache is not None and key is not None and error is None:
                    cache.keep(key, folder, made)
                add_outcome(
                    WindowOutcome(
                        xmid_m=built.xmid_m,  # an exclusion never moves a window
                        folder=folder.name,
                        status="succeeded" if error is None else "failed",
                        duration_s=duration_s,
                        error=error,
                        refused=refused,
                        min_distance_m=built.min_distance_m,
                        max_distance_m=built.max_distance_m,
                    )
                )
        except Stopped:
            for _, folder, created, _ in futures.values():
                undo(folder, created)
            raise Stopped(tuple(sorted(outcomes, key=lambda outcome: outcome.xmid_m))) from None
        except Exception as exc:  # the loop's own failure: undone as a stop, its error said
            executor.kill_workers()
            for _, folder, created, _ in futures.values():
                undo(folder, created)
            kept = tuple(sorted(outcomes, key=lambda outcome: outcome.xmid_m))
            raise RunFailed(exc, kept) from exc

    if cache is not None:
        cache.trim()
    return tuple(sorted(outcomes, key=lambda outcome: outcome.xmid_m))


def _failed(window: Window, folder: Path, error: str) -> WindowOutcome:
    """A window that failed before it ran, its error in its folder's ERROR_LOG_FILE."""
    (folder / ERROR_LOG_FILE).write_text(error + "\n", encoding="utf-8")
    return WindowOutcome(
        xmid_m=window.xmid_m,
        folder=folder.name,
        status="failed",
        error=error,
        min_distance_m=window.min_distance_m,
        max_distance_m=window.max_distance_m,
    )


def _finish(future: Future[float], folder: Path) -> tuple[float | None, str | None, bool]:
    """A finished task's duration, or its error (write_error_log) and whether it is a refusal
    (a ValueError: its data or settings refused)."""
    try:
        return future.result(), None, False
    except Exception as exc:
        return None, write_error_log(exc, folder), isinstance(exc, ValueError)


def _process_record(
    processing: ProfileProcessing,
    record: Record,
    profile: Profile,
    profile_folder: Path,
    folder: Path,
) -> float:
    """Runs in a worker: the record read from its file and run through its steps (its own, else
    the records') into `folder`, a muted record's stream before its muting beside it
    (UNMUTED_FILE: the steps without Shift and Mute), returning their duration in seconds."""
    start = time.perf_counter()
    raw = read_record(profile_folder, profile, record)
    steps = processing.steps_of(record.name)
    steps.run([raw], folder)
    save_before_muting(steps, raw, folder)
    return time.perf_counter() - start


def _process_window(
    processing: ProfileProcessing,
    profile: Profile,
    window: Window,
    records_folder: Path,
    folder: Path,
) -> float:
    """Runs in a worker: the window's steps on its processed records, then its measures,
    returning their duration in seconds."""
    start = time.perf_counter()
    streams = {
        name: Stream.load(record_folder(records_folder, name) / STREAM_FILE)
        for name in window.records
    }
    processing.steps_of_window(window_folder(window.xmid_m)).run(
        window_records(window, streams), folder
    )
    measure_window(processing, profile, window, records_folder, folder)
    return time.perf_counter() - start


def package_versions(packages: Sequence[str] = ()) -> dict[str, str]:
    """The versions of sigpipe and of `packages`."""
    versions = {name: version(name) for name in ("sigpipe", *packages)}
    # sigpipe is installed from git, so its commit says more than its version number.
    direct_url = json.loads(distribution("sigpipe").read_text("direct_url.json") or "{}")
    if commit_id := direct_url.get("vcs_info", {}).get("commit_id"):
        versions["sigpipe"] += f" ({commit_id[:7]})"
    return versions
