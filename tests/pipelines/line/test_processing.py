"""A synthetic line from its records to its velocity section: the presets, a line's processing
checked against its profile, runs in each mode, picks, and the inversion of two windows."""

import hashlib
import json
import pickle
import shutil
import threading
from pathlib import Path

import numpy as np
import pytest
from obspy import Stream as ObspyStream
from obspy import Trace
from obspy.core.util import AttribDict
from pydantic import ValidationError
from synthetic import (
    WINDOWING,
    line_processing,
    run_synthetic_line,
    with_records,
    with_step,
)

from sigpipe.algorithms.measures.model import measure_inversion, measure_model, model_depth
from sigpipe.algorithms.picking.tracking.modes import pick_modes
from sigpipe.algorithms.tasks import Stopped
from sigpipe.base.workspace import Folders
from sigpipe.dataio.dispersion.picks import load_curves, save_pick
from sigpipe.dataio.inversion.files import RESULT_FILE, load_result
from sigpipe.dataio.inversion.summary import LINE_SUMMARY_FIGURE, save_line_summary
from sigpipe.dataio.inversion.window import (
    CHAINS_FIGURE,
    CHAINS_FILE,
    IMAGE_FIGURE,
    MARGINALS_FIGURE,
    WINDOW_FIGURE,
    draw_figures,
    finish_window,
    invert_window,
    window_parts,
)
from sigpipe.dataio.profile import load_profile
from sigpipe.dataio.run import find_run, load_image, load_manifest
from sigpipe.dataio.run.reports import report_path, reported
from sigpipe.dataio.selection_plotting import load_selection
from sigpipe.dataio.signal_plotting import load_spectra
from sigpipe.dataio.stream import loading as stream_loading
from sigpipe.objects.inversion import FixedLayers, FreeLayers, LayerPrior, Sampling
from sigpipe.objects.limits import ModelLimits
from sigpipe.objects.picking import Picking
from sigpipe.objects.profile import ProcessingMode
from sigpipe.objects.report import ModelReport
from sigpipe.objects.stream import Stream
from sigpipe.objects.window import Window
from sigpipe.pipelines.line.folder import (
    MANIFEST_FILE,
    RECORDS_FOLDER,
    STREAM_FILE,
    WINDOW_FILE,
    record_folder,
    window_folder,
)
from sigpipe.pipelines.line.manifest import RunError, RunManifest
from sigpipe.pipelines.line.measuring import record_before_muting
from sigpipe.pipelines.line.processing import (
    LineError,
    LineProcessing,
    check_line,
    preset,
    record_acquisition,
    record_pipeline,
    shot_time,
    trigger_shift,
    window_records,
)
from sigpipe.pipelines.line.runner import preprocess_records, run_line
from sigpipe.pipelines.steps.files import Plot, Save
from sigpipe.pipelines.steps.imaging import DispersionPhaseShift
from sigpipe.pipelines.steps.processing import (
    FilterIIR,
    Mute,
    SelectionFK,
    Shift,
    SliceSegments,
    WhitenOnebit,
    WhitenOnebitApodized,
)


@pytest.mark.parametrize("mode", list(ProcessingMode))
def test_each_preset_reads_as_its_mode(mode: ProcessingMode) -> None:
    processing = preset(mode)

    assert processing.mode == mode and processing.windows.steps
    # Each record as recorded, detrended, saved for its windows and drawn: neither muted nor
    # filtered until a line asks.
    steps = [step.step for step in processing.records.steps]
    assert steps == ["DetrendConstant", "DetrendLinear", "Save", "Plot"]


def test_a_line_processing_is_read_as_it_was_written(tmp_path: Path) -> None:
    processing = with_records(
        line_processing("passive-active"), Shift(), Mute(max_velocity=1_500.0), FilterIIR()
    )

    processing.save(tmp_path / "line.yaml")

    assert LineProcessing.load(tmp_path / "line.yaml") == processing


def test_a_misspelled_step_or_setting_is_refused_by_its_name(tmp_path: Path) -> None:
    path = tmp_path / "line.yaml"
    line_processing("active").save(path)
    text = path.read_text(encoding="utf-8")
    misspelled = text.replace("DetrendLinear", "DetrendLiner").replace(
        "velocity_count", "velocity_counts"
    )
    path.write_text(misspelled, encoding="utf-8")

    with pytest.raises(ValueError, match=r"Invalid line's processing") as refused:
        LineProcessing.load(path)

    said = str(refused.value)
    assert "DetrendLiner" in said and "DetrendLinear" in said  # the step it likely means
    assert "velocity_counts" in said


def _whitened(whitening: WhitenOnebitApodized) -> LineProcessing:
    """The passive preset whitened by `whitening` in place of WhitenOnebit."""
    processing = line_processing("passive")
    steps = tuple(
        whitening if isinstance(step, WhitenOnebit) else step for step in processing.windows.steps
    )
    return processing.replace(windows=processing.windows.replace(steps=steps))


# Processings that would stop a run midway, or leave a step nothing: refused before it starts,
# each with what to change (the synthetic records: 12 receivers, 0.999 s of shots and 3.999 s of
# noise at 1 kHz, no trigger in their files).
ACTIVE = line_processing("active")
REFUSED = [
    pytest.param(
        "noise",
        ACTIVE,
        r"The 'active' processing does not fit passive profile 'noise': use 'passive'\.",
        id="a mode the profile cannot run",
    ),
    pytest.param(
        "shots",
        ACTIVE.replace(windowing=WINDOWING.replace(length=13)),
        r"windowing\.length \(13 receivers\) must not exceed the 12 receivers of profile 'shots'",
        id="a window longer than the line",
    ),
    pytest.param(
        "shots",
        ACTIVE.replace(windowing=WINDOWING.replace(min_distance=50.0)),
        r"No window of profile 'shots' has a valid shot: all 3 positions were skipped\. Widen "
        r"windowing\.min_distance and windowing\.max_distance",
        id="no window with its shot in range",
    ),
    pytest.param(
        "shots",
        ACTIVE.replace(records=ACTIVE.records.without(Save)),
        r"records: no Save: each window reads its records' saved streams\.",
        id="records not saved",
    ),
    pytest.param(
        "shots",
        ACTIVE.replace(windows=ACTIVE.windows.without(Save)),
        r"windows: no Save after a DispersionPhaseShift or a DispersionFTAN",
        id="an image not saved",
    ),
    pytest.param(
        "noise",
        with_records(line_processing("passive"), Mute(min_time=1.0)),
        r"Shift and Mute count from a shot: a passive line has none\. Remove them\.",
        id="a passive line muted",
    ),
    pytest.param(
        "shots",
        with_records(line_processing("passive-active"), Shift(), Mute()),
        r"Shift and Mute keep everything: give Mute a time or a velocity, or remove them\.",
        id="a muting that keeps everything",
    ),
    pytest.param(
        "shots",
        with_records(ACTIVE, Mute(max_velocity=1_500.0, pulse_duration=0.0)),
        r"Mute\.pulse_duration \(0 s\) must be at least one sample of profile 'shots' "
        r"\(0\.001 s\)",
        id="a pulse under one sample",
    ),
    pytest.param(
        "shots",
        with_records(
            ACTIVE, Shift(trigger_time=0.5), Mute(max_velocity=1_500.0, pulse_duration=0.6)
        ),
        r"The trigger \(0\.5 s\) and Mute\.pulse_duration \(0\.6 s\) exceed record 1\.mseed "
        r"\(1\.00 s\)",
        id="the trigger and the pulse past the record",
    ),
    pytest.param(
        "shots",
        with_records(ACTIVE, Shift(trigger_time=1.5)),
        r"The trigger \(1\.5 s\) is past the end of record 1\.mseed \(1\.00 s\): nothing would be "
        r"kept",
        id="a trigger past the record",
    ),
    pytest.param(
        "shots",
        with_records(
            line_processing("passive-active"), Shift(trigger_time=0.2), Mute(min_time=0.9)
        ),
        r"Mute\.min_time \(0\.9 s\) is past the end of record 1\.mseed's data once moved by its "
        r"trigger \(0\.80 s\)",
        id="a window starting after the data",
    ),
    pytest.param(
        "shots",
        with_records(ACTIVE, FilterIIR(max_frequency=600.0)),
        r"FilterIIR\.max_frequency \(600 Hz\) must be below the Nyquist frequency of profile "
        r"'shots' \(500 Hz\)",
        id="a filter above the Nyquist frequency",
    ),
    pytest.param(
        "shots",
        with_records(ACTIVE, FilterIIR(min_frequency=480.0)),
        r"FilterIIR\.min_frequency \(480 Hz\) must be below FilterIIR\.max_frequency, which "
        r"defaults to 475 Hz for profile 'shots'",
        id="a filter's bottom above its derived top",
    ),
    pytest.param(
        "shots",
        with_step(
            with_records(ACTIVE, FilterIIR(min_frequency=5.0, max_frequency=20.0)),
            DispersionPhaseShift,
            min_frequency=30.0,
        ),
        r"DispersionPhaseShift's band \(30-100 Hz\) is outside the 5-20 Hz the filtering and the "
        r"whitening keep",
        id="an image outside the filter's band",
    ),
    pytest.param(
        "shots",
        with_step(ACTIVE, DispersionPhaseShift, min_frequency=500.0, max_frequency=600.0),
        r"DispersionPhaseShift\.min_frequency \(500 Hz\) must be below the Nyquist frequency of "
        r"profile 'shots' \(500 Hz\)",
        id="an image above the Nyquist frequency",
    ),
    pytest.param(
        "noise",
        _whitened(WhitenOnebitApodized(min_frequency=600.0)),
        r"WhitenOnebitApodized\.min_frequency \(600 Hz\) must be below "
        r"WhitenOnebitApodized\.max_frequency, which defaults to 500 Hz for profile 'noise'",
        id="a whitening's bottom above its derived top",
    ),
    pytest.param(
        "noise",
        _whitened(
            WhitenOnebitApodized(min_frequency=10.0, max_frequency=14.0, taper_bandwidth=5.0)
        ),
        r"WhitenOnebitApodized\.taper_bandwidth \(5 Hz\) must be smaller than the band "
        r"max_frequency - min_frequency \(4 Hz\)",
        id="a whitening's taper wider than its band",
    ),
    pytest.param(
        "noise",
        _whitened(
            WhitenOnebitApodized(min_frequency=10.0, max_frequency=11.5, taper_bandwidth=1.0)
        ),
        r"WhitenOnebitApodized: the band max_frequency - min_frequency \(1\.5 Hz\) must span at "
        r"least 2 frequency steps of the 1 s segments \(2 Hz\)",
        id="a whitening's band under two frequency steps",
    ),
    pytest.param(
        "noise",
        with_step(line_processing("passive"), SliceSegments, segment_step=2.0),
        r"SliceSegments\.segment_step \(2 s\) must not exceed SliceSegments\.segment_duration "
        r"\(1 s\)",
        id="segments further apart than they last",
    ),
    pytest.param(
        "noise",
        with_step(
            line_processing("passive"), SliceSegments, segment_duration=5.0, segment_step=5.0
        ),
        r"SliceSegments\.segment_duration \(5 s\) must not exceed the shortest record of profile "
        r"'noise' \(3\.999 s\)",
        id="segments longer than the records",
    ),
]


@pytest.mark.parametrize(("profile", "processing", "said"), REFUSED)
def test_a_processing_that_would_leave_nothing_is_refused(
    workspace: Folders, profile: str, processing: LineProcessing, said: str
) -> None:
    with pytest.raises(LineError, match=said):
        check_line(processing, load_profile(profile, workspace))


def test_every_problem_is_said_a_line_each(workspace: Folders) -> None:
    longer = ACTIVE.replace(windowing=WINDOWING.replace(length=13))

    with pytest.raises(LineError) as refused:
        check_line(
            with_records(longer, FilterIIR(max_frequency=600.0)), load_profile("shots", workspace)
        )

    lines = str(refused.value).splitlines()
    assert lines[0] == "The 'active' processing does not fit profile 'shots':"
    assert lines[1].startswith("- windowing.length (13 receivers)")
    assert lines[2].startswith("- FilterIIR.max_frequency (600 Hz)")
    assert len(lines) == 3


def test_a_processing_refused_writes_nothing(workspace: Folders) -> None:
    with pytest.raises(LineError):
        run_synthetic_line(workspace, "noise", ACTIVE)

    assert not workspace.output_dir.exists()


@pytest.mark.parametrize(
    ("profile", "mode"), [("shots", "active"), ("shots", "passive-active"), ("noise", "passive")]
)
def test_every_mode_runs_into_pacs_layout(workspace: Folders, profile: str, mode: str) -> None:
    processing = line_processing(mode)

    manifest = run_synthetic_line(workspace, profile, processing)

    assert manifest.processing == processing
    assert set(manifest.versions) == {"sigpipe"}
    # Its inputs by name and content: every record, then the position files.
    names = [one.name for one in manifest.inputs]
    assert names[: len(manifest.records)] == [record.name for record in manifest.records]
    assert set(names[len(manifest.records) :]) <= {
        "receiver_positions.yaml",
        "source_positions.yaml",
    }
    first = workspace.input_dir / profile / manifest.inputs[0].name
    assert manifest.inputs[0].sha256 == hashlib.sha256(first.read_bytes()).hexdigest()
    assert manifest.inputs[0].bytes == first.stat().st_size
    assert [window.status for window in manifest.windows] == ["succeeded"] * 3
    assert [window.xmid for window in manifest.windows] == [2.5, 5.5, 8.5]
    assert manifest.position_count == 3
    folder = find_run(manifest.run_id, workspace)
    assert folder == workspace.output_dir / profile / manifest.run_id
    assert load_manifest(manifest.run_id, workspace) == manifest
    for window in manifest.windows:
        assert (folder / window.folder / "DispersionImage_0000.hdf5").exists()
        # Each final step's figure: the image, and the stacked correlations it is made of with
        # their spectra (and the spectra's data); a passive window's fk segment selection.
        figures = {path.name for path in (folder / window.folder).glob("*.png")}
        assert "DispersionImage_0000.png" in figures
        assert ("Stream_0000.png" in figures) == (mode != "active")
        assert ("Spectrum_0000.png" in figures) == (mode != "active")
        spectra = load_spectra(folder / window.folder)
        assert (spectra is not None) == (mode != "active")
        if spectra is not None:
            assert spectra.amplitude.shape == (spectra.positions.size, spectra.freqs.size)
            assert spectra.amplitude.max() == 1.0 and spectra.band is None
        assert ("Selection_0000.png" in figures) == (mode == "passive")
    assert not list(folder.rglob(".partial"))  # every task's outputs moved into place
    for record in manifest.records:
        assert (folder / record.folder / STREAM_FILE).exists()
        assert (folder / record.folder / "Stream_0000.png").exists()


def test_a_passive_run_with_the_fk_selection_draws_every_segments_score(
    workspace: Folders,
) -> None:
    selecting = with_step(line_processing("passive"), SelectionFK, threshold=0.0)

    manifest = run_synthetic_line(workspace, "noise", selecting)

    folder = find_run(manifest.run_id, workspace)
    assert [window.status for window in manifest.windows] == ["succeeded"] * 3
    assert all((folder / one.folder / "Selection_0000.png").exists() for one in manifest.windows)
    # And its data, for Visualization: each segment's ratio and whether it was kept, counted.
    for window in manifest.windows:
        scores = load_selection(folder / window.folder)
        assert scores is not None and scores.threshold == 0.0
        assert scores.segment_count == len(scores.ratios) == len(scores.kept) > 0
        assert scores.kept_count == sum(scores.kept) and 0 < scores.kept_share <= 1
        assert scores.flipped_count == sum(
            1 for ratio, kept in zip(scores.ratios, scores.kept, strict=True) if kept and ratio > 0
        )


def test_a_window_that_fails_says_why_and_the_run_goes_on(workspace: Folders) -> None:
    keeping_none = with_step(line_processing("passive"), SelectionFK, threshold=1.0)

    manifest = run_synthetic_line(workspace, "noise", keeping_none)

    folder = find_run(manifest.run_id, workspace)
    assert [window.status for window in manifest.windows] == ["failed"] * 3
    for window in manifest.windows:
        assert window.error is not None and "lower its threshold" in window.error
        assert "lower its threshold" in (folder / window.folder / "error.log").read_text()
    assert [record.status for record in manifest.records] == ["succeeded"]
    assert load_manifest(manifest.run_id, workspace) == manifest


def test_a_record_that_fails_fails_its_windows_and_the_run_goes_on(
    input_dir: Path, tmp_path: Path
) -> None:
    shutil.copytree(input_dir / "shots", tmp_path / "shots")
    workspace = Folders(input_dir=tmp_path, output_dir=tmp_path / "output", workers=2)
    profile = load_profile("shots", workspace)
    (tmp_path / "shots" / "2.mseed").write_bytes(b"no longer a record")  # since it was read

    manifest = run_line(
        ACTIVE, profile, tmp_path / "shots", tmp_path / "output" / "shots", workers=2
    )

    statuses = {record.name: record.status for record in manifest.records}
    assert statuses == {"1.mseed": "succeeded", "2.mseed": "failed"}
    (failed,) = [record for record in manifest.records if record.status == "failed"]
    folder = find_run(manifest.run_id, workspace)
    assert failed.error is not None and (folder / failed.folder / "error.log").exists()
    # Every window shot from both ends: each fails with its record, saying which.
    assert [window.status for window in manifest.windows] == ["failed"] * 3
    for window in manifest.windows:
        assert window.error is not None
        assert window.error.startswith("record 2.mseed failed preprocessing: ")


def test_a_records_trigger_comes_from_its_file(monkeypatch: pytest.MonkeyPatch) -> None:
    # A Geometrics SEG-2 file: its first sample 20 ms before the shot, on every trace.
    traces = [Trace(np.zeros(100, dtype=np.float32)) for _ in range(3)]
    for trace in traces:
        trace.stats.sampling_rate = 1_000.0
        trace.stats.seg2 = AttribDict({"DELAY": "-0.020"})
    monkeypatch.setattr(stream_loading, "read_obspy", lambda *_, **__: ObspyStream(traces))  # pyright: ignore[reportUnknownLambdaType]

    header = stream_loading.read_seismic_header(Path("1.dat"))

    assert (header.trace_count, header.sample_count, header.trigger_time) == (
        3,
        100,
        pytest.approx(0.02),
    )
    traces[1].stats.seg2 = AttribDict({"DELAY": "0.000"})  # traces that disagree: none
    assert stream_loading.read_seismic_header(Path("1.dat")).trigger_time is None


def test_a_shift_left_to_none_takes_each_records_own_trigger(workspace: Folders) -> None:
    record = load_profile("shots", workspace).records[0].replace(trigger_time=0.02)  # its file's
    muting = with_records(ACTIVE, Shift(), Mute(max_velocity=1_500.0))

    assert record_pipeline(muting, record).steps[0] == Shift(trigger_time=0.02)
    assert trigger_shift(muting, record) == pytest.approx(0.02)
    # A trigger time given wins; without a Shift, the record as recorded.
    given = with_step(muting, Shift, trigger_time=0.005)
    assert record_pipeline(given, record).steps[0] == Shift(trigger_time=0.005)
    assert trigger_shift(given, record) == pytest.approx(0.005)
    assert record_pipeline(ACTIVE, record) == ACTIVE.records
    assert trigger_shift(ACTIVE, record) == 0.0


def test_a_muted_record_is_measured_as_it_was_before_its_muting(workspace: Folders) -> None:
    profile = load_profile("shots", workspace)
    record = profile.records[0].replace(trigger_time=0.02)  # as its file said
    folder = workspace.input_dir / "shots"
    muting = with_records(ACTIVE, Shift(), Mute(min_velocity=200.0, max_velocity=1_500.0))

    found = record_before_muting(muting, record, profile, folder)

    # Neither its trigger shifted (part of the muting) nor muted: as recorded, detrended.
    assert found is not None
    stream, shot = found
    (raw,) = stream_loading.load_seismic(
        [folder / record.name], [record_acquisition(record, profile)]
    )
    (as_recorded,) = ACTIVE.records.without(Save, Plot).run([raw])
    np.testing.assert_allclose(stream.amplitudes, as_recorded.amplitudes)
    # Its shot where the muting's shift puts the time origin; given a trigger, there; not
    # muted, where its file says. Not muted, its processed record is the same: none made again.
    assert shot == pytest.approx(0.02)
    assert shot_time(with_step(muting, Shift, trigger_time=0.005), record) == pytest.approx(0.005)
    assert shot_time(ACTIVE, record) == pytest.approx(0.02)
    assert record_before_muting(ACTIVE, record, profile, folder) is None


def test_a_run_from_before_its_line_processing_is_refused_by_its_preset(
    workspace: Folders,
) -> None:
    # Such a run is converted by the script for people (upgrade-runs): sigpipe reads no older
    # form of a run.
    manifest = run_synthetic_line(workspace, "shots", ACTIVE)
    path = find_run(manifest.run_id, workspace) / MANIFEST_FILE
    older = json.loads(path.read_text(encoding="utf-8"))
    windowing = older.pop("processing")["windowing"]
    older["preset"] = {"mode": "active", "windowing": windowing, "dispersion": {"method": "phase"}}
    path.write_text(json.dumps(older), encoding="utf-8")

    with pytest.raises(ValidationError, match="preset"):
        RunManifest.model_validate_json(path.read_bytes())
    with pytest.raises(ValueError, match="preset"):
        load_manifest(manifest.run_id, workspace)


def test_a_windows_steps_in_memory_make_the_image_the_run_saved(workspace: Folders) -> None:
    processing = line_processing("passive-active")
    manifest = run_synthetic_line(workspace, "shots", processing)
    run = find_run(manifest.run_id, workspace)
    folder = run / manifest.windows[0].folder
    window = Window.load(folder / WINDOW_FILE)
    streams = {
        name: Stream.load(record_folder(run / RECORDS_FOLDER, name) / STREAM_FILE)
        for name in window.records
    }

    (image,) = processing.windows.without(Save, Plot).run(window_records(window, streams))

    saved = load_image(folder)
    np.testing.assert_array_equal(image.energies, saved.energies)
    np.testing.assert_array_equal(image.frequencies, saved.frequencies)
    assert image.acquisition == saved.acquisition


def test_a_stopped_run_keeps_the_windows_that_finished_and_nothing_half_written(
    input_dir: Path, tmp_path: Path
) -> None:
    workspace = Folders(input_dir=input_dir, output_dir=tmp_path / "output", workers=1)
    stop = threading.Event()

    # Stopped as the first window finishes: with one worker, the next is killed or never starts.
    with pytest.raises(Stopped) as stopped:
        run_synthetic_line(
            workspace,
            "shots",
            ACTIVE.replace(windowing=WINDOWING.replace(step=1)),
            on_progress=lambda done, _: stop.set() if done >= 1 else None,
            stop=stop,
        )

    manifest = stopped.value.kept
    assert isinstance(manifest, RunManifest) and manifest.stopped
    assert load_manifest(manifest.run_id, workspace) == manifest
    folder = find_run(manifest.run_id, workspace)
    kept = {window.folder for window in manifest.windows}
    assert 1 <= len(kept) < manifest.position_count
    assert {path.name for path in folder.glob("xmid_*")} == kept  # the others undone
    assert not list(folder.rglob(".partial"))
    assert all((folder / name / "DispersionImage_0000.hdf5").exists() for name in kept)


def test_a_run_stopped_before_any_window_leaves_nothing(workspace: Folders) -> None:
    stop = threading.Event()
    stop.set()

    with pytest.raises(Stopped) as stopped:
        run_synthetic_line(workspace, "shots", ACTIVE, stop=stop)

    assert stopped.value.kept is None
    assert not list(workspace.output_dir.glob("shots/*"))


def test_a_run_stopped_before_a_window_finished_leaves_nothing(workspace: Folders) -> None:
    stop = threading.Event()

    # Stopped as its windows start: none finished, nothing to keep.
    with pytest.raises(Stopped) as stopped:
        run_synthetic_line(
            workspace, "shots", ACTIVE, on_progress=lambda _, __: stop.set(), stop=stop
        )

    assert stopped.value.kept is None
    assert not list(workspace.output_dir.glob("shots/*"))


def test_records_stopped_are_undone(workspace: Folders, tmp_path: Path) -> None:
    profile = load_profile("shots", workspace)
    run_folder = tmp_path / "run"
    run_folder.mkdir()
    stop = threading.Event()
    stop.set()

    with pytest.raises(Stopped) as stopped:
        preprocess_records(ACTIVE, profile, workspace.input_dir / "shots", run_folder, 2, stop=stop)

    assert stopped.value.kept == ()
    assert not list((run_folder / RECORDS_FOLDER).iterdir())


def test_unknown_runs_are_refused(workspace: Folders) -> None:
    for run_id in ("20260923-000000-0000", "../shots", "*"):
        with pytest.raises(RunError, match="Unknown run"):
            find_run(run_id, workspace)


def test_the_shots_wave_is_picked_and_inverted_into_a_section(
    workspace: Folders, tmp_path: Path
) -> None:
    manifest = run_synthetic_line(workspace, "shots", ACTIVE)
    folder = find_run(manifest.run_id, workspace)
    units = [window.folder for window in manifest.windows[:2]]
    for unit in units:
        image = load_image(folder / unit)
        picked = pick_modes(image, Picking())
        assert picked is not None
        (mode_0,) = picked.curves
        # The wave moves out at 200 m/s at every frequency: the pick finds it.
        assert np.median(mode_0.velocities) == pytest.approx(200.0, rel=0.1)
        save_pick(folder / unit, image, mode_0)

    # A layer 1 to 5 m thick over the half-space, each Vs 100 to 400 m/s; two short chains.
    prior = FixedLayers(
        layers=(
            LayerPrior(max_shear_velocity=400.0, max_thickness=5.0),
            LayerPrior(max_shear_velocity=400.0, min_thickness=None, max_thickness=None),
        )
    )
    for unit in units:
        result = invert_window(
            folder / unit, prior, Sampling(iteration_count=1_000, chain_count=2), (0,)
        )
        assert 100 <= result.median.shear_velocities[0] <= 400
        # One file the inversion, its report, its chains and its figures beside it: no other.
        assert _inversion_files(folder / unit) == INVERSION_FILES
        saved = load_result(folder / unit)
        assert saved is not None and saved.model_dump_json() == result.model_dump_json()
        # What the chains ran with, beside the models: each chain's acceptance, each value's
        # typical move.
        assert isinstance(saved.prior, FixedLayers) and len(saved.acceptance_rates) == 2
        assert set(saved.steps) == {"vs1", "vs2", "thick1"}
        # The kept models' curves at the picked frequencies, as the density figure's band: their
        # 10th, 50th and 90th percentiles, for PAC's plot.
        (observed,) = saved.observed_curves
        (spread,) = saved.dispersion_spreads
        np.testing.assert_array_equal(spread.frequencies, observed.frequencies)
        assert (spread.low_velocities <= spread.median_velocities).all()
        assert (spread.median_velocities <= spread.high_velocities).all()
        # The kept models' shear velocities at each depth as the same percentiles, down to the
        # models' bottom, for PAC's profile band and section, and the depth informed read from it.
        shear_velocities = saved.shear_velocity_spread
        assert shear_velocities.depths[0] == pytest.approx(0.025)
        assert shear_velocities.depths[-1] < saved.prior.bottom
        low, median, high = (
            shear_velocities.low_shear_velocities,
            shear_velocities.median_shear_velocities,
            shear_velocities.high_shear_velocities,
        )
        assert (low <= median).all() and (median <= high).all()
        # Its report beside it: the inversion measured as it ran, at sigpipe's limits; the
        # chains' agreement on Vs at the depths the curve resolves.
        assert reported(folder / unit / RESULT_FILE)
        report = ModelReport.load(report_path(folder / unit / RESULT_FILE))
        assert report.model_dump_json() == _model_report(folder / unit).model_dump_json()
        measures = report.inversion
        assert measures.watched_series and set(measures.watched_series) <= set(measures.rhats)
        assert {"vs1", "vs2", "thick1", "noise"} <= set(measures.rhats)

    # The data choosing the layers: the bounds left out found from the curve, saved as run.
    free, sampling = FreeLayers(), Sampling(iteration_count=1_500, chain_count=2)
    invert_window(folder / units[0], free, sampling, (0,))
    saved = load_result(folder / units[0])
    assert saved is not None
    ran = saved.prior
    assert isinstance(ran, FreeLayers) and ran.max_depth is not None
    # How its chains moved, saved with it: each move's step and acceptance, the exchanges.
    assert {"vs", "noise"} <= set(saved.steps)
    assert {"birth", "death"} <= set(saved.move_acceptance_rates)
    assert saved.exchange_rate is not None
    assert reported(folder / units[0] / RESULT_FILE)
    report = ModelReport.load(report_path(folder / units[0] / RESULT_FILE))
    assert report.model_dump_json() == _model_report(folder / units[0]).model_dump_json()
    measures = report.inversion
    assert {"layers", "top_vs", "half_space_vs", "deepest_interface"} <= {
        share.parameter for share in measures.bound_shares
    }
    assert measures.max_depth == ran.bottom
    assert {"layers", "noise"} <= set(measures.rhats)
    # Its figures, drawn from its result alone, again as they were.
    figures = [folder / units[0] / name for name in (IMAGE_FIGURE, WINDOW_FIGURE, MARGINALS_FIGURE)]
    assert all(figure.exists() for figure in figures)
    for figure in figures:
        figure.unlink()
    draw_figures(folder / units[0], saved)
    assert all(figure.exists() and figure.stat().st_size > 10_000 for figure in figures)
    # In two steps around its chains, as a line's scheduler runs them: the window's parts pickled
    # to the workers, its chains run apart, in any order, then its files made of their outputs.
    # The inversion invert_window makes for the same seed, and the same files.
    one_call, two_steps = tmp_path / "one_call", tmp_path / "two_steps"
    expected = invert_window(
        folder / units[0], free, sampling, (0,), output_folder=one_call, seed=4
    )
    parts = pickle.loads(
        pickle.dumps(window_parts(folder / units[0], free, sampling, (0,), seed=4))
    )
    chains = parts.inversion.parts
    outputs = {index: chains[index]() for index in reversed(range(len(chains)))}
    result = finish_window(parts, [outputs[index] for index in range(len(chains))], two_steps)
    assert len(chains) == sampling.chain_count
    assert result.model_dump_json() == expected.model_dump_json()
    assert sorted(path.name for path in two_steps.iterdir()) == sorted(
        path.name for path in one_call.iterdir()
    )
    made, run = load_result(two_steps), load_result(one_call)
    assert made is not None and run is not None
    assert made.model_dump_json() == run.model_dump_json()

    # The line at a glance, from each window's measures (its products: test_products.py).
    assert save_line_summary(folder, units) == folder / LINE_SUMMARY_FIGURE
    # A folder never inverted holds no result.
    assert load_result(tmp_path) is None


# A window's seismic inversion's files: its result, its report, its chains and its figures.
INVERSION_FILES = {
    RESULT_FILE,
    report_path(Path(RESULT_FILE)).name,
    CHAINS_FILE,
    IMAGE_FIGURE,
    WINDOW_FIGURE,
    MARGINALS_FIGURE,
    CHAINS_FIGURE,
}


def _inversion_files(folder: Path) -> set[str]:
    """The seismic inversion's files in window folder `folder`, every other text, CSV, npz or log
    file of an inversion refused."""
    assert not [path for pattern in ("*.csv", "*.npz", "*.log") for path in folder.glob(pattern)]
    return {path.name for path in folder.glob("SeismicInversion_*")}


def _model_report(folder: Path) -> ModelReport:
    """Window folder `folder`'s inversion measured as it ran, at sigpipe's limits."""
    result = load_result(folder)
    assert result is not None
    limits = ModelLimits()
    measures = measure_inversion(result, load_curves(folder), limits)
    ran = result.prior
    return measure_model(measures, limits, model_depth(ran), isinstance(ran, FreeLayers))


def test_a_windows_folder_is_named_by_its_xmid() -> None:
    assert window_folder(12.5) == "xmid_12.50"
    assert window_folder(-3.004) == "xmid_-3.00"
