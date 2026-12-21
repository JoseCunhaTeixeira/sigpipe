"""A synthetic profile from its records to its velocity section: a profile's processing checked
against its profile, runs in each mode, picks, and the inversion of two windows."""

import hashlib
import json
import os
import pickle
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from synthetic import (
    WINDOWING,
    profile_processing,
    run_synthetic_profile,
    with_records,
    with_step,
)

from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.algorithms.dispersion.picking.tracking.modes import pick_modes
from sigpipe.algorithms.measures.model import measure_inversion, measure_model, model_depth
from sigpipe.applications.profile.folder import (
    ERROR_LOG_FILE,
    IMAGE_FILE,
    RECORDS_FOLDER,
    RUN_LOCK,
    RUNNER,
    SPECTRA_FILE,
    STREAM_FILE,
    UNMUTED_FILE,
    WINDOW_FIGURE_PREFIXES,
    WINDOW_FILE,
    RunError,
    being_computed,
    computing,
    find_run,
    list_runs,
    load_image,
    load_manifest,
    load_selection,
    record_folder,
    window_folder,
    window_stacks,
)
from sigpipe.applications.profile.inversion import (
    CHAINS_FIGURE,
    CHAINS_FILE,
    IMAGE_FIGURE,
    MARGINALS_FIGURE,
    PROFILE_SUMMARY_FIGURE,
    RESULT_FILE,
    WINDOW_FIGURE,
    draw_figures,
    finish_window,
    invert_window,
    load_chains,
    load_result,
    save_profile_summary,
    window_parts,
)
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest
from sigpipe.applications.profile.measuring import record_before_muting, save_before_muting
from sigpipe.applications.profile.picking import load_curves, save_pick
from sigpipe.applications.profile.processing import (
    MODES,
    ProcessingMode,
    ProfileProcessing,
    check_processing,
    muting_keeps_everything,
    read_record,
    shot_time,
    trigger_shift,
    window_records,
)
from sigpipe.applications.profile.runner import preprocess_records, process_windows, run_profile
from sigpipe.io.profile_folder import read_profile, read_stream
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.acquisition.profile import ProfileKind, Record
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.dispersion.picking import Picking
from sigpipe.objects.inversion.inversion import FixedLayers, FreeLayers, LayerPrior, Sampling
from sigpipe.objects.measures.limits import ModelLimits
from sigpipe.objects.measures.report import ModelReport, SignalReport, report_path, reported
from sigpipe.objects.records.spectra import TraceSpectra
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.step import Step
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.files import Plot, Save
from sigpipe.pipelines.steps.records import (
    FilterIIR,
    Mute,
    SelectionFK,
    Shift,
    SliceSegments,
    WhitenOnebit,
    WhitenOnebitApodized,
)
from sigpipe.running.locking import lock_file, unlock_file
from sigpipe.running.tasks import Stopped


def test_a_profile_processing_is_read_as_it_was_written(tmp_path: Path) -> None:
    processing = with_records(
        profile_processing("passive-active"),
        Shift(),
        Mute(max_velocity_m_per_s=1_500.0),
        FilterIIR(),
    )
    own = with_records(profile_processing("active"), Shift(trigger_time_s=0.01)).records
    own_window = with_step(processing, DispersionPhaseShift, max_frequency_hz=40.0).windows
    processing = processing.replace(
        record_steps={"2.mseed": own}, window_steps={window_folder(5.5): own_window}
    )

    processing.save(tmp_path / "profile.yaml")

    assert ProfileProcessing.load(tmp_path / "profile.yaml") == processing


def test_a_misspelled_step_or_setting_is_refused_by_its_name(tmp_path: Path) -> None:
    path = tmp_path / "profile.yaml"
    profile_processing("active").save(path)
    text = path.read_text(encoding="utf-8")
    misspelled = text.replace("DetrendLinear", "DetrendLiner").replace(
        "velocity_count", "velocity_counts"
    )
    path.write_text(misspelled, encoding="utf-8")

    with pytest.raises(ValueError, match=r"Invalid profile's processing") as refused:
        ProfileProcessing.load(path)

    said = str(refused.value)
    assert "DetrendLiner" in said and "DetrendLinear" in said  # the step it likely means
    assert "velocity_counts" in said


def _whitened(whitening: WhitenOnebitApodized) -> ProfileProcessing:
    """The tests' passive processing whitened by `whitening` in place of WhitenOnebit."""
    processing = profile_processing("passive")
    steps = tuple(
        whitening if isinstance(step, WhitenOnebit) else step for step in processing.windows.steps
    )
    return processing.replace(windows=processing.windows.replace(steps=steps))


# Processings that would stop a run midway, or leave a step nothing: refused before it starts,
# each with what to change (the synthetic records: 12 receivers, 0.999 s of shots and 3.999 s of
# noise at 1 kHz, no trigger in their files).
ACTIVE = profile_processing("active")
REFUSED = [
    pytest.param(
        "noise",
        ACTIVE,
        r"The 'active' processing does not fit passive profile 'noise'\. Use 'passive'\.",
        id="a mode the profile cannot run",
    ),
    pytest.param(
        "shots",
        ACTIVE.replace(windowing=WINDOWING.replace(receiver_count=13)),
        r"windowing\.receiver_count \(13 receivers\) must not exceed the 12 receivers of profile "
        r"'shots'",
        id="a window longer than the profile",
    ),
    pytest.param(
        "shots",
        ACTIVE.replace(windowing=WINDOWING.replace(min_distance_m=50.0)),
        r"No window of profile 'shots' has a valid shot: all 3 positions were skipped\. Widen "
        r"windowing\.min_distance_m and windowing\.max_distance_m",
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
        ACTIVE.replace(record_steps={"2.mseed": ACTIVE.records.without(Save)}),
        r"record_steps\[2\.mseed\]: no Save: each window reads its records' saved streams\.",
        id="a record's own steps not saved",
    ),
    pytest.param(
        "shots",
        ACTIVE.replace(record_steps={"9.mseed": ACTIVE.records}),
        r"record_steps names record 9\.mseed, which profile 'shots' does not hold\.",
        id="a record's own steps for a record the profile does not hold",
    ),
    pytest.param(
        "shots",
        ACTIVE.replace(
            record_steps={"2.mseed": with_records(ACTIVE, Shift(trigger_time_s=1.5)).records}
        ),
        r"record_steps\[2\.mseed\]: The trigger \(1\.5 s\) is past the end of record 2\.mseed",
        id="a record's own trigger past its end",
    ),
    pytest.param(
        "shots",
        ACTIVE.replace(windows=ACTIVE.windows.without(Save)),
        r"windows: no Save after a DispersionPhaseShift or a DispersionFTAN",
        id="an image not saved",
    ),
    pytest.param(
        "shots",
        ACTIVE.replace(window_steps={window_folder(5.5): ACTIVE.windows.without(Save)}),
        r"window_steps\[xmid_5\.50\]: no Save after a DispersionPhaseShift or a DispersionFTAN",
        id="a window's own image not saved",
    ),
    pytest.param(
        "shots",
        ACTIVE.replace(window_steps={window_folder(4.0): ACTIVE.windows}),
        r"window_steps names window xmid_4\.00, which the profile's windowing does not make\.",
        id="a window's own steps for a window the profile does not make",
    ),
    pytest.param(
        "shots",
        ACTIVE.replace(
            window_steps={
                window_folder(5.5): with_step(
                    ACTIVE, DispersionPhaseShift, min_frequency_hz=500.0, max_frequency_hz=600.0
                ).windows
            }
        ),
        r"window_steps\[xmid_5\.50\]: DispersionPhaseShift\.min_frequency_hz \(500 Hz\) must be "
        r"below the Nyquist frequency of profile 'shots' \(500 Hz\)",
        id="a window's own image above the Nyquist frequency",
    ),
    pytest.param(
        "noise",
        with_records(profile_processing("passive"), Mute(min_time_s=1.0)),
        r"Shift and Mute count from a shot: a passive profile has none\. Remove them\.",
        id="a passive profile muted",
    ),
    pytest.param(
        "shots",
        with_records(profile_processing("passive-active"), Shift(), Mute()),
        r"Shift and Mute keep everything: give Mute a time or a velocity, or remove them\.",
        id="a muting that keeps everything",
    ),
    pytest.param(
        "shots",
        with_records(ACTIVE, Mute(max_velocity_m_per_s=1_500.0, pulse_duration_s=0.0)),
        r"Mute\.pulse_duration_s \(0 s\) must be at least one sample of profile 'shots' "
        r"\(0\.001 s\)",
        id="a pulse under one sample",
    ),
    pytest.param(
        "shots",
        with_records(
            ACTIVE,
            Shift(trigger_time_s=0.5),
            Mute(max_velocity_m_per_s=1_500.0, pulse_duration_s=0.6),
        ),
        r"The trigger \(0\.5 s\) and Mute\.pulse_duration_s \(0\.6 s\) exceed record 1\.mseed "
        r"\(1\.00 s\)",
        id="the trigger and the pulse past the record",
    ),
    pytest.param(
        "shots",
        with_records(ACTIVE, Shift(trigger_time_s=1.5)),
        r"The trigger \(1\.5 s\) is past the end of record 1\.mseed \(1\.00 s\): nothing would be "
        r"kept",
        id="a trigger past the record",
    ),
    pytest.param(
        "shots",
        with_records(
            profile_processing("passive-active"), Shift(trigger_time_s=0.2), Mute(min_time_s=0.9)
        ),
        r"Mute\.min_time_s \(0\.9 s\) is past the end of record 1\.mseed's data once moved by its "
        r"trigger \(0\.80 s\)",
        id="a window starting after the data",
    ),
    pytest.param(
        "shots",
        with_records(ACTIVE, FilterIIR(max_frequency_hz=600.0)),
        r"FilterIIR\.max_frequency_hz \(600 Hz\) must be below the Nyquist frequency of profile "
        r"'shots' \(500 Hz\)",
        id="a filter above the Nyquist frequency",
    ),
    pytest.param(
        "shots",
        with_records(ACTIVE, FilterIIR(min_frequency_hz=480.0)),
        r"FilterIIR\.min_frequency_hz \(480 Hz\) must be below FilterIIR\.max_frequency_hz, which "
        r"defaults to 475 Hz for profile 'shots'",
        id="a filter's bottom above its derived top",
    ),
    pytest.param(
        "shots",
        with_step(
            with_records(ACTIVE, FilterIIR(min_frequency_hz=5.0, max_frequency_hz=20.0)),
            DispersionPhaseShift,
            min_frequency_hz=30.0,
        ),
        r"DispersionPhaseShift's band \(30-100 Hz\) is outside the 5-20 Hz the filtering and the "
        r"whitening keep",
        id="an image outside the filter's band",
    ),
    pytest.param(
        "shots",
        with_step(ACTIVE, DispersionPhaseShift, min_frequency_hz=500.0, max_frequency_hz=600.0),
        r"DispersionPhaseShift\.min_frequency_hz \(500 Hz\) must be below the Nyquist frequency of "
        r"profile 'shots' \(500 Hz\)",
        id="an image above the Nyquist frequency",
    ),
    pytest.param(
        "noise",
        _whitened(WhitenOnebitApodized(min_frequency_hz=600.0)),
        r"WhitenOnebitApodized\.min_frequency_hz \(600 Hz\) must be below "
        r"WhitenOnebitApodized\.max_frequency_hz, which defaults to 500 Hz for profile 'noise'",
        id="a whitening's bottom above its derived top",
    ),
    pytest.param(
        "noise",
        _whitened(
            WhitenOnebitApodized(
                min_frequency_hz=10.0, max_frequency_hz=14.0, taper_bandwidth_hz=5.0
            )
        ),
        r"WhitenOnebitApodized\.taper_bandwidth_hz \(5 Hz\) must be smaller than the band "
        r"max_frequency_hz - min_frequency_hz \(4 Hz\)",
        id="a whitening's taper wider than its band",
    ),
    pytest.param(
        "noise",
        _whitened(
            WhitenOnebitApodized(
                min_frequency_hz=10.0, max_frequency_hz=11.5, taper_bandwidth_hz=1.0
            )
        ),
        r"WhitenOnebitApodized: the band max_frequency_hz - min_frequency_hz \(1\.5 Hz\) must "
        r"span at "
        r"least 2 frequency steps of the 1 s segments \(2 Hz\)",
        id="a whitening's band under two frequency steps",
    ),
    pytest.param(
        "noise",
        with_step(profile_processing("passive"), SliceSegments, segment_step_s=2.0),
        r"SliceSegments\.segment_step_s \(2 s\) must not exceed SliceSegments\.segment_duration_s "
        r"\(1 s\)",
        id="segments further apart than they last",
    ),
    pytest.param(
        "noise",
        with_step(
            profile_processing("passive"), SliceSegments, segment_duration_s=5.0, segment_step_s=5.0
        ),
        r"SliceSegments\.segment_duration_s \(5 s\) must not exceed the shortest record of profile "
        r"'noise' \(3\.999 s\)",
        id="segments longer than the records",
    ),
    pytest.param(
        "noise",
        profile_processing("passive").replace(
            window_steps={
                window_folder(2.5): with_step(
                    profile_processing("passive"),
                    SliceSegments,
                    segment_duration_s=5.0,
                    segment_step_s=5.0,
                ).windows
            }
        ),
        r"window_steps\[xmid_2\.50\]: SliceSegments\.segment_duration_s \(5 s\) must not exceed "
        r"the shortest record of profile 'noise' \(3\.999 s\)",
        id="a window's own segments longer than the records",
    ),
]


@pytest.mark.parametrize(("profile", "processing", "said"), REFUSED)
def test_a_processing_that_would_leave_nothing_is_refused(
    records_folder: Path, profile: str, processing: ProfileProcessing, said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        check_processing(processing, read_profile(records_folder / profile))


def test_every_problem_is_said_a_line_each(records_folder: Path) -> None:
    longer = ACTIVE.replace(windowing=WINDOWING.replace(receiver_count=13))

    with pytest.raises(ValueError) as refused:
        check_processing(
            with_records(longer, FilterIIR(max_frequency_hz=600.0)),
            read_profile(records_folder / "shots"),
        )

    lines = str(refused.value).splitlines()
    assert lines[0] == "The 'active' processing does not fit profile 'shots':"
    assert lines[1].startswith("- windowing.receiver_count (13 receivers)")
    assert lines[2].startswith("- FilterIIR.max_frequency_hz (600 Hz)")
    assert len(lines) == 3


def test_a_processing_refused_writes_nothing(records_folder: Path, processing_folder: Path) -> None:
    with pytest.raises(ValueError):
        run_synthetic_profile(records_folder, processing_folder, "noise", ACTIVE)

    assert not processing_folder.exists()


@pytest.mark.parametrize(
    ("profile", "mode"), [("shots", "active"), ("shots", "passive-active"), ("noise", "passive")]
)
def test_every_mode_runs_into_pacs_layout(
    records_folder: Path, processing_folder: Path, profile: str, mode: str
) -> None:
    processing = profile_processing(mode)

    manifest = run_synthetic_profile(records_folder, processing_folder, profile, processing)

    assert manifest.processing == processing
    assert set(manifest.versions) == {"sigpipe"}
    # Its inputs by name and content: every record, then the position files.
    names = [one.name for one in manifest.inputs]
    assert names[: len(manifest.records)] == [record.name for record in manifest.records]
    assert set(names[len(manifest.records) :]) <= {
        "receiver_positions.yaml",
        "source_positions.yaml",
    }
    first = records_folder / profile / manifest.inputs[0].name
    assert manifest.inputs[0].sha256 == hashlib.sha256(first.read_bytes()).hexdigest()
    assert manifest.inputs[0].bytes == first.stat().st_size
    assert [window.status for window in manifest.windows] == ["succeeded"] * 3
    assert [window.xmid_m for window in manifest.windows] == [2.5, 5.5, 8.5]
    assert manifest.position_count == 3
    folder = find_run(manifest.run_id, processing_folder)
    assert folder == processing_folder / profile / manifest.run_id
    assert load_manifest(manifest.run_id, processing_folder) == manifest
    for window in manifest.windows:
        assert (folder / window.folder / "DispersionImage_0000.hdf5").exists()
        # Each final step's figure: the image, and the stacked correlations it is made of with
        # their spectra (and the spectra's data); a passive window's fk segment selection.
        figures = {path.name for path in (folder / window.folder).glob("*.png")}
        assert all(name.startswith(WINDOW_FIGURE_PREFIXES) for name in figures)
        assert "DispersionImage_0000.png" in figures
        assert ("Stream_0000.png" in figures) == (mode != "active")
        assert ("TraceSpectra_0000.png" in figures) == (mode != "active")
        spectra_path = folder / window.folder / SPECTRA_FILE
        assert spectra_path.exists() == (mode != "active")
        if spectra_path.exists():
            spectra = TraceSpectra.load(spectra_path)
            assert spectra.amplitudes.max() == 1.0 and spectra.min_frequency_hz is None
        assert ("Selection_0000.png" in figures) == (mode == "passive")
    assert not list(folder.rglob(".partial"))  # every task's outputs moved into place
    for record in manifest.records:
        assert (folder / record.folder / STREAM_FILE).exists()
        assert (folder / record.folder / "Stream_0000.png").exists()


def test_a_passive_run_with_the_fk_selection_draws_every_segments_score(
    records_folder: Path, processing_folder: Path
) -> None:
    selecting = with_step(profile_processing("passive"), SelectionFK, threshold=0.0)

    manifest = run_synthetic_profile(records_folder, processing_folder, "noise", selecting)

    folder = find_run(manifest.run_id, processing_folder)
    assert [window.status for window in manifest.windows] == ["succeeded"] * 3
    assert all((folder / one.folder / "Selection_0000.png").exists() for one in manifest.windows)
    # And its data, for Visualization: each segment's ratio and whether it was kept, counted.
    for window in manifest.windows:
        scores = load_selection(folder / window.folder)
        assert scores is not None and scores.threshold == 0.0
        assert scores.segment_count == len(scores.ratios) == len(scores.kept) > 0
        assert scores.kept_count == sum(scores.kept) and scores.kept_fraction is not None
        assert 0 < scores.kept_fraction <= 1
        assert scores.flipped_count == sum(
            1 for ratio, kept in zip(scores.ratios, scores.kept, strict=True) if kept and ratio > 0
        )


def test_a_window_that_fails_says_why_and_the_run_goes_on(
    records_folder: Path, processing_folder: Path
) -> None:
    keeping_none = with_step(profile_processing("passive"), SelectionFK, threshold=1.0)

    manifest = run_synthetic_profile(records_folder, processing_folder, "noise", keeping_none)

    folder = find_run(manifest.run_id, processing_folder)
    assert [window.status for window in manifest.windows] == ["failed"] * 3
    for window in manifest.windows:
        assert window.error is not None and "Lower its threshold." in window.error
        # A refusal of the settings (NoSegmentSelected, a ValueError), said so by its catcher.
        assert window.refused
        assert "Lower its threshold." in (folder / window.folder / ERROR_LOG_FILE).read_text()
    assert [record.status for record in manifest.records] == ["succeeded"]
    assert load_manifest(manifest.run_id, processing_folder) == manifest


def test_a_record_that_fails_fails_its_windows_and_the_run_goes_on(
    records_folder: Path, tmp_path: Path
) -> None:
    shutil.copytree(records_folder / "shots", tmp_path / "shots")
    profile = read_profile(tmp_path / "shots")
    (tmp_path / "shots" / "2.mseed").write_bytes(b"no longer a record")  # since it was read

    manifest = run_profile(
        ACTIVE, profile, tmp_path / "shots", tmp_path / "processing" / "shots", workers=2
    )

    statuses = {record.name: record.status for record in manifest.records}
    assert statuses == {"1.mseed": "succeeded", "2.mseed": "failed"}
    (failed,) = [record for record in manifest.records if record.status == "failed"]
    folder = find_run(manifest.run_id, tmp_path / "processing")
    assert failed.error is not None and (folder / failed.folder / ERROR_LOG_FILE).exists()
    # Every window shot from both ends: each fails with its record, saying which.
    assert [window.status for window in manifest.windows] == ["failed"] * 3
    for window in manifest.windows:
        assert window.error is not None
        assert window.error.startswith("record 2.mseed failed preprocessing: ")


def test_a_record_runs_its_own_steps_and_is_measured_by_them(
    records_folder: Path, processing_folder: Path
) -> None:
    folder = records_folder / "shots"
    profile = read_profile(folder)
    own = with_records(
        ACTIVE, Shift(trigger_time_s=0.01), Mute(min_velocity_m_per_s=200.0, pulse_duration_s=0.1)
    ).records
    processing = ACTIVE.replace(record_steps={"2.mseed": own})

    manifest = run_synthetic_profile(records_folder, processing_folder, "shots", processing)

    assert manifest.processing == processing
    run_folder = find_run(manifest.run_id, processing_folder)
    for record in profile.records:
        steps = own if record.name == "2.mseed" else ACTIVE.records
        (expected,) = steps.without(Save, Plot).run([read_record(folder, profile, record)])
        unit = record_folder(run_folder / RECORDS_FOLDER, record.name)
        np.testing.assert_allclose(Stream.load(unit / STREAM_FILE).amplitudes, expected.amplitudes)
        # Measured by its own steps: a muted record's noise before its muting, kept beside it.
        assert (unit / UNMUTED_FILE).exists() == (record.name == "2.mseed")
    assert [window.status for window in manifest.windows] == ["succeeded"] * 3


def test_a_window_runs_its_own_steps_and_is_measured_by_them(
    records_folder: Path, processing_folder: Path
) -> None:
    passive = profile_processing("passive")
    own = with_step(passive, DispersionPhaseShift, min_frequency_hz=5.0, max_frequency_hz=30.0)
    processing = passive.replace(window_steps={window_folder(5.5): own.windows})

    manifest = run_synthetic_profile(records_folder, processing_folder, "noise", processing)

    assert manifest.processing == processing
    assert [window.status for window in manifest.windows] == ["succeeded"] * 3
    run_folder = find_run(manifest.run_id, processing_folder)
    for window in manifest.windows:
        folder = run_folder / window.folder
        frequencies_hz = load_image(folder).frequencies_hz
        margin_hz = float(np.diff(frequencies_hz)[0])  # the image's bins nearest the band's bounds
        stacks = window_stacks(folder)
        assert stacks
        imaged_tops_hz = [
            band_hz[1]
            for stacked in stacks
            if (band_hz := SignalReport.load(report_path(stacked)).imaged_band_hz) is not None
        ]
        assert imaged_tops_hz
        if window.folder == window_folder(5.5):
            # Its image in its own band, and its stacks measured in it.
            assert frequencies_hz.min() >= 5.0 - margin_hz
            assert frequencies_hz.max() <= 30.0 + margin_hz
            assert max(imaged_tops_hz) <= 30.0 + margin_hz
        else:
            assert frequencies_hz.max() > 30.0 + margin_hz
            assert max(imaged_tops_hz) > 30.0 + margin_hz


def test_a_shift_left_to_none_takes_each_records_own_trigger(records_folder: Path) -> None:
    folder = records_folder / "shots"
    profile = read_profile(folder)
    record = profile.records[0].replace(trigger_time_s=0.02)  # as its file would say
    muting = with_records(ACTIVE, Shift(), Mute(max_velocity_m_per_s=1_500.0))

    # Read as the profile reads it: its trigger the profile's (its MiniSEED file says none).
    raw = read_record(folder, profile, record)
    assert raw.trigger_time_s == 0.02
    assert read_record(folder, profile, profile.records[0]).trigger_time_s is None
    (own,) = muting.records.without(Save, Plot).run([raw])
    given_own = with_step(muting, Shift, trigger_time_s=0.02).records.without(Save, Plot)
    np.testing.assert_array_equal(own.amplitudes, given_own.run([raw])[0].amplitudes)
    assert trigger_shift(muting.records, record) == pytest.approx(0.02)
    # A trigger time given wins; without a Shift, the record as recorded.
    given = with_step(muting, Shift, trigger_time_s=0.005)
    assert trigger_shift(given.records, record) == pytest.approx(0.005)
    assert trigger_shift(ACTIVE.records, record) == 0.0


def test_a_muting_keeps_everything_with_no_bound_and_no_record_moved(records_folder: Path) -> None:
    records = read_profile(records_folder / "shots").records  # their files say no trigger
    moved = (records[0].replace(trigger_time_s=0.02), *records[1:])  # as its file would say

    def keeps(steps: tuple[Step, ...], of: tuple[Record, ...] = records) -> bool:
        return muting_keeps_everything(with_records(ACTIVE, *steps).records, of)

    # As check_processing refuses it: no time nor velocity to mute by, no record moved by its
    # trigger.
    assert keeps((Shift(), Mute()))
    assert keeps((Mute(),)) and keeps((Shift(),))
    assert not keeps((Shift(), Mute(max_velocity_m_per_s=1_500.0)))
    assert not keeps((Shift(trigger_time_s=0.01), Mute()))
    assert not keeps((Shift(), Mute()), moved)
    # No Shift nor Mute: nothing to refuse.
    assert not keeps(())


def test_a_muted_record_is_measured_as_it_was_before_its_muting(
    records_folder: Path, tmp_path: Path
) -> None:
    profile = read_profile(records_folder / "shots")
    record = profile.records[0].replace(trigger_time_s=0.02)  # as its file said
    folder = records_folder / "shots"
    muting = with_records(
        ACTIVE, Shift(), Mute(min_velocity_m_per_s=200.0, max_velocity_m_per_s=1_500.0)
    )
    raw = read_record(folder, profile, record)

    save_before_muting(muting.records, raw, tmp_path)
    found = record_before_muting(muting, record, tmp_path)

    # Neither its trigger shifted (part of the muting) nor muted: as recorded, detrended.
    assert found is not None
    stream, shot = found
    (as_recorded,) = ACTIVE.records.without(Save, Plot).run([raw])
    np.testing.assert_allclose(stream.amplitudes, as_recorded.amplitudes)
    # Its shot where the muting's shift puts the time origin; given a trigger, there; not
    # muted, where its file says. Not muted, its processed record is the same: none made again.
    assert shot == pytest.approx(0.02)
    given = with_step(muting, Shift, trigger_time_s=0.005)
    assert shot_time(given.records, record) == pytest.approx(0.005)
    assert shot_time(ACTIVE.records, record) == pytest.approx(0.02)
    assert record_before_muting(ACTIVE, record, tmp_path) is None
    save_before_muting(ACTIVE.records, raw, tmp_path / "not muted")
    assert not (tmp_path / "not muted").exists()


def test_a_record_is_read_as_the_profile_reads_it(records_folder: Path) -> None:
    shots = read_profile(records_folder / "shots")
    noise = read_profile(records_folder / "noise")

    shot = read_record(records_folder / "shots", shots, shots.records[0])
    ambient = read_record(records_folder / "noise", noise, noise.records[0])

    # Every receiver of the profile, its shot the record's; a passive record's the first
    # receiver, standing in.
    assert known_acquisition(shot.acquisition).receivers == shots.receivers
    assert known_acquisition(shot.acquisition).source == shots.records[0].source
    assert known_acquisition(ambient.acquisition).source == noise.receivers[0]
    expected = read_stream(
        records_folder / "shots", shots, shots.records[0], known_acquisition(shot.acquisition)
    )
    assert shot.model_dump_json() == expected.model_dump_json()


def test_a_run_from_before_its_profile_processing_is_refused_by_its_preset(
    records_folder: Path, processing_folder: Path
) -> None:
    # Such a run is converted by the script for people (upgrade-runs): sigpipe reads no older
    # form of a run.
    manifest = run_synthetic_profile(records_folder, processing_folder, "shots", ACTIVE)
    path = find_run(manifest.run_id, processing_folder) / MANIFEST_FILE
    older = json.loads(path.read_text(encoding="utf-8"))
    windowing = older.pop("processing")["windowing"]
    older["preset"] = {"mode": "active", "windowing": windowing, "dispersion": {"method": "phase"}}
    path.write_text(json.dumps(older), encoding="utf-8")

    with pytest.raises(ValidationError, match="preset"):
        RunManifest.model_validate_json(path.read_bytes())
    with pytest.raises(ValueError, match="preset"):
        load_manifest(manifest.run_id, processing_folder)


def test_a_windows_steps_in_memory_make_the_image_the_run_saved(
    records_folder: Path, processing_folder: Path
) -> None:
    processing = profile_processing("passive-active")
    manifest = run_synthetic_profile(records_folder, processing_folder, "shots", processing)
    run = find_run(manifest.run_id, processing_folder)
    folder = run / manifest.windows[0].folder
    window = Window.load(folder / WINDOW_FILE)
    streams = {
        name: Stream.load(record_folder(run / RECORDS_FOLDER, name) / STREAM_FILE)
        for name in window.records
    }

    (image,) = processing.windows.without(Save, Plot).run(window_records(window, streams))

    saved = load_image(folder)
    np.testing.assert_array_equal(image.energies, saved.energies)
    np.testing.assert_array_equal(image.frequencies_hz, saved.frequencies_hz)
    assert image.acquisition == saved.acquisition


def test_a_stopped_run_keeps_the_windows_that_finished_and_nothing_half_written(
    records_folder: Path, tmp_path: Path
) -> None:
    processing_folder = tmp_path / "processing"
    stop = threading.Event()

    # Stopped as the first window finishes: with one worker, the next is killed or never starts.
    with pytest.raises(Stopped) as stopped:
        run_synthetic_profile(
            records_folder,
            processing_folder,
            "shots",
            ACTIVE.replace(windowing=WINDOWING.replace(receiver_step=1)),
            workers=1,
            on_progress=lambda done, _: stop.set() if done >= 1 else None,
            stop=stop,
        )

    manifest = stopped.value.kept
    assert isinstance(manifest, RunManifest) and manifest.ended == "stopped"
    assert load_manifest(manifest.run_id, processing_folder) == manifest
    folder = find_run(manifest.run_id, processing_folder)
    kept = {window.folder for window in manifest.windows}
    assert 1 <= len(kept) < manifest.position_count
    assert {path.name for path in folder.glob("xmid_*")} == kept  # the others undone
    assert not list(folder.rglob(".partial"))
    assert all((folder / name / "DispersionImage_0000.hdf5").exists() for name in kept)


def test_a_run_is_being_computed_while_its_runner_holds_its_lock(
    records_folder: Path, tmp_path: Path
) -> None:
    processing_folder = tmp_path / "processing"
    seen: list[tuple[bool, str]] = []
    listed: list[list[str]] = []

    def on_progress(_done: int, _total: int) -> None:
        (run_folder,) = (processing_folder / "shots").iterdir()
        listed.append(list_runs(processing_folder))  # listed while it is computed
        # A writer sharing the run's lock (as PAC's pages do) is refused meanwhile, its holder
        # named in it.
        with (run_folder / RUN_LOCK).open("a+", encoding="utf-8") as lock:
            with pytest.raises(BlockingIOError):
                lock_file(lock, shared=True, wait=False)
            lock.seek(0)
            seen.append((being_computed(run_folder), lock.read()))

    manifest = run_synthetic_profile(
        records_folder, processing_folder, "shots", ACTIVE, on_progress=on_progress
    )

    assert seen and all(computed and holder == RUNNER for computed, holder in seen)
    assert all(runs == [f"shots/{manifest.run_id}"] for runs in listed)
    run_folder = find_run(manifest.run_id, processing_folder)
    assert manifest.ended == "completed" and manifest.error is None
    assert not being_computed(run_folder)  # its lock let go, as a killed runner's is


def test_a_run_another_holds_is_waited_for_or_refused_at_once(tmp_path: Path) -> None:
    run_folder = tmp_path / "run"
    run_folder.mkdir()
    # A writer sharing the run's lock, as PAC's pages and jobs do.
    with (run_folder / RUN_LOCK).open("a+", encoding="utf-8") as shared:
        lock_file(shared, shared=True)
        with pytest.raises(BlockingIOError), computing(run_folder, wait=False):
            pass
        assert not being_computed(run_folder)  # left as it was
        held: list[bool] = []
        holding = threading.Thread(target=lambda: _computed(run_folder, held))
        holding.start()
        holding.join(0.2)
        assert holding.is_alive() and not held  # waited for
        unlock_file(shared)
    holding.join(5)
    assert held == [True]


def _computed(run_folder: Path, held: list[bool]) -> None:
    with computing(run_folder):
        held.append(being_computed(run_folder))


def test_a_runs_manifest_grows_as_its_windows_finish_ended_none_until_it_ends(
    records_folder: Path, tmp_path: Path
) -> None:
    processing_folder = tmp_path / "processing"
    read: list[tuple[RunManifest, bool]] = []

    def on_progress(_done: int, _total: int) -> None:
        (run_folder,) = (processing_folder / "shots").iterdir()
        read.append((RunManifest.load(run_folder / MANIFEST_FILE), being_computed(run_folder)))

    # One worker: read as its windows start, then as each finishes, the next one running.
    manifest = run_synthetic_profile(
        records_folder, processing_folder, "shots", ACTIVE, workers=1, on_progress=on_progress
    )

    assert [len(one.windows) for one, _ in read] == list(range(len(manifest.windows) + 1))
    (first,) = read[1][0].windows
    assert first in manifest.windows and first.status == "succeeded"
    assert all(one.records == manifest.records for one, _ in read)  # its records done first
    assert all(one.ended is None and one.finished_at is None and computed for one, computed in read)
    assert manifest.ended == "completed" and manifest.finished_at is not None


# A profile run in a process of its own, which says when its first window finished and waits there
# to be killed: its records' folder, its processing's file and its runs' folder its arguments.
KILLED_RUN = """
import sys
import time
from pathlib import Path

from sigpipe.applications.profile.processing import ProfileProcessing
from sigpipe.applications.profile.runner import run_profile
from sigpipe.io.profile_folder import read_profile


def wait_to_be_killed(done: int, _total: int) -> None:
    if done >= 1:
        print("a window finished", flush=True)
        time.sleep(600)


records_folder, processing_file, runs_folder = (Path(one) for one in sys.argv[1:])
run_profile(
    ProfileProcessing.load(processing_file),
    read_profile(records_folder),
    records_folder,
    runs_folder,
    workers=1,
    on_progress=wait_to_be_killed,
)
"""


def test_a_run_whose_process_was_killed_is_listed_with_the_windows_that_finished(
    records_folder: Path, tmp_path: Path
) -> None:
    processing_folder = tmp_path / "processing"
    processing_file = tmp_path / "processing.json"
    ACTIVE.replace(windowing=WINDOWING.replace(receiver_step=1)).save(processing_file)
    arguments = (records_folder / "shots", processing_file, processing_folder / "shots")
    # Its own session: the runner and its workers one group, killed together; its own temporary
    # folder, removed here: killed, its workers' server cannot remove what it made there.
    with (
        tempfile.TemporaryDirectory() as temporary_folder,
        subprocess.Popen(
            [sys.executable, "-c", KILLED_RUN, *map(str, arguments)],
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
            env=os.environ | {"TMPDIR": temporary_folder},
        ) as runner,
    ):
        # Killed after a while whatever it says, should its first window never finish.
        deadline = threading.Timer(300, os.killpg, (runner.pid, signal.SIGKILL))
        deadline.start()
        try:
            said = runner.stdout.readline() if runner.stdout is not None else ""
        finally:
            deadline.cancel()
            os.killpg(runner.pid, signal.SIGKILL)  # without a word: no end written, no lock let go

    assert said == "a window finished\n"
    (folder,) = (processing_folder / "shots").iterdir()
    manifest = RunManifest.load(folder / MANIFEST_FILE)
    assert list_runs(processing_folder) == [f"shots/{manifest.run_id}"]
    assert manifest.ended is None and manifest.finished_at is None and not being_computed(folder)
    assert manifest.windows and all(
        (folder / window.folder / IMAGE_FILE).exists() for window in manifest.windows
    )


def test_a_failed_run_keeps_the_windows_that_finished_and_says_why(
    records_folder: Path, tmp_path: Path
) -> None:
    processing_folder = tmp_path / "processing"

    def failing(done: int, _total: int) -> None:
        if done >= 1:
            raise OSError("No space left on device")

    # Failed as the first window finishes: with one worker, the next is killed or never starts.
    with pytest.raises(OSError, match="No space left"):
        run_synthetic_profile(
            records_folder,
            processing_folder,
            "shots",
            ACTIVE.replace(windowing=WINDOWING.replace(receiver_step=1)),
            workers=1,
            on_progress=failing,
        )

    (folder,) = (processing_folder / "shots").iterdir()
    manifest = RunManifest.load(folder / MANIFEST_FILE)
    assert manifest.ended == "failed" and manifest.error == "OSError: No space left on device"
    assert "OSError" in (folder / ERROR_LOG_FILE).read_text(encoding="utf-8")
    kept = {window.folder for window in manifest.windows}
    assert 1 <= len(kept) < manifest.position_count
    assert {path.name for path in folder.glob("xmid_*")} == kept  # the others undone
    assert not list(folder.rglob(".partial")) and not being_computed(folder)


@pytest.mark.parametrize("stage", ["records", "windows"])
def test_a_run_that_fails_before_any_window_finished_leaves_nothing(
    records_folder: Path, processing_folder: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    def failing(*_arguments: object, **_keywords: object) -> None:
        raise OSError("No space left on device")

    # In the records' stage, or as the windows' loop starts.
    if stage == "records":
        monkeypatch.setattr("sigpipe.applications.profile.runner.preprocess_records", failing)

    # Its error raised, as a stopped run's nothing kept: no empty run to open.
    with pytest.raises(OSError, match="No space left"):
        run_synthetic_profile(
            records_folder,
            processing_folder,
            "shots",
            ACTIVE,
            workers=1,
            on_progress=failing if stage == "windows" else None,
        )

    assert not list(processing_folder.glob("shots/*"))


def test_a_run_stopped_before_any_window_leaves_nothing(
    records_folder: Path, processing_folder: Path
) -> None:
    stop = threading.Event()
    stop.set()

    with pytest.raises(Stopped) as stopped:
        run_synthetic_profile(records_folder, processing_folder, "shots", ACTIVE, stop=stop)

    assert stopped.value.kept is None
    assert not list(processing_folder.glob("shots/*"))


def test_a_run_stopped_before_a_window_finished_leaves_nothing(
    records_folder: Path, processing_folder: Path
) -> None:
    stop = threading.Event()

    # Stopped as its windows start: none finished, nothing to keep.
    with pytest.raises(Stopped) as stopped:
        run_synthetic_profile(
            records_folder,
            processing_folder,
            "shots",
            ACTIVE,
            on_progress=lambda _, __: stop.set(),
            stop=stop,
        )

    assert stopped.value.kept is None
    assert not list(processing_folder.glob("shots/*"))


def test_records_stopped_are_undone(records_folder: Path, tmp_path: Path) -> None:
    profile = read_profile(records_folder / "shots")
    run_folder = tmp_path / "run"
    run_folder.mkdir()
    stop = threading.Event()
    stop.set()

    with pytest.raises(Stopped) as stopped:
        preprocess_records(ACTIVE, profile, records_folder / "shots", run_folder, 2, stop=stop)

    assert stopped.value.kept == ()
    assert not list((run_folder / RECORDS_FOLDER).iterdir())


def test_unknown_runs_are_refused(processing_folder: Path) -> None:
    for run_id in ("20260923-000000-0000", "../shots", "*"):
        with pytest.raises(RunError, match="Unknown run"):
            find_run(run_id, processing_folder)


def test_the_shots_wave_is_picked_and_inverted_into_a_section(
    records_folder: Path, processing_folder: Path, tmp_path: Path
) -> None:
    manifest = run_synthetic_profile(records_folder, processing_folder, "shots", ACTIVE)
    folder = find_run(manifest.run_id, processing_folder)
    units = [window.folder for window in manifest.windows[:2]]
    for unit in units:
        image = load_image(folder / unit)
        picked = pick_modes(image, Picking())
        assert picked is not None
        (mode_0,) = picked.curves
        # The wave moves out at 200 m/s at every frequency: the pick finds it.
        assert np.median(mode_0.velocities_m_per_s) == pytest.approx(200.0, rel=0.1)
        save_pick(folder / unit, image, mode_0)

    # A layer 1 to 5 m thick over the half-space, each Vs 100 to 400 m/s; two short chains.
    prior = FixedLayers(
        layers=(
            LayerPrior(max_shear_velocity_m_per_s=400.0, max_thickness_m=5.0),
            LayerPrior(
                max_shear_velocity_m_per_s=400.0, min_thickness_m=None, max_thickness_m=None
            ),
        )
    )
    for unit in units:
        result = invert_window(
            folder / unit, prior, Sampling(iteration_count=1_000, chain_count=2), (0,)
        )
        assert 100 <= result.models["median"].shear_velocities_m_per_s[0] <= 400
        # One file the inversion, its report, its chains and its figures beside it: no other.
        assert _inversion_files(folder / unit) == INVERSION_FILES
        saved = load_result(folder / unit)
        assert saved is not None and saved.model_dump_json() == result.model_dump_json()
        # What the chains ran with, beside the models: each chain's acceptance, each value's
        # typical move.
        assert isinstance(saved.prior, FixedLayers) and len(saved.acceptance_fractions) == 2
        assert set(saved.step_sizes) == {
            "shear_velocity_m_per_s_of_layer_1",
            "shear_velocity_m_per_s_of_layer_2",
            "thickness_m_of_layer_1",
        }
        # The kept models' curves at the picked frequencies, as the density figure's band: their
        # 10th, 50th and 90th percentiles, for PAC's plot.
        (observed,) = saved.observed_curves
        (spread,) = saved.dispersion_spreads
        np.testing.assert_array_equal(spread.frequencies_hz, observed.frequencies_hz)
        assert (spread.low_velocities_m_per_s <= spread.median_velocities_m_per_s).all()
        assert (spread.median_velocities_m_per_s <= spread.high_velocities_m_per_s).all()
        # The kept models' shear velocities at each depth as the same percentiles, down to the
        # models' bottom, for PAC's profile band and section, and the depth informed read from it.
        shear_velocities_m_per_s = saved.shear_velocity_spread
        assert shear_velocities_m_per_s.depths_m[0] == pytest.approx(0.025)
        assert shear_velocities_m_per_s.depths_m[-1] < saved.prior.bottom_depth_m
        low_m_per_s, median_m_per_s, high_m_per_s = (
            shear_velocities_m_per_s.low_shear_velocities_m_per_s,
            shear_velocities_m_per_s.median_shear_velocities_m_per_s,
            shear_velocities_m_per_s.high_shear_velocities_m_per_s,
        )
        assert (low_m_per_s <= median_m_per_s).all() and (median_m_per_s <= high_m_per_s).all()
        # Its report beside it: the inversion measured as it ran, at sigpipe's limits; the
        # chains' agreement on Vs at the depths the curve resolves.
        assert reported(folder / unit / RESULT_FILE)
        report = ModelReport.load(report_path(folder / unit / RESULT_FILE))
        assert report.model_dump_json() == _model_report(folder / unit).model_dump_json()
        measures = report.inversion
        assert measures.watched_series and set(measures.watched_series) <= set(measures.rhats)
        assert {
            "shear_velocity_m_per_s_of_layer_1",
            "shear_velocity_m_per_s_of_layer_2",
            "thickness_m_of_layer_1",
            "noise_factor",
        } <= set(measures.rhats)

    # The data choosing the layers: the bounds left out found from the curve, saved as run.
    free, sampling = FreeLayers(), Sampling(iteration_count=1_500, chain_count=2)
    invert_window(folder / units[0], free, sampling, (0,))
    saved = load_result(folder / units[0])
    assert saved is not None
    ran = saved.prior
    assert isinstance(ran, FreeLayers) and ran.max_depth_m is not None
    # How its chains moved, saved with it: each move's step and acceptance, the exchanges.
    assert {"shear_velocity", "noise_factor"} <= set(saved.step_sizes)
    assert {"birth", "death"} <= set(saved.move_acceptance_fractions)
    assert saved.exchange_fraction is not None
    assert reported(folder / units[0] / RESULT_FILE)
    report = ModelReport.load(report_path(folder / units[0] / RESULT_FILE))
    assert report.model_dump_json() == _model_report(folder / units[0]).model_dump_json()
    measures = report.inversion
    assert {
        "layer_count",
        "shear_velocity_m_per_s_of_top_layer",
        "shear_velocity_m_per_s_of_half_space",
        "depth_m_of_deepest_interface",
    } <= {fraction.parameter for fraction in measures.bound_fractions}
    assert measures.max_depth_m == ran.bottom_depth_m
    assert {"layer_count", "noise_factor"} <= set(measures.rhats)
    # Its figures, drawn from its result, its saved measures and chains, again as they were.
    figures = [
        folder / units[0] / name
        for name in (IMAGE_FIGURE, WINDOW_FIGURE, MARGINALS_FIGURE, CHAINS_FIGURE)
    ]
    assert all(figure.exists() for figure in figures)
    for figure in figures:
        figure.unlink()
    saved_chains = load_chains(folder / units[0])
    assert saved_chains is not None
    draw_figures(folder / units[0], saved, measures, saved_chains)
    assert all(figure.exists() and figure.stat().st_size > 10_000 for figure in figures)
    # Without its measures and chains (a window not measured: no mode 0 picked), the window's and
    # the chains' figures are not drawn: nothing is measured again, nothing said unmeasured.
    for figure in figures:
        figure.unlink()
    draw_figures(folder / units[0], saved, None, None)
    assert [figure.exists() for figure in figures] == [True, False, True, False]
    # In two steps around its chains, as a profile's scheduler runs them: the window's parts pickled
    # to the workers, its chains run apart, in any order, then its files made of their outputs.
    # The inversion invert_window makes for the same seed, and the same files.
    one_call, two_steps = tmp_path / "one_call", tmp_path / "two_steps"
    expected = invert_window(
        folder / units[0], free, sampling, (0,), staging_folder=one_call, seed=4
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

    # The profile at a glance, from each window's measures (its products: test_profile_products.py).
    assert save_profile_summary(folder, units) == folder / PROFILE_SUMMARY_FIGURE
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


def test_a_profile_given_relative_folders_runs_as_given_absolute_ones(
    records_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its workers start in the run's folder (start_worker): folders given relative to where the
    # caller stands are read from there all the same.
    monkeypatch.chdir(tmp_path)
    profile_folder = Path(os.path.relpath(records_folder / "shots", tmp_path))

    manifest = run_profile(
        ACTIVE, read_profile(records_folder / "shots"), profile_folder, Path("runs"), workers=2
    )

    assert manifest.records and all(one.status == "succeeded" for one in manifest.records)
    assert manifest.windows and all(one.status == "succeeded" for one in manifest.windows)


def test_records_given_relative_folders_are_processed_as_given_absolute_ones(
    records_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its workers start in the run's folder (start_worker): folders given relative to where the
    # caller stands are read from there all the same.
    monkeypatch.chdir(tmp_path)
    profile_folder = Path(os.path.relpath(records_folder / "shots", tmp_path))
    Path("run").mkdir()

    outcomes = preprocess_records(
        ACTIVE, read_profile(records_folder / "shots"), profile_folder, Path("run"), workers=2
    )

    assert outcomes and all(one.status == "succeeded" for one in outcomes)


def test_windows_given_a_relative_run_folder_are_processed_as_given_an_absolute_one(
    records_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its workers start in the run's folder (start_worker): the run's folder given relative to
    # where the caller stands is read from there all the same.
    profile = read_profile(records_folder / "shots")
    records = preprocess_records(ACTIVE, profile, records_folder / "shots", tmp_path / "run", 2)
    monkeypatch.chdir(tmp_path)

    outcomes = process_windows(
        ACTIVE, profile, build_windows(profile, ACTIVE.windowing), records, Path("run"), 2
    )

    assert outcomes and all(one.status == "succeeded" for one in outcomes)


def test_a_profile_is_processed_in_its_kinds_modes_its_own_first() -> None:
    assert MODES[ProfileKind.ACTIVE] == (ProcessingMode.ACTIVE, ProcessingMode.PASSIVE_ACTIVE)
    assert MODES[ProfileKind.PASSIVE] == (ProcessingMode.PASSIVE,)
