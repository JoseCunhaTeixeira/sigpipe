"""A line's units measured as they are made, each one's report beside it: its records' (their
measures, their usable band, each trace's SNR before its muting, the line's reach) and their
spectra, its windows' images and correlations; a run from before measured again."""

from pathlib import Path

import numpy as np
import pytest
from synthetic import N_RECEIVERS, SPACING

from sigpipe.algorithms.measures.image import measure_image
from sigpipe.algorithms.measures.signal import line_reach, measure_signal, selection_measures
from sigpipe.algorithms.measures.traces import trace_snrs
from sigpipe.algorithms.picking.tracking.modes import pick_modes
from sigpipe.algorithms.presets import make_preset, resolve_preset, stage_kwargs
from sigpipe.base.workspace import Folders
from sigpipe.dataio.dispersion.picks import save_curves, save_pick
from sigpipe.dataio.inversion.files import RESULT_FILE, load_result
from sigpipe.dataio.inversion.measuring import save_model_report
from sigpipe.dataio.inversion.window import invert_window
from sigpipe.dataio.profile import load_profile
from sigpipe.dataio.run import find_run, load_image
from sigpipe.dataio.run.finding import IMAGE_FILE
from sigpipe.dataio.run.reports import report_path, reported
from sigpipe.dataio.selection_plotting import load_selection
from sigpipe.dataio.signal_plotting import load_spectra
from sigpipe.objects.inversion import FixedLayers, LayerPrior, Sampling
from sigpipe.objects.limits import ImageLimits, SignalLimits
from sigpipe.objects.picking import Picking
from sigpipe.objects.report import ImageReport, SignalReport
from sigpipe.objects.stream import Stream
from sigpipe.objects.window import Window
from sigpipe.runs import run_processing
from sigpipe.runs.measuring import (
    before_muting,
    measure_records,
    measure_run,
    record_reports,
    unmeasured,
)
from sigpipe.runs.processing import preprocess_records
from sigpipe.transformers.composites import PREPROCESSED, unmuted_record

WINDOWS = {"windowing": {"length": 6, "step": 3}}
MUTED = {"muting": {"method": "mute", "min_velocity": 150.0, "max_velocity": 1_500.0}}
LIMITS = SignalLimits()
# A layer 1 to 5 m thick over the half-space, each Vs 100 to 400 m/s; two short chains.
PRIOR = FixedLayers(
    layers=(
        LayerPrior(max_shear_velocity=400.0, max_thickness=5.0),
        LayerPrior(max_shear_velocity=400.0, min_thickness=None, max_thickness=None),
    )
)
SAMPLING = Sampling(iteration_count=1_000, chain_count=2)


def test_an_active_lines_records_hold_their_reports_as_they_are_made(
    workspace: Folders, tmp_path: Path
) -> None:
    profile = load_profile("shots", workspace)
    preset = resolve_preset(make_preset("active", WINDOWS), profile)
    run_folder = tmp_path / "run"

    records = preprocess_records(preset, profile, workspace.input_dir, run_folder, 2)
    reports = record_reports(run_folder, records)

    assert set(reports) == {"1.mseed", "2.mseed"}
    # The line's reach, from every trace's SNR (one definition, on the reports' own SNRs).
    reach = line_reach(
        [
            (one.trace_distances, one.trace_snrs_db)
            for one in reports.values()
            if one.trace_distances is not None and one.trace_snrs_db is not None
        ],
        LIMITS,
        (N_RECEIVERS - 1) * SPACING,
    )
    dispersion = stage_kwargs(preset, "dispersion")
    band = dispersion["min_frequency"], dispersion["max_frequency"]
    for record in records:
        path = run_folder / record.folder / PREPROCESSED
        stream = Stream.load(path)
        report = reports[record.name]
        assert report.reach == reach
        # Each record measured as sigpipe measures a shot, within the line's reach, its SNR in
        # the band its images use; its traces' SNRs as trace_snrs gives them.
        expected = measure_signal(
            stream,
            LIMITS,
            source="shot",
            reach=reach,
            spectra=True,
            image_band=band,
            shot_time=0.0,
        )
        assert report.model_dump_json(
            include={"measures", "usable_band"}
        ) == expected.model_dump_json(include={"measures", "usable_band"})
        found = trace_snrs(
            stream,
            LIMITS.min_group_velocity,
            LIMITS.max_group_velocity,
            LIMITS.window_padding,
            shot_time=0.0,
        )
        assert found is not None
        assert report.trace_distances is not None and report.trace_snrs_db is not None
        assert np.array_equal(report.trace_distances, found[0])
        assert np.allclose(report.trace_snrs_db, found[1])
        # Its spectra beside it, its usable band drawn.
        spectra = load_spectra(path.parent)
        assert spectra is not None and spectra.band == report.usable_band

    # A failed record has none.
    failed = (records[0].replace(status="failed"), *records[1:])
    assert records[0].name not in record_reports(run_folder, failed)


def test_a_record_gone_from_its_profile_is_left_without_a_report(
    workspace: Folders, tmp_path: Path
) -> None:
    # A run measured again once its profile lost one of its records: the others measured, that
    # one left without a report (its shot is the profile's to say).
    profile = load_profile("shots", workspace)
    preset = resolve_preset(make_preset("active", WINDOWS), profile)
    run_folder = tmp_path / "run"
    records = preprocess_records(preset, profile, workspace.input_dir, run_folder, 2)
    for record in records:
        report_path(run_folder / record.folder / PREPROCESSED).unlink()
    gone, *kept = profile.records

    measure_records(
        run_folder, preset, profile.replace(records=tuple(kept)), workspace.input_dir, records
    )

    assert set(record_reports(run_folder, records)) == {record.name for record in kept}
    assert gone.name not in record_reports(run_folder, records)


def test_a_muted_records_noise_is_measured_before_its_muting(
    workspace: Folders, tmp_path: Path
) -> None:
    profile = load_profile("shots", workspace)
    preset = resolve_preset(make_preset("active", WINDOWS | MUTED), profile)
    run_folder = tmp_path / "run"

    records = preprocess_records(preset, profile, workspace.input_dir, run_folder, 2)
    report = record_reports(run_folder, records)["1.mseed"]

    snr = next(one for one in report.measures if one.name == "snr_db")
    assert snr.over.endswith("before the muting")
    # The record before its muting, for a muted preset only; its shot at 0, no trigger in its file.
    found = before_muting(preset, profile.records[0], profile, workspace.input_dir)
    assert found is not None and found[1] == 0.0 and found[0].amplitudes.dtype == np.float32
    unmuted_preset = resolve_preset(make_preset("active", WINDOWS), profile)
    assert before_muting(unmuted_preset, profile.records[0], profile, workspace.input_dir) is None
    # Its traces' SNRs on the record before its muting: the muted one has no noise left.
    unmuted = unmuted_record(preset, profile.records[0], profile, workspace.input_dir)
    found = trace_snrs(
        unmuted,
        LIMITS.min_group_velocity,
        LIMITS.max_group_velocity,
        LIMITS.window_padding,
        shot_time=0.0,
    )
    assert found is not None and report.trace_snrs_db is not None
    assert np.allclose(report.trace_snrs_db, found[1], atol=1e-3)


def test_a_passive_lines_records_carry_neither_reach_nor_snrs(
    workspace: Folders, tmp_path: Path
) -> None:
    profile = load_profile("noise", workspace)
    preset = resolve_preset(make_preset("passive", WINDOWS), profile)
    run_folder = tmp_path / "run"

    records = preprocess_records(preset, profile, workspace.input_dir, run_folder, 2)
    report = record_reports(run_folder, records)["1.mseed"]

    assert report.reach is None
    assert report.trace_distances is None and report.trace_snrs_db is None
    assert {one.name for one in report.measures} >= {"dead_traces", "spectral_outliers"}


def test_the_lines_reach_is_where_its_traces_snr_falls_under_its_limit() -> None:
    near = (np.array([1.0, 2.0, 3.0, 4.0]), np.array([30.0, 30.0, 30.0, 30.0]))
    far = (np.array([9.0, 10.0, 11.0, 12.0]), np.array([0.0, 0.0, 0.0, 0.0]))

    reach = line_reach([near, far], LIMITS, 15.0)

    # Binned every fifteenth of the line (1 m): between the last bin above and the first under.
    assert reach is not None and 4.5 < reach < 9.5
    assert line_reach([near], LIMITS, 15.0) is None  # never under
    assert line_reach([], LIMITS, 15.0) is None
    assert line_reach([near], LIMITS, 0.0) is None  # a line of one receiver


def test_a_lines_windows_hold_their_images_reports(workspace: Folders) -> None:
    manifest = run_processing("shots", "active", WINDOWS, workspace, wave_type="rayleigh")
    run_folder = find_run(manifest.run_id, workspace)
    records = record_reports(run_folder, manifest.records)

    assert manifest.windows
    for outcome in manifest.windows:
        folder = run_folder / outcome.folder
        window = Window.load(folder / "window.json")
        # The band every record of the window keeps usable, as their reports say.
        bands = [records[name].usable_band for name in window.records]
        known = [band for band in bands if band is not None]
        low, high = max(one[0] for one in known), min(one[1] for one in known)
        expected = measure_image(load_image(folder), ImageLimits(), (low, high))
        assert reported(folder / IMAGE_FILE)
        report = ImageReport.load(report_path(folder / IMAGE_FILE))
        assert report.model_dump_json() == expected.model_dump_json()


def test_a_passive_windows_correlations_report_holds_its_selection(workspace: Folders) -> None:
    manifest = run_processing("noise", "passive", WINDOWS, workspace, wave_type="rayleigh")
    run_folder = find_run(manifest.run_id, workspace)
    dispersion = stage_kwargs(manifest.preset, "dispersion")

    assert manifest.windows
    for outcome in manifest.windows:
        folder = run_folder / outcome.folder
        # Its stacked correlations measured from their virtual source, its fk selection with them.
        path = folder / PREPROCESSED
        expected = measure_signal(
            Stream.load(path),
            LIMITS,
            source="virtual",
            spectra=True,
            image_band=(dispersion["min_frequency"], dispersion["max_frequency"]),
            shot_time=0.0,
        )
        selection = load_selection(folder)
        assert selection is not None
        measures = (*expected.measures, *selection_measures(selection, LIMITS))
        assert reported(path)
        report = SignalReport.load(report_path(path))
        assert [one.model_dump_json() for one in report.measures] == [
            one.model_dump_json() for one in measures
        ]
        assert reported(folder / IMAGE_FILE)


def _reports(run_folder: Path) -> dict[Path, str]:
    """Every report run folder `run_folder` holds, as written."""
    return {
        path: path.read_text(encoding="utf-8")
        for path in sorted(run_folder.rglob("*_Report_*.json"))
    }


def test_an_active_run_measured_again_holds_the_reports_it_was_made_with(
    workspace: Folders,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.chdir(tmp_path)  # sigpipe's Pipeline.run writes logs/ where it runs
    manifest = run_processing("shots", "active", WINDOWS, workspace, wave_type="rayleigh")
    run_folder = find_run(manifest.run_id, workspace)
    folder = run_folder / manifest.windows[0].folder
    image = load_image(folder)
    picked = pick_modes(image, Picking())
    assert picked is not None
    (mode_0,) = picked.curves
    save_pick(folder, image, mode_0)
    invert_window(folder, PRIOR, SAMPLING, (0,))
    made = _reports(run_folder)
    assert {path.name for path in made} == {
        "Stream_Report_0000.json",
        "DispersionImage_Report_0000.json",
        "DispersionCurves_Report_0000.json",
        "SeismicInversion_Report_0000.json",
    }
    for path in made:
        path.unlink()
    # Each unit without its report, as measure_run measures them.
    assert {report_path(unit) for unit in unmeasured(run_folder)} == set(made)

    measure_run(run_folder, workspace)

    assert _reports(run_folder) == made and unmeasured(run_folder) == ()
    # A window whose mode 0 is gone keeps its inversion, without a report: nothing to measure it
    # against.
    save_curves(folder, image, ())
    result = load_result(folder)
    assert result is not None
    save_model_report(folder, result)
    assert not report_path(folder / RESULT_FILE).exists()
    assert "not measured" in caplog.text
    assert unmeasured(run_folder) == ()


def test_a_passive_run_measured_again_holds_the_reports_it_was_made_with(
    workspace: Folders,
) -> None:
    manifest = run_processing("noise", "passive", WINDOWS, workspace, wave_type="rayleigh")
    run_folder = find_run(manifest.run_id, workspace)
    made = _reports(run_folder)
    assert {path.name for path in made} == {
        "Stream_Report_0000.json",
        "DispersionImage_Report_0000.json",
    }
    for path in made:
        path.unlink()
    assert {report_path(unit) for unit in unmeasured(run_folder)} == set(made)

    measure_run(run_folder, workspace)

    assert _reports(run_folder) == made and unmeasured(run_folder) == ()
    # A unit written again since its report: its report stands for it no more.
    stacked = run_folder / manifest.windows[0].folder / PREPROCESSED
    stacked.touch()
    assert unmeasured(run_folder) == (stacked,)
