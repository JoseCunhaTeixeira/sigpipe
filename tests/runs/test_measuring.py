"""A line's records measured as they are made: each preprocessed record's report beside it (its
measures, its usable band, each trace's SNR before its muting, the line's reach) and its
spectra, read back by record."""

from pathlib import Path

import numpy as np
from synthetic import N_RECEIVERS, SPACING

from sigpipe.algorithms.presets import make_preset, resolve_preset, stage_kwargs
from sigpipe.algorithms.quality.image import ImageLimits, ImageReport, measure_image
from sigpipe.algorithms.quality.measures import (
    SignalLimits,
    SignalReport,
    line_reach,
    measure_signal,
    selection_measures,
)
from sigpipe.algorithms.quality.signal import trace_snrs
from sigpipe.base.window import MASWWindow
from sigpipe.base.workspace import Folders
from sigpipe.dataio.profile import load_profile
from sigpipe.dataio.run import find_run, load_image
from sigpipe.dataio.run.finding import IMAGE_FILE
from sigpipe.dataio.run.reports import load_report
from sigpipe.dataio.selection_plotting import load_selection
from sigpipe.dataio.signal_plotting import load_spectra
from sigpipe.dataio.stream.loading import load_stream
from sigpipe.runs import run_processing
from sigpipe.runs.measuring import before_muting, record_reports
from sigpipe.runs.processing import preprocess_records
from sigpipe.transformers.composites import PREPROCESSED, unmuted_record

WINDOWS = {"masw": {"length": 6, "step": 3}}
MUTED = {"muting": {"method": "mute", "vmin": 150.0, "vmax": 1_500.0}}
LIMITS = SignalLimits()


def test_an_active_lines_records_hold_their_reports_as_they_are_made(
    workspace: Folders, tmp_path: Path
) -> None:
    profile = load_profile("shots", workspace)
    preset = resolve_preset(make_preset("active", WINDOWS), profile)
    run_folder = tmp_path / "run"

    records = preprocess_records(preset, profile, run_folder, 2)
    reports = record_reports(run_folder, records)

    assert set(reports) == {"1.mseed", "2.mseed"}
    # The line's reach, from every trace's SNR (one definition, on the reports' own SNRs).
    reach = line_reach(
        [one.snrs for one in reports.values() if one.snrs is not None],
        LIMITS,
        (N_RECEIVERS - 1) * SPACING,
    )
    dispersion = stage_kwargs(preset, "dispersion")
    fmin, fmax = dispersion["fmin"], dispersion["fmax"]
    for record in records:
        path = run_folder / record.folder / PREPROCESSED
        stream = load_stream([path])[0]
        report = reports[record.name]
        assert report.reach_m == reach
        # Each record measured as sigpipe measures a shot, within the line's reach, its SNR in
        # the band its images use; its traces' SNRs as trace_snrs gives them.
        expected = measure_signal(
            stream, LIMITS, source="shot", reach_m=reach, spectra=True, image_band=(fmin, fmax)
        )
        assert report.model_dump_json(include={"measures", "band"}) == expected.model_dump_json(
            include={"measures", "band"}
        )
        found = trace_snrs(stream, LIMITS.vg_min, LIMITS.vg_max, LIMITS.pad_s)
        assert found is not None and report.snrs is not None
        assert np.array_equal(report.snrs[0], found[0])
        assert np.allclose(report.snrs[1], found[1])
        # Its spectra beside it, its usable band drawn.
        spectra = load_spectra(path.parent)
        assert spectra is not None and spectra.band == report.band

    # A failed record has none.
    failed = (records[0].replace(status="failed"), *records[1:])
    assert records[0].name not in record_reports(run_folder, failed)


def test_a_muted_records_noise_is_measured_before_its_muting(
    workspace: Folders, tmp_path: Path
) -> None:
    profile = load_profile("shots", workspace)
    preset = resolve_preset(make_preset("active", WINDOWS | MUTED), profile)
    run_folder = tmp_path / "run"

    records = preprocess_records(preset, profile, run_folder, 2)
    report = record_reports(run_folder, records)["1.mseed"]

    snr = next(one for one in report.measures if one.name == "snr_db")
    assert snr.over.endswith("before the muting")
    # The record before its muting, for a muted preset only; its shot at 0, no trigger in its file.
    found = before_muting(preset, profile.records[0], profile)
    assert found is not None and found[1] == 0.0 and found[0].xt.dtype == np.float32
    unmuted_preset = resolve_preset(make_preset("active", WINDOWS), profile)
    assert before_muting(unmuted_preset, profile.records[0], profile) is None
    # Its traces' SNRs on the record before its muting: the muted one has no noise left.
    unmuted = unmuted_record(preset, profile.records[0], profile)
    found = trace_snrs(unmuted, LIMITS.vg_min, LIMITS.vg_max, LIMITS.pad_s)
    assert found is not None and report.snrs is not None
    assert np.allclose(report.snrs[1], found[1], atol=1e-3)


def test_a_passive_lines_records_carry_neither_reach_nor_snrs(
    workspace: Folders, tmp_path: Path
) -> None:
    profile = load_profile("noise", workspace)
    preset = resolve_preset(make_preset("passive", WINDOWS), profile)
    run_folder = tmp_path / "run"

    records = preprocess_records(preset, profile, run_folder, 2)
    report = record_reports(run_folder, records)["1.mseed"]

    assert report.reach_m is None and report.snrs is None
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
    manifest = run_processing("shots", "active", WINDOWS, workspace)
    run_folder = find_run(manifest.run_id, workspace)
    records = record_reports(run_folder, manifest.records)

    assert manifest.windows
    for outcome in manifest.windows:
        folder = run_folder / outcome.folder
        window = MASWWindow.model_validate_json((folder / "window.json").read_text("utf-8"))
        # The band every record of the window keeps usable, as their reports say.
        bands = [records[path.name].band for path in window.selected_files]
        known = [band for band in bands if band is not None]
        low, high = max(one[0] for one in known), min(one[1] for one in known)
        expected = measure_image(load_image(folder), ImageLimits(), (low, high))
        report = load_report(folder / IMAGE_FILE, ImageReport)
        assert report is not None and report.model_dump_json() == expected.model_dump_json()


def test_a_passive_windows_correlations_report_holds_its_selection(workspace: Folders) -> None:
    manifest = run_processing("noise", "passive", WINDOWS, workspace)
    run_folder = find_run(manifest.run_id, workspace)
    dispersion = stage_kwargs(manifest.preset, "dispersion")

    assert manifest.windows
    for outcome in manifest.windows:
        folder = run_folder / outcome.folder
        # Its stacked correlations measured from their virtual source, its fk selection with them.
        path = folder / PREPROCESSED
        expected = measure_signal(
            load_stream([path])[0],
            LIMITS,
            source="virtual",
            spectra=True,
            image_band=(dispersion["fmin"], dispersion["fmax"]),
        )
        selection = load_selection(folder)
        assert selection is not None
        measures = (*expected.measures, *selection_measures(selection, LIMITS))
        report = load_report(path, SignalReport)
        assert report is not None
        assert [one.model_dump_json() for one in report.measures] == [
            one.model_dump_json() for one in measures
        ]
        assert load_report(folder / IMAGE_FILE, ImageReport) is not None
