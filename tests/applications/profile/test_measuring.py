"""A profile's units measured as they are made, each one's report beside it: its records' (their
measures, their usable band, each trace's SNR before its muting, the profile's reach) and their
spectra, its windows' images and correlations, how many geometries they were stacked in; a run
from before measured again."""

import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from synthetic import (
    N_RECEIVERS,
    SPACING_M,
    profile_processing,
    run_synthetic_profile,
    with_records,
)

from sigpipe.algorithms.dispersion.picking.tracking.modes import pick_modes
from sigpipe.algorithms.measures.image import measure_image
from sigpipe.algorithms.measures.signal import (
    measure_signal,
    profile_reach,
    selection_measures,
    stack_measures,
)
from sigpipe.algorithms.measures.traces import trace_snrs
from sigpipe.applications.profile.folder import (
    IMAGE_FILE,
    SPECTRA_FILE,
    STREAM_FILE,
    UNMUTED_FILE,
    WINDOW_FILE,
    find_run,
    load_image,
    load_selection,
)
from sigpipe.applications.profile.inversion import (
    RESULT_FILE,
    invert_window,
    load_result,
    save_model_report,
)
from sigpipe.applications.profile.measuring import (
    measure_records,
    measure_run,
    measured_reach_m,
    record_before_muting,
    record_reports,
    unmeasured,
)
from sigpipe.applications.profile.picking import save_curves, save_pick
from sigpipe.applications.profile.runner import preprocess_records
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.dispersion.picking import Picking
from sigpipe.objects.inversion.inversion import FixedLayers, LayerPrior, Sampling
from sigpipe.objects.measures.limits import ImageLimits, SignalLimits
from sigpipe.objects.measures.report import ImageReport, SignalReport, report_path, reported
from sigpipe.objects.records.spectra import TraceSpectra
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.records import Mute, Shift

ACTIVE = profile_processing("active")
MUTED = with_records(
    ACTIVE, Shift(), Mute(min_velocity_m_per_s=150.0, max_velocity_m_per_s=1_500.0)
)
LIMITS = SignalLimits()
# A layer 1 to 5 m thick over the half-space, each Vs 100 to 400 m/s; two short chains.
PRIOR = FixedLayers(
    layers=(
        LayerPrior(max_shear_velocity_m_per_s=400.0, max_thickness_m=5.0),
        LayerPrior(max_shear_velocity_m_per_s=400.0, min_thickness_m=None, max_thickness_m=None),
    )
)
SAMPLING = Sampling(iteration_count=1_000, chain_count=2)


def test_an_active_profiles_records_hold_their_reports_as_they_are_made(
    records_folder: Path, tmp_path: Path
) -> None:
    profile = read_profile(records_folder / "shots")
    run_folder = tmp_path / "run"

    records = preprocess_records(ACTIVE, profile, records_folder / "shots", run_folder, 2)
    reports = record_reports(run_folder, records)

    assert set(reports) == {"1.mseed", "2.mseed"}
    # The profile's reach, from every trace's SNR (one definition, on the reports' own SNRs).
    reach = profile_reach(
        [
            (one.trace_distances_m, one.trace_snrs_db)
            for one in reports.values()
            if one.trace_distances_m is not None and one.trace_snrs_db is not None
        ],
        LIMITS,
        (N_RECEIVERS - 1) * SPACING_M,
    )
    dispersion = ACTIVE.windows.first(DispersionPhaseShift)
    assert dispersion is not None
    band_hz = dispersion.min_frequency_hz, dispersion.max_frequency_hz
    for record in records:
        path = run_folder / record.folder / STREAM_FILE
        stream = Stream.load(path)
        report = reports[record.name]
        assert report.reach_m == reach
        # Each record measured as sigpipe measures a shot, within the profile's reach, its SNR in
        # the band its images use; its traces' SNRs as trace_snrs gives them.
        expected = measure_signal(
            stream,
            LIMITS,
            source="shot",
            reach_m=reach,
            spectra=True,
            image_band_hz=band_hz,
            shot_time_s=0.0,
        )
        assert report.model_dump_json(
            include={"measures", "usable_band"}
        ) == expected.model_dump_json(include={"measures", "usable_band"})
        found = trace_snrs(
            stream,
            LIMITS.min_group_velocity_m_per_s,
            LIMITS.max_group_velocity_m_per_s,
            LIMITS.window_padding_s,
            shot_time_s=0.0,
        )
        assert found is not None
        assert report.trace_distances_m is not None and report.trace_snrs_db is not None
        assert np.array_equal(report.trace_distances_m, found[0])
        assert np.allclose(report.trace_snrs_db, found[1])
        # Its spectra beside it, its usable band drawn.
        spectra = TraceSpectra.load(path.parent / SPECTRA_FILE)
        drawn = report.usable_band_hz or (None, None)
        assert (spectra.min_frequency_hz, spectra.max_frequency_hz) == drawn

    # A failed record has none.
    failed = (records[0].replace(status="failed"), *records[1:])
    assert records[0].name not in record_reports(run_folder, failed)


def test_the_profiles_reach_is_the_one_its_records_were_measured_within() -> None:
    within = {name: SignalReport(measures=(), reach_m=42.5) for name in ("1.mseed", "2.mseed")}
    apart = {**within, "3.mseed": SignalReport(measures=(), reach_m=30.0)}

    assert measured_reach_m(within) == 42.5
    assert measured_reach_m({"1.mseed": SignalReport(measures=())}) is None  # passive
    assert measured_reach_m({}) is None
    with pytest.raises(ValueError, match="measured over different reaches"):
        measured_reach_m(apart)


def test_a_record_gone_from_its_profile_is_left_without_a_report(
    records_folder: Path, tmp_path: Path
) -> None:
    # A run measured again once its profile lost one of its records: the others measured, that
    # one left without a report (its shot is the profile's to say).
    profile = read_profile(records_folder / "shots")
    run_folder = tmp_path / "run"
    folder = records_folder / "shots"
    records = preprocess_records(ACTIVE, profile, folder, run_folder, 2)
    for record in records:
        report_path(run_folder / record.folder / STREAM_FILE).unlink()
    gone, *kept = profile.records

    measure_records(run_folder, ACTIVE, profile.replace(records=tuple(kept)), records)

    assert set(record_reports(run_folder, records)) == {record.name for record in kept}
    assert gone.name not in record_reports(run_folder, records)


def test_a_muted_records_noise_is_measured_before_its_muting(
    records_folder: Path, tmp_path: Path
) -> None:
    profile = read_profile(records_folder / "shots")
    run_folder = tmp_path / "run"
    folder = records_folder / "shots"

    records = preprocess_records(MUTED, profile, folder, run_folder, 2)
    report = record_reports(run_folder, records)["1.mseed"]

    snr = next(one for one in report.measures if one.name == "snr_db")
    assert snr.over is not None and snr.over.endswith("before the muting")
    # The record before its muting, for a muted profile only, saved by the records' stage beside
    # the processed one and read there; its shot at 0, no trigger in its file.
    unit = run_folder / records[0].folder
    found = record_before_muting(MUTED, profile.records[0], unit)
    assert (unit / UNMUTED_FILE).exists()
    assert found is not None and found[1] == 0.0 and found[0].amplitudes.dtype == np.float32
    assert record_before_muting(ACTIVE, profile.records[0], unit) is None
    # Its traces' SNRs on the record before its muting: the muted one has no noise left.
    unmuted, _ = found
    found = trace_snrs(
        unmuted,
        LIMITS.min_group_velocity_m_per_s,
        LIMITS.max_group_velocity_m_per_s,
        LIMITS.window_padding_s,
        shot_time_s=0.0,
    )
    assert found is not None and report.trace_snrs_db is not None
    assert np.allclose(report.trace_snrs_db, found[1], atol=1e-3)


def test_a_passive_profiles_records_carry_neither_reach_nor_snrs(
    records_folder: Path, tmp_path: Path
) -> None:
    profile = read_profile(records_folder / "noise")
    run_folder = tmp_path / "run"
    passive = profile_processing("passive")

    records = preprocess_records(passive, profile, records_folder / "noise", run_folder, 2)
    report = record_reports(run_folder, records)["1.mseed"]

    assert report.reach_m is None
    assert report.trace_distances_m is None and report.trace_snrs_db is None
    assert {one.name for one in report.measures} >= {"dead_traces", "spectral_outliers"}


def test_the_profiles_reach_is_where_its_traces_snr_falls_under_its_limit() -> None:
    near = (np.array([1.0, 2.0, 3.0, 4.0]), np.array([30.0, 30.0, 30.0, 30.0]))
    far = (np.array([9.0, 10.0, 11.0, 12.0]), np.array([0.0, 0.0, 0.0, 0.0]))

    reach = profile_reach([near, far], LIMITS, 15.0)

    # Binned every fifteenth of the profile (1 m): between the last bin above and the first under.
    assert reach is not None and 4.5 < reach < 9.5
    assert profile_reach([near], LIMITS, 15.0) is None  # never under
    assert profile_reach([], LIMITS, 15.0) is None
    assert profile_reach([near], LIMITS, 0.0) is None  # a profile of one receiver


def test_a_profiles_windows_hold_their_images_reports(
    records_folder: Path, processing_folder: Path
) -> None:
    manifest = run_synthetic_profile(records_folder, processing_folder, "shots", ACTIVE)
    run_folder = find_run(manifest.run_id, processing_folder)
    records = record_reports(run_folder, manifest.records)

    assert manifest.windows
    for outcome in manifest.windows:
        folder = run_folder / outcome.folder
        window = Window.load(folder / WINDOW_FILE)
        # The band every record of the window keeps usable, as their reports say.
        bands = [records[name].usable_band_hz for name in window.records]
        known = [band for band in bands if band is not None]
        low, high = max(one[0] for one in known), min(one[1] for one in known)
        expected = measure_image(load_image(folder), ImageLimits(), (low, high))
        assert reported(folder / IMAGE_FILE)
        report = ImageReport.load(report_path(folder / IMAGE_FILE))
        assert report.model_dump_json() == expected.model_dump_json()


def test_a_passive_windows_correlations_report_holds_its_selection(
    records_folder: Path, processing_folder: Path
) -> None:
    manifest = run_synthetic_profile(
        records_folder, processing_folder, "noise", profile_processing("passive")
    )
    run_folder = find_run(manifest.run_id, processing_folder)
    dispersion = manifest.processing.windows.first(DispersionPhaseShift)
    assert dispersion is not None

    assert manifest.windows
    for outcome in manifest.windows:
        folder = run_folder / outcome.folder
        # Its stacked correlations measured from their virtual source, its fk selection with them.
        path = folder / STREAM_FILE
        expected = measure_signal(
            Stream.load(path),
            LIMITS,
            source="virtual",
            spectra=True,
            image_band_hz=(dispersion.min_frequency_hz, dispersion.max_frequency_hz),
            shot_time_s=0.0,
        )
        selection = load_selection(folder)
        assert selection is not None
        measures = (*expected.measures, *selection_measures(selection, LIMITS))
        # The segments kept are measured as a fraction of all.
        assert {one.name: one.kind for one in selection_measures(selection, LIMITS)} == {
            "fk_segments": "number",
            "fk_kept": "fraction",
            "fk_flipped": "number",
        }
        assert reported(path)
        report = SignalReport.load(report_path(path))
        assert [one.model_dump_json() for one in report.measures] == [
            one.model_dump_json() for one in measures
        ]
        assert reported(folder / IMAGE_FILE)


def test_a_window_of_two_geometries_holds_a_stack_each_and_says_why(
    records_folder: Path, tmp_path: Path, processing_folder: Path
) -> None:
    # The shots' profile, its last receiver 0.5 m further: the last window's (6 to 11.5 m) traces
    # at other distances from its last receiver, where the shot past it is correlated, than from
    # its first, where the shot before it is.
    root = tmp_path / "records"
    shutil.copytree(records_folder / "shots", root / "uneven")
    positions = root / "uneven" / "receiver_positions.yaml"
    receivers = yaml.safe_load(positions.read_text(encoding="utf-8"))
    receivers[-1]["x_m"] += 0.5
    positions.write_text(yaml.safe_dump(receivers), encoding="utf-8")

    manifest = run_synthetic_profile(
        root, processing_folder, "uneven", profile_processing("passive-active")
    )

    assert [outcome.status for outcome in manifest.windows] == ["succeeded"] * 3
    run_folder = find_run(manifest.run_id, processing_folder)
    *even, uneven = (run_folder / outcome.folder for outcome in manifest.windows)
    # Its stacks saved in the order their geometries first appear, the shot before it first.
    near, far = (Stream.load(uneven / f"Stream_000{index}.hdf5") for index in (0, 1))
    assert (
        known_acquisition(near.acquisition).source.x_m,
        known_acquisition(far.acquisition).source.x_m,
    ) == (6.0, 11.5)
    report = SignalReport.load(report_path(uneven / STREAM_FILE))
    said = [one for one in report.measures if one.name == "stack_count"]
    assert said == list(stack_measures(2)) and said[0].value == 2
    # Each stack measured as a record is, from its own virtual source, its spectra beside it; and
    # each a unit measure_run measures again.
    for index, stack in enumerate((near, far)):
        unit = uneven / f"Stream_000{index}.hdf5"
        report = SignalReport.load(report_path(unit))
        assert report.virtual_source == known_acquisition(stack.acquisition).source
        assert "snr_db" in {one.name for one in report.measures}
        assert (uneven / f"TraceSpectra_000{index}.hdf5").exists()
        report_path(unit).unlink()
    assert unmeasured(run_folder) == tuple(uneven / f"Stream_000{index}.hdf5" for index in (0, 1))
    # Its image the mean of its stacks' (StackImagesLinear), one image as the even windows have.
    assert sorted(path.name for path in uneven.glob("DispersionImage_*.hdf5")) == [IMAGE_FILE]
    for folder in even:
        assert [path.name for path in folder.glob("Stream_*.hdf5")] == [STREAM_FILE]
        measures = SignalReport.load(report_path(folder / STREAM_FILE)).measures
        assert "stack_count" not in {one.name for one in measures}


def _reports(run_folder: Path) -> dict[Path, str]:
    """Every report run folder `run_folder` holds, as written."""
    return {
        path: path.read_text(encoding="utf-8")
        for path in sorted(run_folder.rglob("*_Report_*.json"))
    }


def test_an_active_run_measured_again_holds_the_reports_it_was_made_with(
    records_folder: Path, processing_folder: Path, caplog: pytest.LogCaptureFixture
) -> None:
    manifest = run_synthetic_profile(records_folder, processing_folder, "shots", ACTIVE)
    run_folder = find_run(manifest.run_id, processing_folder)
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

    measure_run(run_folder, records_folder / "shots")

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


def test_a_muted_run_from_before_is_measured_on_its_records_before_their_muting(
    records_folder: Path, processing_folder: Path
) -> None:
    manifest = run_synthetic_profile(records_folder, processing_folder, "shots", MUTED)
    run_folder = find_run(manifest.run_id, processing_folder)
    units = [run_folder / outcome.folder for outcome in manifest.records]
    made = _reports(run_folder)
    for unit in units:
        (unit / UNMUTED_FILE).unlink()  # a run from before its records' stage saved them
    for path in made:
        path.unlink()

    measure_run(run_folder, records_folder / "shots")

    # Each made again from its record's file, its noise measured on it as the run measured it.
    assert all((unit / UNMUTED_FILE).exists() for unit in units)
    assert _reports(run_folder) == made


def test_a_passive_run_measured_again_holds_the_reports_it_was_made_with(
    records_folder: Path, processing_folder: Path
) -> None:
    manifest = run_synthetic_profile(
        records_folder, processing_folder, "noise", profile_processing("passive")
    )
    run_folder = find_run(manifest.run_id, processing_folder)
    made = _reports(run_folder)
    assert {path.name for path in made} == {
        "Stream_Report_0000.json",
        "DispersionImage_Report_0000.json",
    }
    for path in made:
        path.unlink()
    assert {report_path(unit) for unit in unmeasured(run_folder)} == set(made)

    measure_run(run_folder, records_folder / "noise")

    assert _reports(run_folder) == made and unmeasured(run_folder) == ()
    # A unit written again since its report: its report stands for it no more.
    stacked = run_folder / manifest.windows[0].folder / STREAM_FILE
    stacked.touch()
    assert unmeasured(run_folder) == (stacked,)
