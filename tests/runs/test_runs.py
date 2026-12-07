"""A synthetic line from its records to its velocity section: profiles, presets fitted to them,
runs in each mode, picks, and the inversion of two windows."""

import hashlib
import json
import pickle
import threading
from pathlib import Path

import numpy as np
import pytest
from obspy import Stream as ObspyStream
from obspy import Trace
from obspy.core.util import AttribDict
from synthetic import SAMPLING

from sigpipe.algorithms.inversion.measuring import USEFUL_REFERENCE
from sigpipe.algorithms.picking.tracking.modes import pick_modes
from sigpipe.algorithms.presets import (
    ActivePreset,
    PresetError,
    make_preset,
    resolve_preset,
    stage_kwargs,
)
from sigpipe.algorithms.quality.model import ModelLimits, ModelReport, measure_model, model_depth
from sigpipe.base.workspace import Folders
from sigpipe.dataio.dispersion.picks import save_pick
from sigpipe.dataio.inversion.files import RESULT_FILE, load_result
from sigpipe.dataio.inversion.measuring import measure_inversion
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
from sigpipe.dataio.run import RunError, RunManifest, find_run, load_image, load_manifest
from sigpipe.dataio.run.reports import load_report, report_path
from sigpipe.dataio.selection_plotting import load_selection
from sigpipe.dataio.signal_plotting import load_spectra
from sigpipe.dataio.stream import loading as stream_loading
from sigpipe.objects.inversion import FixedLayers, FreeLayers, LayerPrior, Sampling
from sigpipe.objects.picking import Picking
from sigpipe.runs import Stopped, run_processing
from sigpipe.runs.processing import preprocess_records, window_folder
from sigpipe.transformers import Mute, Shift
from sigpipe.transformers.composites import RecordPreprocessing, shot_time_s, unmuted_record

WINDOWS = {"windowing": {"length": 6, "step": 3}}


def test_a_preset_is_fitted_to_its_profile(workspace: Folders) -> None:
    shots = load_profile("shots", workspace)

    preset = resolve_preset(
        make_preset(
            "passive-active",
            {
                "muting": {"method": "mute", "min_velocity": 80.0, "max_velocity": 1_500.0},
                "filtering": {"method": "iir"},
            },
        ),
        shots,
    )

    values = preset.model_dump()
    # A bound left out is none: no stand-in value in its place. The pulse kept, one sample:
    # derived under its name in full, as the filter's highest frequency.
    assert values["muting"]["min_time"] is None and values["muting"]["max_time"] is None
    assert values["muting"]["pulse_duration"] == pytest.approx(1 / SAMPLING)
    assert values["filtering"]["max_frequency"] == pytest.approx(0.95 * SAMPLING / 2)
    assert "correlation_window" not in values  # no such stage: the muting's velocities cut the same
    # On, with no bound and no trigger (the synthetic files have none), it would cut nothing.
    with pytest.raises(PresetError, match="keeps everything"):
        resolve_preset(make_preset("passive-active", {"muting": {"method": "mute"}}), shots)
    # A pulse under one sample would empty the trace at the shot.
    narrow = {"muting": {"method": "mute", "max_velocity": 1_500.0, "pulse_duration": 0.0}}
    under = r"muting\.pulse_duration \(0 s\) must be at least one sample"
    with pytest.raises(PresetError, match=under):
        resolve_preset(make_preset("passive-active", narrow), shots)
    with pytest.raises(PresetError, match="does not fit passive profile"):
        resolve_preset(make_preset("active"), load_profile("noise", workspace))


# Settings that would stop a run midway, or leave a stage nothing: refused before it starts, each
# with what to change (the synthetic records: 12 receivers, 1 s at 1 kHz, no trigger in files).
REFUSED = [
    pytest.param(
        "shots",
        "active",
        {"trigger": {"trigger_time": -0.01}},
        r"trigger\.trigger_time: must be >= 0",
        id="a trigger before the record",
    ),
    pytest.param(
        "shots",
        "active",
        {"muting": {"method": "mute", "max_velocity": 0.0}},
        r"muting\.max_velocity: must be > 0",
        id="a fastest velocity of 0",
    ),
    pytest.param(
        "shots",
        "active",
        {"muting": {"method": "mute", "min_time": 0.5, "max_time": 0.2}},
        r"muting: max_time \(0\.2\) must be greater than min_time \(0\.5\)",
        id="a time window upside down",
    ),
    pytest.param(
        "shots",
        "active",
        {"muting": {"method": "mute", "min_velocity": 300.0, "max_velocity": 200.0}},
        r"muting: max_velocity \(200\) must be greater than min_velocity \(300\)",
        id="velocities upside down",
    ),
    pytest.param(
        "shots",
        "active",
        {
            "muting": {"method": "mute", "max_velocity": 1_500.0, "pulse_duration": 0.6},
            "trigger": {"trigger_time": 0.5},
        },
        r"The trigger \(0\.5 s\) and muting\.pulse_duration \(0\.6 s\) exceed record 1\.mseed",
        id="the trigger and the pulse past the record",
    ),
    pytest.param(
        "shots",
        "passive-active",
        {"muting": {"method": "mute", "min_time": 0.9}, "trigger": {"trigger_time": 0.2}},
        r"muting\.min_time \(0\.9 s\) is past the end of record 1\.mseed's data once moved by its "
        r"trigger \(0\.80 s\)",
        id="a window starting after the data",
    ),
    pytest.param(
        "noise",
        "passive",
        {"selection": {"method": "none"}},
        r"selection cannot be switched off in a passive run: set its parameters instead",
        id="a passive run without its fk selection",
    ),
    pytest.param(
        "shots",
        "active",
        {"windowing": {"length": 13}},
        r"windowing\.length \(13 receivers\) must not exceed the 12 receivers of profile 'shots'",
        id="a window longer than the line",
    ),
    pytest.param(
        "shots",
        "active",
        {"dispersion": {"min_frequency": 60.0, "max_frequency": 30.0}},
        r"dispersion: max_frequency \(30\) must be greater than min_frequency \(60\)",
        id="an image's band upside down",
    ),
    pytest.param(
        "shots",
        "active",
        {
            "filtering": {"method": "iir", "min_frequency": 5.0, "max_frequency": 20.0},
            "dispersion": {"min_frequency": 30.0},
        },
        r"dispersion's band \(30-100 Hz\) is outside the 5-20 Hz the filtering and the whitening "
        r"keep",
        id="an image outside the filter's band",
    ),
    pytest.param(
        "noise",
        "passive",
        {"muting": {"method": "mute", "min_time": 1.0}},
        r"muting: not a stage of preset 'passive'",
        id="a passive line muted",
    ),
    pytest.param(
        "noise",
        "passive",
        {"selection": {"method": "fk", "min_velocity": 500.0, "max_velocity": 100.0}},
        r"selection: max_velocity \(100\) must be greater than min_velocity \(500\)",
        id="a selection's velocities upside down",
    ),
    pytest.param(
        "noise",
        "passive",
        {"whitening": {"method": "onebit_apod", "min_frequency": 50.0, "max_frequency": 20.0}},
        r"whitening: max_frequency \(20\) must be greater than min_frequency \(50\)",
        id="a whitening's band upside down",
    ),
]


@pytest.mark.parametrize(("profile", "mode", "overrides", "said"), REFUSED)
def test_settings_that_would_leave_nothing_are_refused(
    workspace: Folders, profile: str, mode: str, overrides: dict[str, object], said: str
) -> None:
    with pytest.raises(PresetError, match=said):
        resolve_preset(make_preset(mode, overrides), load_profile(profile, workspace))


@pytest.mark.parametrize(
    ("profile", "mode"), [("shots", "active"), ("shots", "passive-active"), ("noise", "passive")]
)
def test_every_mode_runs_into_pacs_layout(workspace: Folders, profile: str, mode: str) -> None:
    manifest = run_processing(profile, mode, WINDOWS, workspace, wave_type="rayleigh", packages=())

    assert manifest.preset.mode == mode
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
    folder = find_run(manifest.run_id, workspace)
    assert folder == workspace.output_dir / profile / manifest.run_id
    assert load_manifest(manifest.run_id, workspace) == manifest
    for window in manifest.windows:
        assert (folder / window.folder / "DispersionImage_0000.hdf5").exists()
        # Each final step's figure: the image, and the stacked correlations it is made of with
        # their spectra (and the spectra's data); a passive window's fk segment selection, always
        # on.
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
        assert (folder / record.folder / "Stream_0000.hdf5").exists()
        assert (folder / record.folder / "Stream_0000.png").exists()


def test_a_passive_run_with_the_fk_selection_draws_every_segments_score(
    workspace: Folders,
) -> None:
    selecting = WINDOWS | {"selection": {"method": "fk", "threshold": 0.0}}

    manifest = run_processing(
        "noise", "passive", selecting, workspace, wave_type="rayleigh", packages=()
    )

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


def test_the_trigger_moves_a_shots_origin_with_the_muting_only(
    workspace: Folders, tmp_path: Path
) -> None:
    profile = load_profile("shots", workspace)
    record = profile.records[0].replace(trigger_time=0.02)  # as its file said
    windows = {"windowing": {"length": 6, "step": 3}}

    def shift(overrides: dict[str, object]) -> float:
        preset = resolve_preset(make_preset("active", windows | overrides), profile)
        built = RecordPreprocessing(
            preset=preset,
            record=record,
            profile=profile,
            input_dir=workspace.input_dir,
            output_folder=tmp_path,
        ).pipeline()
        (step,) = [step for step in built.steps if isinstance(step, Shift)]
        return float(step.params["trigger_time"])  # pyright: ignore[reportArgumentType]

    # Off: the record as recorded; on, by its own trigger; a trigger time given wins.
    assert shift({}) == 0.0
    assert shift({"muting": {"method": "mute", "max_velocity": 1_500.0}}) == pytest.approx(0.02)
    mute = {"method": "mute", "max_velocity": 1_500.0}
    assert shift({"muting": mute, "trigger": {"trigger_time": 0.005}}) == pytest.approx(0.005)
    # A bound left out reaches sigpipe as none; a value the profile derives never does.
    preset = resolve_preset(make_preset("active", windows | {"muting": mute}), profile)
    assert stage_kwargs(preset, "muting")["min_time"] is None


def test_a_records_checks_measure_it_before_its_muting(workspace: Folders) -> None:
    profile = load_profile("shots", workspace)
    record = profile.records[0].replace(trigger_time=0.02)  # as its file said
    windows = {"windowing": {"length": 6, "step": 3}}
    mute = {"method": "mute", "min_velocity": 200.0, "max_velocity": 1_500.0}

    def preset(overrides: dict[str, object]) -> ActivePreset:
        return resolve_preset(make_preset("active", windows | overrides), profile)

    muted = preset({"muting": mute})
    built = RecordPreprocessing(
        preset=muted, record=record, profile=profile, input_dir=workspace.input_dir, muted=False
    ).pipeline()

    # Neither its trigger shifted (part of the muting) nor muted: as recorded, filtered.
    assert not [step for step in built.steps if isinstance(step, Shift)]
    assert [step.method for step in built.steps if isinstance(step, Mute)] == ["none"]
    as_recorded = unmuted_record(preset({}), record, profile, workspace.input_dir)
    np.testing.assert_allclose(
        unmuted_record(muted, record, profile, workspace.input_dir).amplitudes,
        as_recorded.amplitudes,
    )
    # Its shot where the muting's shift puts the time origin; off, where its file says.
    assert shot_time_s(muted, record) == pytest.approx(0.02)
    corrected = preset({"muting": mute, "trigger": {"trigger_time": 0.005}})
    assert shot_time_s(corrected, record) == pytest.approx(0.005)
    assert shot_time_s(preset({}), record) == pytest.approx(0.02)


@pytest.mark.parametrize(
    ("profile", "mode", "dropped"),
    [
        # As an earlier sigpipe wrote a passive-active run: its surface-wave mute before
        # correlating.
        (
            "shots",
            "passive-active",
            {"correlation_window": {"method": "mute", "vmin": 80.0, "vmax": 1_500.0, "taper": 50}},
        ),
        # And a passive run: its muting and its trigger.
        (
            "noise",
            "passive",
            {"muting": {"method": "mute", "tmin": 1.0, "width": 0.001}, "trigger": {"t0": None}},
        ),
    ],
)
def test_a_run_holding_a_stage_sigpipe_dropped_is_refused_by_name(
    workspace: Folders, profile: str, mode: str, dropped: dict[str, object]
) -> None:
    # Such a run is converted by the script for people (upgrade-runs), which drops the stage:
    # sigpipe reads no older form of a run.
    manifest = run_processing(profile, mode, WINDOWS, workspace, wave_type="rayleigh", packages=())
    path = find_run(manifest.run_id, workspace) / "run.json"
    older = json.loads(path.read_text(encoding="utf-8"))
    older["preset"] |= dropped
    path.write_text(json.dumps(older), encoding="utf-8")

    with pytest.raises(ValueError, match=next(iter(dropped))):
        load_manifest(manifest.run_id, workspace)


def test_a_stopped_run_keeps_the_windows_that_finished_and_nothing_half_written(
    input_dir: Path, tmp_path: Path
) -> None:
    workspace = Folders(input_dir=input_dir, output_dir=tmp_path / "output", workers=1)
    stop = threading.Event()

    # Stopped as the first window finishes: with one worker, the next is killed or never starts.
    with pytest.raises(Stopped) as stopped:
        run_processing(
            "shots",
            "active",
            {"windowing": {"length": 6, "step": 1}},
            workspace,
            wave_type="rayleigh",
            on_progress=lambda done, _: stop.set() if done >= 1 else None,
            stop=stop,
        )

    manifest = stopped.value.kept
    assert isinstance(manifest, RunManifest) and manifest.stopped
    assert load_manifest(manifest.run_id, workspace) == manifest
    folder = find_run(manifest.run_id, workspace)
    kept = {window.folder for window in manifest.windows}
    assert 1 <= len(kept) < manifest.n_positions
    assert {path.name for path in folder.glob("xmid_*")} == kept  # the others undone
    assert not list(folder.rglob(".partial"))
    assert all((folder / name / "DispersionImage_0000.hdf5").exists() for name in kept)


def test_a_run_stopped_before_any_window_leaves_nothing(workspace: Folders) -> None:
    stop = threading.Event()
    stop.set()

    with pytest.raises(Stopped) as stopped:
        run_processing("shots", "active", WINDOWS, workspace, wave_type="rayleigh", stop=stop)

    assert stopped.value.kept is None
    assert not list(workspace.output_dir.glob("shots/*"))


def test_records_stopped_are_undone(workspace: Folders, tmp_path: Path) -> None:
    profile = load_profile("shots", workspace)
    preset = resolve_preset(make_preset("active", WINDOWS), profile)
    run_folder = tmp_path / "run"
    run_folder.mkdir()
    stop = threading.Event()
    stop.set()

    with pytest.raises(Stopped) as stopped:
        preprocess_records(preset, profile, workspace.input_dir, run_folder, 2, stop=stop)

    assert stopped.value.kept == ()
    assert not list((run_folder / "records").iterdir())


def test_unknown_runs_are_refused(workspace: Folders) -> None:
    for run_id in ("20260923-000000-0000", "../shots", "*"):
        with pytest.raises(RunError, match="Unknown run"):
            find_run(run_id, workspace)


def test_the_shots_wave_is_picked_and_inverted_into_a_section(
    workspace: Folders, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # sigpipe's Pipeline.run writes a logs/ folder in the working directory.
    monkeypatch.chdir(tmp_path)
    manifest = run_processing("shots", "active", WINDOWS, workspace, wave_type="rayleigh")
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
        report = load_report(folder / unit / RESULT_FILE, ModelReport)
        assert report is not None
        assert report.model_dump_json() == _model_report(folder / unit).model_dump_json()
        measures = report.inversion
        assert measures.useful_reference == USEFUL_REFERENCE
        assert measures.watched and set(measures.watched) <= set(measures.rhat)
        assert {"vs1", "vs2", "thick1", "noise"} <= set(measures.rhat)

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
    report = load_report(folder / units[0] / RESULT_FILE, ModelReport)
    assert report is not None
    assert report.model_dump_json() == _model_report(folder / units[0]).model_dump_json()
    measures = report.inversion
    assert {"layers", "top_vs", "half_space_vs", "deepest_interface"} <= {
        share.parameter for share in measures.at_bounds
    }
    assert measures.depth_max_m == ran.bottom
    assert {"layers", "noise"} <= set(measures.rhat)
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

    # The line at a glance, from each window's measures (its products: tests/runs/test_line.py).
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
    measures = measure_inversion(
        folder,
        result,
        n_bands=limits.n_bands,
        bound_edge=limits.bound_edge,
        max_uncertainty=limits.useful_uncertainty,
    )
    ran = result.prior
    return measure_model(measures, limits, model_depth(ran), isinstance(ran, FreeLayers))


def test_a_windows_folder_is_named_by_its_xmid() -> None:
    assert window_folder(12.5) == "xmid_12.50"
    assert window_folder(-3.004) == "xmid_-3.00"
