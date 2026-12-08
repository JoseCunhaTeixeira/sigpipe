"""A line's units measured as they are made, each one's report beside it: its records as
preprocess_records ends (SignalReport: their measures, usable band, each trace's SNR before its
muting, the line's reach; and their spectra), its windows as each is imaged (the image's
ImageReport; a passive or passive-active window's stacked correlations' SignalReport). Their
picks, inversions and soil columns are measured by their writers (save_curves, finish_window,
invert_window_petro); a run from before its reports, all of them again (measure_run), what
holds none said by unmeasured; and the line's products not saved, saved (sigpipe.runs.line)."""

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sigpipe.algorithms.measures.image import measure_image
from sigpipe.algorithms.measures.signal import line_reach, measure_signal, selection_measures
from sigpipe.algorithms.measures.traces import trace_snrs
from sigpipe.algorithms.presets import PassiveActivePreset, Preset, stage_kwargs
from sigpipe.base.workspace import Workspace
from sigpipe.dataio.dispersion.picks import CURVES_FILE, load_curves, save_curve_report
from sigpipe.dataio.inversion.files import RESULT_FILE, load_result
from sigpipe.dataio.inversion.measuring import save_model_report
from sigpipe.dataio.inversion.window import load_chains, save_chains
from sigpipe.dataio.petro_model.files import MODEL_FILE
from sigpipe.dataio.petro_model.measuring import save_soil_report
from sigpipe.dataio.run import load_image, window_folders
from sigpipe.dataio.run.finding import IMAGE_FILE, RECORDS_FOLDER, WINDOW_FILE
from sigpipe.dataio.run.models import RecordOutcome, RunManifest
from sigpipe.dataio.run.reports import report_path, reported
from sigpipe.dataio.selection_plotting import load_selection
from sigpipe.dataio.signal_plotting import save_spectra
from sigpipe.objects.limits import ImageLimits, SignalLimits
from sigpipe.objects.profile import ProcessingMode, Profile, ProfileKind, Record
from sigpipe.objects.report import SignalReport
from sigpipe.objects.stream import Stream
from sigpipe.objects.window import Window
from sigpipe.runs.line import save_line, save_line_figures
from sigpipe.transformers.composites import (
    PREPROCESSED,
    muting_on,
    record_folder,
    shot_time_s,
    trigger_shift_s,
    unmuted_record,
    window_correlations,
)

logger = logging.getLogger(__name__)


def measure_records(
    run_folder: Path,
    preset: Preset,
    profile: Profile,
    input_dir: Path,
    records: Sequence[RecordOutcome],
) -> None:
    """Each of `records` that run `run_folder` preprocessed with `preset`, measured beside it:
    its report and its spectra; one `profile` no longer holds, not (its shot is the profile's to
    say). A muted record's noise is measured before its muting, from its file in the profile's
    folder under `input_dir`, when at hand. On an active line, each trace's
    SNR first, and the line's reach from them (line_reach), each record then measured within
    it."""
    limits = SignalLimits()
    active = profile.kind == ProfileKind.ACTIVE
    by_name = {record.name: record for record in profile.records}
    done = [
        (by_name[outcome.name], path)
        for outcome in records
        if outcome.status == "succeeded"
        and outcome.name in by_name
        and (path := run_folder / outcome.folder / PREPROCESSED).exists()
    ]
    unmuted = {
        record.name: found
        for record, _ in done
        if (found := before_muting(preset, record, profile, input_dir)) is not None
    }
    snrs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for record, path in done if active else ():
        stream, shot_time = unmuted.get(record.name) or (
            Stream.load(path),
            shot_context(preset, record)[0],
        )
        found = trace_snrs(
            stream,
            limits.min_group_velocity,
            limits.max_group_velocity,
            limits.window_padding,
            shot_time,
        )
        if found is not None:
            snrs[record.name] = found
    reach = line_reach(list(snrs.values()), limits, _span(profile)) if active else None
    band = image_band(preset)
    for record, path in done:
        stream = Stream.load(path)
        shot_time, applied_shift = shot_context(preset, record)
        report = measure_signal(
            stream,
            limits,
            source="shot" if active else "none",
            shot_time=shot_time,
            applied_shift=applied_shift,
            reach=reach,
            before_muting=unmuted.get(record.name),
            spectra=True,
            image_band=band,
        )
        distances, snrs_db = snrs.get(record.name) or (None, None)
        report.model_copy(update={"trace_distances": distances, "trace_snrs_db": snrs_db}).save(
            report_path(path)
        )
        try:
            save_spectra(stream, path.parent, report.usable_band)
        except Exception:  # a figure must not lose the report
            logger.exception("Could not draw the spectra of %s", path.parent)


def measure_run(run_folder: Path, workspace: Workspace, silex_model: str | None = None) -> None:
    """Every unit of run `run_folder` (its profile as the run read it, its records' files in
    the profile's folder under `workspace`'s input folder) measured again from its files, each one's report saved beside it as its writer saves it (a run from before its
    reports): its records, its windows' images and correlations, their picks, their inversions
    (and their chains) and, with `silex_model`, their soil columns of that Silex model; then the
    line's products not saved since, saved with their figures (save_line)."""
    manifest = RunManifest.model_validate_json(
        (run_folder / "run.json").read_text(encoding="utf-8")
    )
    preset, profile, input_dir = manifest.preset, manifest.profile, workspace.input_dir
    measure_records(run_folder, preset, profile, input_dir, manifest.records)
    for unit in window_folders(run_folder):
        folder = run_folder / unit
        if (folder / IMAGE_FILE).exists():
            window = Window.load(folder / WINDOW_FILE)
            measure_window(preset, profile, input_dir, window, run_folder / RECORDS_FOLDER, folder)
            save_curve_report(folder, load_image(folder), load_curves(folder))
        if (result := load_result(folder)) is not None:
            save_model_report(folder, result)
            save_chains(folder, result)
        if silex_model is not None and (folder / MODEL_FILE).exists():
            save_soil_report(folder, silex_model)
    save_line_figures(run_folder, save_line(run_folder, silex_model))


def unmeasured(run_folder: Path) -> tuple[Path, ...]:
    """The units of run `run_folder` that measure_run measures and that hold no report
    (reported: a run from before its reports, or a unit written again since): its preprocessed
    records, its windows' images and stacked correlations, and, in a window with its mode 0 picked,
    its curves, its inversion (its chains too) and its soil column, each measured against that
    mode 0."""
    manifest = RunManifest.model_validate_json(
        (run_folder / "run.json").read_text(encoding="utf-8")
    )
    units = [
        run_folder / outcome.folder / PREPROCESSED
        for outcome in manifest.records
        if outcome.status == "succeeded"
    ]
    for unit in window_folders(run_folder):
        folder = run_folder / unit
        units += [folder / IMAGE_FILE, folder / PREPROCESSED]
        picked = [folder / CURVES_FILE, folder / RESULT_FILE, folder / MODEL_FILE]
        if any(path.exists() and not _measured(path) for path in picked) and any(
            curve.mode == 0 for curve in load_curves(folder)
        ):
            units += picked
    return tuple(unit for unit in units if unit.exists() and not _measured(unit))


def _measured(unit: Path) -> bool:
    """Whether the unit in file `unit` holds what measure_run saves of it: its report, and an
    inversion its chains too."""
    return reported(unit) and (unit.name != RESULT_FILE or load_chains(unit.parent) is not None)


def record_reports(run_folder: Path, records: Sequence[RecordOutcome]) -> dict[str, SignalReport]:
    """The reports of `records` that run `run_folder` preprocessed and measured, by record
    name: those saved, as new as their records."""
    units = {
        outcome.name: run_folder / outcome.folder / PREPROCESSED
        for outcome in records
        if outcome.status == "succeeded"
    }
    return {
        name: SignalReport.load(report_path(unit)) for name, unit in units.items() if reported(unit)
    }


def measure_window(
    preset: Preset,
    profile: Profile,
    input_dir: Path,
    window: Window,
    records_folder: Path,
    folder: Path,
) -> None:
    """Window `window`, imaged into `folder` from the records of `records_folder`, measured
    beside its units: its image, with the band every record of it keeps usable (records_band);
    a passive or passive-active window's stacked correlations from their virtual source, its fk
    selection's measures with them, a muted line's noise on its correlations made again from
    its records before their muting, their files in the profile's folder under `input_dir`
    (not measured without them)."""
    image_report = measure_image(
        load_image(folder), ImageLimits(), records_band(window, records_folder)
    )
    image_report.save(report_path(folder / IMAGE_FILE))
    stacked = folder / PREPROCESSED
    if preset.mode == ProcessingMode.ACTIVE or not stacked.exists():
        return
    limits = SignalLimits()
    before = _correlations_before_muting(preset, profile, input_dir, window)
    report = measure_signal(
        Stream.load(stacked),
        limits,
        source="virtual",
        shot_time=0.0,  # the virtual source at the correlations' zero lag
        spectra=True,
        records_muted=muting_on(preset),
        before_muting=None if before is None else (before, 0.0),
        image_band=image_band(preset),
    )
    selection = load_selection(folder)
    chosen = selection_measures(selection, limits) if selection is not None else ()
    report.model_copy(update={"measures": (*report.measures, *chosen)}).save(report_path(stacked))


def records_band(window: Window, records_folder: Path) -> tuple[float, float] | None:
    """The band every record of `window` keeps usable, as their reports say: the highest low
    edge, the lowest high edge; None when none says one, or they keep none in common."""
    units = [record_folder(records_folder, name) / PREPROCESSED for name in window.records]
    bands = [
        band
        for unit in units
        if reported(unit) and (band := SignalReport.load(report_path(unit)).usable_band) is not None
    ]
    if not bands:
        return None
    low, high = max(band[0] for band in bands), min(band[1] for band in bands)
    return (low, high) if low < high else None


def _correlations_before_muting(
    preset: Preset, profile: Profile, input_dir: Path, window: Window
) -> Stream | None:
    """A muted passive-active window's stacked correlations made again from its records before
    their muting, as its pipeline made them; None on another line, or without them all."""
    if preset.mode != ProcessingMode.PASSIVE_ACTIVE or not muting_on(preset):
        return None
    by_name = {record.name: record for record in profile.records}
    streams: dict[str, Stream] = {}
    for name in window.records:
        found = (
            before_muting(preset, by_name[name], profile, input_dir) if name in by_name else None
        )
        if found is None:
            return None
        streams[name] = found[0]
    passive_active: PassiveActivePreset = preset
    try:
        return window_correlations(passive_active, window, streams)
    except Exception:  # a measure must not lose the window
        logger.exception("Could not correlate the records of %s before their muting", window.xmid)
        return None


def before_muting(
    preset: Preset, record: Record, profile: Profile, input_dir: Path
) -> tuple[Stream, float] | None:
    """`record` before its muting, and where its shot is on it (s): what its noise is measured
    on, a muting zeroing the noise window after the slowest arrival and a trigger's shift the
    one before the trigger (unmuted_record). None when it is not muted (its preprocessed record
    is the same), or its file is not at hand in the profile's folder under `input_dir`."""
    if not muting_on(preset) or not (input_dir / profile.name / record.name).exists():
        return None
    stream = unmuted_record(preset, record, profile, input_dir)
    return stream, shot_time_s(preset, record)


def shot_context(preset: Preset, record: Record) -> tuple[float, float | None]:
    """Where `record`'s shot is on its preprocessed file (s), and the shift its muting applied
    (None: off): with its muting on, at 0 once moved by the trigger; off, where its file puts it
    (0 when it says nothing)."""
    shift = trigger_shift_s(preset, record)
    return shot_time_s(preset, record) - shift, shift if muting_on(preset) else None


def image_band(preset: Preset) -> tuple[float, float] | None:
    """The band `preset`'s dispersion images use (its dispersion's min_frequency and
    max_frequency), what a signal's SNR and coherence are measured in; None when either is not
    set."""
    dispersion = stage_kwargs(preset, "dispersion")
    low, high = dispersion.get("min_frequency"), dispersion.get("max_frequency")
    if isinstance(low, int | float) and isinstance(high, int | float):
        return float(low), float(high)
    return None


def _span(profile: Profile) -> float:
    positions = [receiver.x for receiver in profile.receivers]
    return max(positions) - min(positions) if positions else 0.0
