"""A profile's units measured as they are made, each one's report beside it: its records as
preprocess_records ends (SignalReport: their measures, usable band, each trace's SNR before its
muting, the profile's reach; and their spectra), its windows as each is imaged (the image's
ImageReport; a passive or passive-active window's stacked correlations' SignalReport, and their
spectra; how many stacks they make, a geometry each, when more than one). Their picks,
inversions and soil columns are measured by their writers (save_curves, finish_window,
invert_window_petro); a run from before its reports, all of them again (measure_run), what holds
none said by unmeasured; and the profile's products not saved, saved (products.py)."""

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sigpipe.algorithms.inversion.dispersion.petro.catalog import check_silex_model
from sigpipe.algorithms.measures.image import measure_image
from sigpipe.algorithms.measures.signal import (
    measure_signal,
    profile_reach,
    selection_measures,
    stack_measures,
)
from sigpipe.algorithms.measures.traces import trace_snrs
from sigpipe.algorithms.records.spectra import common_band, stream_spectra
from sigpipe.applications.profile.folder import (
    IMAGE_FILE,
    RECORDS_FOLDER,
    STREAM_FILE,
    UNMUTED_FILE,
    WINDOW_FILE,
    load_image,
    load_selection,
    record_folder,
    spectra_files,
    window_folder,
    window_folders,
    window_stacks,
)
from sigpipe.applications.profile.inversion import (
    RESULT_FILE,
    load_chains,
    load_result,
    save_chains,
    save_model_report,
)
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RecordOutcome, RunManifest
from sigpipe.applications.profile.petro import MODEL_FILE, save_soil_report
from sigpipe.applications.profile.picking import CURVES_FILE, load_curves, save_curve_report
from sigpipe.applications.profile.processing import (
    DISPERSIONS,
    ProcessingMode,
    ProfileProcessing,
    muted,
    read_record,
    shot_time,
    trigger_shift,
    window_records,
)
from sigpipe.applications.profile.products import save_profile_figures, save_profile_products
from sigpipe.figures.records import plot_trace_spectra
from sigpipe.figures.style import save_figure
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.acquisition.profile import Profile, ProfileKind, Record
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.coordinate import POSITION_MARGIN_M
from sigpipe.objects.measures.limits import ImageLimits, SignalLimits
from sigpipe.objects.measures.report import SignalReport, report_path, reported
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.files import Plot, Save
from sigpipe.pipelines.steps.records import Mute, Shift

logger = logging.getLogger(__name__)


def measure_records(
    run_folder: Path,
    processing: ProfileProcessing,
    profile: Profile,
    records: Sequence[RecordOutcome],
) -> None:
    """Each of `records` that run `run_folder` processed with `processing`, measured beside it:
    its report and its spectra; one `profile` no longer holds, not (its shot is the profile's to
    say). A muted record's noise is measured before its muting, on the stream the records' stage
    saved so (record_before_muting), when at hand. On an active profile, each trace's SNR first, and
    the profile's reach from them (profile_reach), each record then measured within it."""
    limits = SignalLimits()
    active = profile.kind == ProfileKind.ACTIVE
    by_name = {record.name: record for record in profile.records}
    done = [
        (by_name[outcome.name], path)
        for outcome in records
        if outcome.status == "succeeded"
        and outcome.name in by_name
        and (path := run_folder / outcome.folder / STREAM_FILE).exists()
    ]
    unmuted = {
        record.name: found
        for record, path in done
        if (found := record_before_muting(processing, record, path.parent)) is not None
    }
    snrs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for record, path in done if active else ():
        stream, shot = unmuted.get(record.name) or (
            Stream.load(path),
            shot_context(processing, record)[0],
        )
        found = trace_snrs(
            stream,
            limits.min_group_velocity_m_per_s,
            limits.max_group_velocity_m_per_s,
            limits.window_padding_s,
            shot,
        )
        if found is not None:
            snrs[record.name] = found
    reach_m = profile_reach(list(snrs.values()), limits, _span(profile)) if active else None
    band_hz = image_band(processing.windows)
    for record, path in done:
        stream = Stream.load(path)
        shot, applied_shift_s = shot_context(processing, record)
        report = measure_signal(
            stream,
            limits,
            source="shot" if active else "none",
            shot_time_s=shot,
            applied_shift_s=applied_shift_s,
            reach_m=reach_m,
            before_muting=unmuted.get(record.name),
            spectra=True,
            image_band_hz=band_hz,
        )
        distances_m, snrs_db = snrs.get(record.name) or (None, None)
        report.model_copy(update={"trace_distances_m": distances_m, "trace_snrs_db": snrs_db}).save(
            report_path(path)
        )
        try:
            _save_spectra(stream, path, report.usable_band_hz)
        except Exception:  # a figure must not lose the report
            logger.exception("Could not draw the spectra of %s", path.parent)


def measure_run(
    run_folder: Path, profile_folder: Path, silex_model_folder: Path | None = None
) -> None:
    """Every unit of run `run_folder` (its profile as the run read it, its records' files in
    `profile_folder`) measured again from its files, each one's report saved beside it as its
    writer saves it (a run from before its reports): its records (a muted run's from before its
    records' stage saved them before their muting, those made first from their files:
    save_before_muting), its windows' images and correlations, their picks, their inversions (and their chains) and, with `silex_model_folder`,
    their soil columns of the Silex model in that folder (ValueError, nothing measured, when it
    is refused: check_silex_model); then the profile's products not saved since, saved with their
    figures (save_profile_products)."""
    card = None if silex_model_folder is None else check_silex_model(silex_model_folder)
    manifest = RunManifest.load(run_folder / MANIFEST_FILE)
    processing, profile = manifest.processing, manifest.profile
    by_name = {record.name: record for record in profile.records}
    for outcome in manifest.records:
        # A muted record of a run from before its records' stage saved them before their muting.
        folder = run_folder / outcome.folder
        record = by_name.get(outcome.name)
        steps = processing.steps_of(outcome.name)
        if (
            outcome.status == "succeeded"
            and record is not None
            and muted(steps)
            and not (folder / UNMUTED_FILE).exists()
            and (profile_folder / record.name).exists()
        ):
            save_before_muting(steps, read_record(profile_folder, profile, record), folder)
    measure_records(run_folder, processing, profile, manifest.records)
    for unit in window_folders(run_folder):
        folder = run_folder / unit
        if (folder / IMAGE_FILE).exists():
            window = Window.load(folder / WINDOW_FILE)
            measure_window(processing, profile, window, run_folder / RECORDS_FOLDER, folder)
            save_curve_report(folder, load_image(folder), load_curves(folder))
        if (result := load_result(folder)) is not None:
            save_model_report(folder, result)
            save_chains(folder, result)
        if card is not None and (folder / MODEL_FILE).exists():
            save_soil_report(folder, card)
    save_profile_figures(run_folder, save_profile_products(run_folder, silex_model_folder))


def unmeasured(run_folder: Path) -> tuple[Path, ...]:
    """The units of run `run_folder` that measure_run measures and that hold no report
    (reported: a run from before its reports, or a unit written again since): its processed
    records, its windows' images and stacked correlations, and, in a window with its mode 0 picked,
    its curves, its inversion (its chains too) and its soil column, each measured against that
    mode 0."""
    manifest = RunManifest.load(run_folder / MANIFEST_FILE)
    units = [
        run_folder / outcome.folder / STREAM_FILE
        for outcome in manifest.records
        if outcome.status == "succeeded"
    ]
    for unit in window_folders(run_folder):
        folder = run_folder / unit
        units += [folder / IMAGE_FILE, *window_stacks(folder)]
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
    """The reports of `records` that run `run_folder` processed and measured, by record name:
    those saved, as new as their records."""
    units = {
        outcome.name: run_folder / outcome.folder / STREAM_FILE
        for outcome in records
        if outcome.status == "succeeded"
    }
    return {
        name: SignalReport.load(report_path(unit)) for name, unit in units.items() if reported(unit)
    }


def measured_reach_m(reports: Mapping[str, SignalReport]) -> float | None:
    """The profile's reach its records were measured within, as their `reports` say (measure_records
    finds it once, from every record, and each report holds it); None where none was measured (a
    passive profile, no report). ValueError for reports measured within different reaches (measured
    apart: measure the run's records again)."""
    reaches_m = [report.reach_m for report in reports.values()]
    known_m = [reach_m for reach_m in reaches_m if reach_m is not None]
    if not known_m:
        return None
    if len(known_m) < len(reaches_m) or max(known_m) - min(known_m) > POSITION_MARGIN_M:
        raise ValueError(
            "The records were measured over different reaches. Measure the run's records again."
        )
    return known_m[0]


def measure_window(
    processing: ProfileProcessing,
    profile: Profile,
    window: Window,
    records_folder: Path,
    folder: Path,
) -> None:
    """Window `window`, imaged into `folder` from the records of `records_folder`, measured
    beside its units: its image, with the band every record of it keeps usable (records_band);
    a passive or passive-active window's stacks of correlations (window_stacks: two where its
    records make two geometries), each from its virtual source, with its spectra, the window's
    f-k selection's measures and how many stacks it holds, a muted profile's noise on its
    correlations made again from its records before their muting, as the records' stage saved
    them (not measured without them)."""
    image_report = measure_image(
        load_image(folder), ImageLimits(), records_band(window, records_folder)
    )
    image_report.save(report_path(folder / IMAGE_FILE))
    stacks = window_stacks(folder)
    if processing.mode == ProcessingMode.ACTIVE or not stacks:
        return
    limits = SignalLimits()
    befores = _correlations_before_muting(processing, profile, window, records_folder)
    selection = load_selection(folder)
    chosen = selection_measures(selection, limits) if selection is not None else ()
    window_measures = (*chosen, *stack_measures(len(stacks)))
    for index, stacked in enumerate(stacks):
        correlations = Stream.load(stacked)
        before = None if befores is None or index >= len(befores) else befores[index]
        report = measure_signal(
            correlations,
            limits,
            source="virtual",
            shot_time_s=0.0,  # the virtual source at the correlations' zero lag
            spectra=True,
            records_muted=window_muted(processing, window),
            before_muting=None if before is None else (before, 0.0),
            image_band_hz=image_band(processing.steps_of_window(window_folder(window.xmid_m))),
        )
        report.model_copy(
            update={
                "measures": (*report.measures, *window_measures),
                "virtual_source": known_acquisition(correlations.acquisition).source,
            }
        ).save(report_path(stacked))
        try:
            _save_spectra(correlations, stacked, None)
        except Exception:  # a figure must not lose the report
            logger.exception("Could not draw the spectra of %s", stacked)


def records_band(window: Window, records_folder: Path) -> tuple[float, float] | None:
    """The band every record of `window` keeps usable, as their reports say: the highest low
    edge, the lowest high edge; None when none says one, or they keep none in common."""
    units = [record_folder(records_folder, name) / STREAM_FILE for name in window.records]
    bands_hz = [
        band_hz
        for unit in units
        if reported(unit)
        and (band_hz := SignalReport.load(report_path(unit)).usable_band_hz) is not None
    ]
    return common_band(bands_hz)


def shot_context(processing: ProfileProcessing, record: Record) -> tuple[float, float | None]:
    """Where `record`'s shot is on its processed file (s), and the shift its muting applied
    (None: not muted): muted, at 0 once moved by the trigger; not, where its file puts it (0
    when it says nothing)."""
    steps = processing.steps_of(record.name)
    shift = trigger_shift(steps, record)
    return shot_time(steps, record) - shift, shift if muted(steps) else None


def window_muted(processing: ProfileProcessing, window: Window) -> bool:
    """Whether `processing` mutes a record of `window`."""
    return any(muted(processing.steps_of(name)) for name in window.records)


def image_band(windows: Pipeline) -> tuple[float, float] | None:
    """The band the images of a window's steps `windows` use (their first dispersion's
    min_frequency_hz and max_frequency_hz): what a signal's SNR and coherence are measured in;
    None without one. A record's in the profile's windows' band (ProfileProcessing.windows)."""
    dispersion = next((step for step in windows.steps if isinstance(step, DISPERSIONS)), None)
    if dispersion is None:
        return None
    return dispersion.min_frequency_hz, dispersion.max_frequency_hz


def save_before_muting(steps: Pipeline, raw: Stream, folder: Path) -> None:
    """Record `raw` (as read from its file: read_record) run through its `steps` without Shift
    and Mute, saved in its record's `folder` (UNMUTED_FILE): what its noise is measured on
    (record_before_muting); nothing for steps that do not mute."""
    if not muted(steps):
        return
    (stream,) = _in_memory(steps.without(Shift, Mute)).run([raw])
    stream.save(folder / UNMUTED_FILE)


def record_before_muting(
    processing: ProfileProcessing, record: Record, folder: Path
) -> tuple[Stream, float] | None:
    """`record` before its muting, and where its shot is on it (s): what its noise is measured
    on, a muting zeroing the noise window after the slowest arrival and a trigger's shift the
    one before the trigger. Its records' steps without Shift and Mute, as the records' stage saved
    them in its `folder` (UNMUTED_FILE: its times the file's, its shot at shot_time_s). None when
    it is not muted (its processed record is the same), or the folder holds none (a run from
    before the stage saved it)."""
    path = folder / UNMUTED_FILE
    steps = processing.steps_of(record.name)
    if not muted(steps) or not path.exists():
        return None
    return Stream.load(path), shot_time(steps, record)


def _correlations_before_muting(
    processing: ProfileProcessing, profile: Profile, window: Window, records_folder: Path
) -> list[Stream] | None:
    """A muted passive-active window's stacks of correlations made again from its records before
    their muting (record_before_muting, in `records_folder`), by its steps before its image, a
    geometry each in the order window_stacks holds them; None on another profile, or without them
    all."""
    if processing.mode != ProcessingMode.PASSIVE_ACTIVE or not window_muted(processing, window):
        return None
    by_name = {record.name: record for record in profile.records}
    streams: dict[str, Stream] = {}
    for name in window.records:
        found = (
            record_before_muting(processing, by_name[name], record_folder(records_folder, name))
            if name in by_name
            else None
        )
        if found is None:
            return None
        streams[name] = found[0]
    windows = processing.steps_of_window(window_folder(window.xmid_m))
    steps = windows.steps
    imaged = next(
        (index for index, step in enumerate(steps) if isinstance(step, DISPERSIONS)), len(steps)
    )
    correlating = _in_memory(windows.replace(steps=steps[:imaged]))
    try:
        correlations = correlating.run(window_records(window, streams))
    except Exception:  # a measure must not lose the window
        logger.exception("Could not correlate the records of %s before their muting", window.xmid_m)
        return None
    return correlations


def _in_memory(steps: Pipeline) -> Pipeline:
    """`steps` without those that write their objects to files (Save, Plot): run in memory."""
    return steps.without(Save, Plot)


def _span(profile: Profile) -> float:
    positions_m = [receiver.x_m for receiver in profile.receivers]
    return max(positions_m) - min(positions_m) if positions_m else 0.0


def _save_spectra(stream: Stream, unit: Path, band_hz: tuple[float, float] | None) -> None:
    """`stream`'s spectra beside its file `unit`, `band_hz` drawn over them, and their figure
    (spectra_files), for a view to show them without computing them."""
    low, high = band_hz if band_hz is not None else (None, None)
    spectra = stream_spectra(stream, min_frequency_hz=low, max_frequency_hz=high)
    spectra_file, figure_file = spectra_files(unit)
    spectra.save(spectra_file)
    figure = plot_trace_spectra(spectra)
    save_figure(figure, figure_file)
    plt.close(figure)
