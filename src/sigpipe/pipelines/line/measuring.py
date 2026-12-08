"""A line's units measured as they are made, each one's report beside it: its records as
preprocess_records ends (SignalReport: their measures, usable band, each trace's SNR before its
muting, the line's reach; and their spectra), its windows as each is imaged (the image's
ImageReport; a passive or passive-active window's stacked correlations' SignalReport, and their
spectra). Their picks, inversions and soil columns are measured by their writers (save_curves,
finish_window, invert_window_petro); a run from before its reports, all of them again
(measure_run), what holds none said by unmeasured; and the line's products not saved, saved
(products.py)."""

import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sigpipe.algorithms.imaging.spectra import stream_spectra
from sigpipe.algorithms.measures.image import measure_image
from sigpipe.algorithms.measures.signal import line_reach, measure_signal, selection_measures
from sigpipe.algorithms.measures.traces import trace_snrs
from sigpipe.dataio.dispersion.picks import CURVES_FILE, load_curves, save_curve_report
from sigpipe.dataio.inversion.files import RESULT_FILE, load_result
from sigpipe.dataio.inversion.measuring import save_model_report
from sigpipe.dataio.inversion.window import load_chains, save_chains
from sigpipe.dataio.petro_model.files import MODEL_FILE
from sigpipe.dataio.petro_model.measuring import save_soil_report
from sigpipe.dataio.run import load_image
from sigpipe.dataio.selection_plotting import load_selection
from sigpipe.objects.limits import ImageLimits, SignalLimits
from sigpipe.objects.profile import ProcessingMode, Profile, ProfileKind, Record
from sigpipe.objects.report import SignalReport, report_path, reported
from sigpipe.objects.seismic_files import read_streams
from sigpipe.objects.stream import Stream
from sigpipe.objects.window import Window
from sigpipe.pipelines.figures.spectra import plot_trace_spectra
from sigpipe.pipelines.figures.style import save_figure
from sigpipe.pipelines.line.folder import (
    IMAGE_FILE,
    MANIFEST_FILE,
    RECORDS_FOLDER,
    SPECTRA_FIGURE,
    SPECTRA_FILE,
    STREAM_FILE,
    WINDOW_FILE,
    record_folder,
    window_folders,
)
from sigpipe.pipelines.line.manifest import RecordOutcome, RunManifest
from sigpipe.pipelines.line.processing import (
    DISPERSIONS,
    LineProcessing,
    muted,
    record_acquisition,
    shot_time,
    trigger_shift,
    window_records,
)
from sigpipe.pipelines.line.products import save_line, save_line_figures
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.files import Plot, Save
from sigpipe.pipelines.steps.processing import Mute, Shift

logger = logging.getLogger(__name__)


def measure_records(
    run_folder: Path,
    processing: LineProcessing,
    profile: Profile,
    profile_folder: Path,
    records: Sequence[RecordOutcome],
) -> None:
    """Each of `records` that run `run_folder` processed with `processing`, measured beside it:
    its report and its spectra; one `profile` no longer holds, not (its shot is the profile's to
    say). A muted record's noise is measured before its muting, from its file in
    `profile_folder`, when at hand. On an active line, each trace's SNR first, and the line's
    reach from them (line_reach), each record then measured within it."""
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
        for record, _ in done
        if (found := record_before_muting(processing, record, profile, profile_folder)) is not None
    }
    snrs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for record, path in done if active else ():
        stream, shot = unmuted.get(record.name) or (
            Stream.load(path),
            shot_context(processing, record)[0],
        )
        found = trace_snrs(
            stream,
            limits.min_group_velocity,
            limits.max_group_velocity,
            limits.window_padding,
            shot,
        )
        if found is not None:
            snrs[record.name] = found
    reach = line_reach(list(snrs.values()), limits, _span(profile)) if active else None
    band = image_band(processing)
    for record, path in done:
        stream = Stream.load(path)
        shot, applied_shift = shot_context(processing, record)
        report = measure_signal(
            stream,
            limits,
            source="shot" if active else "none",
            shot_time=shot,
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
            _save_spectra(stream, path.parent, report.usable_band)
        except Exception:  # a figure must not lose the report
            logger.exception("Could not draw the spectra of %s", path.parent)


def measure_run(run_folder: Path, profile_folder: Path, silex_model: str | None = None) -> None:
    """Every unit of run `run_folder` (its profile as the run read it, its records' files in
    `profile_folder`) measured again from its files, each one's report saved beside it as its
    writer saves it (a run from before its reports): its records, its windows' images and
    correlations, their picks, their inversions (and their chains) and, with `silex_model`,
    their soil columns of that Silex model; then the line's products not saved since, saved with
    their figures (save_line)."""
    manifest = RunManifest.load(run_folder / MANIFEST_FILE)
    processing, profile = manifest.processing, manifest.profile
    measure_records(run_folder, processing, profile, profile_folder, manifest.records)
    for unit in window_folders(run_folder):
        folder = run_folder / unit
        if (folder / IMAGE_FILE).exists():
            window = Window.load(folder / WINDOW_FILE)
            measure_window(
                processing, profile, profile_folder, window, run_folder / RECORDS_FOLDER, folder
            )
            save_curve_report(folder, load_image(folder), load_curves(folder))
        if (result := load_result(folder)) is not None:
            save_model_report(folder, result)
            save_chains(folder, result)
        if silex_model is not None and (folder / MODEL_FILE).exists():
            save_soil_report(folder, silex_model)
    save_line_figures(run_folder, save_line(run_folder, silex_model))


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
        units += [folder / IMAGE_FILE, folder / STREAM_FILE]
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


def measure_window(
    processing: LineProcessing,
    profile: Profile,
    profile_folder: Path,
    window: Window,
    records_folder: Path,
    folder: Path,
) -> None:
    """Window `window`, imaged into `folder` from the records of `records_folder`, measured
    beside its units: its image, with the band every record of it keeps usable (records_band);
    a passive or passive-active window's stacked correlations from their virtual source, with
    their spectra and its f-k selection's measures, a muted line's noise on its correlations
    made again from its records before their muting, their files in `profile_folder` (not
    measured without them)."""
    image_report = measure_image(
        load_image(folder), ImageLimits(), records_band(window, records_folder)
    )
    image_report.save(report_path(folder / IMAGE_FILE))
    stacked = folder / STREAM_FILE
    if processing.mode == ProcessingMode.ACTIVE or not stacked.exists():
        return
    limits = SignalLimits()
    correlations = Stream.load(stacked)
    before = _correlations_before_muting(processing, profile, profile_folder, window)
    report = measure_signal(
        correlations,
        limits,
        source="virtual",
        shot_time=0.0,  # the virtual source at the correlations' zero lag
        spectra=True,
        records_muted=muted(processing),
        before_muting=None if before is None else (before, 0.0),
        image_band=image_band(processing),
    )
    selection = load_selection(folder)
    chosen = selection_measures(selection, limits) if selection is not None else ()
    report.model_copy(update={"measures": (*report.measures, *chosen)}).save(report_path(stacked))
    try:
        _save_spectra(correlations, folder, None)
    except Exception:  # a figure must not lose the report
        logger.exception("Could not draw the spectra of %s", folder)


def records_band(window: Window, records_folder: Path) -> tuple[float, float] | None:
    """The band every record of `window` keeps usable, as their reports say: the highest low
    edge, the lowest high edge; None when none says one, or they keep none in common."""
    units = [record_folder(records_folder, name) / STREAM_FILE for name in window.records]
    bands = [
        band
        for unit in units
        if reported(unit) and (band := SignalReport.load(report_path(unit)).usable_band) is not None
    ]
    if not bands:
        return None
    low, high = max(band[0] for band in bands), min(band[1] for band in bands)
    return (low, high) if low < high else None


def shot_context(processing: LineProcessing, record: Record) -> tuple[float, float | None]:
    """Where `record`'s shot is on its processed file (s), and the shift its muting applied
    (None: not muted): muted, at 0 once moved by the trigger; not, where its file puts it (0
    when it says nothing)."""
    shift = trigger_shift(processing, record)
    return shot_time(processing, record) - shift, shift if muted(processing) else None


def image_band(processing: LineProcessing) -> tuple[float, float] | None:
    """The band `processing`'s images use (its first dispersion's min_frequency and
    max_frequency): what a signal's SNR and coherence are measured in; None without one."""
    dispersion = next(
        (step for step in processing.windows.steps if isinstance(step, DISPERSIONS)), None
    )
    if dispersion is None:
        return None
    return dispersion.min_frequency, dispersion.max_frequency


def record_before_muting(
    processing: LineProcessing, record: Record, profile: Profile, profile_folder: Path
) -> tuple[Stream, float] | None:
    """`record` before its muting, and where its shot is on it (s): what its noise is measured
    on, a muting zeroing the noise window after the slowest arrival and a trigger's shift the
    one before the trigger. Its file read and run through the records' steps in memory, without
    Shift and Mute (its times the file's, its shot at shot_time). None when it is not muted (its
    processed record is the same), or its file is not in `profile_folder`."""
    path = profile_folder / record.name
    if not muted(processing) or not path.exists():
        return None
    (raw,) = read_streams([path], [record_acquisition(record, profile)])
    (stream,) = _in_memory(processing.records.without(Shift, Mute)).run([raw])
    return stream, shot_time(processing, record)


def _correlations_before_muting(
    processing: LineProcessing, profile: Profile, profile_folder: Path, window: Window
) -> Stream | None:
    """A muted passive-active window's stacked correlations made again from its records before
    their muting, by its steps before its image; None on another line, or without them all."""
    if processing.mode != ProcessingMode.PASSIVE_ACTIVE or not muted(processing):
        return None
    by_name = {record.name: record for record in profile.records}
    streams: dict[str, Stream] = {}
    for name in window.records:
        found = (
            record_before_muting(processing, by_name[name], profile, profile_folder)
            if name in by_name
            else None
        )
        if found is None:
            return None
        streams[name] = found[0]
    steps = processing.windows.steps
    imaged = next(
        (index for index, step in enumerate(steps) if isinstance(step, DISPERSIONS)), len(steps)
    )
    correlating = _in_memory(processing.windows.replace(steps=steps[:imaged]))
    try:
        (correlations,) = correlating.run(window_records(window, streams))
    except Exception:  # a measure must not lose the window
        logger.exception("Could not correlate the records of %s before their muting", window.xmid)
        return None
    return correlations


def _in_memory(steps: Pipeline) -> Pipeline:
    """`steps` without those that write their objects to files (Save, Plot): run in memory."""
    return steps.without(Save, Plot)


def _span(profile: Profile) -> float:
    positions = [receiver.x for receiver in profile.receivers]
    return max(positions) - min(positions) if positions else 0.0


def _save_spectra(stream: Stream, folder: Path, band: tuple[float, float] | None) -> None:
    """`stream`'s spectra in `folder` (SPECTRA_FILE), `band` drawn over them, and their figure
    (SPECTRA_FIGURE), for a view to show them without computing them."""
    low, high = band if band is not None else (None, None)
    spectra = stream_spectra(stream, min_frequency=low, max_frequency=high)
    spectra.save(folder / SPECTRA_FILE)
    figure = plot_trace_spectra(spectra)
    save_figure(figure, folder / SPECTRA_FIGURE)
    plt.close(figure)
