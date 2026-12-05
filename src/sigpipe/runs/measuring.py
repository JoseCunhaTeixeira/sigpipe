"""A line's records measured as they are made (preprocess_records ends with it): each preprocessed
record's report beside it (SignalReport: its measures, its usable band, each trace's SNR before its
muting, the line's reach) and its spectra, its usable band drawn; read back by record."""

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sigpipe.algorithms.presets import Preset, stage_kwargs
from sigpipe.algorithms.quality.measures import (
    SignalLimits,
    SignalReport,
    line_reach,
    measure_signal,
)
from sigpipe.algorithms.quality.signal import trace_snrs
from sigpipe.base.profile import Profile, ProfileKind, Record
from sigpipe.base.stream import Stream
from sigpipe.dataio.run.models import RecordOutcome
from sigpipe.dataio.run.reports import load_report, save_report
from sigpipe.dataio.signal_plotting import save_spectra
from sigpipe.dataio.stream.loading import load_stream
from sigpipe.transformers.composites import (
    PREPROCESSED,
    muting_on,
    shot_time_s,
    trigger_shift_s,
    unmuted_record,
)

logger = logging.getLogger(__name__)


def measure_records(
    run_folder: Path, preset: Preset, profile: Profile, records: Sequence[RecordOutcome]
) -> None:
    """Each of `records` that run `run_folder` preprocessed with `preset`, measured beside it:
    its report and its spectra. A muted record's noise is measured before its muting. On an
    active line, each trace's SNR first, and the line's reach from them (line_reach), each
    record then measured within it."""
    limits = SignalLimits()
    active = profile.kind == ProfileKind.ACTIVE
    by_name = {record.path.name: record for record in profile.records}
    done = [
        (by_name[outcome.name], path)
        for outcome in records
        if outcome.status == "succeeded"
        and (path := run_folder / outcome.folder / PREPROCESSED).exists()
    ]
    unmuted = {
        record.path.name: found
        for record, _ in done
        if (found := before_muting(preset, record, profile)) is not None
    }
    snrs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for record, path in done if active else ():
        stream, shot_s = unmuted.get(record.path.name) or (
            load_stream([path])[0],
            shot_context(preset, record)[0],
        )
        found = trace_snrs(stream, limits.vg_min, limits.vg_max, limits.pad_s, shot_s)
        if found is not None:
            snrs[record.path.name] = found
    reach_m = line_reach(list(snrs.values()), limits, _span(profile)) if active else None
    band = image_band(preset)
    for record, path in done:
        stream = load_stream([path])[0]
        shot_s, applied_s = shot_context(preset, record)
        report = measure_signal(
            stream,
            limits,
            source="shot" if active else "none",
            shot_s=shot_s,
            applied_s=applied_s,
            reach_m=reach_m,
            before_muting=unmuted.get(record.path.name),
            spectra=True,
            image_band=band,
        )
        save_report(path, report.model_copy(update={"snrs": snrs.get(record.path.name)}))
        try:
            save_spectra(stream, path.parent, report.band)
        except Exception:  # a figure must not lose the report
            logger.exception("Could not draw the spectra of %s", path.parent)


def record_reports(run_folder: Path, records: Sequence[RecordOutcome]) -> dict[str, SignalReport]:
    """The reports of `records` that run `run_folder` preprocessed and measured, by record
    name: those saved, as new as their records."""
    return {
        outcome.name: report
        for outcome in records
        if outcome.status == "succeeded"
        and (report := load_report(run_folder / outcome.folder / PREPROCESSED, SignalReport))
        is not None
    }


def before_muting(preset: Preset, record: Record, profile: Profile) -> tuple[Stream, float] | None:
    """`record` before its muting, and where its shot is on it (s): what its noise is measured
    on, a muting zeroing the noise window after the slowest arrival and a trigger's shift the
    one before the trigger (unmuted_record). In single precision: a line's records are held at
    once. None when it is not muted (its preprocessed record is the same), or its input is not
    at hand."""
    if not muting_on(preset) or not record.path.exists():
        return None
    stream = unmuted_record(preset, record, profile)
    return stream.replace(xt=np.asarray(stream.xt, dtype=np.float32)), shot_time_s(preset, record)


def shot_context(preset: Preset, record: Record) -> tuple[float, float | None]:
    """Where `record`'s shot is on its preprocessed file (s), and the shift its muting applied
    (None: off): with its muting on, at 0 once moved by the trigger; off, where its file puts it
    (0 when it says nothing)."""
    shift = trigger_shift_s(preset, record)
    return shot_time_s(preset, record) - shift, shift if muting_on(preset) else None


def image_band(preset: Preset) -> tuple[float, float] | None:
    """The band `preset`'s dispersion images use (its dispersion's fmin and fmax), what a
    signal's SNR and coherence are measured in; None when either is not set."""
    dispersion = stage_kwargs(preset, "dispersion")
    fmin, fmax = dispersion.get("fmin"), dispersion.get("fmax")
    if isinstance(fmin, int | float) and isinstance(fmax, int | float):
        return float(fmin), float(fmax)
    return None


def _span(profile: Profile) -> float:
    positions = [receiver.x for receiver in profile.receivers]
    return max(positions) - min(positions) if positions else 0.0
