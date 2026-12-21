"""A profile's processing: its mode, its windows, each record's steps (the records' or a record's
own) and each window's, written as YAML; the rules it must meet on a profile
(`check_processing`), and a record and a window's records as the profile reads them
(`read_record`, `window_records`)."""

from collections.abc import Iterable, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Self, override

from pydantic import Field

from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.io.profile_folder import read_stream
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.acquisition.profile import Profile, ProfileKind, Record
from sigpipe.objects.acquisition.window import Window, Windowing
from sigpipe.objects.model import Model, load_yaml, save_yaml
from sigpipe.objects.records.stream import Stream, span_sample_count
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.dispersion import DispersionFTAN, DispersionPhaseShift
from sigpipe.pipelines.steps.files import Save
from sigpipe.pipelines.steps.records import (
    IIR_MAX_FREQUENCY_NYQUIST_FRACTION,
    FilterIIR,
    Mute,
    Shift,
    SliceSegments,
    WhitenOnebitApodized,
)


class ProcessingMode(StrEnum):
    """How a profile is processed: an active profile as shots (active) or by interferometry on
    its shots (passive-active: each shot's gather cross-correlated with the receiver nearest the
    shot, the correlations stacked); a passive profile as ambient noise."""

    ACTIVE = "active"
    PASSIVE = "passive"
    PASSIVE_ACTIVE = "passive-active"


# The modes each kind of profile can be processed in, its own first.
MODES: dict[ProfileKind, tuple[ProcessingMode, ...]] = {
    ProfileKind.ACTIVE: (ProcessingMode.ACTIVE, ProcessingMode.PASSIVE_ACTIVE),
    ProfileKind.PASSIVE: (ProcessingMode.PASSIVE,),
}


# The steps that image a window's records.
DISPERSIONS = (DispersionPhaseShift, DispersionFTAN)


class ProfileProcessing(Model):
    """A profile's processing: in `mode`, its windows along the profile (`windowing`), each record's
    steps (`records`, run once on the whole record, the run's folder its own; a record named in
    `record_steps` its own instead, by its file's name: a shot's own trigger and mute) and each
    window's (`windows`, on its records cut to its receivers; a window named in `window_steps`
    its own instead, by its folder's name, xmid_<x>: a window's own band or segment selection).
    Written and read as YAML."""

    mode: ProcessingMode
    windowing: Windowing = Windowing()
    records: Pipeline
    record_steps: dict[str, Pipeline] = Field(default_factory=dict)
    windows: Pipeline
    window_steps: dict[str, Pipeline] = Field(default_factory=dict)

    def steps_of(self, record: str) -> Pipeline:
        """The steps record `record` (its file's name) runs: its own, else the records'."""
        return self.record_steps.get(record, self.records)

    def steps_of_window(self, folder: str) -> Pipeline:
        """The steps the window of folder `folder` (xmid_<x>, window_folder) runs: its own, else
        the windows'."""
        return self.window_steps.get(folder, self.windows)

    @override
    def save(self, path: Path) -> None:
        """This profile's processing written to `path` as YAML."""
        save_yaml(self, path)

    @override
    @classmethod
    def load(cls, path: Path) -> Self:
        """The profile's processing written in `path` (load_yaml: a misspelled step's or setting's
        likely name among its problems)."""
        return load_yaml(path, cls, "profile's processing")


def check_processing(processing: ProfileProcessing, profile: Profile) -> None:
    """`processing` checked against `profile` before any work: ValueError with every problem
    found, a line each. The rules its steps check in every window that depend on the profile,
    and those without which a step would leave nothing (a window past the records' data, an
    image outside the band kept). Each max_<x> above its min_<x> is the steps' own check."""
    if processing.mode not in MODES[profile.kind]:
        modes = " or ".join(f"'{mode}'" for mode in MODES[profile.kind])
        raise ValueError(
            f"The '{processing.mode}' processing does not fit {profile.kind} profile "
            f"'{profile.name}'. Use {modes}."
        )
    problems = [
        *_windowing_rules(processing, profile),
        *_record_steps_rules(processing, profile),
        *_window_steps_rules(processing, profile),
        *_file_rules(processing, profile),
        *_muting_rules(processing, profile),
        *_band_rules(processing, profile),
        *_slicing_rules(processing, profile),
    ]
    problems = list(dict.fromkeys(problems))  # a rule two records' steps break, said once
    if problems:
        raise ValueError(
            f"The '{processing.mode}' processing does not fit profile '{profile.name}':\n"
            + "\n".join(f"- {problem}" for problem in problems)
        )


def count_positions(profile: Profile, windowing: Windowing) -> int:
    """The window positions along `profile`, before any is skipped for want of a shot."""
    return len(
        range(0, len(profile.receivers) - windowing.receiver_count + 1, windowing.receiver_step)
    )


def muted(steps: Pipeline) -> bool:
    """Whether a record's `steps` mute it: a Shift or a Mute among them (a passive profile has
    neither)."""
    return any(isinstance(step, Shift | Mute) for step in steps.steps)


def trigger_shift(steps: Pipeline, record: Record) -> float:
    """The shift `record`'s `steps` give its time origin, s: their Shift's trigger_time_s or, left
    to None, the record's own trigger from its file (0 when it says none); 0 without a Shift, the
    record left as recorded."""
    shift = steps.first(Shift)
    if shift is None:
        return 0.0
    given_s = shift.trigger_time_s
    return float(given_s if given_s is not None else record.trigger_time_s or 0.0)


def muting_keeps_everything(steps: Pipeline, records: Iterable[Record]) -> bool:
    """Whether `steps` hold a Shift or a Mute that keep everything of `records`, which
    check_processing refuses: no time nor velocity to mute by, and no record moved by its trigger
    (trigger_shift)."""
    shift, mute = steps.first(Shift), steps.first(Mute)
    if shift is None and mute is None:
        return False
    bounds = ("min_time_s", "max_time_s", "min_velocity_m_per_s", "max_velocity_m_per_s")
    return (mute is None or all(getattr(mute, bound) is None for bound in bounds)) and not any(
        trigger_shift(steps, record) for record in records
    )


def shot_time(steps: Pipeline, record: Record) -> float:
    """Where `record`'s shot is on it as recorded, s: where its `steps`' Shift puts the time
    origin (trigger_shift), else its file's trigger, else 0."""
    if steps.first(Shift) is not None:
        return trigger_shift(steps, record)
    return float(record.trigger_time_s or 0.0)


def read_record(folder: Path, profile: Profile, record: Record) -> Stream:
    """`record` of `profile` read from profile folder `folder` as the processing reads it
    (read_stream): its traces in the order of the profile's receivers, which are all its
    acquisition's, its shot the source (a passive record has none: the first receiver stands in, as
    in build_windows), its trigger time the profile's (None: not known), which a Shift left to None
    takes."""
    source = record.source if record.source is not None else profile.receivers[0]
    stream = read_stream(
        folder, profile, record, LinearAcquisition(source=source, receivers=profile.receivers)
    )
    return stream.replace(trigger_time_s=record.trigger_time_s)


def window_records(window: Window, streams: Mapping[str, Stream]) -> list[Stream]:
    """The window's records from `streams` (each record's, by its file's name), cut to the
    window's receivers (each record its own, when some of its traces are excluded), on the
    window's acquisitions."""
    records: list[Stream] = []
    for index, name in enumerate(window.records):
        stream = streams[name]
        indices = window.record_receiver_indices(index)
        arrivals = None if stream.arrivals is None else tuple(stream.arrivals[i] for i in indices)
        records.append(
            stream.replace(
                amplitudes=stream.amplitudes[list(indices), :],
                acquisition=window.acquisitions[index],
                arrivals=arrivals,
            )
        )
    return records


def _windowing_rules(processing: ProfileProcessing, profile: Profile) -> list[str]:
    """The windows on the profile: none longer than it, nor a step past it, and one at least with
    a shot in its range."""
    windowing, receivers = processing.windowing, len(profile.receivers)
    problems = [
        f"windowing.{key} ({getattr(windowing, key)} receivers) must not exceed the {receivers} "
        f"receivers of profile '{profile.name}'."
        for key in ("receiver_count", "receiver_step")
        if getattr(windowing, key) > receivers
    ]
    if not problems and not build_windows(profile, windowing):
        problems.append(
            f"No window of profile '{profile.name}' has a valid shot: all "
            f"{count_positions(profile, windowing)} positions were skipped. Widen "
            "windowing.min_distance_m and windowing.max_distance_m, or change "
            "windowing.receiver_count."
        )
    return problems


def _record_steps_rules(processing: ProfileProcessing, profile: Profile) -> list[str]:
    """Each record given its own steps a record of the profile."""
    names = {record.name for record in profile.records}
    return [
        f"record_steps names record {name}, which profile '{profile.name}' does not hold."
        for name in processing.record_steps
        if name not in names
    ]


def _window_steps_rules(processing: ProfileProcessing, profile: Profile) -> list[str]:
    """Each window given its own steps a window the profile's windowing makes."""
    if not processing.window_steps:
        return []
    # Imported here: the folders' module reads a run's manifest, which holds a ProfileProcessing.
    from sigpipe.applications.profile.folder import window_folder

    made = {window_folder(window.xmid_m) for window in build_windows(profile, processing.windowing)}
    return [
        f"window_steps names window {name}, which the profile's windowing does not make."
        for name in processing.window_steps
        if name not in made
    ]


def _windows_steps(processing: ProfileProcessing) -> list[tuple[str, Pipeline]]:
    """Each set of steps the profile's windows run, with what a problem in it begins with (none for
    the windows', `window_steps[<folder>]: ` for a window's own)."""
    return [
        ("", processing.windows),
        *((f"window_steps[{name}]: ", steps) for name, steps in processing.window_steps.items()),
    ]


def _records_steps(
    processing: ProfileProcessing, profile: Profile
) -> list[tuple[str, Pipeline, tuple[Record, ...]]]:
    """Each set of steps the profile's records run, with what a problem in it begins with (none
    for the records', `record_steps[<name>]: ` for a record's own) and the records that run it;
    the records' left out where every record has its own."""
    own = processing.record_steps
    shared = tuple(record for record in profile.records if record.name not in own)
    found = [("", processing.records, shared)] if shared else []
    found += [
        (f"record_steps[{record.name}]: ", own[record.name], (record,))
        for record in profile.records
        if record.name in own
    ]
    return found


def _file_rules(processing: ProfileProcessing, profile: Profile) -> list[str]:
    """What the runner reads of a run's units: each record's saved stream, each window's saved
    image."""
    problems = [
        f"{where or 'records: '}no Save: each window reads its records' saved streams."
        for where, steps, _ in _records_steps(processing, profile)
        if steps.first(Save) is None
    ]
    for where, windows in _windows_steps(processing):
        steps = windows.steps
        imaged = [index for index, step in enumerate(steps) if isinstance(step, DISPERSIONS)]
        if not imaged or not any(isinstance(step, Save) for step in steps[imaged[-1] :]):
            problems.append(
                f"{where or 'windows: '}no Save after a DispersionPhaseShift or a DispersionFTAN: "
                "each window's image is read from its file."
            )
    return problems


def _muting_rules(processing: ProfileProcessing, profile: Profile) -> list[str]:
    """Each record's muting (the records' steps', a record's own) within what it mutes
    (_steps_muting_rules)."""
    return [
        problem
        for where, steps, records in _records_steps(processing, profile)
        for problem in _steps_muting_rules(steps, records, processing.mode, profile, where)
    ]


def _steps_muting_rules(
    steps: Pipeline,
    records: tuple[Record, ...],
    mode: ProcessingMode,
    profile: Profile,
    where: str,
) -> list[str]:
    """A muting that cuts something: a bound, or the trigger it applies (a shot's time origin,
    given or from each record's file); what each of `records`, which run `steps`, keeps once
    moved by its trigger, the pulse at the shot at least and a window that starts within it. A
    passive profile has no shot to mute from. Each problem begins with `where`."""
    shift, mute = steps.first(Shift), steps.first(Mute)
    if shift is None and mute is None:
        return []
    if mode == ProcessingMode.PASSIVE:
        return [
            f"{where}Shift and Mute count from a shot: a passive profile has none. Remove them."
        ]
    if muting_keeps_everything(steps, records):
        return [
            f"{where}Shift and Mute keep everything: give Mute a time or a velocity, or remove "
            "them."
        ]
    problems: list[str] = []
    shifts = {record.name: trigger_shift(steps, record) for record in records}
    # At least one sample kept after the slowest arrival: the trace at the shot never emptied.
    sample_s = 1 / profile.sampling_frequency_hz
    pulse = None if mute is None else mute.pulse_duration_at(profile.sampling_frequency_hz)
    if pulse is not None and pulse < sample_s * (1 - 1e-9):
        problems.append(
            f"{where}Mute.pulse_duration_s ({pulse:g} s) must be at least one sample of profile "
            f"'{profile.name}' ({sample_s:g} s): the trace at the shot would keep nothing."
        )
    # The record whose data, once moved by its trigger, ends first: every record keeps its part.
    record = min(records, key=lambda one: one.duration_s - shifts[one.name])
    shift_time_s = shifts[record.name]
    end_s = record.duration_s - shift_time_s
    if pulse is not None and pulse > end_s * (1 + 1e-9):
        problems.append(
            f"{where}The trigger ({shift_time_s:g} s) and Mute.pulse_duration_s ({pulse:g} s) "
            "exceed "
            "record "
            f"{record.name} ({record.duration_s:.2f} s): the pulse at the shot would not fit. "
            "Lower the trigger or the pulse."
        )
    elif pulse is None and end_s <= 0:
        problems.append(
            f"{where}The trigger ({shift_time_s:g} s) is past the end of record {record.name} "
            f"({record.duration_s:.2f} s): nothing would be kept. Lower the trigger."
        )
    if mute is not None and mute.min_time_s is not None and mute.min_time_s >= end_s:
        problems.append(
            f"{where}Mute.min_time_s ({mute.min_time_s:g} s) is past the end of record "
            f"{record.name}'s "
            "data "
            f"once moved by its trigger ({end_s:.2f} s): nothing would be kept."
        )
    return problems


def _band_rules(processing: ProfileProcessing, profile: Profile) -> list[str]:
    """Each band within the profile's, for each record's steps (the records', a record's own) with
    each window's (the windows', a window's own: _steps_band_rules)."""
    return [
        problem
        for where, steps, _ in _records_steps(processing, profile)
        for window_where, windows in _windows_steps(processing)
        for problem in _steps_band_rules(steps, windows, profile, where, window_where)
    ]


def _steps_band_rules(
    steps: Pipeline, windows: Pipeline, profile: Profile, where: str, window_where: str
) -> list[str]:
    """Each band within the profile's: the filter of a record's `steps` (a problem with it
    beginning with `where`) and the whitening of a window's `windows` (with `window_where`) below
    the Nyquist frequency, their derived tops above their bottoms; its images' within what they
    keep."""
    name, nyquist_hz = profile.name, profile.nyquist_frequency_hz
    problems: list[str] = []
    kept = (0.0, nyquist_hz)  # the band the filter and the whitening keep
    if (filtering := steps.first(FilterIIR)) is not None:
        if filtering.max_frequency_hz is None:
            top_hz = IIR_MAX_FREQUENCY_NYQUIST_FRACTION * nyquist_hz
            problems += [
                where + problem
                for problem in _below_derived(
                    "FilterIIR", filtering.min_frequency_hz, top_hz, profile
                )
            ]
        elif filtering.max_frequency_hz >= nyquist_hz:
            top_hz = filtering.max_frequency_hz
            problems.append(
                f"{where}FilterIIR.max_frequency_hz ({top_hz:g} Hz) must be below the Nyquist "
                f"frequency of profile '{name}' ({nyquist_hz:g} Hz)."
            )
        else:
            top_hz = filtering.max_frequency_hz
        kept = (filtering.min_frequency_hz, top_hz)
    if (whitening := windows.first(WhitenOnebitApodized)) is not None:
        top_hz = (
            whitening.max_frequency_hz if whitening.max_frequency_hz is not None else nyquist_hz
        )
        if whitening.max_frequency_hz is None:
            problems += [
                window_where + problem
                for problem in _below_derived(
                    "WhitenOnebitApodized", whitening.min_frequency_hz, top_hz, profile
                )
            ]
        problems += [
            window_where + problem
            for problem in _whitening_rules(
                whitening.min_frequency_hz, top_hz, whitening, windows, profile
            )
        ]
        kept = (max(kept[0], whitening.min_frequency_hz), min(kept[1], top_hz))
    if (dispersion := windows.first(DispersionPhaseShift)) is not None:
        low_hz, high_hz = dispersion.min_frequency_hz, dispersion.max_frequency_hz
        if low_hz >= nyquist_hz:
            problems.append(
                f"{window_where}DispersionPhaseShift.min_frequency_hz ({low_hz:g} Hz) must be "
                f"below the Nyquist frequency of profile '{name}' ({nyquist_hz:g} Hz)."
            )
        # The image within the band the filter and the whitening keep (the whole band without
        # them, which holds any image's: its top above 0, its bottom under the Nyquist
        # frequency): outside, noise alone.
        elif not (low_hz < kept[1] and high_hz > kept[0]):
            problems.append(
                f"{where}{window_where}DispersionPhaseShift's band ({low_hz:g}-{high_hz:g} Hz) is "
                f"outside the {kept[0]:g}-{kept[1]:g} Hz the filtering and the whitening keep: "
                "the image would hold noise alone."
            )
    return problems


def _below_derived(step: str, low_hz: float, top_hz: float, profile: Profile) -> list[str]:
    """A step's min_frequency_hz below the max_frequency_hz it takes left to None, `top_hz`."""
    if low_hz < top_hz:
        return []
    return [
        f"{step}.min_frequency_hz ({low_hz:g} Hz) must be below {step}.max_frequency_hz, which "
        "defaults "
        f"to {top_hz:g} Hz for profile '{profile.name}'. Lower {step}.min_frequency_hz or set "
        f"{step}.max_frequency_hz."
    ]


def _whitening_rules(
    low_hz: float,
    high_hz: float,
    whitening: WhitenOnebitApodized,
    windows: Pipeline,
    profile: Profile,
) -> list[str]:
    """An apodized whitening's band, from `low_hz` to `high_hz`, wider than its tapers and two of
    the frequency steps of the segments a window's `windows` cut at least (each segment is
    whitened on its own)."""
    slicing = windows.first(SliceSegments)
    if slicing is None or low_hz >= high_hz:
        return []
    band_hz, taper_hz = high_hz - low_hz, whitening.taper_bandwidth_hz
    # The frequency step on a segment: sampling rate / its samples.
    duration_s = slicing.segment_duration_s
    step_hz = profile.sampling_frequency_hz / span_sample_count(
        duration_s, profile.sampling_frequency_hz
    )
    problems: list[str] = []
    if band_hz <= taper_hz:
        problems.append(
            f"WhitenOnebitApodized.taper_bandwidth_hz ({taper_hz:g} Hz) must be smaller than the "
            f"band max_frequency_hz - min_frequency_hz ({band_hz:g} Hz)."
        )
    if int(band_hz / step_hz) < 2:
        problems.append(
            f"WhitenOnebitApodized: the band max_frequency_hz - min_frequency_hz ({band_hz:g} Hz) "
            "must "
            f"span at least 2 frequency steps of the {duration_s:g} s segments ({2 * step_hz:.3g} "
            "Hz). "
            "Widen the band or lengthen SliceSegments.segment_duration_s."
        )
    return problems


def _slicing_rules(processing: ProfileProcessing, profile: Profile) -> list[str]:
    """Segments that fit in every record, and that start no further apart than they last, in each
    window's steps (the windows', a window's own)."""
    shortest = min(record.duration_s for record in profile.records)
    problems: list[str] = []
    for where, windows in _windows_steps(processing):
        slicing = windows.first(SliceSegments)
        if slicing is None:
            continue
        duration_s, step_s = slicing.segment_duration_s, slicing.segment_step_s
        if step_s > duration_s:
            problems.append(
                f"{where}SliceSegments.segment_step_s ({step_s:g} s) must not exceed "
                f"SliceSegments.segment_duration_s ({duration_s:g} s)."
            )
        if duration_s > shortest:
            problems.append(
                f"{where}SliceSegments.segment_duration_s ({duration_s:g} s) must not exceed the "
                f"shortest record of profile '{profile.name}' ({shortest:g} s)."
            )
    return problems
