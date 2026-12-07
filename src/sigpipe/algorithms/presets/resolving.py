"""Fitting a preset to a profile: the values derived from the acquisition, and the rules sigpipe
checks inside every window, checked once against the profile before any work."""

import contextlib
from typing import Any

from sigpipe.algorithms.presets.making import make_preset
from sigpipe.algorithms.presets.models import ActivePreset, PassivePreset, PresetError
from sigpipe.algorithms.presets.stages import STAGES
from sigpipe.objects.profile import MODES, ProcessingMode, Profile

# A switched-on IIR filter without max_frequency stops just below the Nyquist frequency: sigpipe's
# filter requires max_frequency < Nyquist.
IIR_MAX_FREQUENCY_NYQUIST_FRACTION = 0.95


def resolve_preset[P: ActivePreset | PassivePreset](preset: P, profile: Profile) -> P:
    """`preset` with every value left to None derived from `profile`, and checked against it.

    Every problem is reported at once, one line each, in a single PresetError.
    """
    if preset.mode not in MODES[profile.kind]:
        modes = " or ".join(f"'{mode}'" for mode in MODES[profile.kind])
        raise PresetError(
            f"Preset '{preset.mode}' does not fit {profile.kind} profile '{profile.name}': use "
            f"{modes}."
        )

    values = preset.model_dump()
    problems = _derive_values(values, profile) + _sigpipe_rules(values, profile)
    if problems:
        raise PresetError(
            f"Preset '{preset.mode}' does not fit profile '{profile.name}':\n"
            + "\n".join(f"- {problem}" for problem in problems)
        )

    # Validating again runs every other check on the completed values.
    return type(preset).model_validate(values)


def method_defaults(mode: str, profile: Profile) -> dict[str, dict[str, dict[str, Any]]]:
    """For each stage of preset `mode` with a choice of methods, each method's values for
    `profile` (those the profile derives filled in): what a form offers when its method
    changes. A method whose derived values clash with the profile keeps its own defaults; one
    the preset cannot start without more values is left out. The rules a run must meet (a
    muting that cuts something) are not a form's: its values are filled in all the same."""
    methods: dict[str, dict[str, dict[str, Any]]] = {}
    for name, stage in STAGES[ProcessingMode(mode)].items():
        if not stage.selectable:
            continue
        methods[name] = {}
        for method in [*(["none"] if stage.none and stage.optional else []), *stage.functions]:
            try:
                preset = make_preset(mode, {name: {"method": method}})
            except PresetError:
                continue
            derived = preset.model_dump()
            if not _derive_values(derived, profile):
                with contextlib.suppress(ValueError):
                    preset = type(preset).model_validate(derived)
            values = dict(preset.model_dump(mode="json")[name])
            values.pop("method")
            methods[name][method] = values
    return methods


def _derive_values(values: dict[str, Any], profile: Profile) -> list[str]:
    """Fill the values left to None; report those that clash with an override."""
    nyquist = profile.nyquist_frequency
    problems: list[str] = []

    muting = values.get("muting")  # the modes of shots
    if muting is not None and muting["method"] == "mute" and muting["pulse_duration"] is None:
        muting["pulse_duration"] = 1 / profile.sampling_frequency  # one sample

    filtering = values["filtering"]
    if filtering["method"] == "iir" and filtering["max_frequency"] is None:
        highest = IIR_MAX_FREQUENCY_NYQUIST_FRACTION * nyquist
        problems += _derive(
            values, "filtering", "min_frequency", "max_frequency", highest, "Hz", profile
        )

    whitening = values.get("whitening")  # passive only
    if (
        whitening is not None
        and whitening["method"] == "onebit_apod"
        and whitening["max_frequency"] is None
    ):
        problems += _derive(
            values, "whitening", "min_frequency", "max_frequency", nyquist, "Hz", profile
        )

    return problems


def _derive(
    values: dict[str, Any],
    stage: str,
    lower: str,
    upper: str,
    value: float,
    unit: str,
    profile: Profile,
) -> list[str]:
    """Set `stage.upper` to its derived `value`, which must stay above `stage.lower`."""
    parameters = values[stage]
    parameters[upper] = value
    # sigpipe lets some lower bounds be None, meaning no bound (e.g. muting.min_time).
    if parameters[lower] is not None and parameters[lower] >= value:
        return [
            f"{stage}.{lower} ({parameters[lower]:g} {unit}) must be below {stage}.{upper}, which "
            f"defaults to {value:g} {unit} for profile '{profile.name}'. "
            f"Lower {stage}.{lower} or set {stage}.{upper}."
        ]
    return []


def _sigpipe_rules(values: dict[str, Any], profile: Profile) -> list[str]:
    """The rules a run must meet, in pipeline order: those sigpipe checks in every window and
    that depend on the profile, and those without which a stage would leave nothing (a window
    past the records' data, an image outside the band kept). A form may say the same before a
    run is asked for. Each max_<x> above its min_<x> is the models' own check (generation.py).

    A dispersion max_frequency above Nyquist is not one: sigpipe lowers it to Nyquist, with a
    warning.
    """
    name, nyquist = profile.name, profile.nyquist_frequency
    problems: list[str] = _windowing_rules(values["windowing"], profile) + _muting_rules(
        values, profile
    )
    mode = ProcessingMode(values["mode"])
    problems += [
        f"{stage_name} cannot be switched off in a {mode.value} run: set its parameters instead."
        for stage_name, stage in STAGES[mode].items()
        if not stage.optional and values[stage_name].get("method") == "none"
    ]

    filtering = values["filtering"]
    kept: tuple[float, float] = (0.0, nyquist)  # the band the filter and the whitening keep
    if filtering["method"] == "iir":
        if filtering["max_frequency"] >= nyquist:
            problems.append(
                f"filtering.max_frequency ({filtering['max_frequency']:g} Hz) must be below the "
                f"Nyquist frequency of profile '{name}' ({nyquist:g} Hz)."
            )
        kept = (filtering["min_frequency"], filtering["max_frequency"])

    if (slicing := values.get("slicing")) is not None:  # passive only
        problems += _slicing_rules(slicing, profile)
        whitening = values["whitening"]
        if whitening["method"] == "onebit_apod":
            problems += _whitening_rules(whitening, slicing, profile)
            kept = (
                max(kept[0], whitening["min_frequency"]),
                min(kept[1], whitening["max_frequency"]),
            )

    dispersion = values["dispersion"]
    if dispersion["min_frequency"] >= nyquist:
        problems.append(
            f"dispersion.min_frequency ({dispersion['min_frequency']:g} Hz) must be below the "
            f"Nyquist frequency of profile '{name}' ({nyquist:g} Hz)."
        )
    # The image within the band the filter and the whitening keep: outside, noise alone.
    elif kept != (0.0, nyquist) and not (
        dispersion["min_frequency"] < kept[1] and dispersion["max_frequency"] > kept[0]
    ):
        problems.append(
            f"dispersion's band ({dispersion['min_frequency']:g}-"
            f"{dispersion['max_frequency']:g} Hz) is outside the "
            f"{kept[0]:g}-{kept[1]:g} Hz the filtering and the whitening keep: the image would "
            "hold noise alone."
        )

    return problems


def _windowing_rules(windowing: dict[str, Any], profile: Profile) -> list[str]:
    """The windows on the line: none longer than it, nor a step past it."""
    receivers = len(profile.receivers)
    return [
        f"windowing.{key} ({windowing[key]} receivers) must not exceed the {receivers} receivers of "
        f"profile '{profile.name}'."
        for key in ("length", "step")
        if windowing[key] > receivers
    ]


def _muting_rules(values: dict[str, Any], profile: Profile) -> list[str]:
    """A muting that cuts something: a bound, or the trigger it applies (a shot's time origin,
    given or from each record's file); what each record keeps once moved by its trigger, the
    pulse at the shot at least and a window that starts within it."""
    muting = values.get("muting")  # the modes of shots
    if muting is None or muting["method"] != "mute":
        return []
    problems: list[str] = []
    trigger = values.get("trigger")
    given = trigger["trigger_time"] if trigger is not None else None
    # Each record's shift: the trigger time given, else its file's trigger (0 when it says none).
    shifts = {
        record.name: given if given is not None else record.trigger_time or 0.0
        for record in profile.records
    }
    bounds = ("min_time", "max_time", "min_velocity", "max_velocity")
    if all(muting[bound] is None for bound in bounds) and not any(shifts.values()):
        problems.append(
            "muting is on but keeps everything: give it a time or a velocity, or switch it off."
        )
    # At least one sample kept after the slowest arrival: the trace at the shot never emptied.
    sample = 1 / profile.sampling_frequency
    pulse = muting["pulse_duration"]
    if pulse is not None and pulse < sample * (1 - 1e-9):
        problems.append(
            f"muting.pulse_duration ({pulse:g} s) must be at least one sample of profile "
            f"'{profile.name}' ({sample:g} s): the trace at the shot would keep nothing."
        )
    # The record whose data, once moved by its trigger, ends first: every record keeps its part.
    record = min(profile.records, key=lambda one: one.duration - shifts[one.name])
    shift = shifts[record.name]
    end = record.duration - shift
    if pulse is not None and pulse > end * (1 + 1e-9):
        problems.append(
            f"The trigger ({shift:g} s) and muting.pulse_duration ({pulse:g} s) exceed record "
            f"{record.name} ({record.duration:.2f} s): the pulse at the shot would not fit. "
            "Lower the trigger or the pulse."
        )
    if muting["min_time"] is not None and muting["min_time"] >= end:
        problems.append(
            f"muting.min_time ({muting['min_time']:g} s) is past the end of record {record.name}'s "
            f"data once moved by its trigger ({end:.2f} s): nothing would be kept."
        )
    return problems


def _slicing_rules(slicing: dict[str, Any], profile: Profile) -> list[str]:
    duration, step = slicing["segment_duration"], slicing["segment_step"]
    shortest = min(record.duration for record in profile.records)
    problems: list[str] = []
    if step > duration:
        problems.append(
            f"slicing.segment_step ({step:g} s) must not exceed "
            f"slicing.segment_duration ({duration:g} s)."
        )
    if duration > shortest:
        problems.append(
            f"slicing.segment_duration ({duration:g} s) must not exceed the shortest record "
            f"of profile '{profile.name}' ({shortest:g} s)."
        )
    return problems


def _whitening_rules(
    whitening: dict[str, Any], slicing: dict[str, Any], profile: Profile
) -> list[str]:
    if (
        whitening["method"] != "onebit_apod"
        or whitening["min_frequency"] >= whitening["max_frequency"]
    ):
        return []

    band = whitening["max_frequency"] - whitening["min_frequency"]
    taper = whitening["taper_bandwidth"]
    # Whitening runs on each segment. sigpipe's frequency step there: sampling rate / samples,
    # with round(duration * sampling rate) + 1 samples in a segment.
    duration = slicing["segment_duration"]
    step = profile.sampling_frequency / (round(duration * profile.sampling_frequency) + 1)
    problems: list[str] = []
    if band <= taper:
        problems.append(
            f"whitening.taper_bandwidth ({taper:g} Hz) must be smaller than the band "
            f"max_frequency - min_frequency ({band:g} Hz)."
        )
    if int(band / step) < 2:
        problems.append(
            f"whitening: the band max_frequency - min_frequency ({band:g} Hz) must span at least "
            f"2 frequency steps of the {duration:g} s segments ({2 * step:.3g} Hz). Widen the "
            "band or lengthen slicing.segment_duration."
        )
    return problems
