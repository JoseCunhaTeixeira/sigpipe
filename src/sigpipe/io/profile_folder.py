"""A profile read from its folder: a folder of the input folder holding seismic records, a
receiver_positions.yaml and, for active profiles only, a source_positions.yaml. Every file that is
not .yaml or .json is a record, read by sigpipe's readers (sigpipe.io.seismic_files), so any
format obspy can read is accepted; positions become Coordinates. The profile is named by its
folder and its records by their files: no path in it. A profile's folder is found by its name in
the input folder (profile_folder), which refuses any other name."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from sigpipe.io.seismic_files import read_seismic_header
from sigpipe.io.text import read_hand_written
from sigpipe.objects.acquisition.profile import Profile, ProfileKind, Record
from sigpipe.objects.coordinate import Coordinate

RECEIVER_POSITIONS_FILE = "receiver_positions.yaml"
SOURCE_POSITIONS_FILE = "source_positions.yaml"

# Files with these suffixes are metadata, not records.
_NON_RECORD_SUFFIXES = {".yaml", ".json"}

_MAX_LISTED = 5


class ProfileError(ValueError):
    """A profile is unknown or malformed. Messages say what to fix, for whoever asked."""


def profile_names(input_folder: Path) -> list[str]:
    """Names of the profile folders in `input_folder`, sorted."""
    return sorted(
        path.name
        for path in input_folder.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )


def profile_folder(input_folder: Path, name: str) -> Path:
    """The folder of profile `name` in `input_folder`. Raises ProfileError for a name no profile
    there has (one reaching out of it, as "../x", included: only its own folders are
    profiles)."""
    if not input_folder.is_dir() or name not in profile_names(input_folder):
        raise _unknown(name, input_folder)
    return input_folder / name


def read_profile(folder: Path) -> Profile:
    """The profile in `folder`, a folder of the input folder: named by it, each record by its
    file. Raises ProfileError where the folder does not exist, or its files do not make a
    profile."""
    name = folder.name
    if not folder.is_dir():
        raise _unknown(name, folder.parent)

    record_paths = sorted(
        path
        for path in folder.iterdir()
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix not in _NON_RECORD_SUFFIXES
    )
    if not record_paths:
        raise ProfileError(
            f"Profile '{name}' has no record files (any file that is not .yaml or .json)."
        )

    receivers = _read_receivers(folder / RECEIVER_POSITIONS_FILE, name)
    sources = _read_sources(folder / SOURCE_POSITIONS_FILE, record_paths, name)

    records = tuple(
        _read_record(path, None if sources is None else sources[path.name], receivers, name)
        for path in record_paths
    )

    sampling_frequencies_hz = sorted({record.sampling_frequency_hz for record in records})
    if len(sampling_frequencies_hz) > 1:
        raise ProfileError(
            f"Profile '{name}': all records must share one sampling frequency, found "
            f"{', '.join(f'{frequency_hz:g} Hz' for frequency_hz in sampling_frequencies_hz)}."
        )

    return Profile(
        name=name,
        kind=ProfileKind.PASSIVE if sources is None else ProfileKind.ACTIVE,
        records=records,
        receivers=receivers,
    )


def _unknown(name: str, input_folder: Path) -> ProfileError:
    available = profile_names(input_folder) if input_folder.is_dir() else []
    return ProfileError(
        f"Unknown profile '{name}'. Available profiles: {', '.join(available) or 'none'}."
    )


def _read_record(
    path: Path,
    source: Coordinate | None,
    receivers: tuple[Coordinate, ...],
    profile_name: str,
) -> Record:
    # Its header, as sigpipe's reader reads the record (one read of the file), with its trigger.
    try:
        header = read_seismic_header(path)
    except Exception as error:
        raise ProfileError(
            f"Profile '{profile_name}': sigpipe cannot load record {path.name} ({error}). "
            f"{RECEIVER_POSITIONS_FILE} lists {len(receivers)} receivers."
        ) from error
    if header.trace_count != len(receivers):
        raise ProfileError(
            f"Profile '{profile_name}': sigpipe cannot load record {path.name} (it has "
            f"{header.trace_count} traces). {RECEIVER_POSITIONS_FILE} lists {len(receivers)} "
            "receivers."
        )

    return Record(
        name=path.name,
        trace_count=header.trace_count,
        sampling_frequency_hz=header.sampling_frequency_hz,
        duration_s=(header.sample_count - 1) / header.sampling_frequency_hz,
        source=source,
        trigger_time_s=header.trigger_time_s,
    )


def _read_receivers(path: Path, profile_name: str) -> tuple[Coordinate, ...]:
    if not path.exists():
        raise ProfileError(f"Profile '{profile_name}' has no {RECEIVER_POSITIONS_FILE}.")

    raw = _load_yaml(path, profile_name)
    if not isinstance(raw, list):
        raise ProfileError(
            f"Profile '{profile_name}': {RECEIVER_POSITIONS_FILE} must be a list of {{x, z}} "
            "entries."
        )

    receivers = tuple(
        _parse_coordinate(entry, RECEIVER_POSITIONS_FILE, profile_name) for entry in raw
    )

    if len(receivers) < 2:
        raise ProfileError(
            f"Profile '{profile_name}': {RECEIVER_POSITIONS_FILE} needs at least 2 receivers, "
            f"found {len(receivers)}."
        )
    positions_m = [receiver.x_m for receiver in receivers]
    if positions_m != sorted(positions_m):
        raise ProfileError(
            f"Profile '{profile_name}': receivers in {RECEIVER_POSITIONS_FILE} must be sorted by x."
        )
    return receivers


def _read_sources(
    path: Path, record_paths: Sequence[Path], profile_name: str
) -> dict[str, Coordinate] | None:
    # No source file means a passive profile.
    if not path.exists():
        return None

    raw = _load_yaml(path, profile_name)
    if not isinstance(raw, dict):
        raise ProfileError(
            f"Profile '{profile_name}': {SOURCE_POSITIONS_FILE} must map each record file name "
            "to its {x, z} source position."
        )

    record_names = {record_path.name for record_path in record_paths}
    listed_names = {str(key) for key in raw}
    if listed_names != record_names:
        problems = []
        if missing := sorted(record_names - listed_names):
            problems.append(f"no source position for {_short_list(missing)}")
        if unknown := sorted(listed_names - record_names):
            problems.append(f"positions for unknown records {_short_list(unknown)}")
        raise ProfileError(
            f"Profile '{profile_name}': {SOURCE_POSITIONS_FILE} does not match the record files: "
            f"{'; '.join(problems)}."
        )

    return {
        str(key): _parse_coordinate(value, f"{SOURCE_POSITIONS_FILE} entry '{key}'", profile_name)
        for key, value in raw.items()
    }


def _load_yaml(path: Path, profile_name: str) -> Any:  # noqa: ANN401
    try:
        return yaml.safe_load(read_hand_written(path))
    except yaml.YAMLError as error:
        raise ProfileError(
            f"Profile '{profile_name}': {path.name} is not valid YAML ({error})."
        ) from error


def _parse_coordinate(entry: object, where: str, profile_name: str) -> Coordinate:
    # Profiles are 2D lines in (x_m, z_m), metres: y is ignored and set to 0.
    try:
        return Coordinate(x_m=float(entry["x_m"]), y_m=0.0, z_m=float(entry["z_m"]))  # type: ignore[index]
    except (KeyError, TypeError, ValueError) as error:
        raise ProfileError(
            f"Profile '{profile_name}': {where} needs numeric 'x_m' and 'z_m', got {entry!r}."
        ) from error


def _short_list(names: Sequence[str]) -> str:
    shown = ", ".join(names[:_MAX_LISTED])
    extra = len(names) - _MAX_LISTED
    return f"{shown} and {extra} more" if extra > 0 else shown
