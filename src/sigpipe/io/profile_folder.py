"""A profile read from its folder: a folder of the records folder holding seismic records, a
receiver_positions.yaml and, for active profiles only, a source_positions.yaml. Every file that is
not .yaml or .json is a record, read by sigpipe's readers (sigpipe.io.seismic_files), so any
format obspy can read is accepted; positions become Coordinates. The positions file lists each
trace's receiver in the records' trace order, in any order of x: the profile's receivers are
sorted by x, each with its trace (`Profile.trace_indices`), and a record is read with its traces
in that order (`read_stream`), so nothing after the reading knows the file's order. The profile
is named by its folder, or as its caller names it, and its records by their files: no path in it.
A profile's folder is found by its name in the records folder (profile_folder), which refuses any
other name."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from sigpipe.io.seismic_files import read_seismic_header, read_streams, write_stream
from sigpipe.io.text import read_hand_written
from sigpipe.objects.acquisition.acquisition import Acquisition
from sigpipe.objects.acquisition.profile import Profile, ProfileKind, Record
from sigpipe.objects.coordinate import POSITION_MARGIN_M, Coordinate, same_points
from sigpipe.objects.model import replacing
from sigpipe.objects.records.stream import Stream

RECEIVER_POSITIONS_FILE = "receiver_positions.yaml"
SOURCE_POSITIONS_FILE = "source_positions.yaml"

# Files with these suffixes are metadata, not records.
_NON_RECORD_SUFFIXES = {".yaml", ".json"}

_MAX_LISTED = 5


def profile_names(records_folder: Path) -> list[str]:
    """Names of the profile folders in `records_folder`, sorted."""
    return sorted(
        path.name
        for path in records_folder.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )


def profile_folder(records_folder: Path, name: str) -> Path:
    """The folder of profile `name` in `records_folder`. Raises ValueError for a name no profile
    there has (one reaching out of it, as "../x", included: only its own folders are
    profiles)."""
    if not records_folder.is_dir() or name not in profile_names(records_folder):
        raise _unknown(name, records_folder)
    return records_folder / name


def read_profile(folder: Path, name: str | None = None) -> Profile:
    """The profile in `folder`, named `name` (the folder's name where None: a folder of the
    records folder), each record by its file. Raises ValueError, naming the profile so, where
    the folder does not exist (listing the records folder's profiles where `name` is None), or
    its files do not make a profile."""
    if not folder.is_dir():
        if name is None:
            raise _unknown(folder.name, folder.parent)
        raise ValueError(f"Profile '{name}' has no folder: {folder} does not exist.")
    name = folder.name if name is None else name

    record_paths = sorted(
        path
        for path in folder.iterdir()
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix not in _NON_RECORD_SUFFIXES
    )
    if not record_paths:
        raise ValueError(
            f"Profile '{name}' has no record files. A record is any file that is not .yaml or "
            ".json."
        )

    listed = _read_receivers(folder / RECEIVER_POSITIONS_FILE, name)
    sources = _read_sources(folder / SOURCE_POSITIONS_FILE, record_paths, name)

    records = tuple(
        _read_record(path, None if sources is None else sources[path.name], listed, name)
        for path in record_paths
    )

    sampling_frequencies_hz = sorted({record.sampling_frequency_hz for record in records})
    if len(sampling_frequencies_hz) > 1:
        raise ValueError(
            f"Profile '{name}': all records must share one sampling frequency. Found {', '.join(f'{frequency_hz:g} Hz' for frequency_hz in sampling_frequencies_hz)}."
        )

    # By x, those at one x in the file's order (the sort is stable).
    trace_indices = tuple(sorted(range(len(listed)), key=lambda trace: listed[trace].x_m))
    return Profile(
        name=name,
        kind=ProfileKind.PASSIVE if sources is None else ProfileKind.ACTIVE,
        records=records,
        receivers=tuple(listed[trace] for trace in trace_indices),
        trace_indices=trace_indices,
    )


def read_stream(folder: Path, profile: Profile, record: Record, acquisition: Acquisition) -> Stream:
    """`record`'s file in `folder` (the folder `profile` was read from), read by `read_streams` on
    `acquisition`, its traces put in the order of the profile's receivers: each receiver's trace
    (`profile.trace_indices`), whatever order the file holds them in."""
    (stream,) = read_streams([folder / record.name], [acquisition])
    return stream.replace(amplitudes=stream.amplitudes[list(profile.trace_indices)])


def write_profile(folder: Path, records: Mapping[str, Stream]) -> None:
    """The profile of `records` (a file name each, and its shot's stream) written into `folder`,
    made where missing, whole or not at all (replacing), as read_profile reads it: each record a
    MiniSEED file (write_stream), RECEIVER_POSITIONS_FILE (the receivers, which every record
    shares, in the order of the traces) and SOURCE_POSITIONS_FILE (each record's shot).
    FileExistsError where `folder` holds anything: a profile is written into a new or empty
    folder; ValueError for no record, records that do not share their receivers, a record without
    its shot's place, or a point off the line (its files hold x_m and z_m: y_m 0)."""
    if not records:
        raise ValueError("A profile needs at least one record.")
    acquisitions = [stream.acquisition for stream in records.values()]
    if any(acquisition is None for acquisition in acquisitions):
        raise ValueError("Each record of a profile of shots needs its shot's place.")
    known = [acquisition for acquisition in acquisitions if acquisition is not None]
    receivers = known[0].receivers
    if any(not same_points(acquisition.receivers, receivers) for acquisition in known):
        raise ValueError("The records of a profile must share their receivers. These do not.")
    shots = [
        (f"{name}'s shot", acquisition.source)
        for name, acquisition in zip(records, known, strict=True)
    ]
    points = [*shots, *((f"receiver {index}", one) for index, one in enumerate(receivers))]
    off = [
        f"{where} at y_m {point.y_m:g}"
        for where, point in points
        if abs(point.y_m) > POSITION_MARGIN_M
    ]
    if off:
        raise ValueError(
            "A profile is a straight line, so its files hold x_m and z_m only. These points are "
            f"off the line: {_short_list(off)}."
        )
    check_empty(folder)
    with replacing(folder) as partial:
        partial.mkdir(parents=True)
        for name, stream in records.items():
            write_stream(stream, partial / name)
        (partial / RECEIVER_POSITIONS_FILE).write_text(
            yaml.safe_dump([_place(receiver) for receiver in receivers]), encoding="utf-8"
        )
        sources = {name: _place(source) for name, (_, source) in zip(records, shots, strict=True)}
        (partial / SOURCE_POSITIONS_FILE).write_text(yaml.safe_dump(sources), encoding="utf-8")
        if folder.exists():
            folder.rmdir()  # empty (check_empty): the profile takes its place


def check_empty(folder: Path) -> None:
    """FileExistsError where `folder` holds anything: a profile is written into a new or empty
    folder, never over other files."""
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(
            f"{folder} is not empty. Write the profile into a new or empty folder."
        )


def _place(coordinate: Coordinate) -> dict[str, float]:
    """`coordinate` as a positions file lists it: x_m and z_m."""
    return {"x_m": coordinate.x_m, "z_m": coordinate.z_m}


def _unknown(name: str, records_folder: Path) -> ValueError:
    available = profile_names(records_folder) if records_folder.is_dir() else []
    return ValueError(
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
        raise ValueError(
            f"Profile '{profile_name}': record {path.name} cannot be loaded ({error}). "
            f"{RECEIVER_POSITIONS_FILE} lists {len(receivers)} receivers."
        ) from error
    if header.trace_count != len(receivers):
        raise ValueError(
            f"Profile '{profile_name}': record {path.name} has {header.trace_count} traces, but "
            f"{RECEIVER_POSITIONS_FILE} lists {len(receivers)} receivers."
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
        raise ValueError(f"Profile '{profile_name}' has no {RECEIVER_POSITIONS_FILE}.")

    raw = _load_yaml(path, profile_name)
    if not isinstance(raw, list):
        raise ValueError(
            f"Profile '{profile_name}': {RECEIVER_POSITIONS_FILE} must be a list of {{x_m, z_m}} "
            "entries."
        )

    receivers = tuple(
        _parse_coordinate(entry, RECEIVER_POSITIONS_FILE, profile_name) for entry in raw
    )

    if len(receivers) < 2:
        raise ValueError(
            f"Profile '{profile_name}': {RECEIVER_POSITIONS_FILE} needs at least 2 receivers. "
            f"Found {len(receivers)}."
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
        raise ValueError(
            f"Profile '{profile_name}': {SOURCE_POSITIONS_FILE} must map each record file name "
            "to its {x_m, z_m} source position."
        )

    record_names = {record_path.name for record_path in record_paths}
    listed_names = {str(key) for key in raw}
    if listed_names != record_names:
        problems = []
        if missing := sorted(record_names - listed_names):
            problems.append(f"no source position for {_short_list(missing)}")
        if unknown := sorted(listed_names - record_names):
            problems.append(f"positions for unknown records {_short_list(unknown)}")
        raise ValueError(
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
        raise ValueError(
            f"Profile '{profile_name}': {path.name} is not valid YAML ({error})."
        ) from error


def _parse_coordinate(entry: object, where: str, profile_name: str) -> Coordinate:
    # Profiles are 2D lines in (x_m, z_m), metres: y is ignored and set to 0.
    try:
        return Coordinate(x_m=float(entry["x_m"]), y_m=0.0, z_m=float(entry["z_m"]))  # pyright: ignore[reportIndexIssue]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Profile '{profile_name}': {where} needs numeric 'x_m' and 'z_m'. Got {entry!r}."
        ) from error


def _short_list(names: Sequence[str]) -> str:
    shown = ", ".join(names[:_MAX_LISTED])
    extra = len(names) - _MAX_LISTED
    return f"{shown} and {extra} more" if extra > 0 else shown
