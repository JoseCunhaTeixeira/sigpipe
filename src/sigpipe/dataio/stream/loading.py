"""The readers of records into streams: a seismic file's (SEG-2, SEG-Y, MiniSEED…, by obspy),
gero's HDF5 files (a passive record; an active file's shots) and the streams `Stream.save`
wrote, each cut to the receivers asked and, asked, ordered by offset."""

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TypeGuard

import h5py
import numpy as np
from obspy import read as read_obspy

from sigpipe.objects.acquisition import UNKNOWN_ACQUISITION, Acquisition
from sigpipe.objects.model import Model
from sigpipe.objects.stream import Stream


def load_stream(
    file_paths: Sequence[Path],
    sort: bool = False,
    acquisitions: Sequence[Acquisition] | None = None,  # one per file, for the loaded receivers
    receivers_to_load: Sequence[int] | Sequence[Sequence[int]] | None = None,
) -> list[Stream]:
    """The streams `Stream.save` wrote at `file_paths`. `receivers_to_load` keeps the same
    receivers of every file, or each file its own (one sequence per file); the saved
    acquisition, cut to those receivers, stands unless `acquisitions` is given."""
    if acquisitions is not None and len(acquisitions) != len(file_paths):
        raise ValueError(
            "requires one acquisition per file, got "
            f"{len(acquisitions)} for {len(file_paths)} files"
        )
    receivers_per_file = _receivers_per_file(receivers_to_load, len(file_paths))
    streams: list[Stream] = []
    for index, path in enumerate(file_paths):
        stream = Stream.load(path)
        if (receivers := receivers_per_file[index]) is not None:
            acquisition = stream.acquisition
            stream = _traces(
                stream,
                receivers,
                acquisition.replace(receivers=tuple(acquisition.receivers[i] for i in receivers)),
            )
        if acquisitions is not None:
            _one_receiver_a_trace(stream.trace_count, acquisitions[index])
            stream = stream.replace(acquisition=acquisitions[index])
        streams.append(_by_offset(stream) if sort else stream)
    return streams


class SeismicHeader(Model):
    """What a seismic record's file says of itself."""

    trace_count: int
    sampling_frequency: float
    sample_count: int
    # The shot's time after the record's first sample, in s: SEG-2's DELAY (the first sample's
    # time after the trigger) negated; Geometrics' recorders start 20 ms before the shot. None
    # when the file does not say, or its traces disagree.
    trigger_time: float | None


def read_seismic_header(path: Path) -> SeismicHeader:
    """The header of the record at `path`, as load_seismic reads it (obspy); the samples are
    left unread where the format allows (SEG-2 reads them anyway)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", module=r"obspy\.io\.seg2\.seg2")
        traces = read_obspy(path, headonly=True)
    delays = {getattr(trace.stats, "seg2", {}).get("DELAY") for trace in traces}
    trigger_time: float | None = None
    if len(delays) == 1 and (delay := delays.pop()) is not None:
        try:
            trigger_time = -float(delay)
        except ValueError:
            trigger_time = None
    return SeismicHeader(
        trace_count=len(traces),
        sampling_frequency=float(traces[0].stats.sampling_rate),
        sample_count=int(traces[0].stats.npts),
        trigger_time=trigger_time,
    )


def load_seismic(
    file_paths: Sequence[Path],
    acquisitions: Sequence[Acquisition],  # one acquisition per file
    sort: bool = False,
    receivers_to_load: Sequence[int] | Sequence[Sequence[int]] | None = None,
) -> list[Stream]:
    """The records at `file_paths` (obspy's formats), each on its acquisition (its loaded
    receivers'), cut to `receivers_to_load` (the same for every file, or one sequence a file)
    and, if `sort`, ordered by offset."""
    if not isinstance(acquisitions, Sequence) or isinstance(acquisitions, (str, bytes)):
        raise TypeError(f"Expected Sequence for acquisitions, got {type(acquisitions).__name__}")
    if len(file_paths) != len(acquisitions):
        raise ValueError(
            "requires one acquisition per file, got "
            f"{len(acquisitions)} for {len(file_paths)} files"
        )
    if not all(isinstance(acquisition, Acquisition) for acquisition in acquisitions):
        raise TypeError("All elements in acquisitions must be Acquisition")

    receivers_per_file = _receivers_per_file(receivers_to_load, len(file_paths))
    streams: list[Stream] = []
    for path, acquisition, receivers in zip(
        file_paths, acquisitions, receivers_per_file, strict=True
    ):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", module=r"obspy\.io\.seg2\.seg2")
            traces = read_obspy(path)
        amplitudes = np.zeros((len(traces), traces[0].stats.npts), dtype=np.float32)
        for index, trace in enumerate(traces):
            amplitudes[index, :] = trace.data
        if receivers is not None:
            amplitudes = amplitudes[receivers, :]
        stream = _record(amplitudes, float(traces[0].stats.sampling_rate), acquisition)
        streams.append(_by_offset(stream) if sort else stream)
    return streams


def load_gero_passive(
    file_paths: Sequence[Path],
    *,
    key: str = "signal",
    sampling_frequency: float | None = None,
    acquisition: Acquisition = UNKNOWN_ACQUISITION,  # one unique acquisition for all files
    sort: bool = False,
    receivers_to_load: Sequence[int] | None = None,
) -> list[Stream]:
    """Passive records in gero's HDF5 files: each file's dataset `key` (by receiver and sample,
    or 1 by receiver by sample) at its sampling frequency (its attribute fs, or
    `sampling_frequency`: equal where both say), on `acquisition`, cut to `receivers_to_load`
    and, if `sort`, ordered by offset."""
    streams: list[Stream] = []
    for path in file_paths:
        if not path.exists():
            raise FileNotFoundError(path)
        with h5py.File(path, "r") as file:
            amplitudes = np.array(_dataset(file, key)[:], dtype=np.float32)
            if amplitudes.ndim == 3 and amplitudes.shape[0] == 1:
                amplitudes = np.squeeze(amplitudes, axis=0)
            if amplitudes.ndim != 2:
                raise ValueError("a passive record must be 2D")
            if receivers_to_load is not None:
                amplitudes = amplitudes[_indices(receivers_to_load, "receivers_to_load"), :]
            frequency = _gero_sampling_frequency(_dataset(file, key), sampling_frequency)
        stream = _record(amplitudes, frequency, acquisition)
        streams.append(_by_offset(stream) if sort else stream)
    return streams


def load_gero_active(
    file_paths: Sequence[Path],
    *,
    key: str = "signal",
    sampling_frequency: float | None = None,
    acquisitions_per_file: Sequence[Sequence[Acquisition]],  # one acquisition per shot per file
    sort: bool = False,
    sources_to_load: Sequence[int] | None = None,
    receivers_to_load: Sequence[int] | None = None,
) -> list[Stream]:
    """Active shots in gero's HDF5 files: each file's dataset `key` (by shot, receiver and sample)
    at its sampling frequency (as `load_gero_passive`'s), each shot on its acquisition, cut to
    `sources_to_load` and `receivers_to_load` and, if `sort`, ordered by offset."""
    if not isinstance(acquisitions_per_file, Sequence) or isinstance(
        acquisitions_per_file, (str, bytes)
    ):
        raise TypeError(
            "Expected Sequence for acquisitions_per_file, got "
            f"{type(acquisitions_per_file).__name__}"
        )
    if len(file_paths) != len(acquisitions_per_file):
        raise ValueError(
            "requires one sequence of acquisitions per file, got "
            f"{len(acquisitions_per_file)} for {len(file_paths)} files"
        )
    if not all(
        isinstance(acquisition, Acquisition)
        for acquisitions in acquisitions_per_file
        for acquisition in acquisitions
    ):
        raise TypeError("All elements in acquisitions_per_file must be Acquisition")

    streams: list[Stream] = []
    for path, acquisitions in zip(file_paths, acquisitions_per_file, strict=True):
        if not path.exists():
            raise FileNotFoundError(path)
        with h5py.File(path, "r") as file:
            amplitudes = np.array(_dataset(file, key)[:], dtype=np.float32)
            if amplitudes.ndim != 3:
                raise ValueError("active shots must be 3D")
            if sources_to_load is not None:
                amplitudes = amplitudes[_indices(sources_to_load, "sources_to_load"), :, :]
            if receivers_to_load is not None:
                amplitudes = amplitudes[:, _indices(receivers_to_load, "receivers_to_load"), :]
            if amplitudes.shape[0] != len(acquisitions):
                raise ValueError(
                    "requires one acquisition a shot: "
                    f"{amplitudes.shape[0]} shots, {len(acquisitions)} acquisitions"
                )
            frequency = _gero_sampling_frequency(_dataset(file, key), sampling_frequency)
        for shot_amplitudes, acquisition in zip(amplitudes, acquisitions, strict=True):
            stream = _record(shot_amplitudes, frequency, acquisition)
            streams.append(_by_offset(stream) if sort else stream)
    return streams


def sample_times(sample_count: int, sampling_frequency: float) -> np.ndarray:
    """The times in s of `sample_count` samples at `sampling_frequency` (Hz), the first at 0."""
    if sample_count <= 0:
        raise ValueError(f"sample_count ({sample_count}) must be greater than 0")
    if sampling_frequency <= 0:
        raise ValueError(f"sampling_frequency ({sampling_frequency}) must be greater than 0")
    return np.arange(sample_count) / sampling_frequency


def _record(amplitudes: np.ndarray, sampling_frequency: float, acquisition: Acquisition) -> Stream:
    """A record's stream: its `amplitudes` (by trace and sample) from 0 s, one receiver a trace."""
    _one_receiver_a_trace(amplitudes.shape[0], acquisition)
    return Stream(
        amplitudes=amplitudes,
        times=sample_times(amplitudes.shape[1], sampling_frequency),
        sampling_frequency=sampling_frequency,
        acquisition=acquisition,
    )


def _one_receiver_a_trace(trace_count: int, acquisition: Acquisition) -> None:
    """Raises ValueError unless `acquisition` has one receiver a trace, whatever its positions."""
    if trace_count != len(acquisition.receivers):
        raise ValueError(
            "requires one receiver a trace: "
            f"{trace_count} traces, {len(acquisition.receivers)} receivers"
        )


def _traces(stream: Stream, indices: Sequence[int], acquisition: Acquisition) -> Stream:
    """`stream`'s traces `indices`, in their order, with their arrivals, on `acquisition`."""
    arrivals = None if stream.arrivals is None else tuple(stream.arrivals[i] for i in indices)
    return stream.replace(
        amplitudes=stream.amplitudes[list(indices), :], acquisition=acquisition, arrivals=arrivals
    )


def _by_offset(stream: Stream) -> Stream:
    """`stream`'s traces ordered by offset; as they are where its positions are unknown."""
    acquisition = stream.acquisition
    if acquisition.is_unknown:
        return stream
    order = [int(index) for index in np.argsort(acquisition.offsets)]
    return _traces(
        stream, order, acquisition.replace(receivers=tuple(acquisition.receivers[i] for i in order))
    )


def _dataset(file: h5py.File, key: str) -> h5py.Dataset:
    """Gero's dataset `key` in `file`. Raises ValueError where the file holds none."""
    found = file.get(key)
    if not isinstance(found, h5py.Dataset):
        raise ValueError(f"Missing dataset '{key}'. Available objects: {list(file)}")
    return found


def _gero_sampling_frequency(dataset: h5py.Dataset, given: float | None) -> float:
    """The sampling frequency of gero's `dataset`: its attribute fs, or `given`; equal where both
    say. Raises ValueError where neither says, or they differ."""
    said = dataset.attrs.get("fs")
    if said is None:
        if given is None:
            raise ValueError(
                f"Missing 'fs' attribute. Available attributes: {list(dataset.attrs.keys())}. "
                "One may give sampling_frequency"
            )
        return given
    if given is not None and not np.isclose(float(said), given):
        raise ValueError(f"Sampling frequency mismatch ({given} != {float(said)})")
    return given if given is not None else float(said)


def _is_indices(values: object) -> TypeGuard[Sequence[int]]:
    return (
        isinstance(values, Sequence)
        and not isinstance(values, (str, bytes))
        and all(isinstance(x, int) for x in values)
    )


def _indices(values: object, name: str) -> list[int]:
    if not _is_indices(values):
        raise TypeError(f"Expected Sequence[int] for {name}, got {type(values).__name__}")
    return list(values)


def _receivers_per_file(
    receivers_to_load: Sequence[int] | Sequence[Sequence[int]] | None,
    file_count: int,
) -> list[list[int] | None]:
    """receivers_to_load for each file: the same sequence for every file, or
    one sequence per file."""
    if receivers_to_load is None:
        return [None] * file_count
    if _is_indices(receivers_to_load):
        return [_indices(receivers_to_load, "receivers_to_load")] * file_count
    if (
        isinstance(receivers_to_load, Sequence)
        and not isinstance(receivers_to_load, (str, bytes))
        and all(_is_indices(own) for own in receivers_to_load)
    ):
        if len(receivers_to_load) != file_count:
            raise ValueError(
                "requires one receivers_to_load per file, got "
                f"{len(receivers_to_load)} for {file_count} files"
            )
        return [_indices(own, "receivers_to_load") for own in receivers_to_load]
    raise TypeError(
        "Expected Sequence[int], or one Sequence[int] per file, for receivers_to_load, "
        f"got {type(receivers_to_load).__name__}"
    )
