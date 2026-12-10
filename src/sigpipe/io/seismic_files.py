"""Raw seismic files read into streams: a record's file (SEG-2, SEG-Y, MiniSEED…, by obspy:
`read_streams`, its header `read_seismic_header`) and gero's HDF5 files (`read_gero_passive`, a
passive record; `read_gero_active`, an active file's shots), each on the acquisitions given and,
asked, ordered by offset; a stream written as a MiniSEED record (`write_stream`). `dataset` reads
a dataset of an HDF5 file by hand."""

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TypeGuard

import h5py
import numpy as np
from obspy import Stream as ObspyStream
from obspy import Trace, UTCDateTime
from obspy import read as read_obspy

from sigpipe.objects.acquisition.acquisition import Acquisition
from sigpipe.objects.model import Model
from sigpipe.objects.records.stream import Stream

# A file's sampling frequency and the one given, apart by less than this fraction of it, are one:
# float32's rounding of the file's attribute (6e-8 of it), never two rates.
SAMPLING_FREQUENCY_MARGIN_FRACTION = 1e-6


def dataset(group: h5py.Group, key: str) -> h5py.Dataset:
    """The dataset `key` of `group`. Raises ValueError where it holds none."""
    found = group.get(key)
    if not isinstance(found, h5py.Dataset):
        raise ValueError(f"Missing dataset '{key}'. Available objects: {list(group)}")
    return found


class SeismicHeader(Model):
    """What a seismic record's file says of itself."""

    trace_count: int
    sampling_frequency_hz: float
    sample_count: int
    # The shot's time after the record's first sample, in s: SEG-2's DELAY (the first sample's
    # time after the trigger) negated; Geometrics' recorders start 20 ms before the shot. None
    # when the file does not say, or its traces disagree.
    trigger_time_s: float | None


def read_seismic_header(path: Path) -> SeismicHeader:
    """The header of the record at `path`, as read_streams reads it (obspy); the samples are
    left unread where the format allows (SEG-2 reads them anyway)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", module=r"obspy\.io\.seg2\.seg2")
        traces = read_obspy(path, headonly=True)
    return SeismicHeader(
        trace_count=len(traces),
        sampling_frequency_hz=float(traces[0].stats.sampling_rate),
        sample_count=int(traces[0].stats.npts),
        trigger_time_s=_trigger_time_s(traces),
    )


def _trigger_time_s(traces: ObspyStream) -> float | None:
    """A record's trigger time as its traces' headers say it (SeismicHeader.trigger_time_s)."""
    delays_s = {getattr(trace.stats, "seg2", {}).get("DELAY") for trace in traces}
    if len(delays_s) != 1 or (delay_s := delays_s.pop()) is None:
        return None
    try:
        return -float(delay_s)
    except ValueError:
        return None


def read_streams(
    file_paths: Sequence[Path],
    acquisitions: Sequence[Acquisition | None],  # one acquisition per file
    *,
    by_offset: bool = False,
) -> list[Stream]:
    """The records at `file_paths` (obspy's formats), each on its acquisition (None: its source
    and receivers not known) with its trigger time as its header says it (read_seismic_header's)
    and, if `by_offset`, ordered by offset."""
    if not isinstance(acquisitions, Sequence) or isinstance(acquisitions, (str, bytes)):
        raise TypeError(f"Expected Sequence for acquisitions, got {type(acquisitions).__name__}")
    if len(file_paths) != len(acquisitions):
        raise ValueError(
            "requires one acquisition per file, got "
            f"{len(acquisitions)} for {len(file_paths)} files"
        )
    if not all(
        acquisition is None or isinstance(acquisition, Acquisition) for acquisition in acquisitions
    ):
        raise TypeError("All elements in acquisitions must be Acquisition or None")

    streams: list[Stream] = []
    for path, acquisition in zip(file_paths, acquisitions, strict=True):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", module=r"obspy\.io\.seg2\.seg2")
            traces = read_obspy(path)
        amplitudes = np.zeros((len(traces), traces[0].stats.npts), dtype=np.float32)
        for index, trace in enumerate(traces):
            amplitudes[index, :] = trace.data
        stream = _record(
            amplitudes,
            float(traces[0].stats.sampling_rate),
            acquisition,
            trigger_time_s=_trigger_time_s(traces),
        )
        streams.append(_by_offset(stream) if by_offset else stream)
    return streams


def write_stream(stream: Stream, path: Path) -> None:
    """`stream` written to `path` as a MiniSEED record: one float32 trace a receiver, from time 0,
    at its sampling frequency, the stations named R00, R01, ..."""
    header = {"sampling_rate": stream.sampling_frequency_hz, "starttime": UTCDateTime(0)}
    traces = [
        Trace(data=np.array(row), header=header | {"station": f"R{index:02d}"})
        for index, row in enumerate(stream.amplitudes)
    ]
    ObspyStream(traces).write(str(path), format="MSEED")


def read_gero_passive(
    file_paths: Sequence[Path],
    *,
    key: str = "signal",
    sampling_frequency_hz: float | None = None,
    acquisition: Acquisition | None,  # one acquisition for all files
    by_offset: bool = False,
    receivers_to_load: Sequence[int] | None = None,
) -> list[Stream]:
    """Passive records in gero's HDF5 files: each file's dataset `key` (by receiver and sample,
    or 1 by receiver by sample) at its sampling frequency (its attribute fs, or
    `sampling_frequency_hz`: equal where both say), on `acquisition` (None: its receivers not
    known), cut to `receivers_to_load` and, if `by_offset`, ordered by offset (as they are where
    the receivers are not known)."""
    streams: list[Stream] = []
    for path in file_paths:
        if not path.exists():
            raise FileNotFoundError(path)
        with h5py.File(path, "r") as file:
            amplitudes = np.array(dataset(file, key)[:], dtype=np.float32)
            if amplitudes.ndim == 3 and amplitudes.shape[0] == 1:
                amplitudes = np.squeeze(amplitudes, axis=0)
            if amplitudes.ndim != 2:
                raise ValueError("a passive record must be 2D")
            if receivers_to_load is not None:
                amplitudes = amplitudes[_indices(receivers_to_load, "receivers_to_load"), :]
            frequency_hz = _gero_sampling_frequency(dataset(file, key), sampling_frequency_hz)
        stream = _record(amplitudes, frequency_hz, acquisition)
        streams.append(_by_offset(stream) if by_offset else stream)
    return streams


def read_gero_active(
    file_paths: Sequence[Path],
    *,
    key: str = "signal",
    sampling_frequency_hz: float | None = None,
    acquisitions_per_file: Sequence[Sequence[Acquisition]],  # one acquisition per shot per file
    by_offset: bool = False,
    sources_to_load: Sequence[int] | None = None,
    receivers_to_load: Sequence[int] | None = None,
) -> list[Stream]:
    """Active shots in gero's HDF5 files: each file's dataset `key` (by shot, receiver and sample)
    at its sampling frequency (as `read_gero_passive`'s), each shot on its acquisition, cut to
    `sources_to_load` and `receivers_to_load` and, if `by_offset`, ordered by offset."""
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
            amplitudes = np.array(dataset(file, key)[:], dtype=np.float32)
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
            frequency_hz = _gero_sampling_frequency(dataset(file, key), sampling_frequency_hz)
        for shot_amplitudes, acquisition in zip(amplitudes, acquisitions, strict=True):
            stream = _record(shot_amplitudes, frequency_hz, acquisition)
            streams.append(_by_offset(stream) if by_offset else stream)
    return streams


def _sample_times(sample_count: int, sampling_frequency_hz: float) -> np.ndarray:
    """The times in s of `sample_count` samples at `sampling_frequency_hz` (Hz), the first at 0."""
    if sample_count <= 0:
        raise ValueError(f"sample_count ({sample_count}) must be greater than 0")
    if sampling_frequency_hz <= 0:
        raise ValueError(f"sampling_frequency_hz ({sampling_frequency_hz}) must be greater than 0")
    return np.arange(sample_count) / sampling_frequency_hz


def _record(
    amplitudes: np.ndarray,
    sampling_frequency_hz: float,
    acquisition: Acquisition | None,
    *,
    trigger_time_s: float | None = None,
) -> Stream:
    """A record's stream: its `amplitudes` (by trace and sample) from 0 s, one receiver a trace
    (where its receivers are known), its shot `trigger_time_s` after its first sample (None: not
    known)."""
    if acquisition is not None:
        _one_receiver_a_trace(amplitudes.shape[0], acquisition)
    return Stream(
        amplitudes=amplitudes,
        times_s=_sample_times(amplitudes.shape[1], sampling_frequency_hz),
        sampling_frequency_hz=sampling_frequency_hz,
        acquisition=acquisition,
        trigger_time_s=trigger_time_s,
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
    """`stream`'s traces ordered by offset; as they are where its receivers are not known."""
    acquisition = stream.acquisition
    if acquisition is None:
        return stream
    order = [int(index) for index in np.argsort(acquisition.offsets_m)]
    return _traces(
        stream, order, acquisition.replace(receivers=tuple(acquisition.receivers[i] for i in order))
    )


def _gero_sampling_frequency(amplitudes: h5py.Dataset, given_hz: float | None) -> float:
    """The sampling frequency of gero's `amplitudes`: its attribute fs, or `given_hz`; equal where
    both say. Raises ValueError where neither says, or they differ."""
    said = amplitudes.attrs.get("fs")
    if said is None:
        if given_hz is None:
            raise ValueError(
                f"Missing 'fs' attribute. Available attributes: {list(amplitudes.attrs.keys())}. "
                "One may give sampling_frequency_hz"
            )
        return given_hz
    if (
        given_hz is not None
        and abs(float(said) - given_hz) > SAMPLING_FREQUENCY_MARGIN_FRACTION * given_hz
    ):
        raise ValueError(f"Sampling frequency mismatch ({given_hz} != {float(said)})")
    return given_hz if given_hz is not None else float(said)


def _is_indices(values: object) -> TypeGuard[Sequence[int]]:
    return (
        isinstance(values, Sequence)
        and not isinstance(values, (str, bytes))
        and all(isinstance(index, int) for index in values)
    )


def _indices(values: object, name: str) -> list[int]:
    if not _is_indices(values):
        raise TypeError(f"Expected Sequence[int] for {name}, got {type(values).__name__}")
    return list(values)
