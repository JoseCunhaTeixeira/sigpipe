"""A record's file read into a stream (read_streams) and its header (read_seismic_header); a
dataset of an HDF5 file read by hand (gero's records), by its key."""

from pathlib import Path

import h5py
import numpy as np
import pytest
from obspy import Stream as ObspyStream
from obspy import Trace, UTCDateTime
from obspy import read as read_obspy
from obspy.core.util import AttribDict
from synthetic import N_RECEIVERS

from sigpipe.io import seismic_files
from sigpipe.io.seismic_files import (
    dataset,
    read_gero_active,
    read_gero_passive,
    read_seismic_header,
    read_streams,
    write_stream,
)
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, known_acquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Stream


def test_a_dataset_is_read_by_its_key(tmp_path: Path) -> None:
    with h5py.File(tmp_path / "file.hdf5", "w") as file:
        file.create_dataset("signal", data=np.zeros(3))
        assert dataset(file, "signal").shape == (3,)


@pytest.mark.parametrize("key", ["absent", "shots"])
def test_a_missing_dataset_is_named_with_what_the_file_holds(tmp_path: Path, key: str) -> None:
    with h5py.File(tmp_path / "file.hdf5", "w") as file:
        file.create_dataset("signal", data=np.zeros(3))
        file.create_group("shots")
        with pytest.raises(
            ValueError, match=rf"Missing dataset '{key}'\. Available objects: \['shots', 'signal'\]"
        ):
            dataset(file, key)


def test_a_records_trigger_comes_from_its_file(monkeypatch: pytest.MonkeyPatch) -> None:
    # A Geometrics SEG-2 file: its first sample 20 ms before the shot, on every trace.
    traces = [Trace(np.zeros(100, dtype=np.float32)) for _ in range(3)]
    for trace in traces:
        trace.stats.sampling_rate = 1_000.0
        trace.stats.seg2 = AttribDict({"DELAY": "-0.020"})
    monkeypatch.setattr(seismic_files, "read_obspy", lambda *_, **__: ObspyStream(traces))  # pyright: ignore[reportUnknownLambdaType]
    receivers = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in range(3))
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=-2.0, y_m=0.0, z_m=0.0), receivers=receivers
    )

    header = read_seismic_header(Path("1.dat"))
    (stream,) = read_streams([Path("1.dat")], [acquisition])

    assert (header.trace_count, header.sample_count, header.trigger_time_s) == (
        3,
        100,
        pytest.approx(0.02),
    )
    assert stream.trigger_time_s == header.trigger_time_s  # the stream's, as its header says
    traces[1].stats.seg2 = AttribDict({"DELAY": "0.000"})  # traces that disagree: none
    assert read_seismic_header(Path("1.dat")).trigger_time_s is None
    assert read_streams([Path("1.dat")], [acquisition])[0].trigger_time_s is None


def test_records_are_read_on_their_acquisitions_and_ordered_by_offset(records_folder: Path) -> None:
    path = records_folder / "shots" / "1.mseed"
    receivers = tuple(
        Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in reversed(range(N_RECEIVERS))
    )
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=-2.0, y_m=0.0, z_m=0.0), receivers=receivers
    )

    (as_recorded,) = read_streams([path], [acquisition])
    (ordered,) = read_streams([path], [acquisition], by_offset=True)

    assert as_recorded.acquisition == acquisition
    assert known_acquisition(ordered.acquisition).receivers == receivers[::-1]
    np.testing.assert_array_equal(ordered.amplitudes, as_recorded.amplitudes[::-1])
    with pytest.raises(ValueError, match="needs one receiver per trace"):
        read_streams([path], [acquisition.replace(receivers=receivers[:2])])
    with pytest.raises(ValueError, match="Each file needs one acquisition"):
        read_streams([path], [acquisition, acquisition])


def test_a_stream_is_written_as_a_miniseed_record_one_trace_a_receiver(tmp_path: Path) -> None:
    receivers = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in range(3))
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=-2.0, y_m=0.0, z_m=0.0), receivers=receivers
    )
    amplitudes = np.random.default_rng(0).normal(size=(3, 100)).astype(np.float32)
    stream = Stream(
        amplitudes=amplitudes,
        times_s=np.arange(100) / 500.0,
        sampling_frequency_hz=500.0,
        acquisition=acquisition,
    )

    write_stream(stream, tmp_path / "1.mseed")

    traces = read_obspy(str(tmp_path / "1.mseed"))
    assert [trace.stats.station for trace in traces] == ["R00", "R01", "R02"]
    assert all(trace.stats.sampling_rate == 500.0 for trace in traces)
    assert all(trace.stats.starttime == UTCDateTime(0) for trace in traces)
    assert all(trace.data.dtype == np.float32 for trace in traces)
    np.testing.assert_array_equal(np.array([trace.data for trace in traces]), amplitudes)
    (read,) = read_streams([tmp_path / "1.mseed"], [acquisition])
    np.testing.assert_array_equal(read.amplitudes, amplitudes)
    np.testing.assert_array_equal(read.times_s, stream.times_s)
    assert read.sampling_frequency_hz == 500.0


def _gero_file(path: Path, amplitudes: np.ndarray, sampling_frequency_hz: float = 100.0) -> Path:
    with h5py.File(path, "w") as file:
        file.create_dataset("signal", data=amplitudes).attrs["fs"] = sampling_frequency_hz
    return path


def test_a_gero_passive_record_whose_receivers_are_not_known_is_read_without_them(
    tmp_path: Path,
) -> None:
    path = _gero_file(tmp_path / "passive.hdf5", np.ones((4, 50), dtype=np.float32))

    (stream,) = read_gero_passive([path], acquisition=None)

    assert (stream.trace_count, stream.sample_count, stream.acquisition) == (4, 50, None)


def test_a_gero_passive_record_is_on_the_acquisition_its_caller_says() -> None:
    with pytest.raises(TypeError, match="acquisition"):
        read_gero_passive([Path("passive.hdf5")])  # pyright: ignore[reportCallIssue]


def test_gero_active_shots_are_each_on_its_acquisition_cut_and_ordered_by_offset(
    tmp_path: Path,
) -> None:
    amplitudes = np.arange(3 * 4 * 10, dtype=np.float32).reshape(3, 4, 10)
    path = _gero_file(tmp_path / "active.hdf5", amplitudes)
    receivers = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in range(4))
    acquisitions = [
        LinearAcquisition(source=Coordinate(x_m=x_m, y_m=0.0, z_m=0.0), receivers=receivers)
        for x_m in (-1.0, 4.0)
    ]

    near, far = read_gero_active(
        [path], acquisitions_per_file=[acquisitions], sources_to_load=[0, 2], by_offset=True
    )

    np.testing.assert_array_equal(near.amplitudes, amplitudes[0])
    np.testing.assert_array_equal(far.amplitudes, amplitudes[2][::-1])
    assert far.acquisition is not None
    assert [receiver.x_m for receiver in far.acquisition.receivers] == [3.0, 2.0, 1.0, 0.0]


@pytest.mark.parametrize(
    ("lengths", "starts_s", "rates_hz", "said"),
    [
        ((50, 40), (0.0, 0.0), (500.0, 500.0), "hold 50 and 40 samples"),
        ((50, 50), (0.0, 1.0), (500.0, 500.0), "start 1 s apart"),
        ((50, 50), (0.0, 0.0), (500.0, 250.0), "are sampled at 500 Hz and 250 Hz"),
    ],
    ids=["lengths", "starts", "rates"],
)
def test_a_record_whose_traces_are_not_aligned_is_refused_naming_its_file(
    tmp_path: Path,
    lengths: tuple[int, int],
    starts_s: tuple[float, float],
    rates_hz: tuple[float, float],
    said: str,
) -> None:
    # A record split by a gap (one receiver's trace in two), cut unevenly or mixed.
    traces = [
        Trace(
            np.zeros(length, dtype=np.float32),
            header={"sampling_rate": rate_hz, "starttime": UTCDateTime(start_s)},
        )
        for length, start_s, rate_hz in zip(lengths, starts_s, rates_hz, strict=True)
    ]
    ObspyStream(traces).write(str(tmp_path / "1.mseed"), format="MSEED")

    with pytest.raises(ValueError, match=rf"^1\.mseed: its traces {said}"):
        read_streams([tmp_path / "1.mseed"], [None])


def test_a_stream_not_starting_at_0_s_is_not_written(tmp_path: Path) -> None:
    # A correlation's lags start before 0 s; a record's file starts at its first sample, 0 s.
    stream = Stream(
        amplitudes=np.zeros((2, 10), dtype=np.float32),
        times_s=(np.arange(10) - 5) / 500.0,
        sampling_frequency_hz=500.0,
        acquisition=None,
    )

    with pytest.raises(ValueError, match=r"starts at -0\.01 s"):
        write_stream(stream, tmp_path / "1.mseed")
    assert list(tmp_path.iterdir()) == []
