"""A record's file read into a stream (read_streams) and its header (read_seismic_header); a
dataset of an HDF5 file read by hand (gero's records), by its key."""

from pathlib import Path

import h5py
import numpy as np
import pytest
from obspy import Stream as ObspyStream
from obspy import Trace
from obspy.core.util import AttribDict
from synthetic import N_RECEIVERS

from sigpipe.io import seismic_files
from sigpipe.io.seismic_files import dataset, read_seismic_header, read_streams
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate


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

    header = read_seismic_header(Path("1.dat"))

    assert (header.trace_count, header.sample_count, header.trigger_time_s) == (
        3,
        100,
        pytest.approx(0.02),
    )
    traces[1].stats.seg2 = AttribDict({"DELAY": "0.000"})  # traces that disagree: none
    assert read_seismic_header(Path("1.dat")).trigger_time_s is None


def test_records_are_read_on_their_acquisitions_and_ordered_by_offset(input_dir: Path) -> None:
    path = input_dir / "shots" / "1.mseed"
    receivers = tuple(
        Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in reversed(range(N_RECEIVERS))
    )
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=-2.0, y_m=0.0, z_m=0.0), receivers=receivers
    )

    (as_recorded,) = read_streams([path], [acquisition])
    (ordered,) = read_streams([path], [acquisition], by_offset=True)

    assert as_recorded.acquisition == acquisition
    assert ordered.acquisition.receivers == receivers[::-1]
    np.testing.assert_array_equal(ordered.amplitudes, as_recorded.amplitudes[::-1])
    with pytest.raises(ValueError, match="one receiver a trace"):
        read_streams([path], [acquisition.replace(receivers=receivers[:2])])
    with pytest.raises(ValueError, match="one acquisition per file"):
        read_streams([path], [acquisition, acquisition])
