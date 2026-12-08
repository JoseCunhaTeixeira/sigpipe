"""A stream: its amplitudes (by trace and sample), times, sampling frequency, acquisition and each
trace's arrivals, written as HDF5 by Model and read back as it was."""

import math
from pathlib import Path

import h5py
import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.objects.acquisition.acquisition import UNKNOWN_ACQUISITION, LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Arrival, Stream

SAMPLING_FREQUENCY = 500.0


def _acquisition(receiver_count: int) -> LinearAcquisition:
    return LinearAcquisition(
        source=Coordinate(x=-1.0, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=float(x), y=0.0, z=0.0) for x in range(receiver_count)),
    )


def _stream(trace_count: int = 2, sample_count: int = 4, **changes: object) -> Stream:
    values: dict[str, object] = {
        "amplitudes": np.arange(trace_count * sample_count).reshape(trace_count, sample_count),
        "times": np.arange(sample_count) / SAMPLING_FREQUENCY,
        "sampling_frequency": SAMPLING_FREQUENCY,
        "acquisition": _acquisition(trace_count),
    }
    return Stream.model_validate(values | changes)


def test_a_stream_saved_is_read_back_as_it_was(tmp_path: Path) -> None:
    arrival = Arrival(label="rayleigh", time=0.004, amplitude=1.5)
    stream = _stream(arrivals=((arrival,), ()))
    stream.save(tmp_path / "stream.hdf5")
    loaded = Stream.load(tmp_path / "stream.hdf5")
    assert loaded.amplitudes.dtype == np.float32
    np.testing.assert_array_equal(loaded.amplitudes, stream.amplitudes)
    np.testing.assert_array_equal(loaded.times, stream.times)
    assert loaded.sampling_frequency == SAMPLING_FREQUENCY
    assert isinstance(loaded.acquisition, LinearAcquisition)
    assert loaded.acquisition == stream.acquisition
    assert loaded.arrivals == ((arrival,), ())


def test_a_streams_file_holds_its_arrays_as_datasets_and_the_rest_as_json(tmp_path: Path) -> None:
    _stream().save(tmp_path / "stream.hdf5")
    with h5py.File(tmp_path / "stream.hdf5") as file:
        assert set(file) == {"amplitudes", "times"}
        assert set(file.attrs) == {"sampling_frequency", "acquisition", "arrivals"}


def test_a_stream_of_unknown_positions_is_read_back_as_it_was(tmp_path: Path) -> None:
    # A record whose receivers' positions are not known: one unknown receiver for its traces.
    stream = _stream(trace_count=3, acquisition=UNKNOWN_ACQUISITION)
    stream.save(tmp_path / "stream.hdf5")
    loaded = Stream.load(tmp_path / "stream.hdf5")
    assert loaded.acquisition.kind == "any"
    assert loaded.acquisition.is_unknown
    coordinates = (loaded.acquisition.source, *loaded.acquisition.receivers)
    assert all(math.isnan(value) for point in coordinates for value in point.to_tuple())


def test_a_streams_arrays_are_read_only_float32_amplitudes_at_float64_times() -> None:
    stream = _stream()
    assert stream.amplitudes.dtype == np.float32
    assert stream.times.dtype == np.float64
    with pytest.raises(ValueError, match="read-only"):
        stream.amplitudes[0, 0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        stream.times[0] = 1.0


def test_a_stream_counts_its_samples_and_traces() -> None:
    stream = _stream(trace_count=3, sample_count=5)
    assert (stream.trace_count, stream.sample_count) == (3, 5)


def test_a_stream_refuses_times_not_one_a_sample() -> None:
    with pytest.raises(ValidationError, match=r"4 samples.*3 times"):
        _stream(times=np.arange(3) / SAMPLING_FREQUENCY)


def test_a_stream_refuses_receivers_or_arrivals_not_one_a_trace() -> None:
    with pytest.raises(ValidationError, match=r"2 traces.*3 receivers"):
        _stream(acquisition=_acquisition(3))
    with pytest.raises(ValidationError, match=r"2 traces.*1 tuple"):
        _stream(arrivals=((),))


def test_a_streams_amplitudes_are_traces_of_samples() -> None:
    with pytest.raises(ValidationError, match="by trace and sample"):
        _stream(amplitudes=np.zeros(4))
    with pytest.raises(ValidationError, match="one a sample"):
        _stream(times=np.zeros((4, 1)))


def test_a_streams_envelopes_and_phases_are_its_analytic_signals() -> None:
    # A cosine of eight whole periods: its analytic signal exp(2πift), exactly.
    sample_count, frequency = 256, 8.0
    times = np.arange(sample_count) / 256.0
    stream = _stream(
        trace_count=1,
        sample_count=sample_count,
        amplitudes=np.cos(2 * np.pi * frequency * times)[np.newaxis, :],
        times=times,
        sampling_frequency=256.0,
    )
    assert stream.analytic_signals.dtype == np.complex64
    assert stream.envelopes.dtype == np.float32
    assert stream.instantaneous_phases.dtype == np.float32
    np.testing.assert_allclose(stream.envelopes, 1.0, atol=1e-2)
    turned = np.exp(1j * (stream.instantaneous_phases - 2 * np.pi * frequency * times))
    np.testing.assert_allclose(turned, 1.0, atol=1e-2)
