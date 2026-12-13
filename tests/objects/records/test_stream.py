"""A stream: its amplitudes (by trace and sample), times, sampling frequency, acquisition and each
trace's arrivals, written as HDF5 by Model and read back as it was."""

from pathlib import Path

import h5py
import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Arrival, Stream

SAMPLING_FREQUENCY_HZ = 500.0


def _acquisition(receiver_count: int) -> LinearAcquisition:
    return LinearAcquisition(
        source=Coordinate(x_m=-1.0, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in range(receiver_count)),
    )


def _stream(trace_count: int = 2, sample_count: int = 4, **changes: object) -> Stream:
    values: dict[str, object] = {
        "amplitudes": np.arange(trace_count * sample_count).reshape(trace_count, sample_count),
        "times_s": np.arange(sample_count) / SAMPLING_FREQUENCY_HZ,
        "sampling_frequency_hz": SAMPLING_FREQUENCY_HZ,
        "acquisition": _acquisition(trace_count),
    }
    return Stream.model_validate(values | changes)


def test_a_stream_saved_is_read_back_as_it_was(tmp_path: Path) -> None:
    arrival = Arrival(label="rayleigh", time_s=0.004, amplitude=1.5)
    stream = _stream(arrivals=((arrival,), ()))
    stream.save(tmp_path / "stream.hdf5")
    loaded = Stream.load(tmp_path / "stream.hdf5")
    assert loaded.amplitudes.dtype == np.float32
    np.testing.assert_array_equal(loaded.amplitudes, stream.amplitudes)
    np.testing.assert_array_equal(loaded.times_s, stream.times_s)
    assert loaded.sampling_frequency_hz == SAMPLING_FREQUENCY_HZ
    assert isinstance(loaded.acquisition, LinearAcquisition)
    assert loaded.acquisition == stream.acquisition
    assert loaded.arrivals == ((arrival,), ())


def test_a_streams_file_holds_its_arrays_as_datasets_and_the_rest_as_json(tmp_path: Path) -> None:
    _stream().save(tmp_path / "stream.hdf5")
    with h5py.File(tmp_path / "stream.hdf5") as file:
        assert set(file) == {"amplitudes", "times_s"}
        assert set(file.attrs) == {
            "sampling_frequency_hz",
            "acquisition",
            "quantity",
            "arrivals",
            "trigger_time_s",
        }


def test_a_streams_trigger_is_read_back_and_not_known_in_a_file_without_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "stream.hdf5"
    _stream(trigger_time_s=0.02).save(path)
    assert Stream.load(path).trigger_time_s == 0.02
    # A stream written before streams held their trigger: not known.
    with h5py.File(path, "a") as file:
        del file.attrs["trigger_time_s"]
    assert Stream.load(path).trigger_time_s is None


def test_a_stream_of_unknown_positions_is_read_back_as_it_was(tmp_path: Path) -> None:
    # A record whose source and receivers are not known: none.
    stream = _stream(trace_count=3, acquisition=None)
    stream.save(tmp_path / "stream.hdf5")
    loaded = Stream.load(tmp_path / "stream.hdf5")
    assert loaded.acquisition is None
    assert loaded == stream


def test_a_streams_arrays_are_read_only_float32_amplitudes_at_float64_times() -> None:
    stream = _stream()
    assert stream.amplitudes.dtype == np.float32
    assert stream.times_s.dtype == np.float64
    with pytest.raises(ValueError, match="read-only"):
        stream.amplitudes[0, 0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        stream.times_s[0] = 1.0


def test_a_stream_counts_its_samples_and_traces() -> None:
    stream = _stream(trace_count=3, sample_count=5)
    assert (stream.trace_count, stream.sample_count) == (3, 5)


def test_a_stream_refuses_times_not_one_a_sample() -> None:
    with pytest.raises(ValidationError, match=r"4 samples.*3 times"):
        _stream(times_s=np.arange(3) / SAMPLING_FREQUENCY_HZ)


def test_a_streams_times_are_its_sampling_frequencys() -> None:
    # Its times a sample period apart, as its sampling frequency says: a stream of 100 Hz whose
    # times are 7 s apart is refused; float noise on them (a file's round trip) is not.
    with pytest.raises(ValidationError, match="sampling_frequency_hz"):
        _stream(times_s=7.0 * np.arange(4))
    noisy = np.arange(4) / SAMPLING_FREQUENCY_HZ * (1 + 1e-12)
    assert _stream(times_s=noisy).sampling_frequency_hz == SAMPLING_FREQUENCY_HZ
    with pytest.raises(ValidationError, match="sampling_frequency_hz"):
        _stream(sampling_frequency_hz=0.0)


def test_a_stream_refuses_receivers_or_arrivals_not_one_a_trace() -> None:
    with pytest.raises(ValidationError, match=r"2 traces.*3 receivers"):
        _stream(acquisition=_acquisition(3))
    with pytest.raises(ValidationError, match=r"2 traces.*1 tuple"):
        _stream(arrivals=((),))


def test_a_streams_amplitudes_are_traces_of_samples() -> None:
    with pytest.raises(ValidationError, match=r"2D \(trace by sample\)"):
        _stream(amplitudes=np.zeros(4))
    with pytest.raises(ValidationError, match="one per sample"):
        _stream(times_s=np.zeros((4, 1)))


def test_a_streams_envelopes_and_phases_are_its_analytic_signals() -> None:
    # A cosine of eight whole periods: its analytic signal exp(2πift), exactly.
    sample_count, frequency_hz = 256, 8.0
    times_s = np.arange(sample_count) / 256.0
    stream = _stream(
        trace_count=1,
        sample_count=sample_count,
        amplitudes=np.cos(2 * np.pi * frequency_hz * times_s)[np.newaxis, :],
        times_s=times_s,
        sampling_frequency_hz=256.0,
    )
    assert stream.analytic_signals.dtype == np.complex64
    assert stream.envelopes.dtype == np.float32
    assert stream.instantaneous_phases_rad.dtype == np.float32
    np.testing.assert_allclose(stream.envelopes, 1.0, atol=1e-2)
    turned = np.exp(1j * (stream.instantaneous_phases_rad - 2 * np.pi * frequency_hz * times_s))
    np.testing.assert_allclose(turned, 1.0, atol=1e-2)


def test_a_streams_motion_is_said_where_known_and_none_for_a_field_record(tmp_path: Path) -> None:
    field = _stream()
    modeled = _stream(quantity="velocity")

    modeled.save(tmp_path / "stream.hdf5")

    assert (field.quantity, Stream.load(tmp_path / "stream.hdf5").quantity) == (None, "velocity")
