import numpy as np

from sigpipe.algorithms.records.processing.flipping import FlipAxis, flip
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.records.stream import Arrival, Stream


def test_flip_space_reverses_receiver_order(stream: Stream) -> None:
    out = flip(stream, axis=FlipAxis.SPACE)
    np.testing.assert_array_equal(out.amplitudes, stream.amplitudes[::-1, :])


def test_flip_space_keeps_acquisition_by_default(stream: Stream) -> None:
    out = flip(stream, axis=FlipAxis.SPACE)
    assert out.acquisition == stream.acquisition


def test_flip_space_reverses_acquisition_when_requested(stream: Stream) -> None:
    out = flip(stream, axis=FlipAxis.SPACE, flip_acquisition=True)
    assert out.acquisition.receivers == tuple(reversed(stream.acquisition.receivers))
    assert out.acquisition.source == stream.acquisition.source


def test_flip_time_reverses_samples_not_receivers(stream: Stream) -> None:
    out = flip(stream, axis=FlipAxis.TIME_S)
    np.testing.assert_array_equal(out.amplitudes, stream.amplitudes[:, ::-1])
    assert out.acquisition == stream.acquisition


def test_flip_accepts_string_axis(stream: Stream) -> None:
    out = flip(stream, axis="space")  # pyright: ignore[reportArgumentType]
    np.testing.assert_array_equal(out.amplitudes, stream.amplitudes[::-1, :])


def test_flip_reverses_arrivals(linear_acquisition: LinearAcquisition) -> None:
    nt = 10
    xt = np.zeros((len(linear_acquisition.receivers), nt))
    times_s = np.arange(nt, dtype=np.float32)
    arrivals = tuple(
        (Arrival(label="P", time_s=float(i), amplitude=1.0),)
        for i in range(len(linear_acquisition.receivers))
    )
    s = Stream(
        amplitudes=xt,
        times_s=times_s,
        sampling_frequency_hz=1.0,
        acquisition=linear_acquisition,
        arrivals=arrivals,
    )

    out = flip(s, axis=FlipAxis.SPACE)
    assert out.arrivals == tuple(reversed(arrivals))


def test_flip_preserves_none_arrivals(stream: Stream) -> None:
    assert stream.arrivals is None
    out = flip(stream, axis=FlipAxis.SPACE)
    assert out.arrivals is None
