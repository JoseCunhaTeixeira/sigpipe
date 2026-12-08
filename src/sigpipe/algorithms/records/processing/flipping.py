"""Records flipped in space or time; call flip."""

from enum import StrEnum

from sigpipe.objects.records.stream import Stream


class FlipAxis(StrEnum):
    SPACE = "space"
    TIME_S = "time"


def flip(
    stream: Stream,
    axis: FlipAxis = FlipAxis.SPACE,
    flip_acquisition: bool = False,
) -> Stream:
    axis = FlipAxis(axis)

    amplitudes = stream.amplitudes.copy()
    acquisition = stream.acquisition

    if axis is FlipAxis.SPACE:
        amplitudes = amplitudes[::-1, :]
        if flip_acquisition:
            acquisition = type(stream.acquisition)(
                source=stream.acquisition.source,
                receivers=tuple(reversed(stream.acquisition.receivers)),
            )
    elif axis is FlipAxis.TIME_S:
        amplitudes = amplitudes[:, ::-1]

    arrivals = None
    if stream.arrivals is not None:
        arrivals = tuple(reversed(stream.arrivals))

    return Stream(
        amplitudes=amplitudes,
        times_s=stream.times_s,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        acquisition=acquisition,
        arrivals=arrivals,
    )
