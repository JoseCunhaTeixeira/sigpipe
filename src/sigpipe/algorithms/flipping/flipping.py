from enum import StrEnum

from sigpipe.objects.stream import Stream


class FlipAxis(StrEnum):
    SPACE = "space"
    TIME = "time"


def flip(
    stream: Stream,
    axis: FlipAxis = FlipAxis.SPACE,
    flip_acquisition: bool = False,
) -> Stream:
    axis = FlipAxis(axis)

    xt = stream.amplitudes.copy()
    acquisition = stream.acquisition

    if axis is FlipAxis.SPACE:
        xt = xt[::-1, :]
        if flip_acquisition:
            acquisition = type(stream.acquisition)(
                source=stream.acquisition.source,
                receivers=tuple(reversed(stream.acquisition.receivers)),
            )
    elif axis is FlipAxis.TIME:
        xt = xt[:, ::-1]

    arrivals = None
    if stream.arrivals is not None:
        arrivals = tuple(reversed(stream.arrivals))

    return Stream(
        amplitudes=xt,
        times=stream.times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=acquisition,
        arrivals=arrivals,
    )
