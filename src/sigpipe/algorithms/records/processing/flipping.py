"""Records flipped in space or time; call flip."""

from enum import StrEnum

from sigpipe.objects.records.stream import Stream


class FlipAxis(StrEnum):
    """What a flip reverses: a record's traces (space) or each trace's samples (time)."""

    SPACE = "space"
    TIME = "time"


def flip(
    stream: Stream,
    axis: FlipAxis = FlipAxis.SPACE,
    *,
    flip_acquisition: bool,
) -> Stream:
    """`stream` flipped along `axis`. In space, its traces in reverse order with their arrivals,
    and its receivers reversed with them where `flip_acquisition` (each trace on its receiver) or
    left in place (each trace on its mirror's: the record as if its waves ran the other way, its
    offsets those of its traces only where its receivers' spacings read the same from both
    ends). In time, each trace's samples in reverse order on the same times, its arrivals' times
    and its trigger mirrored (an arrival's residual phase, measured on it as it was, then not
    known); its receivers stay: `flip_acquisition` is refused."""
    axis = FlipAxis(axis)
    if axis is FlipAxis.SPACE:
        acquisition = stream.acquisition
        if flip_acquisition:
            acquisition = acquisition.replace(receivers=tuple(reversed(acquisition.receivers)))
        arrivals = None if stream.arrivals is None else tuple(reversed(stream.arrivals))
        return stream.replace(
            amplitudes=stream.amplitudes[::-1, :], acquisition=acquisition, arrivals=arrivals
        )
    if flip_acquisition:
        raise ValueError(
            "flip_acquisition reverses the receivers with their traces in a flip in space: a flip "
            "in time leaves every trace on its receiver"
        )
    # A time t to its mirror: the record's first and last times swapped, each sample's with them.
    first_s, last_s = float(stream.times_s[0]), float(stream.times_s[-1])
    arrivals = None
    if stream.arrivals is not None:
        arrivals = tuple(
            tuple(
                arrival.replace(time_s=first_s + last_s - arrival.time_s, residual_phase=None)
                for arrival in trace
            )
            for trace in stream.arrivals
        )
    own_s = stream.trigger_time_s  # after the first sample: from its mirror to the last
    return stream.replace(
        amplitudes=stream.amplitudes[:, ::-1],
        arrivals=arrivals,
        trigger_time_s=None if own_s is None else last_s - first_s - own_s,
    )
