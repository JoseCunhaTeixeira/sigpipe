"""Each trace less its least-squares line; call detrend_linear."""

from scipy.signal import detrend

from sigpipe.objects.records.stream import Stream


def detrend_linear(stream: Stream) -> Stream:
    """`stream` with each trace less its least-squares line."""
    return stream.replace(amplitudes=detrend(stream.amplitudes, axis=1, type="linear"))
