"""Each trace less its mean; call detrend_constant."""

from scipy.signal import detrend

from sigpipe.objects.records.stream import Stream


def detrend_constant(stream: Stream) -> Stream:
    """`stream` with each trace less its mean."""
    return stream.replace(amplitudes=detrend(stream.amplitudes, axis=1, type="constant"))
