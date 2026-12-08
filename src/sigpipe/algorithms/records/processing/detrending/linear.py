"""Each trace less its least-squares line; call detrend_linear."""

from scipy.signal import detrend

from sigpipe.objects.records.stream import Stream


def detrend_linear(stream: Stream) -> Stream:
    xt_detrended = detrend(stream.amplitudes, axis=1, type="linear")
    return Stream(
        amplitudes=xt_detrended,
        times=stream.times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=stream.acquisition,
    )
