"""Each trace less its mean; call detrend_constant."""

from scipy.signal import detrend

from sigpipe.objects.records.stream import Stream


def detrend_constant(stream: Stream) -> Stream:
    xt_detrended = detrend(stream.amplitudes, axis=1, type="constant")
    return Stream(
        amplitudes=xt_detrended,
        times=stream.times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=stream.acquisition,
    )
