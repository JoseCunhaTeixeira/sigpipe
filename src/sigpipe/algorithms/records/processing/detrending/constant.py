"""Each trace less its mean; call detrend_constant."""

from scipy.signal import detrend

from sigpipe.objects.records.stream import Stream


def detrend_constant(stream: Stream) -> Stream:
    xt_detrended = detrend(stream.amplitudes, axis=1, type="constant")
    return Stream(
        amplitudes=xt_detrended,
        times_s=stream.times_s,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        acquisition=stream.acquisition,
    )
