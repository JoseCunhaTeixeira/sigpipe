from scipy.signal import butter, sosfiltfilt

from sigpipe.objects.stream import Stream


def filter_iir(
    stream: Stream,
    *,
    fmin: float,
    fmax: float,
    order: int = 4,
) -> Stream:

    nyq = 0.5 * stream.sampling_frequency

    if not (0 <= fmin < fmax < nyq):
        raise ValueError("Require 0 <= fmin < fmax < sampling_frequency/2")

    if fmin == 0:
        sos = butter(
            order,
            fmax / nyq,
            btype="low",
            output="sos",
        )
    else:
        sos = butter(
            order,
            [fmin / nyq, fmax / nyq],
            btype="band",
            output="sos",
        )

    filtered = sosfiltfilt(sos, stream.amplitudes, axis=-1)

    return Stream(
        amplitudes=filtered,
        times=stream.times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=stream.acquisition,
    )
