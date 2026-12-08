"""A zero-phase Butterworth low- or band-pass; call filter_iir."""

from scipy.signal import butter, sosfiltfilt

from sigpipe.objects.records.stream import Stream


def filter_iir(
    stream: Stream,
    *,
    min_frequency: float = 0.0,
    max_frequency: float,
    order: int = 4,
) -> Stream:
    """`stream` through a zero-phase Butterworth filter of `order`: a low-pass below
    `max_frequency` when `min_frequency` is 0, a band-pass between them otherwise."""
    nyquist = 0.5 * stream.sampling_frequency
    if not (0 <= min_frequency < max_frequency < nyquist):
        raise ValueError("Require 0 <= min_frequency < max_frequency < sampling_frequency/2")
    if min_frequency == 0:
        sections = butter(order, max_frequency / nyquist, btype="low", output="sos")
    else:
        band = [min_frequency / nyquist, max_frequency / nyquist]
        sections = butter(order, band, btype="band", output="sos")
    return Stream(
        amplitudes=sosfiltfilt(sections, stream.amplitudes, axis=-1),
        times=stream.times,
        sampling_frequency=stream.sampling_frequency,
        acquisition=stream.acquisition,
    )
