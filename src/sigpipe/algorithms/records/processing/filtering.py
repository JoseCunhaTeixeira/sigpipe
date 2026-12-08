"""A zero-phase Butterworth low- or band-pass; call filter_iir."""

from scipy.signal import butter, sosfiltfilt

from sigpipe.objects.records.stream import Stream


def filter_iir(
    stream: Stream,
    *,
    min_frequency_hz: float = 0.0,
    max_frequency_hz: float,
    order: int = 4,
) -> Stream:
    """`stream` through a zero-phase Butterworth filter of `order`: a low-pass below
    `max_frequency_hz` when `min_frequency_hz` is 0, a band-pass between them otherwise."""
    nyquist_hz = 0.5 * stream.sampling_frequency_hz
    if not (0 <= min_frequency_hz < max_frequency_hz < nyquist_hz):
        raise ValueError(
            "Require 0 <= min_frequency_hz < max_frequency_hz < sampling_frequency_hz/2"
        )
    if min_frequency_hz == 0:
        sections = butter(order, max_frequency_hz / nyquist_hz, btype="low", output="sos")
    else:
        band = [min_frequency_hz / nyquist_hz, max_frequency_hz / nyquist_hz]
        sections = butter(order, band, btype="band", output="sos")
    return Stream(
        amplitudes=sosfiltfilt(sections, stream.amplitudes, axis=-1),
        times_s=stream.times_s,
        sampling_frequency_hz=stream.sampling_frequency_hz,
        acquisition=stream.acquisition,
    )
