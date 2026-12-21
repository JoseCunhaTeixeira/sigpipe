"""A stream's spectra: each trace's amplitude spectrum, from 0 to Nyquist, scaled to its own
largest, at its receiver along the profile."""

from collections.abc import Sequence

import numpy as np

from sigpipe.algorithms.records.processing.stacking.stacked import offset_margin_m
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.records.spectra import TraceSpectra
from sigpipe.objects.records.stream import Stream

# The frequencies a spectrum keeps at most: the largest of each group of them (a figure, a
# preview, shows no more).
MAX_FREQUENCY_COUNT = 1_000


def trace_spectra(
    amplitudes: np.ndarray,
    sampling_frequency_hz: float,
    max_frequency_count: int = MAX_FREQUENCY_COUNT,
) -> tuple[np.ndarray, np.ndarray]:
    """Each trace's amplitude spectrum (`amplitudes`, a row a trace, its mean removed), from 0 to
    Nyquist, each scaled to its own largest (0 to 1), the largest of each group of frequencies
    kept (`max_frequency_count` at most): the frequencies, and the spectra (traces x
    frequencies)."""
    traces = np.nan_to_num(np.asarray(amplitudes, dtype=float))
    traces = traces - traces.mean(axis=1, keepdims=True)
    spectra = np.abs(np.fft.rfft(traces, axis=1))
    frequencies_hz = np.fft.rfftfreq(traces.shape[1], d=1.0 / sampling_frequency_hz)
    group = max(1, -(-frequencies_hz.size // max_frequency_count))
    grouped_count = frequencies_hz.size // group * group
    kept_hz = np.concatenate(
        (frequencies_hz[:grouped_count:group], frequencies_hz[grouped_count:][:1])
    )
    grouped = spectra[:, :grouped_count].reshape(spectra.shape[0], -1, group).max(axis=2)
    if grouped_count < frequencies_hz.size:
        rest = spectra[:, grouped_count:].max(axis=1, keepdims=True)
        grouped = np.concatenate((grouped, rest), axis=1)
    peaks = grouped.max(axis=1, keepdims=True)
    return kept_hz, grouped / np.where(peaks > 0, peaks, 1.0)


def stream_spectra(
    stream: Stream, min_frequency_hz: float | None = None, max_frequency_hz: float | None = None
) -> TraceSpectra:
    """`stream`'s spectra (trace_spectra) at its receivers along the profile, their x (their offsets
    when the profile runs along y), the band `min_frequency_hz` to `max_frequency_hz` (Hz) drawn
    over them."""
    acquisition = known_acquisition(stream.acquisition)
    positions_m = np.array([receiver.x_m for receiver in acquisition.receivers])
    # Receivers whose x lie within offset_margin_m of one another (a profile along y, surveyed to
    # the millimetre) are told apart by their offsets.
    if positions_m.size > 1 and np.ptp(positions_m) <= offset_margin_m(acquisition):
        positions_m = acquisition.offsets_m
    frequencies_hz, amplitudes = trace_spectra(stream.amplitudes, stream.sampling_frequency_hz)
    return TraceSpectra(
        positions_m=positions_m,
        frequencies_hz=frequencies_hz,
        amplitudes=amplitudes,
        min_frequency_hz=min_frequency_hz,
        max_frequency_hz=max_frequency_hz,
    )


def common_band(bands_hz: Sequence[tuple[float, float]]) -> tuple[float, float] | None:
    """The band all of `bands_hz` (Hz, each its low and high edge) hold: the highest low edge, the
    lowest high edge; None without a band, or with none in common."""
    if not bands_hz:
        return None
    low, high = max(band_hz[0] for band_hz in bands_hz), min(band_hz[1] for band_hz in bands_hz)
    return (low, high) if low < high else None
