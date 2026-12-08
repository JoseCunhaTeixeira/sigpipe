"""A stream's spectra: each trace's amplitude spectrum, from 0 to Nyquist, scaled to its own
largest, at its receiver along the line."""

from collections.abc import Sequence

import numpy as np

from sigpipe.objects.records.spectra import TraceSpectra
from sigpipe.objects.records.stream import Stream

# The frequencies a spectrum keeps at most: the largest of each group of them (a figure, a
# preview, shows no more).
MAX_FREQUENCY_COUNT = 1_000


def trace_spectra(
    amplitudes: np.ndarray,
    sampling_frequency: float,
    max_frequency_count: int = MAX_FREQUENCY_COUNT,
) -> tuple[np.ndarray, np.ndarray]:
    """Each trace's amplitude spectrum (`amplitudes`, a row a trace, its mean removed), from 0 to
    Nyquist, each scaled to its own largest (0 to 1), the largest of each group of frequencies
    kept (`max_frequency_count` at most): the frequencies, and the spectra (traces x
    frequencies)."""
    traces = np.nan_to_num(np.asarray(amplitudes, dtype=float))
    traces = traces - traces.mean(axis=1, keepdims=True)
    spectra = np.abs(np.fft.rfft(traces, axis=1))
    frequencies = np.fft.rfftfreq(traces.shape[1], d=1.0 / sampling_frequency)
    group = max(1, -(-frequencies.size // max_frequency_count))
    grouped_count = frequencies.size // group * group
    kept = np.concatenate((frequencies[:grouped_count:group], frequencies[grouped_count:][:1]))
    grouped = spectra[:, :grouped_count].reshape(spectra.shape[0], -1, group).max(axis=2)
    if grouped_count < frequencies.size:
        rest = spectra[:, grouped_count:].max(axis=1, keepdims=True)
        grouped = np.concatenate((grouped, rest), axis=1)
    peaks = grouped.max(axis=1, keepdims=True)
    return kept, grouped / np.where(peaks > 0, peaks, 1.0)


def stream_spectra(
    stream: Stream, min_frequency: float | None = None, max_frequency: float | None = None
) -> TraceSpectra:
    """`stream`'s spectra (trace_spectra) at its receivers along the line, their x (their offsets
    when the line runs along y), the band `min_frequency` to `max_frequency` (Hz) drawn over
    them."""
    positions = np.array([receiver.x for receiver in stream.acquisition.receivers])
    if np.ptp(positions) == 0 and positions.size > 1:
        positions = stream.acquisition.offsets
    frequencies, amplitudes = trace_spectra(stream.amplitudes, stream.sampling_frequency)
    return TraceSpectra(
        positions=positions,
        frequencies=frequencies,
        amplitudes=amplitudes,
        min_frequency=min_frequency,
        max_frequency=max_frequency,
    )


def common_band(bands: Sequence[tuple[float, float]]) -> tuple[float, float] | None:
    """The band all of `bands` (Hz, each its low and high edge) hold: the highest low edge, the
    lowest high edge; None without a band, or with none in common."""
    if not bands:
        return None
    low, high = max(band[0] for band in bands), min(band[1] for band in bands)
    return (low, high) if low < high else None
