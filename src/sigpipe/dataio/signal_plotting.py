"""A stream's spectra (a record's, a window's stacked correlations), for the figure a run saves
beside it, the data a view draws them from, and a filter's preview: each trace's amplitude
spectrum by its receiver's position, and the band the signal's measures found or a filter
keeps."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sigpipe.objects.model import Array, Float32Array, Model
from sigpipe.objects.stream import Stream

# The frequencies a spectrum keeps at most: the largest of each group of them (a figure, a
# preview, shows no more).
SPECTRUM_POINTS = 1_000
# The figure and its data, beside the stream (the data's amplitudes in 256 levels: the colour
# map's).
SPECTRA_STEM = "Spectrum"
_LEVELS = 255


class TraceSpectra(Model):
    """Each trace's amplitude spectrum at its receiver along the line."""

    positions: Array  # m
    freqs: Array  # Hz, 0 to Nyquist
    amplitude: Float32Array  # traces x freqs, 0 to 1 of each trace's largest
    band: tuple[float, float] | None  # the band drawn over them, Hz


def trace_spectra(
    xt: np.ndarray, sampling_frequency: float, points: int = SPECTRUM_POINTS
) -> tuple[np.ndarray, np.ndarray]:
    """Each trace's amplitude spectrum (its mean removed), from 0 to Nyquist, each scaled to its
    own largest (0 to 1), the largest of each group of frequencies kept (`points` at most):
    frequencies, and amplitudes (traces x frequencies)."""
    data = np.nan_to_num(np.asarray(xt, dtype=float))
    data = data - data.mean(axis=1, keepdims=True)
    amplitude = np.abs(np.fft.rfft(data, axis=1))
    freqs = np.fft.rfftfreq(data.shape[1], d=1.0 / sampling_frequency)
    group = max(1, -(-freqs.size // points))
    n = freqs.size // group * group
    kept = np.concatenate((freqs[:n:group], freqs[n:][:1]))
    grouped = amplitude[:, :n].reshape(amplitude.shape[0], -1, group).max(axis=2)
    if n < freqs.size:
        grouped = np.concatenate((grouped, amplitude[:, n:].max(axis=1, keepdims=True)), axis=1)
    peaks = grouped.max(axis=1, keepdims=True)
    return kept, grouped / np.where(peaks > 0, peaks, 1.0)


def stream_spectra(stream: Stream, band: tuple[float, float] | None = None) -> TraceSpectra:
    """`stream`'s spectra (trace_spectra) at its receivers along the line: their x, or their
    offsets when the line runs along y."""
    positions = np.array([receiver.x for receiver in stream.acquisition.receivers])
    if np.ptp(positions) == 0 and positions.size > 1:
        positions = stream.acquisition.offsets
    freqs, amplitude = trace_spectra(stream.amplitudes, stream.sampling_frequency)
    return TraceSpectra(positions=positions, freqs=freqs, amplitude=amplitude, band=band)


def save_spectra(
    stream: Stream, folder: Path, band: tuple[float, float] | None = None, index: int = 0
) -> Path:
    """`stream`'s spectra in `folder`: the figure (`Spectrum_0000.png`, `band` dashed) and its
    data (`Spectrum_0000.npz`), for Visualization to draw them without computing them. Returns
    the figure's path."""
    # Imported here: sigpipe.pipelines.figures imports TraceSpectra from this module.
    from sigpipe.pipelines.figures.spectra import plot_trace_spectra
    from sigpipe.pipelines.figures.style import save_figure

    spectra = stream_spectra(stream, band)
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"{SPECTRA_STEM}_{index:04d}"
    np.savez_compressed(
        stem.with_suffix(".npz"),
        positions=spectra.positions,
        freqs=spectra.freqs,
        amplitude=np.round(spectra.amplitude * _LEVELS).astype(np.uint8),
        band=np.asarray(band if band is not None else ()),
    )
    figure = plot_trace_spectra(spectra)
    path = stem.with_suffix(".png")
    save_figure(figure, path)
    plt.close(figure)
    return path


def load_spectra(folder: Path, index: int = 0) -> TraceSpectra | None:
    """The spectra save_spectra saved in `folder`; None when it saved none."""
    path = folder / f"{SPECTRA_STEM}_{index:04d}.npz"
    if not path.exists():
        return None
    with np.load(path) as saved:
        band = tuple(float(one) for one in saved["band"])
        return TraceSpectra(
            positions=saved["positions"],
            freqs=saved["freqs"],
            amplitude=saved["amplitude"] / _LEVELS,
            band=(band[0], band[1]) if len(band) == 2 else None,
        )
