"""A stream as a gather: each trace's wiggle at its receiver's position, time down; what a person
sees of a gather (gather_view)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from scipy.signal import resample_poly

from sigpipe.figures.style import DISPLAY_DPI, DOUBLE_COLUMN_M, INCHES_PER_M
from sigpipe.objects.records.selection import Selection
from sigpipe.objects.records.spectra import TraceSpectra
from sigpipe.objects.records.stream import Stream

# The colors: a segment kept (flipped when its ratio is positive), one left out.
_KEPT = "#2a78d6"

_FLIPPED = "#eb6834"

_REJECTED = "#a9abb2"

_LIMIT = "#898781"


def plot_selection(selection: Selection) -> Figure:
    """Each segment's f-k ratio (`selection.ratios` and whether each was kept, `selection.kept`,
    in the order the window met them, record after record), from -1 (energy all towards negative
    wavenumbers) to 1: kept beyond ±`selection.threshold` (dashed; the band between them shaded),
    those positive flipped so that every kept segment runs one way."""
    ratios = np.array(selection.ratios)
    kept = np.array(selection.kept, dtype=bool)
    threshold = selection.threshold
    segments = np.arange(1, ratios.size + 1)
    figure, axes = plt.subplots(
        figsize=(DOUBLE_COLUMN_M * INCHES_PER_M, 0.07 * INCHES_PER_M),
        dpi=DISPLAY_DPI,
        layout="constrained",
    )
    axes.axhspan(-threshold, threshold, color=(0.5, 0.5, 0.55, 0.08), linewidth=0)
    for bound in (-threshold, threshold):
        axes.axhline(bound, color=_LIMIT, linestyle=(0, (4, 3)), linewidth=0.8)
    axes.axhline(0.0, color=_LIMIT, linewidth=0.5)
    size = 10 if ratios.size <= 300 else 4
    axes.scatter(
        segments[~kept],
        ratios[~kept],
        s=size,
        facecolors="none",
        edgecolors=_REJECTED,
        linewidths=0.6,
        label=f"left out ({int((~kept).sum())})",
    )
    axes.scatter(
        segments[kept & (ratios < 0)],
        ratios[kept & (ratios < 0)],
        s=size,
        color=_KEPT,
        label=f"kept ({int((kept & (ratios < 0)).sum())})",
    )
    axes.scatter(
        segments[kept & (ratios > 0)],
        ratios[kept & (ratios > 0)],
        s=size,
        color=_FLIPPED,
        label=f"kept, flipped ({int((kept & (ratios > 0)).sum())})",
    )
    axes.set_ylim(-1.05, 1.05)
    axes.set_xlim(0, ratios.size + 1)
    axes.set_xlabel("Segment", fontsize=7)
    axes.set_ylabel("F-k ratio", fontsize=7)
    axes.set_title(
        f"{int(kept.sum())} of {ratios.size} segments kept (|ratio| > {threshold:g})",
        fontsize=8,
        loc="left",
    )
    axes.tick_params(labelsize=6)
    axes.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    return figure


# The band drawn over the spectra: a pass green.
_BAND = "#1a9e4b"

_SMALL = 7


def plot_trace_spectra(spectra: TraceSpectra) -> Figure:
    """Each trace's amplitude spectrum (`spectra.amplitudes`, traces x `spectra.frequencies`, each
    scaled to its own largest) at its receiver's position, bone reversed (white: nothing, black:
    the trace's largest): the whole of it, 0 to Nyquist; its band (`spectra.min_frequency_hz` to
    `spectra.max_frequency_hz`, Hz) dashed. No title."""
    figure, axes = plt.subplots(
        figsize=(DOUBLE_COLUMN_M * INCHES_PER_M, 0.09 * INCHES_PER_M),
        dpi=DISPLAY_DPI,
        layout="constrained",
    )
    mesh = axes.pcolormesh(
        spectra.positions_m,
        spectra.frequencies_hz,
        spectra.amplitudes.T,
        shading="nearest",
        cmap="bone_r",
        vmin=0.0,
        vmax=1.0,
    )
    colorbar = figure.colorbar(mesh, ax=axes, pad=0.01, fraction=0.035)
    colorbar.set_label("Amplitude [normalized per trace]", fontsize=_SMALL)
    colorbar.ax.tick_params(labelsize=_SMALL - 1)
    low_hz, high_hz = spectra.min_frequency_hz, spectra.max_frequency_hz
    if low_hz is not None and high_hz is not None:
        for frequency_hz in (low_hz, high_hz):
            axes.axhline(frequency_hz, color=_BAND, linestyle=(0, (5, 4)), linewidth=1.0)
        axes.plot(
            [],
            [],
            color=_BAND,
            linestyle=(0, (5, 4)),
            label=f"usable band, {low_hz:.0f}-{high_hz:.0f} Hz",
        )
        axes.legend(fontsize=_SMALL - 1, frameon=True, loc="upper right")
    axes.set_xlabel("Position [m]", fontsize=_SMALL)
    axes.set_ylabel("Frequency [Hz]", fontsize=_SMALL)
    axes.tick_params(labelsize=_SMALL - 1)
    return figure


# The samples a trace keeps in a gather's figure: what it shows, far faster.
GATHER_SAMPLES = 1_200
# A gather's colors: the traces' ink, the shot's star.
_INK = "#1a1a1a"
_SOURCE = "#2a78d6"


def gather_view(stream: Stream, max_sample_count: int, per_trace: bool) -> Stream:
    """What a person sees of `stream`'s gather, its traces in its receivers' order, each at its
    receiver's position (its acquisition's): resampled to one sample in n (scipy's resample_poly,
    which filters what the fewer samples would alias), n the least that keeps at most
    `max_sample_count` a trace, then scaled to ±1, each trace by its own largest value
    (`per_trace`) or the gather by its largest; a trace without signal stays flat, and a NaN
    sample (a dead or gapped trace's) is no signal: 0."""
    if max_sample_count < 1:
        raise ValueError(f"max_sample_count ({max_sample_count}) must be at least 1")
    stride = max(1, -(-stream.sample_count // max_sample_count))
    amplitudes = np.nan_to_num(stream.amplitudes)
    kept = amplitudes if stride == 1 else resample_poly(amplitudes, 1, stride, axis=1)
    magnitudes = np.abs(kept)
    peaks = (
        magnitudes.max(axis=1, keepdims=True, initial=0.0)
        if per_trace
        else magnitudes.max(initial=0.0)
    )
    return stream.replace(
        amplitudes=np.divide(kept, peaks, out=np.zeros(kept.shape), where=peaks > 0),
        times_s=stream.times_s[::stride],
        sampling_frequency_hz=stream.sampling_frequency_hz / stride,
    )


def plot_stream(stream: Stream, normalize: bool = True) -> Figure:
    """`stream`'s gather on a figure of its own, as draw_stream draws it."""
    figure, axes = plt.subplots(
        figsize=(DOUBLE_COLUMN_M * INCHES_PER_M, 0.11 * INCHES_PER_M),
        dpi=DISPLAY_DPI,
        layout="constrained",
    )
    draw_stream(axes, stream, normalize)
    return figure


def draw_stream(axes: Axes, stream: Stream, normalize: bool = True) -> None:
    """`stream`'s traces on `axes` as a gather: wiggles at their receivers'
    positions along the line (their offsets when the line runs along y; their numbers where the
    receivers are not known), positive lobes filled,
    each trace scaled to its own largest value (`normalize`; else the gather's), the whole of it,
    at most GATHER_SAMPLES samples a trace; time down. A shot off the receivers is a star above
    its position (a virtual source or a passive record's stand-in, on a receiver, none)."""
    view = gather_view(stream, GATHER_SAMPLES, per_trace=normalize)
    amplitudes, times_s = view.amplitudes, view.times_s
    acquisition = stream.acquisition
    # Each trace's place on the x axis: its receiver's position (m), or its number.
    if acquisition is None:
        places = np.arange(stream.trace_count, dtype=float)
    else:
        places = np.array([receiver.x_m for receiver in acquisition.receivers])
        if np.ptp(places) == 0 and places.size > 1:
            places = acquisition.offsets_m
    gaps = np.diff(np.sort(places))
    gap = float(np.min(gaps[gaps > 0])) if (gaps > 0).any() else 1.0
    half = 0.9 * gap
    wiggles = [
        np.column_stack((x + half * trace, times_s))
        for x, trace in zip(places, amplitudes, strict=True)
    ]
    lobes = [
        np.column_stack(
            (
                np.concatenate(([x], x + half * np.maximum(trace, 0.0), [x])),
                np.concatenate(([times_s[0]], times_s, [times_s[-1]])),
            )
        )
        for x, trace in zip(places, amplitudes, strict=True)
    ]
    axes.add_collection(PolyCollection(lobes, facecolors=_INK, edgecolors="none", linewidths=0))
    axes.add_collection(LineCollection(wiggles, colors=_INK, linewidths=0.35))
    source_m = None if acquisition is None else acquisition.source.x_m
    shot = source_m is not None and not bool(np.any(np.isclose(places, source_m)))
    if shot and source_m is not None:
        axes.plot([source_m], [times_s[0]], marker="*", color=_SOURCE, markersize=9, clip_on=False)
    if stream.arrivals is not None:
        for arrivals, x in zip(stream.arrivals, places, strict=False):
            for arrival in arrivals:
                axes.plot([x], [arrival.time_s], marker="+", color="red", markersize=5)
    low = float(places.min())
    high = float(places.max())
    if shot and source_m is not None:
        low, high = min(low, source_m), max(high, source_m)
    axes.set_xlim(low - gap, high + gap)
    axes.set_ylim(float(times_s[-1]), float(times_s[0]))
    axes.set_xlabel("Trace" if acquisition is None else "Position [m]", fontsize=7)
    axes.set_ylabel("Time [s]", fontsize=7)
    axes.tick_params(labelsize=6)
