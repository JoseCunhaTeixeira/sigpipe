"""A stream as a gather: each trace's wiggle at its receiver's position, time down; what a person
sees of a gather (gather_view)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure

from sigpipe.objects.stream import Stream
from sigpipe.pipelines.figures.style import CM, DISP_DPI, DOUBLE_COLUMN_CM

# The samples a trace keeps in a gather's figure: what it shows, far faster.
GATHER_SAMPLES = 1_200
# A gather's colours: the traces' ink, the shot's star.
_INK = "#1a1a1a"
_SOURCE = "#2a78d6"


def gather_view(stream: Stream, max_sample_count: int, per_trace: bool) -> Stream:
    """What a person sees of `stream`'s gather: one sample in n kept, n the least that keeps at
    most `max_sample_count` a trace, then scaled to ±1, each trace by its own largest value
    (`per_trace`) or the gather by its largest; a trace without signal stays flat."""
    if max_sample_count < 1:
        raise ValueError(f"max_sample_count ({max_sample_count}) must be at least 1")
    stride = max(1, -(-stream.sample_count // max_sample_count))
    kept = stream.amplitudes[:, ::stride]
    magnitudes = np.abs(kept)
    peaks = (
        magnitudes.max(axis=1, keepdims=True, initial=0.0)
        if per_trace
        else magnitudes.max(initial=0.0)
    )
    return stream.replace(
        amplitudes=np.divide(kept, peaks, out=np.zeros(kept.shape), where=peaks > 0),
        times=stream.times[::stride],
        sampling_frequency=stream.sampling_frequency / stride,
    )


def plot_stream(stream: Stream, normalize: bool = True) -> Figure:
    """`stream`'s gather on a figure of its own, as draw_stream draws it."""
    figure, axes = plt.subplots(
        figsize=(DOUBLE_COLUMN_CM * CM, 11.0 * CM), dpi=DISP_DPI, layout="constrained"
    )
    draw_stream(axes, stream, normalize)
    return figure


def draw_stream(axes: Axes, stream: Stream, normalize: bool = True) -> None:
    """`stream`'s traces on `axes` as a gather: wiggles at their receivers'
    positions along the line (their offsets when the line runs along y), positive lobes filled,
    each trace scaled to its own largest value (`normalize`; else the gather's), the whole of it,
    at most GATHER_SAMPLES samples a trace; time down. A shot off the receivers is a star above
    its position (a virtual source or a passive record's stand-in, on a receiver, none)."""
    view = gather_view(stream, GATHER_SAMPLES, per_trace=normalize)
    amplitudes, times = view.amplitudes, view.times
    receivers = stream.acquisition.receivers
    positions = np.array([receiver.x for receiver in receivers])
    if np.ptp(positions) == 0 and positions.size > 1:
        positions = stream.acquisition.offsets
    gaps = np.diff(np.sort(positions))
    gap = float(np.min(gaps[gaps > 0])) if (gaps > 0).any() else 1.0
    half = 0.9 * gap
    wiggles = [
        np.column_stack((x + half * trace, times))
        for x, trace in zip(positions, amplitudes, strict=True)
    ]
    lobes = [
        np.column_stack(
            (
                np.concatenate(([x], x + half * np.maximum(trace, 0.0), [x])),
                np.concatenate(([times[0]], times, [times[-1]])),
            )
        )
        for x, trace in zip(positions, amplitudes, strict=True)
    ]
    axes.add_collection(PolyCollection(lobes, facecolors=_INK, edgecolors="none", linewidths=0))
    axes.add_collection(LineCollection(wiggles, colors=_INK, linewidths=0.35))
    source = stream.acquisition.source.x
    shot = bool(np.isfinite(source)) and not bool(np.any(np.isclose(positions, source)))
    if shot:
        axes.plot([source], [times[0]], marker="*", color=_SOURCE, markersize=9, clip_on=False)
    if stream.arrivals is not None:
        for arrivals, x in zip(stream.arrivals, positions, strict=False):
            for arrival in arrivals:
                axes.plot([x], [arrival.time], marker="+", color="red", markersize=5)
    low = min(float(positions.min()), source) if shot else float(positions.min())
    high = max(float(positions.max()), source) if shot else float(positions.max())
    axes.set_xlim(low - gap, high + gap)
    axes.set_ylim(float(times[-1]), float(times[0]))
    axes.set_xlabel("Position [m]", fontsize=7)
    axes.set_ylabel("Time [s]", fontsize=7)
    axes.tick_params(labelsize=6)
