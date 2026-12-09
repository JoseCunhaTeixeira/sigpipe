"""A source's wavelet as a display plots it (wavelet_plot): in time and its amplitude spectrum; a
shot's waves as a display plays them (wavefield_view): thinned, scaled to a percentile; a line's
SPECFEM2D run's mesh along the line (plot_run_mesh)."""

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from sigpipe.figures.style import DISP_DPI, DOUBLE_COLUMN_M, INCHES_PER_M
from sigpipe.objects.forward.mesh import MeshedRun, centre_values
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.forward.wavelet import Wavelet, WaveletPlot, wavelet_at

# A plot's points in time and in frequency.
PLOT_POINT_COUNT = 600
# A wavelet is plotted in time from its onset to where it last holds this fraction of its peak.
FADED_LEVEL = 0.01
# Its spectrum is plotted up to this many times its highest frequency, read FREQUENCY_RESOLUTION_HZ
# apart (finer where its samples last longer).
SPECTRUM_PAST_TOP_RATIO = 1.25
FREQUENCY_RESOLUTION_HZ = 0.1
# A wavefield's view holds at most this many grid points and frames.
VIEW_POINT_COUNT = 20_000
VIEW_FRAME_COUNT = 60
# ...scaled to this percentile of its motion's size, its louder points beyond 1 (a point source's
# near field), as Madagascar's grey clips by default (pclip=99).
VIEW_CLIP_PERCENTILE = 99.0
# A run's mesh is drawn as wide as a page; its height the mesh's at equal scales, from these
# fractions of its width (the colour bar's and the labels' room added).
MESH_HEIGHT_FRACTIONS = (0.25, 1.5)
_SMALL = 7
_EDGE_COLOR = (0.0, 0.0, 0.0, 0.35)
_LAYER_COLOR = (1.0, 1.0, 1.0, 0.45)
_MARKED = "#d63c3c"


def wavelet_plot(wavelet: Wavelet) -> WaveletPlot:
    """`wavelet` as a display plots it: PLOT_POINT_COUNT samples from its onset to where it last
    holds FADED_LEVEL of its peak, and its amplitude spectrum (its peak 1) up to
    SPECTRUM_PAST_TOP_RATIO times its highest frequency."""
    table = wavelet.sampled()
    held = np.flatnonzero(np.abs(table.amplitudes) >= FADED_LEVEL)
    end_s = (int(held[-1]) + 1) / table.sampling_frequency_hz - table.lead_time_s
    times_s = np.linspace(-table.lead_time_s, end_s, PLOT_POINT_COUNT)
    sample_count = 2 ** math.ceil(
        math.log2(max(table.sampling_frequency_hz / FREQUENCY_RESOLUTION_HZ, table.amplitudes.size))
    )
    table_frequencies_hz = np.fft.rfftfreq(sample_count, 1 / table.sampling_frequency_hz)
    spectrum = np.abs(np.fft.rfft(table.amplitudes, sample_count))
    frequencies_hz = np.linspace(
        0.0, SPECTRUM_PAST_TOP_RATIO * wavelet.highest_frequency_hz, PLOT_POINT_COUNT
    )
    return WaveletPlot(
        times_s=times_s,
        samples=wavelet_at(wavelet, times_s),
        frequencies_hz=frequencies_hz,
        amplitudes=np.interp(frequencies_hz, table_frequencies_hz, spectrum / spectrum.max()),
        min_frequency_hz=wavelet.min_frequency_hz,
        max_frequency_hz=wavelet.max_frequency_hz,
        lowest_frequency_hz=wavelet.lowest_frequency_hz,
        highest_frequency_hz=wavelet.highest_frequency_hz,
        lead_time_s=wavelet.lead_time_s,
    )


def wavefield_view(
    wavefield: Wavefield,
    max_point_count: int = VIEW_POINT_COUNT,
    max_frame_count: int = VIEW_FRAME_COUNT,
) -> Wavefield:
    """`wavefield` as a display plays it: thinned to at most `max_point_count` grid points (every
    k-th row and column, the same k along and down: its spacing kept equal) and `max_frame_count`
    frames (every j-th, from the first), its amplitudes divided by the VIEW_CLIP_PERCENTILE-th
    percentile of either motion's size over what it shows (1 then, its louder points beyond it;
    none where it is still), NaN above the surface kept. ValueError for a count under 1."""
    if max_point_count < 1 or max_frame_count < 1:
        raise ValueError(
            "max_point_count and max_frame_count must be 1 at least, got "
            f"{max_point_count} and {max_frame_count}"
        )
    row_count, column_count = wavefield.elevations_m.size, wavefield.positions_m.size
    stride = 1
    while math.ceil(row_count / stride) * math.ceil(column_count / stride) > max_point_count:
        stride += 1
    frame_stride = math.ceil(wavefield.times_s.size / max_frame_count)
    vertical, horizontal = (
        amplitudes[::frame_stride, ::stride, ::stride]
        for amplitudes in (wavefield.vertical_amplitudes, wavefield.horizontal_amplitudes)
    )
    level = float(np.nanpercentile(np.abs((vertical, horizontal)), VIEW_CLIP_PERCENTILE))
    scale = 1 / level if level > 0 else 1.0
    return Wavefield(
        positions_m=wavefield.positions_m[::stride],
        elevations_m=wavefield.elevations_m[::stride],
        times_s=wavefield.times_s[::frame_stride],
        vertical_amplitudes=vertical * scale,
        horizontal_amplitudes=horizontal * scale,
    )


def plot_run_mesh(run: MeshedRun) -> Figure:
    """`run`'s mesh along the line, x along it and the elevation upward at equal scales: its
    elements thinly outlined, each filled by its Vs at its centre GLL point (viridis, its colour
    bar in m/s), its absorbing layers veiled in white (C-PML) or its absorbing edges drawn
    (Stacey's condition), its source a star and its stations triangles (drawn whole on the
    surface)."""
    mesh = run.mesh
    nodes_m = mesh.node_positions_m + np.array([run.shot_position_m, 0.0])
    quadrilaterals_m = nodes_m[mesh.element_nodes]
    (left_m, bottom_m), (right_m, top_m) = nodes_m.min(axis=0), nodes_m.max(axis=0)
    width_in = DOUBLE_COLUMN_M * INCHES_PER_M
    low, high = MESH_HEIGHT_FRACTIONS
    height_fraction = min(max((top_m - bottom_m) / (right_m - left_m), low), high)
    figure, axes = plt.subplots(
        figsize=(width_in, width_in * height_fraction + 0.8),
        dpi=DISP_DPI,
        layout="constrained",
    )
    elements = PolyCollection(
        list(quadrilaterals_m),
        array=centre_values(mesh.shear_velocities_m_per_s),
        cmap="viridis",
        edgecolors=_EDGE_COLOR,
        linewidths=0.1,
    )
    axes.add_collection(elements)
    colorbar = figure.colorbar(elements, ax=axes, pad=0.01, fraction=0.035)
    colorbar.set_label("Vs [m/s]", fontsize=_SMALL)
    colorbar.ax.tick_params(labelsize=_SMALL - 1)
    if run.absorbing_boundary == "c-pml":
        layers = list(quadrilaterals_m[mesh.pml_regions[:, 0]])
        axes.add_collection(PolyCollection(layers, facecolors=_LAYER_COLOR, edgecolors="none"))
        absorbing = Patch(facecolor=_LAYER_COLOR, edgecolor=_EDGE_COLOR, label="Absorbing layers")
    else:
        edges_m = list(nodes_m[mesh.absorbing_edges[:, 1:3]])
        axes.add_collection(LineCollection(edges_m, colors=_MARKED, linewidths=1.2))
        absorbing = Line2D([], [], color=_MARKED, linewidth=1.2, label="Absorbing edges")
    shift_m = np.array([run.shot_position_m, 0.0])
    source_x_m, source_z_m = run.source_m + shift_m
    stations_m = run.stations_m + shift_m
    axes.plot(
        source_x_m, source_z_m, "*", color=_MARKED, markersize=7, clip_on=False, label="Source"
    )
    axes.plot(
        stations_m[:, 0], stations_m[:, 1], "v", color="white", markeredgecolor="black",
        markeredgewidth=0.3, markersize=3, linestyle="none", clip_on=False, label="Stations",
    )  # fmt: skip
    axes.set_xlim(left_m, right_m)
    axes.set_ylim(bottom_m, top_m)
    axes.set_aspect("equal")
    axes.set_xlabel("Position [m]", fontsize=_SMALL)
    axes.set_ylabel("Elevation [m]", fontsize=_SMALL)
    axes.tick_params(labelsize=_SMALL - 1)
    handles, _ = axes.get_legend_handles_labels()
    axes.legend(
        handles=[absorbing, *handles], fontsize=_SMALL - 1, loc="lower right", framealpha=0.8
    )
    return figure
