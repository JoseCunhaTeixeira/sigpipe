"""A stream's spectra: each trace's amplitude spectrum by its receiver's position, and the band
the signal's measures found or a filter keeps."""

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from sigpipe.objects.spectra import TraceSpectra
from sigpipe.pipelines.figures.style import CM, DISP_DPI, DOUBLE_COLUMN_CM

# The band drawn over the spectra: a pass green.
_BAND = "#1a9e4b"
_SMALL = 7


def plot_trace_spectra(spectra: TraceSpectra) -> Figure:
    """Each trace's amplitude spectrum (`spectra.amplitudes`, traces x `spectra.frequencies`, each
    scaled to its own largest) at its receiver's position, bone reversed (white: nothing, black:
    the trace's largest): the whole of it, 0 to Nyquist; its band (`spectra.min_frequency` to
    `spectra.max_frequency`, Hz) dashed. No title."""
    figure, axes = plt.subplots(
        figsize=(DOUBLE_COLUMN_CM * CM, 9.0 * CM), dpi=DISP_DPI, layout="constrained"
    )
    mesh = axes.pcolormesh(
        spectra.positions,
        spectra.frequencies,
        spectra.amplitudes.T,
        shading="nearest",
        cmap="bone_r",
        vmin=0.0,
        vmax=1.0,
    )
    colorbar = figure.colorbar(mesh, ax=axes, pad=0.01, fraction=0.035)
    colorbar.set_label("Amplitude [normalized per trace]", fontsize=_SMALL)
    colorbar.ax.tick_params(labelsize=_SMALL - 1)
    low, high = spectra.min_frequency, spectra.max_frequency
    if low is not None and high is not None:
        for frequency in (low, high):
            axes.axhline(frequency, color=_BAND, linestyle=(0, (5, 4)), linewidth=1.0)
        axes.plot(
            [],
            [],
            color=_BAND,
            linestyle=(0, (5, 4)),
            label=f"usable band, {low:.0f}-{high:.0f} Hz",
        )
        axes.legend(fontsize=_SMALL - 1, frameon=True, loc="upper right")
    axes.set_xlabel("Position [m]", fontsize=_SMALL)
    axes.set_ylabel("Frequency [Hz]", fontsize=_SMALL)
    axes.tick_params(labelsize=_SMALL - 1)
    return figure
