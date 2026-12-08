"""A passive window's segment selection: each segment's score, kept or not, around the threshold
it was kept by."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from sigpipe.objects.selection import Selection
from sigpipe.pipelines.figures.style import CM, DISP_DPI, DOUBLE_COLUMN_CM

# The colours: a segment kept (flipped when its ratio is positive), one left out.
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
        figsize=(DOUBLE_COLUMN_CM * CM, 7.0 * CM), dpi=DISP_DPI, layout="constrained"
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
