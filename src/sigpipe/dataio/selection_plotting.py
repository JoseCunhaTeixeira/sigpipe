"""A passive window's segment selection, for the figure a run saves and the data Visualization
shows it from: each segment's score, kept or not, around the threshold it was kept by."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt

from sigpipe.algorithms.processing.selection import selection_scores
from sigpipe.objects.selection import Selection
from sigpipe.pipelines.figures.selection import plot_selection
from sigpipe.pipelines.figures.style import save_figure

SELECTION_STEM = "Selection"


def save_selection(
    scores: Sequence[tuple[float, bool]],
    threshold: float,
    flip_negatives: bool,
    folder: Path,
    stem: str = SELECTION_STEM,
) -> Path:
    """The selection in `folder`: its figure (`Selection_0000.png`, plot_selection) and its data
    (`Selection_0000.json`, Selection), for Visualization to show it without measuring it
    again. Returns the figure's path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}_0000"
    selection = selection_scores(scores, threshold, flip_negatives)
    selection.save(path.with_suffix(".json"))
    figure = plot_selection(selection)
    save_figure(figure, path.with_suffix(".png"))
    plt.close(figure)
    return path.with_suffix(".png")


def load_selection(folder: Path, stem: str = SELECTION_STEM) -> Selection | None:
    """The selection save_selection saved in `folder`; None when it saved none."""
    path = folder / f"{stem}_0000.json"
    return Selection.load(path) if path.exists() else None
