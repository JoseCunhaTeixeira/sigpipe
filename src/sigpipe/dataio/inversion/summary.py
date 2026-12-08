"""The line's inversions at a glance, for the figure a run saves: per window along the line, how
deep its data inform it, how well its median of the ensemble fits the picks, whether its chains
agree and how many layers its layered median has."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sigpipe.algorithms.measures.model import MODELS, informed_depth
from sigpipe.dataio.inversion.files import RESULT_FILE
from sigpipe.dataio.run.reports import report_path, reported
from sigpipe.objects.report import ModelReport
from sigpipe.pipelines.figures.inversion import line_summary_figure
from sigpipe.pipelines.figures.style import save_figure

LINE_SUMMARY_FIGURE = "SeismicInversion_LineSummary_0000.png"


def save_line_summary(
    run_folder: Path, units: Sequence[str], max_misfit: float = 2.0, max_rhat: float = 1.1
) -> Path | None:
    """The figure of the line's inversions at a glance (LINE_SUMMARY_FIGURE, at run folder
    `run_folder`'s root), from the reports saved with the windows of `units`: per window, the
    depth the data inform (its models' bottom beside it), the RMS misfit of the median of the
    ensemble (`max_misfit` dashed), the largest split R-hat of Vs at the depths watched
    (`max_rhat` dashed), and the layered median's number of layers; a value past its limit in
    red. None with fewer than two windows measured."""
    rows: list[tuple[float, float | None, float, float | None, float | None, int]] = []
    for unit in units:
        path = run_folder / unit / RESULT_FILE
        if not reported(path):
            continue
        measures = ModelReport.load(report_path(path)).inversion
        fit = next((one for one in measures.fits if one.model == MODELS[0]), None)
        agreement = [
            value
            for name, value in measures.rhats.items()
            if name in measures.watched_series and value is not None
        ]
        rows.append(
            (
                float(unit.removeprefix("xmid_")),
                informed_depth(measures),
                measures.max_depth,
                fit.misfit if fit is not None else None,
                max(agreement) if agreement else None,
                len(measures.layered_shear_velocities),
            )
        )
    if len(rows) < 2:
        return None
    rows.sort()
    figure = line_summary_figure(
        positions=np.array([row[0] for row in rows]),
        informed_depths=np.array([np.nan if row[1] is None else row[1] for row in rows]),
        bottom_depths=np.array([row[2] for row in rows]),
        misfits=np.array([np.nan if row[3] is None else row[3] for row in rows]),
        rhats=np.array([np.nan if row[4] is None else row[4] for row in rows]),
        layer_counts=np.array([row[5] for row in rows], dtype=float),
        max_misfit=max_misfit,
        max_rhat=max_rhat,
    )
    path = run_folder / LINE_SUMMARY_FIGURE
    save_figure(figure, path)
    plt.close(figure)
    return path
