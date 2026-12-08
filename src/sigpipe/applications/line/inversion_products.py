"""The line's velocity section and pseudo-section comparison, from its windows' inversions: its
views and files. Each inverted window folder holds its inversion's result, its five models
(MODEL_NAMES) and the curves each predicts among them; the default view is the median of the
ensemble (DEFAULT_MODEL). Builders take a run folder and the inversions of window folders of it
(inverted_windows: by unit, named xmid_<x>), each read once. What the line shows of them, the
run's products (sigpipe.applications.line.products): its section (InversionSection) and its picked curves
against those modelled (InversionComparisons), each figure drawn from them; the grids' math is
sigpipe.algorithms.grounds.sections's. The line's inversions at a glance (save_line_summary): per window
along the line, how deep its data inform it, how well its median of the ensemble fits the picks,
whether its chains agree and how many layers its layered median has."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar

import matplotlib.pyplot as plt
import numpy as np
from pydantic import Field, field_validator

from sigpipe.algorithms.dispersion.sections import grids_of
from sigpipe.algorithms.grounds.sections.smoothing import smoothed_name
from sigpipe.algorithms.grounds.sections.velocity import DEFAULT_MODEL, line_section
from sigpipe.algorithms.inversion.dispersion.seismic.posterior import predicted_curve
from sigpipe.algorithms.measures.model import MODELS, informed_depth
from sigpipe.applications.line.folder import LineProduct, Stage, product_inputs, window_folders
from sigpipe.applications.line.inversion import RESULT_FILE, load_inversion_measures, load_result
from sigpipe.applications.line.manifest import window_length
from sigpipe.applications.line.picking import load_curves
from sigpipe.figures.dispersion import plot_comparison_grids
from sigpipe.figures.grounds import plot_line_section
from sigpipe.figures.inversion import line_summary_figure
from sigpipe.figures.style import save_figure
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    mode_name,
    under_mode_names,
)
from sigpipe.objects.dispersion.sections import ComparisonGrids, DispersionSection
from sigpipe.objects.grounds.sections import LineSection
from sigpipe.objects.inversion.inversion import InversionResult, ModelName
from sigpipe.objects.measures.limits import ModelLimits


class InversionSection(LineProduct):
    """The line's section of the default model (`line_section` of
    sigpipe.algorithms.grounds.sections.velocity) as the windows' columns (`plain`) and smoothed along the
    line over a share of a window's length (`smoothed`); None with fewer than two windows
    inverted."""

    FILE: ClassVar[str] = "SeismicInversion_Section_0000.hdf5"
    STAGE: ClassVar[Stage] = "inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("inversion",)

    plain: LineSection | None = None
    smoothed: LineSection | None = None


class InversionComparisons(LineProduct):
    """Each mode's picked curves against those the default model gives back (`comparison_grids`
    of sigpipe.applications.line.inversion_products), under its name (mode_name), all of one wave:
    the modes picked and modelled in two windows or more."""

    FILE: ClassVar[str] = "SeismicInversion_Comparisons_0000.hdf5"
    STAGE: ClassVar[Stage] = "inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("picking", "inversion")

    comparisons: dict[str, ComparisonGrids] = Field(default_factory=dict)

    @field_validator("comparisons")
    @classmethod
    def _of_one_wave(cls, comparisons: dict[str, ComparisonGrids]) -> dict[str, ComparisonGrids]:
        under_mode_names("A line's comparisons", comparisons)
        return comparisons


# The figures of the line a run saves: the views not smoothed laterally and by frequency;
# smoothed, "_lateralsmooth" before ".png" (smoothed_name), by wavelength "_wavelength"; a mode's
# comparison <stem>_<label>.png.
SECTION_FIGURE = "SeismicInversion_VelocitySection_0000.png"
COMPARISON_STEM = "SeismicInversion_PseudoSectionComparison_0000"
WAVELENGTH_SUFFIX = "_wavelength"
LINE_SUMMARY_FIGURE = "SeismicInversion_LineSummary_0000.png"  # the line at a glance


def is_inverted(folder: Path) -> bool:
    """Whether window folder `folder` holds an inversion."""
    return (folder / RESULT_FILE).exists()


def inverted_windows(run_folder: Path, units: Sequence[str]) -> dict[str, InversionResult]:
    """The inversions the window folders of `units` hold, by unit, each read once; a window
    holding none left out."""
    return {unit: one for unit in units if (one := load_result(run_folder / unit)) is not None}


def inversion_section(run_folder: Path) -> InversionSection:
    """Run `run_folder`'s section, of the inversions its windows hold now, smoothed over its
    window length."""
    made_of = product_inputs(run_folder, InversionSection)
    results = inverted_windows(run_folder, window_folders(run_folder))
    inverted = list(results.values())
    measures = [load_inversion_measures(run_folder / unit) for unit in results]
    length = window_length(run_folder)
    return InversionSection(
        plain=line_section(inverted, measures, DEFAULT_MODEL, False, length),
        smoothed=line_section(inverted, measures, DEFAULT_MODEL, True, length),
        made_of=made_of,
    )


def save_section(run_folder: Path, product: InversionSection) -> None:
    """The figures of `product` (plot_line_section), at run folder `run_folder`'s root: as the
    windows' columns (SECTION_FIGURE) and smoothed along the line (smoothed_name); with them, the
    line at a glance at sigpipe's limits (save_line_summary). Those from before removed."""
    figures = {SECTION_FIGURE: product.plain, smoothed_name(SECTION_FIGURE): product.smoothed}
    for name in (*figures, LINE_SUMMARY_FIGURE):
        (run_folder / name).unlink(missing_ok=True)
    for name, section in figures.items():
        if section is not None:
            figure = plot_line_section(section)
            save_figure(figure, run_folder / name)
            plt.close(figure)
    limits = ModelLimits()
    save_line_summary(run_folder, window_folders(run_folder), limits.max_misfit, limits.max_rhat)


def picked_curve(folder: Path, mode: int) -> DispersionCurve | None:
    """The curve of mode `mode` picked in window folder `folder`; None when it has none."""
    return next((curve for curve in load_curves(folder) if curve.mode == mode), None)


def comparison_sections(
    run_folder: Path,
    results: Mapping[str, InversionResult],
    mode: int,
    model: ModelName = DEFAULT_MODEL,
) -> tuple[DispersionSection, DispersionSection] | None:
    """The picked curves of mode `mode` along the line, and the curves `model` predicts for them,
    over the window folders of `run_folder` `results` invert (by unit) holding both; None with
    fewer than two."""
    observed: list[DispersionCurve] = []
    predicted: list[DispersionCurve] = []
    for unit, result in results.items():
        picked = picked_curve(run_folder / unit, mode)
        modeled = None if picked is None else predicted_curve(result, picked, model)
        if picked is None or modeled is None:
            continue
        observed.append(picked)
        predicted.append(modeled)
    if len(observed) < 2:
        return None
    return (
        DispersionSection(curves=tuple(observed)),
        DispersionSection(curves=tuple(predicted)),
    )


def save_comparison_figures(grids: ComparisonGrids, stem: Path) -> Path:
    """`grids`' figures (plot_comparison_grids), by frequency (`stem`.png) and by wavelength
    (`stem`_wavelength.png); the first's path."""
    paths = [stem.with_name(f"{stem.name}{suffix}.png") for suffix in ("", WAVELENGTH_SUFFIX)]
    for figure, path in zip(plot_comparison_grids(grids), paths, strict=True):
        save_figure(figure, path)
        plt.close(figure)
    return paths[0]


def comparison_grids(
    run_folder: Path,
    results: Mapping[str, InversionResult],
    mode: int,
    model: ModelName = DEFAULT_MODEL,
) -> ComparisonGrids | None:
    """The picked curves of mode `mode` against those `model` gives back, over the window folders
    of `run_folder` `results` invert (by unit), on grids; None with fewer than two windows holding
    both."""
    sections = comparison_sections(run_folder, results, mode, model)
    if sections is None:
        return None
    return grids_of(*sections)


def inversion_comparisons(run_folder: Path) -> InversionComparisons:
    """Run `run_folder`'s comparisons, of the curves and inversions its windows hold now."""
    made_of = product_inputs(run_folder, InversionComparisons)
    units = window_folders(run_folder)
    results = inverted_windows(run_folder, units)
    picked = {curve.mode for unit in units for curve in load_curves(run_folder / unit)}
    comparisons: dict[str, ComparisonGrids] = {}
    for mode in sorted(picked):
        grids = comparison_grids(run_folder, results, mode)
        if grids is not None:
            comparisons[mode_name(grids.wave_type, grids.mode)] = grids
    return InversionComparisons(comparisons=comparisons, made_of=made_of)


def save_comparisons(run_folder: Path, product: InversionComparisons) -> None:
    """The figures of `product`'s comparisons (save_comparison_figures), at run folder
    `run_folder`'s root (COMPARISON_STEM), those from before removed."""
    for path in run_folder.glob(f"{COMPARISON_STEM}_*.png"):
        path.unlink(missing_ok=True)
    for label, grids in product.comparisons.items():
        save_comparison_figures(grids, run_folder / f"{COMPARISON_STEM}_{label}")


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
        measures = load_inversion_measures(run_folder / unit)
        if measures is None:
            continue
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
