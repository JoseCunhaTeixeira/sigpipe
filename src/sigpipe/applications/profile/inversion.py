"""The seismic inversion of a window, then of a profile.

A window's: sigpipe's MCMC on the window's picked curves, its result beside them (RESULT_FILE), its
report (save_model_report: the measures of sigpipe.algorithms.measures.model of its result against
the curves picked there, against sigpipe's limits, a ModelReport) and its chains (save_chains),
each made from the result, and its figures (draw_figures), from the three. In one call
(invert_window), or in two around its chains, for a caller that runs them itself (window_parts,
then finish_window).

A profile's: every window's chains share the workers, each on whichever is free, the costliest first
(scheduling.py), then the window's files and report in a worker too, into a staging folder whose
files replace the window's only once they are all written, and only while its curves are those it
inverted (check_curves); a window that fails kept to itself (the profile's products: products.py).
A window inverted anew is back in the profile's section (no longer left out: SECTION_LEFT_OUT_FILE).
Stoppable: see stopping.py.

The profile's velocity section and pseudo-section comparison, from its windows' inversions: its
views and files. Each inverted window folder holds its inversion's result, its five models
(MODEL_NAMES) and the curves each predicts among them; the default view is the median of the
ensemble (DEFAULT_MODEL). Builders take a run folder and the inversions of window folders of it
(inverted_windows: by unit, named xmid_<x>), each read once. What the profile shows of them, the
run's products (sigpipe.applications.profile.products): its section (InversionSection) and its
picked curves against those modeled (InversionComparisons), both made without the windows the run's
SECTION_LEFT_OUT_FILE names (save_section_left_out), each figure drawn from them; the grids' math is
sigpipe.algorithms.grounds.sections's. The profile's inversions at a glance (save_profile_summary):
per window along the profile, how deep its data inform it, how well its median of the ensemble fits
the picks, whether its chains agree and how many layers its layered median has.
"""

import logging
import threading
import time
import traceback
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import ClassVar

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from pydantic import Field, ValidationError, field_validator

from sigpipe.algorithms.dispersion.resolution import (
    longest_reached_wavelength,
    min_resolvable_wavelength,
)
from sigpipe.algorithms.dispersion.sections import grids_of
from sigpipe.algorithms.grounds.sections.smoothing import smoothed_name
from sigpipe.algorithms.grounds.sections.velocity import DEFAULT_MODEL, profile_section
from sigpipe.algorithms.inversion.dispersion.seismic.chains import inversion_chains, marginals
from sigpipe.algorithms.inversion.dispersion.seismic.mcmc import (
    InversionParts,
    Ran,
    inversion_parts,
    inversion_result,
    run_parts,
)
from sigpipe.algorithms.inversion.dispersion.seismic.posterior import predicted_curve
from sigpipe.algorithms.measures.model import (
    MODELS,
    informed_depth_or_bottom,
    measure_inversion,
    measure_model,
    model_depth,
    watched_series,
)
from sigpipe.applications.profile.folder import (
    STAGE_FILES,
    ProfileProduct,
    Stage,
    load_image,
    product_inputs,
    set_aside,
    window_folders,
    xmid_of,
)
from sigpipe.applications.profile.manifest import InversionOutcome, window_length
from sigpipe.applications.profile.picking import load_curves, load_mode_0, not_picked
from sigpipe.figures.dispersion import (
    plot_comparison_grids,
    plot_comparison_grids_by_wavelength,
    plot_dispersion_image,
)
from sigpipe.figures.grounds import plot_profile_section
from sigpipe.figures.inversion import (
    plot_chains,
    plot_inversion_window,
    plot_posterior_marginals,
    plot_profile_summary,
    series_label,
)
from sigpipe.figures.style import save_figure
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    DispersionCurves,
    known_position,
    mode_name,
    under_mode_names,
)
from sigpipe.objects.dispersion.sections import ComparisonGrids, DispersionSection
from sigpipe.objects.grounds.sections import ProfileSection
from sigpipe.objects.inversion.chains import Chains
from sigpipe.objects.inversion.inversion import (
    AnyPrior,
    FreeLayers,
    InversionResult,
    ModelName,
    Sampling,
)
from sigpipe.objects.measures.limits import ModelLimits
from sigpipe.objects.measures.report import InversionMeasures, ModelReport, report_path, reported
from sigpipe.objects.model import Model
from sigpipe.running.scheduling import Scheduler, Split, start_worker
from sigpipe.running.stopping import commit, staging, undo
from sigpipe.running.tasks import Stopped
from sigpipe.running.workers import one_thread_each

logger = logging.getLogger(__name__)

RESULT_FILE = "SeismicInversion_Result_0000.hdf5"
# The figures saved beside an inversion (draw_figures).
IMAGE_FIGURE = "SeismicInversion_DispersionImage_0000.png"
WINDOW_FIGURE = "SeismicInversion_DensityCurves_0000.png"
MARGINALS_FIGURE = "SeismicInversion_Marginals_0000.png"
CHAINS_FIGURE = "SeismicInversion_Chains_0000.png"
# Its chains, saved beside it for whoever shows them (save_chains).
CHAINS_FILE = "SeismicInversion_Chains_0000.json"
# A profile's sections as its products save them, its figures' and its viewers': about
# SECTION_ELEVATION_COUNT elevations (the inversion's 1 cm gives a modest profile some 4,000, for no
# visible difference) and, smoothed along the profile, SECTION_POSITION_COUNT columns at most.
SECTION_ELEVATION_COUNT = 200
SECTION_POSITION_COUNT = 600
# The windows a profile's section and comparisons leave out, at the run's root
# (save_section_left_out); who left them out, and why, is the caller's to keep.
SECTION_LEFT_OUT_FILE = "SeismicInversion_LeftOut_0000.json"


def load_result(folder: Path) -> InversionResult | None:
    """The inversion saved in window folder `folder`; None when it holds none. Raises OSError when
    its file cannot be read and ValueError when it holds no inversion (InversionResult.load)."""
    path = folder / RESULT_FILE
    if not path.exists():
        return None
    return InversionResult.load(path)


def load_model_report(folder: Path) -> ModelReport | None:
    """The report saved with the inversion in window folder `folder`; None when it holds none, or
    its result was written again since (reported)."""
    path = folder / RESULT_FILE
    return ModelReport.load(report_path(path)) if reported(path) else None


def load_inversion_measures(folder: Path) -> InversionMeasures | None:
    """What the report saved with the inversion in window folder `folder` says of its models;
    None when it holds none (load_model_report)."""
    report = load_model_report(folder)
    return None if report is None else report.inversion


class WindowParts(Model):
    """A window's inversion before its chains ran: the curves of window folder `folder` it
    inverts, and its parts (the MCMC's inversion_parts), which run wherever its caller has them
    run."""

    folder: Path
    curves: DispersionCurves
    inversion: InversionParts


def invert_window(
    folder: Path,
    prior: AnyPrior,
    sampling: Sampling,
    modes: Collection[int],
    chain_jobs: int = 1,
    staging_folder: Path | None = None,
    seed: int | None = None,
) -> InversionResult:
    """Invert the curves of `modes` saved in window folder `folder` with `prior` and `sampling`,
    the chains in `chain_jobs` processes seeded with `seed` (None: unseeded, two runs draw other
    models), and write its files next to them, or in `staging_folder` (see
    sigpipe.running.stopping)."""
    window = window_parts(folder, prior, sampling, modes, seed)
    return finish_window(window, run_parts(window.inversion.parts, chain_jobs), staging_folder)


def window_parts(
    folder: Path,
    prior: AnyPrior,
    sampling: Sampling,
    modes: Collection[int],
    seed: int | None = None,
) -> WindowParts:
    """invert_window's inversion before its chains run, for a caller that runs its parts where
    it chooses, then hands their outputs to finish_window (a profile's windows' parts on whichever
    workers are free: see sigpipe.running.scheduling): the curves of `modes` saved in window
    folder `folder`, with `prior` and `sampling`, seeded with `seed` (None: unseeded)."""
    curves = _curves(folder, modes)
    inversion = inversion_parts(
        curves.curves,
        known_position(curves.curves[0]),
        prior=prior,
        sampling=sampling,
        seed=seed,
    )
    return WindowParts(folder=folder, curves=curves, inversion=inversion)


def finish_window(
    window: WindowParts, ran: Sequence[Ran], staging_folder: Path | None = None
) -> InversionResult:
    """The window's inversion made of its parts' outputs (in its parts' order), its result saved
    next to its curves, or in `staging_folder` (see sigpipe.running.stopping), then its report
    (save_model_report) and its chains (save_chains) made from it, and its figures (draw_figures)
    from the three."""
    folder = window.folder
    out = staging_folder or folder
    result = inversion_result(window.inversion, ran)
    out.mkdir(parents=True, exist_ok=True)
    result.save(out / RESULT_FILE)
    measures = save_model_report(folder, result, staging_folder)
    chains = save_chains(folder, result, staging_folder)
    draw_figures(folder, result, measures, chains, staging_folder)
    return result


def save_model_report(
    folder: Path, result: InversionResult, staging_folder: Path | None = None
) -> InversionMeasures | None:
    """`result`, the inversion of window folder `folder`, measured as it ran, at sigpipe's limits:
    its report beside it (or in `staging_folder`); its measures. One that cannot be measured
    (no mode 0 picked in `folder` to measure it against) has none, logged: None."""
    out = staging_folder or folder
    limits = ModelLimits()
    try:
        measures = measure_inversion(result, load_curves(folder), limits)
    except OSError, ValueError:
        logger.warning("The inversion of %s was not measured", folder.name, exc_info=True)
        report_path(out / RESULT_FILE).unlink(missing_ok=True)
        return None
    ran = result.prior
    report = measure_model(measures, limits, model_depth(ran), isinstance(ran, FreeLayers))
    report.save(report_path(out / RESULT_FILE))
    return measures


def draw_figures(
    folder: Path,
    result: InversionResult,
    measures: InversionMeasures | None,
    chains: Chains | None,
    staging_folder: Path | None = None,
) -> None:
    """Draw the figures of `result`, the inversion of window folder `folder`, beside it, or in
    `staging_folder` (the image staying in `folder`): the dispersion image with the median of the
    ensemble's curves (IMAGE_FIGURE), the window with what its saved `measures` say of it
    (WINDOW_FIGURE), the kept models' marginals (MARGINALS_FIGURE) and its saved `chains` as they
    ran (CHAINS_FIGURE); a window without measures or chains (not measured: no mode 0 picked)
    without the figure drawing them. A figure that fails is logged and left out: it must not
    lose the inversion."""
    out = staging_folder or folder
    drawers: dict[str, Callable[[], Figure]] = {
        IMAGE_FIGURE: lambda: _image_figure(folder, result),
        MARGINALS_FIGURE: lambda: plot_posterior_marginals(
            {series_label(name): values for name, values in marginals(result).items()}
        ),
    }
    if measures is not None:
        drawers[WINDOW_FIGURE] = lambda: plot_inversion_window(result, measures)
    if chains is not None:
        drawers[CHAINS_FIGURE] = lambda: plot_chains(chains)
    for name, draw in drawers.items():
        figure = None
        try:
            figure = draw()
            save_figure(figure, out / name)
        except Exception:  # a figure must not lose the inversion
            logger.exception("Could not draw %s in %s", name, out)
        finally:
            if figure is not None:
                plt.close(figure)


def _image_figure(folder: Path, result: InversionResult) -> Figure:
    """The dispersion image with the curves inverted and the median of the ensemble's."""
    image = load_image(folder)
    modeled = result.predicted_curves["ensemble"]
    return plot_dispersion_image(
        image,
        picked_curves=DispersionCurves(curves=result.observed_curves),
        modeled_curves=DispersionCurves(curves=modeled) if modeled else None,
        # Where the checks' flags start: under min_wavelength_m the aliasing zone, over
        # max_wavelength_m beyond the window's reach.
        min_wavelength_m=min_resolvable_wavelength(image.acquisition),
        max_wavelength_m=longest_reached_wavelength(image.acquisition),
        normalize=True,
        show_errorbars=True,
    )


def save_chains(
    folder: Path, result: InversionResult, staging_folder: Path | None = None
) -> Chains | None:
    """The chains of `result`, the inversion of window folder `folder`, saved beside it (or in
    `staging_folder`) (inversion_chains, Vs watched at the depths of the mode 0 picked in
    `folder`), whole or not at all; the chains saved. Ones that cannot be made (no mode 0 picked)
    are not, logged, as its report (save_model_report): None."""
    out = staging_folder or folder
    try:
        chains = inversion_chains(
            result, watched_series(load_mode_0(folder), result.prior.bottom_depth_m)
        )
    except OSError, ValueError:
        logger.warning("The chains of %s were not saved", folder.name, exc_info=True)
        (out / CHAINS_FILE).unlink(missing_ok=True)
        return None
    chains.save(out / CHAINS_FILE)
    return chains


def load_chains(folder: Path) -> Chains | None:
    """The chains saved beside the inversion in window folder `folder`; None without them, when
    its result was written again since (as a report: sigpipe.objects.measures.report), or when saved in a
    form this sigpipe cannot read (logged), as ones not measured."""
    path, result = folder / CHAINS_FILE, folder / RESULT_FILE
    if not (path.exists() and result.exists()):
        return None
    if path.stat().st_mtime_ns < result.stat().st_mtime_ns:
        return None
    try:
        return Chains.load(path)
    except ValidationError as error:
        logger.warning("%s cannot be read, read as not measured: %s", path, error)
        return None


def _curves(folder: Path, modes: Collection[int]) -> DispersionCurves:
    chosen = _picked(folder, modes)
    if not chosen:
        raise not_picked(modes)
    return DispersionCurves(curves=chosen)


def _picked(folder: Path, modes: Collection[int]) -> tuple[DispersionCurve, ...]:
    """The curves of `modes` picked in window folder `folder`, in their modes' order."""
    return tuple(curve for curve in load_curves(folder) if curve.mode in modes)


class CurvesChanged(Exception):
    """A window's curves changed while it was inverted: its inversion, of the curves before, is
    not kept."""


def check_curves(folder: Path, modes: Collection[int], inverted: Sequence[DispersionCurve]) -> None:
    """CurvesChanged unless the curves of `modes` picked in window folder `folder` are `inverted`,
    those its inversion read: checked right before a profile's window is committed, as a page may
    let a pick in while the profile is inverted."""
    if _picked(folder, modes) != tuple(inverted):
        raise CurvesChanged("The window's curves changed during its inversion. Invert it again.")


# Called with (windows done, windows to invert, the outcome of the one just done).
type OnWindow = Callable[[int, int, InversionOutcome], None]


def invert_profile(
    run_folder: Path,
    units: Sequence[str],
    prior: AnyPrior,
    sampling: Sampling,
    modes: Collection[int],
    workers: int,
    on_window: OnWindow | None = None,
    stop: threading.Event | None = None,
    seed: int | None = None,
    own_settings: Mapping[str, tuple[AnyPrior, Sampling]] | None = None,
) -> tuple[InversionOutcome, ...]:
    """Each window folder of `units` inverted, its curves of `modes` with `prior` and `sampling`
    (one of `own_settings` with its own prior and sampling in their place), in up to `workers`
    processes shared by all; the outcomes in the order given. Seeded with `seed` (None:
    unseeded, two runs draw other models), each window with its own child seed
    (SeedSequence(seed).spawn, in the order given), the seed its own inversion takes
    (invert_window). A window refused before its chains run (no curve of `modes`) fails alone, at
    once; a window's files are replaced only once its inversion succeeded, of the curves it holds
    then (check_curves: one whose curves changed fails, CurvesChanged), those it replaces set
    aside: one that fails keeps those it had. A window inverted is back in the profile's section,
    its new model in (no longer left out: load_section_left_out).

    `stop`, once set, stops them at once: the windows not finished keep what they had, and
    Stopped is raised with the outcomes of those that finished. The workers start in the run's
    folder (start_worker): a run folder given relative is read from where the caller stands."""
    run_folder = run_folder.resolve()
    outcomes: dict[str, InversionOutcome] = {}

    def ended(outcome: InversionOutcome) -> None:
        outcomes[outcome.unit] = outcome
        if on_window is not None:
            on_window(len(outcomes), len(units), outcome)

    # Each window's curves read and its chains set up here, before any worker starts.
    seeds = (
        [None] * len(units)
        if seed is None
        else [
            int(child.generate_state(1)[0])
            for child in np.random.SeedSequence(seed).spawn(len(units))
        ]
    )
    windows: dict[str, WindowParts] = {}
    for unit, window_seed in zip(units, seeds, strict=True):
        own_prior, own_sampling = (own_settings or {}).get(unit, (prior, sampling))
        try:
            windows[unit] = window_parts(
                run_folder / unit, own_prior, own_sampling, modes, window_seed
            )
        except Exception as error:
            ended(_failed(unit, error))
    part_count = sum(len(window.inversion.parts) for window in windows.values())
    one_thread_each()  # the workers are the cores the profile takes
    with Scheduler(
        max(1, min(workers, part_count)), initializer=start_worker, initargs=(run_folder,)
    ) as scheduler:
        futures: dict[Future[float], str] = {
            scheduler.submit(
                Split(
                    parts=[partial(_timed, part) for part in window.inversion.parts],
                    finish=partial(_finish_timed, window, staging(run_folder / unit)),
                    cost=window.inversion.cost,
                )
            ): unit
            for unit, window in windows.items()
        }
        try:
            for future in scheduler.finished(futures, stop):
                unit = futures.pop(future)
                try:
                    duration_s = future.result()
                    check_curves(run_folder / unit, modes, windows[unit].curves.curves)
                    aside = set_aside(run_folder / unit, "inversion")
                    commit(run_folder / unit, replacing=STAGE_FILES["inversion"])
                    _back_in_section(run_folder, unit)
                    outcome = InversionOutcome(unit=unit, duration_s=duration_s, aside=aside)
                except Exception as error:
                    undo(run_folder / unit, created=False)
                    outcome = _failed(unit, error)
                ended(outcome)
        except Stopped:
            for unit in futures.values():
                undo(run_folder / unit, created=False)
            raise Stopped(tuple(outcomes[unit] for unit in units if unit in outcomes)) from None
    return tuple(outcomes[unit] for unit in units)


def _back_in_section(run_folder: Path, unit: str) -> None:
    """Window `unit` of run `run_folder`, inverted anew, no longer left out of its section."""
    left_out = load_section_left_out(run_folder)
    if unit in left_out:
        save_section_left_out(run_folder, left_out - {unit})


def _failed(unit: str, error: Exception) -> InversionOutcome:
    """Window `unit`'s inversion failed with `error`, said so."""
    return InversionOutcome(
        unit=unit,
        error_type=type(error).__name__,
        message=str(error),
        traceback="".join(traceback.format_exception(error)),
        refused=isinstance(error, ValueError),
    )


def _timed(part: Callable[[], Ran]) -> tuple[Ran, float]:
    """Runs in a worker: a part of a window's inversion (one of its chains, or a fixed layering's
    chains together), and its duration in seconds."""
    start = time.perf_counter()
    ran = part()
    return ran, time.perf_counter() - start


def _finish_timed(
    window: WindowParts, staging_folder: Path, ran: Sequence[tuple[Ran, float]]
) -> float:
    """Runs in a worker: the window's inversion made of its chains' outputs, its files and report
    in `staging_folder`. The time the window took in the workers, its
    chains' and this, in seconds."""
    start = time.perf_counter()
    finish_window(window, [chain for chain, _ in ran], staging_folder)
    return sum(seconds for _, seconds in ran) + time.perf_counter() - start


class SectionLeftOut(Model):
    """The windows (their units, sorted) a run's section and comparisons leave out."""

    units: tuple[str, ...] = ()


def save_section_left_out(run_folder: Path, units: Collection[str]) -> None:
    """The windows of `units` left out of run `run_folder`'s section and comparisons, in place of
    those before, whole or not at all: both made again at the profile's next save."""
    SectionLeftOut(units=tuple(sorted(set(units)))).save(run_folder / SECTION_LEFT_OUT_FILE)


def load_section_left_out(run_folder: Path) -> frozenset[str]:
    """The windows run `run_folder`'s section and comparisons leave out; none without the file."""
    path = run_folder / SECTION_LEFT_OUT_FILE
    return frozenset(SectionLeftOut.load(path).units) if path.is_file() else frozenset()


def in_section(run_folder: Path) -> list[str]:
    """Run `run_folder`'s windows its section and comparisons are made of: all but those left out
    (load_section_left_out), in their order."""
    left_out = load_section_left_out(run_folder)
    return [unit for unit in window_folders(run_folder) if unit not in left_out]


class InversionSection(ProfileProduct):
    """The profile's section of the default model (`profile_section` of
    sigpipe.algorithms.grounds.sections.velocity) as the windows' columns (`plain`) and smoothed along the
    profile over a fraction of a window's length (`smoothed`), the windows left out aside
    (in_section); None with fewer than two windows inverted."""

    FILE: ClassVar[str] = "SeismicInversion_Section_0000.hdf5"
    STAGE: ClassVar[Stage] = "inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("inversion",)
    RUN_INPUTS: ClassVar[tuple[str, ...]] = (SECTION_LEFT_OUT_FILE,)

    plain: ProfileSection | None = None
    smoothed: ProfileSection | None = None


class InversionComparisons(ProfileProduct):
    """Each mode's picked curves against those the default model gives back (`comparison_grids`
    of sigpipe.applications.profile.inversion), under its name (mode_name), all of one wave:
    the modes picked and modeled in two windows or more, the windows left out aside (in_section)."""

    FILE: ClassVar[str] = "SeismicInversion_Comparisons_0000.hdf5"
    STAGE: ClassVar[Stage] = "inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("picking", "inversion")
    RUN_INPUTS: ClassVar[tuple[str, ...]] = (SECTION_LEFT_OUT_FILE,)

    comparisons: dict[str, ComparisonGrids] = Field(default_factory=dict)

    @field_validator("comparisons")
    @classmethod
    def _of_one_wave(cls, comparisons: dict[str, ComparisonGrids]) -> dict[str, ComparisonGrids]:
        under_mode_names("A profile's comparisons", comparisons)
        return comparisons


# The figures of the profile a run saves: the views not smoothed laterally and by frequency;
# smoothed, "_lateralsmooth" before ".png" (smoothed_name), by wavelength "_wavelength"; a mode's
# comparison <stem>_<label>.png.
SECTION_FIGURE = "SeismicInversion_VelocitySection_0000.png"
COMPARISON_STEM = "SeismicInversion_PseudoSectionComparison_0000"
WAVELENGTH_SUFFIX = "_wavelength"
PROFILE_SUMMARY_FIGURE = "SeismicInversion_ProfileSummary_0000.png"  # the profile at a glance


def is_inverted(folder: Path) -> bool:
    """Whether window folder `folder` holds an inversion."""
    return (folder / RESULT_FILE).exists()


def inverted_windows(run_folder: Path, units: Sequence[str]) -> dict[str, InversionResult]:
    """The inversions the window folders of `units` hold, by unit, each read once; a window
    holding none left out."""
    return {unit: one for unit in units if (one := load_result(run_folder / unit)) is not None}


def inversion_section(run_folder: Path, compressional_velocities: bool = False) -> InversionSection:
    """Run `run_folder`'s section, of the inversions its windows in the section hold now
    (in_section), smoothed over its window length; its grids with the models' compressional
    velocities where asked (`compressional_velocities`: a modeling over it needs them; the profile's
    saved section holds none)."""
    made_of = product_inputs(run_folder, InversionSection)
    results = inverted_windows(run_folder, in_section(run_folder))
    inverted = list(results.values())
    measures = [load_inversion_measures(run_folder / unit) for unit in results]
    length_m = window_length(run_folder)
    return InversionSection(
        plain=profile_section(
            inverted,
            measures,
            DEFAULT_MODEL,
            False,
            length_m,
            SECTION_ELEVATION_COUNT,
            SECTION_POSITION_COUNT,
            compressional_velocities=compressional_velocities,
        ),
        smoothed=profile_section(
            inverted,
            measures,
            DEFAULT_MODEL,
            True,
            length_m,
            SECTION_ELEVATION_COUNT,
            SECTION_POSITION_COUNT,
            compressional_velocities=compressional_velocities,
        ),
        made_of=made_of,
    )


def save_section(run_folder: Path, product: InversionSection) -> None:
    """The figures of `product` (plot_profile_section), at run folder `run_folder`'s root: as the
    windows' columns (SECTION_FIGURE) and smoothed along the profile (smoothed_name); with them, the
    profile at a glance at sigpipe's limits (save_profile_summary). Those from before removed."""
    figures = {SECTION_FIGURE: product.plain, smoothed_name(SECTION_FIGURE): product.smoothed}
    for name in (*figures, PROFILE_SUMMARY_FIGURE):
        (run_folder / name).unlink(missing_ok=True)
    for name, section in figures.items():
        if section is not None:
            figure = plot_profile_section(section)
            save_figure(figure, run_folder / name)
            plt.close(figure)
    save_profile_summary(run_folder, window_folders(run_folder))


def picked_curve(folder: Path, mode: int) -> DispersionCurve | None:
    """The curve of mode `mode` picked in window folder `folder`; None when it has none."""
    return next((curve for curve in load_curves(folder) if curve.mode == mode), None)


def comparison_sections(
    run_folder: Path,
    results: Mapping[str, InversionResult],
    mode: int,
    model: ModelName = DEFAULT_MODEL,
) -> tuple[DispersionSection, DispersionSection] | None:
    """The picked curves of mode `mode` along the profile, and the curves `model` predicts for them,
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
    """`grids`' figures, by frequency (plot_comparison_grids, `stem`.png) and by wavelength
    (plot_comparison_grids_by_wavelength, `stem`_wavelength.png); the first's path."""
    paths = [stem.with_name(f"{stem.name}{suffix}.png") for suffix in ("", WAVELENGTH_SUFFIX)]
    for plot, path in zip(
        (plot_comparison_grids, plot_comparison_grids_by_wavelength), paths, strict=True
    ):
        figure = plot(grids)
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
    """Run `run_folder`'s comparisons, of the curves and inversions its windows in the section
    hold now (in_section)."""
    made_of = product_inputs(run_folder, InversionComparisons)
    units = in_section(run_folder)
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


def save_profile_summary(
    run_folder: Path, units: Sequence[str], limits: ModelLimits = ModelLimits()
) -> Path | None:
    """The figure of the profile's inversions at a glance (PROFILE_SUMMARY_FIGURE, at run folder
    `run_folder`'s root), from the reports saved with the windows of `units`: per window, the
    depth the data inform (its models' bottom beside it), the normalized RMS of the median of the
    ensemble, its worst split R-hat (each with its limit in `limits` dashed), and the layered
    median's number of layers; a value past its limit in red. None with fewer than two windows
    measured."""
    rows: list[tuple[float, float | None, float, float | None, float | None, int]] = []
    for unit in units:
        report = load_model_report(run_folder / unit)
        if report is None:
            continue
        measures = report.inversion
        fit = next((one for one in measures.fits if one.model == MODELS[0]), None)
        rows.append(
            (
                xmid_of(unit),
                informed_depth_or_bottom(measures),
                measures.max_depth_m,
                fit.normalized_rms if fit is not None else None,
                report.worst_rhat,
                len(measures.layered_shear_velocities_m_per_s),
            )
        )
    if len(rows) < 2:
        return None
    rows.sort()
    figure = plot_profile_summary(
        positions_m=np.array([row[0] for row in rows]),
        informed_depths_m=np.array([np.nan if row[1] is None else row[1] for row in rows]),
        bottom_depths_m=np.array([row[2] for row in rows]),
        normalized_rms=np.array([np.nan if row[3] is None else row[3] for row in rows]),
        rhats=np.array([np.nan if row[4] is None else row[4] for row in rows]),
        layer_counts=np.array([row[5] for row in rows], dtype=float),
        max_normalized_rms=limits.max_normalized_rms,
        max_rhat=limits.max_rhat,
    )
    path = run_folder / PROFILE_SUMMARY_FIGURE
    save_figure(figure, path)
    plt.close(figure)
    return path
