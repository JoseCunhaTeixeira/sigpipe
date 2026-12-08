"""One window's inversion, on a window folder of a run: sigpipe's MCMC on the window's picked
curves, its result beside them (sigpipe.dataio.inversion.files), its report (measuring's
save_model_report), its chains (save_chains) and its figures (draw_figures), each made from the
result. In one call (invert_window), or in two around its chains, for a caller that runs them
itself (window_parts, then finish_window)."""

import logging
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from pydantic import ValidationError

from sigpipe.algorithms.inversion.seismic.curves import NOISE_BOUNDS
from sigpipe.algorithms.inversion.seismic.mcmc import (
    InversionParts,
    Ran,
    inversion_parts,
    inversion_result,
    run_parts,
)
from sigpipe.algorithms.measures.model import (
    depth_of,
    interface_shares,
    sampled_values,
    useful_depth,
    watched_series,
)
from sigpipe.algorithms.resolution import longest_reached_wavelength, min_resolvable_wavelength
from sigpipe.dataio.dispersion.picks import load_curves, load_mode_0
from sigpipe.dataio.inversion.files import DEPTH_STEP, RESULT_FILE
from sigpipe.dataio.inversion.measuring import save_model_report
from sigpipe.dataio.run import load_image
from sigpipe.objects.dispersion import DispersionCurves
from sigpipe.objects.inversion import (
    AnyPrior,
    FixedLayers,
    FreeLayers,
    InversionResult,
    Sampling,
)
from sigpipe.objects.model import Model, write_atomic
from sigpipe.pipelines.figures.dispersion import plot_dispersion_image
from sigpipe.pipelines.figures.inversion import (
    plot_chains,
    plot_inversion_window,
    plot_posterior_marginals,
)
from sigpipe.pipelines.figures.style import save_figure

logger = logging.getLogger(__name__)

# The figures saved beside an inversion (draw_figures).
IMAGE_FIGURE = "SeismicInversion_DispersionImage_0000.png"
WINDOW_FIGURE = "SeismicInversion_DensityCurves_0000.png"
MARGINALS_FIGURE = "SeismicInversion_Marginals_0000.png"
CHAINS_FIGURE = "SeismicInversion_Chains_0000.png"
# Its chains, saved beside it for whoever shows them (save_chains).
CHAINS_FILE = "SeismicInversion_Chains_0000.json"
TRACE_POINTS = 400  # the most samples of a chain its trace keeps
BINS = 40  # a marginal's bins between its prior's bounds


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
    output_folder: Path | None = None,
    seed: int | None = None,
) -> InversionResult:
    """Invert the curves of `modes` saved in window folder `folder` with `prior` and `sampling`,
    the chains in `chain_jobs` processes seeded with `seed` (None: unseeded, two runs draw other
    models), and write its files next to them, or in `output_folder` (a staging folder: see
    sigpipe.pipelines.line.stopping)."""
    window = window_parts(folder, prior, sampling, modes, seed)
    return finish_window(window, run_parts(window.inversion.parts, chain_jobs), output_folder)


def window_parts(
    folder: Path,
    prior: AnyPrior,
    sampling: Sampling,
    modes: Collection[int],
    seed: int | None = None,
) -> WindowParts:
    """invert_window's inversion before its chains run, for a caller that runs its parts where
    it chooses, then hands their outputs to finish_window (a line's windows' parts on whichever
    workers are free: see sigpipe.pipelines.line.scheduling): the curves of `modes` saved in window
    folder `folder`, with `prior` and `sampling`, seeded with `seed` (None: unseeded)."""
    curves = _curves(folder, modes)
    inversion = inversion_parts(
        curves.curves,
        curves.curves[0].acquisition.mid_position,
        prior=prior,
        sampling=sampling,
        depth_step=DEPTH_STEP,
        seed=seed,
    )
    return WindowParts(folder=folder, curves=curves, inversion=inversion)


def finish_window(
    window: WindowParts, ran: Sequence[Ran], output_folder: Path | None = None
) -> InversionResult:
    """The window's inversion made of its parts' outputs (in its parts' order), its result saved
    next to its curves, or in `output_folder` (a staging folder: see sigpipe.pipelines.line.stopping), then
    its report (save_model_report), its chains (save_chains) and its figures (draw_figures) made
    from it."""
    folder = window.folder
    out = output_folder or folder
    result = inversion_result(window.inversion, ran)
    out.mkdir(parents=True, exist_ok=True)
    result.save(out / RESULT_FILE)
    save_model_report(folder, result, output_folder)
    save_chains(folder, result, output_folder)
    draw_figures(folder, result, output_folder)
    return result


def draw_figures(folder: Path, result: InversionResult, output_folder: Path | None = None) -> None:
    """Draw the figures of `result`, the inversion of window folder `folder`, beside it, or in
    `output_folder` (a staging folder, the image staying in `folder`): the dispersion image with
    the median of the ensemble's curves (IMAGE_FIGURE), the window (WINDOW_FIGURE), the kept
    models' marginals (MARGINALS_FIGURE) and the chains as they ran (CHAINS_FIGURE). A figure
    that fails is logged and left out: it must not lose the inversion."""
    out = output_folder or folder
    drawers = {
        IMAGE_FIGURE: lambda: _image_figure(folder, result),
        WINDOW_FIGURE: lambda: _window_figure(result),
        MARGINALS_FIGURE: lambda: plot_posterior_marginals(marginals(result)),
        CHAINS_FIGURE: lambda: _chains_figure(folder, result),
    }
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
    return plot_dispersion_image(
        image,
        picked_curves=result.observed_curves,
        modeled_curves=result.predicted_curves["ensemble"],
        # Where the checks' flags start: under min_wavelength the aliasing zone, over
        # max_wavelength beyond the window's reach.
        min_wavelength=min_resolvable_wavelength(image.acquisition),
        max_wavelength=longest_reached_wavelength(image.acquisition),
        normalize=True,
        show_errorbars=True,
    )


def _window_figure(result: InversionResult) -> Figure:
    """The window: the curves inverted with the median of the ensemble's curves and the kept
    models' 10-90 %; the median of the ensemble's shear velocities with the models' band, their
    uncertainty U, the depth informed at the checks' default limit and where the models place
    interfaces."""
    kept_models, spread = result.kept_models, result.shear_velocity_spread
    curve_spreads = {
        band.mode: (band.low_velocities, band.high_velocities) for band in result.dispersion_spreads
    }
    return plot_inversion_window(
        result.observed_curves,
        result.predicted_curves["ensemble"],
        curve_spreads,
        result.ensemble,
        spread,
        useful_depth(spread, kept_models, 0.25),
        interface_shares(kept_models, result.prior.bottom),
        explored=kept_models,
    )


def _chains_figure(folder: Path, result: InversionResult) -> Figure:
    """Each chain's saved samples of what it sampled (chain_series) along the run, Vs at the
    depths the chains' agreement is measured at included."""
    series = chain_series(result, watched_series(load_mode_0(folder), result.prior.bottom))
    priors = series_priors(result.prior, series)
    per_chain = result.kept_models.per_chain
    return plot_chains(
        {series_label(name): per_chain(values) for name, values in series.items()},
        {series_label(name): bounds for name, bounds in priors.items()},
    )


def chain_series(result: InversionResult, watched: Sequence[str] = ()) -> dict[str, np.ndarray]:
    """What `result`'s chains sampled, one value per kept model (chain after chain), in
    series_order: Vs at the depths watched (`watched`: "vs@2.5m", ...: measuring's), the layers'
    own values when given (a value fixed left out), the number of layers, the noise factor."""
    kept_models, prior = result.kept_models, result.prior
    series: dict[str, np.ndarray] = {}
    if watched:
        at = kept_models.at(np.array([depth_of(name) for name in watched]))
        series = {name: at[:, j] for j, name in enumerate(watched)}
    fixed = prior.fixed_values()
    series |= {
        name: values
        for name, values in sampled_values(kept_models, prior).items()
        if name not in fixed
    }
    return dict(sorted(series.items(), key=lambda item: series_order(item[0])))


def series_order(name: str) -> tuple[int, float]:
    """Vs at depths from the top, the layers' Vs then thicknesses from the top, the number of
    layers, the noise factor."""
    if name.startswith("vs@"):
        return 0, depth_of(name)
    if name.startswith("vs"):
        return 1, float(name.removeprefix("vs") or 0)
    if name.startswith("thick"):
        return 2, float(name.removeprefix("thick") or 0)
    return (3, 0.0) if name == "layers" else (4, 0.0)


def series_label(name: str) -> str:
    """A series's label: Vs at 2.5 m [m/s], Vs1 [m/s], H1 [m], Layers, Noise factor."""
    if name.startswith("vs@"):
        return f"Vs at {depth_of(name):g} m [m/s]"
    if name.startswith("vs"):
        return f"Vs{name.removeprefix('vs')} [m/s]"
    if name.startswith("thick"):
        return f"H{name.removeprefix('thick')} [m]"
    return {"layers": "Layers", "noise": "Noise factor"}.get(name, name)


def series_priors(prior: AnyPrior, names: Iterable[str]) -> dict[str, tuple[float, float]]:
    """Each series' prior bounds, by name: a layer's own; Vs at a depth, the widest any layer
    allows; the number of layers, 1 to the most allowed; the noise factor's. A value fixed has
    none."""
    own: dict[str, tuple[float, float]] = {}
    if isinstance(prior, FixedLayers):
        shear_velocity_range = (
            min(layer.min_shear_velocity for layer in prior.layers),
            max(layer.max_shear_velocity for layer in prior.layers),
        )
        layers = (float(len(prior.layers)), float(len(prior.layers)))
        own = {
            f"vs{place}": (layer.min_shear_velocity, layer.max_shear_velocity)
            for place, layer in enumerate(prior.layers, 1)
        } | {
            f"thick{place}": layer.thickness_bounds
            for place, layer in enumerate(prior.layers[:-1], 1)
        }
    else:
        shear_velocity_range = (prior.min_shear_velocity or 0.0, prior.max_shear_velocity or 0.0)
        layers = (1.0, float(prior.max_layer_count))
    fixed = prior.fixed_values()
    found: dict[str, tuple[float, float]] = {}
    for name in names:
        if name.startswith("vs@"):
            found[name] = shear_velocity_range
        elif name == "layers":
            found[name] = layers
        elif name == "noise":
            found[name] = NOISE_BOUNDS
        elif name in own and name not in fixed:
            found[name] = own[name]
    return found


def marginals(result: InversionResult) -> dict[str, np.ndarray]:
    """What the marginals figure shows of `result`, one value per kept model: each sampled value
    of the fixed layering; the number of layers and the Vs at three depths, from the shallowest
    interface allowed to the deepest, when the data chose the layers; the noise factor. A value
    the same in every model has no density: left out."""
    prior = result.prior
    samples = sampled_values(result.kept_models, prior)
    shown: dict[str, np.ndarray] = {}
    for name, values in samples.items():
        if name.startswith("vs") and name[2:].isdigit():
            shown[f"Vs{name[2:]} [m/s]"] = values
        elif name.startswith("thick") and name[5:].isdigit():
            shown[f"H{name[5:]} [m]"] = values
    if "layers" in samples and isinstance(prior, FreeLayers):
        shown["Layers"] = samples["layers"]
        top, bottom = prior.min_depth, prior.max_depth
        if top and bottom:
            depths = np.round(np.geomspace(top, bottom, 3), 1)
            at = result.kept_models.at(depths)
            shown |= {f"Vs at {depth:g} m [m/s]": at[:, i] for i, depth in enumerate(depths)}
    if "noise" in samples:
        shown["Noise factor"] = samples["noise"]
    return {name: values for name, values in shown.items() if np.ptp(values) > 0}


class ChainTraces(Model):
    """A series' samples along each chain, every `sample_step`-th kept: a row of `values` a
    chain."""

    parameter: str
    sample_step: int
    values: tuple[tuple[float, ...], ...]


class Marginal(Model):
    """A series' samples per chain in BINS bins between its prior's bounds (`min_value` and
    `max_value`): a row of `counts` a chain."""

    parameter: str
    min_value: float
    max_value: float
    counts: tuple[tuple[int, ...], ...]


class Chains(Model):
    """A window's chains as its chains figure draws them: each series' trace and marginal per
    chain, in series_order."""

    traces: tuple[ChainTraces, ...]
    marginals: tuple[Marginal, ...]


def window_chains(folder: Path, result: InversionResult) -> Chains:
    """The chains of `result`, the inversion of window folder `folder`, as its chains figure
    draws them (chain_series, Vs at the depths watched included): each chain's trace of each
    series, every sample_step-th sample (at most TRACE_POINTS, to 3 decimals), and its marginal of
    each series whose prior spans. ValueError without a mode 0 picked in `folder` to watch Vs at
    its depths."""
    series = chain_series(result, watched_series(load_mode_0(folder), result.prior.bottom))
    per_chain = {name: result.kept_models.per_chain(values) for name, values in series.items()}
    traces: list[ChainTraces] = []
    for name, chains in per_chain.items():
        step = max(1, -(-chains.shape[1] // TRACE_POINTS))
        kept = tuple(tuple(round(float(value), 3) for value in chain[::step]) for chain in chains)
        traces.append(ChainTraces(parameter=name, sample_step=step, values=kept))
    marginals = tuple(
        Marginal(
            parameter=name,
            min_value=low,
            max_value=high,
            counts=tuple(
                tuple(int(count) for count in np.histogram(chain, bins=BINS, range=(low, high))[0])
                for chain in per_chain[name]
            ),
        )
        for name, (low, high) in series_priors(result.prior, series).items()
        if high > low
    )
    return Chains(traces=tuple(traces), marginals=marginals)


def save_chains(folder: Path, result: InversionResult, output_folder: Path | None = None) -> None:
    """The chains of `result`, the inversion of window folder `folder`, saved beside it (or in
    `output_folder`) (window_chains), whole or not at all; ones that cannot be made (no mode 0
    picked) not, logged, as its report (save_model_report)."""
    out = output_folder or folder
    try:
        chains = window_chains(folder, result)
    except OSError, ValueError:
        logger.warning("The chains of %s were not saved", folder.name, exc_info=True)
        (out / CHAINS_FILE).unlink(missing_ok=True)
        return
    write_atomic(out / CHAINS_FILE, chains.model_dump_json())


def load_chains(folder: Path) -> Chains | None:
    """The chains saved beside the inversion in window folder `folder`; None without them, when
    its result was written again since (as a report: sigpipe.dataio.run.reports), or when saved
    in a form this sigpipe cannot read (logged), as ones not measured."""
    path, result = folder / CHAINS_FILE, folder / RESULT_FILE
    if not (path.exists() and result.exists()):
        return None
    if path.stat().st_mtime_ns < result.stat().st_mtime_ns:
        return None
    try:
        return Chains.model_validate_json(path.read_bytes())
    except ValidationError as error:
        logger.warning("%s cannot be read, read as not measured: %s", path, error)
        return None


def _curves(folder: Path, modes: Collection[int]) -> DispersionCurves:
    chosen = tuple(curve for curve in load_curves(folder) if curve.mode in modes)
    if not chosen:
        names = " or ".join(f"mode {mode}" for mode in sorted(modes))
        raise ValueError(
            f"No curve of {names} in {folder.name}: pick it, or pick it again by hand."
        )
    return DispersionCurves(curves=chosen)
