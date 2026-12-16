"""An inversion: the fit and the kept models of its result, one window's figure of it, its chains
and the kept models' marginals; the line's inversions at a glance."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde

from sigpipe.figures.style import (
    BLUE,
    DASHES,
    DISPLAY_DPI,
    DOUBLE_COLUMN_M,
    GRID_COLOR,
    INCHES_PER_M,
    INFORMED_COLOR,
    INK_COLOR,
    LIMIT_COLOR,
    ORANGE,
    RED,
    SMALL_TEXT_SIZE_PT,
    TEXT_SIZE_PT,
    TITLE_SIZE_PT,
    VELOCITY_LABELS,
    WATER_TABLE_COLOR,
    WATER_TABLE_HALO,
    kind_title,
    soil_colors,
)
from sigpipe.objects.dispersion.dispersion import DispersionCurve, VelocityType, WaveType, mode_name
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType, soil_name
from sigpipe.objects.inversion.chains import (
    DEPTH_SERIES_PREFIX,
    LAYER_COUNT,
    LAYER_SHEAR_VELOCITY_PREFIX,
    LAYER_THICKNESS_PREFIX,
    NOISE_FACTOR,
    Chains,
    depth_of,
)
from sigpipe.objects.inversion.inversion import (
    InversionResult,
    ModelName,
)
from sigpipe.objects.measures.report import INTERFACE_DEPTH_STEP_M, InversionMeasures


def plot_petro_window(
    observed: DispersionCurve, modeled: DispersionCurve | None, model: PetroModel
) -> Figure:
    """Left, the picked fundamental mode with its uncertainties and the curve the soil column
    `model` gives back (`modeled`, none when it gave none back); right, the column to scale:
    each layer in its soil's color with its soil, thickness and N value, the water table dashed."""
    figure = plt.figure(
        figsize=(DOUBLE_COLUMN_M * INCHES_PER_M, 0.10 * INCHES_PER_M), dpi=DISPLAY_DPI
    )
    grid = figure.add_gridspec(1, 2, width_ratios=(1.5, 0.7), wspace=0.3)
    fit_axes = figure.add_subplot(grid[0])
    column_axes = figure.add_subplot(grid[1])

    order = np.argsort(observed.frequencies_hz)
    fit_axes.errorbar(
        np.asarray(observed.frequencies_hz)[order],
        np.asarray(observed.velocities_m_per_s)[order],
        yerr=None
        if observed.velocity_stds_m_per_s is None
        else np.asarray(observed.velocity_stds_m_per_s)[order],
        fmt="o",
        color=_PICKED,
        markersize=1.8,
        elinewidth=0.4,
        capsize=0,
        label="picked, ± its uncertainty",
    )
    if modeled is not None:
        order = np.argsort(modeled.frequencies_hz)
        fit_axes.plot(
            np.asarray(modeled.frequencies_hz)[order],
            np.asarray(modeled.velocities_m_per_s)[order],
            color=_MODELED,
            linestyle="--",
            linewidth=1.0,
            label="given back by the soil column",
        )
    fit_axes.set_xlabel("Frequency [Hz]", fontsize=TEXT_SIZE_PT)
    fit_axes.set_ylabel("Phase velocity [m/s]", fontsize=TEXT_SIZE_PT)
    fit_axes.set_title("Picked and modeled curve", fontsize=TITLE_SIZE_PT, loc="left")
    fit_axes.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        fontsize=SMALL_TEXT_SIZE_PT,
        frameon=False,
        ncol=2,
    )

    thicknesses_m, top_depths_m = model.thicknesses_m, model.top_depths_m
    total_m = float(thicknesses_m.sum())
    names = [soil_name(soil) for soil in model.soils]
    colors_by_soil = soil_colors(names)
    for top_depth_m, thickness_m, soil, name, coordination_number in zip(
        top_depths_m, thicknesses_m, model.soils, names, model.coordination_numbers, strict=True
    ):
        column_axes.add_patch(
            Rectangle(
                (0.0, top_depth_m),
                1.0,
                thickness_m,
                facecolor=colors_by_soil[name],
                edgecolor="white",
                linewidth=1,
            )
        )
        if thickness_m >= 0.035 * total_m:
            column_axes.text(
                0.5,
                top_depth_m + thickness_m / 2,
                # A soil of its own properties named briefly: its name does not fit.
                f"{soil.value if isinstance(soil, SoilType) else 'own soil'} · {thickness_m:.3g} m"
                f" · N {coordination_number:g}",
                ha="center",
                va="center",
                fontsize=SMALL_TEXT_SIZE_PT,
                color=INK_COLOR,
            )
    column_axes.axhline(
        model.water_table_depth_m,
        color=WATER_TABLE_COLOR,
        linestyle=DASHES,
        linewidth=1.0,
        path_effects=WATER_TABLE_HALO,
    )
    column_axes.text(
        0.98,
        model.water_table_depth_m,
        f"water table {model.water_table_depth_m:.1f} m",
        ha="right",
        va="bottom",
        fontsize=SMALL_TEXT_SIZE_PT,
        color=WATER_TABLE_COLOR,
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.0},
    )
    column_axes.set_xlim(0.0, 1.0)
    column_axes.set_ylim(total_m, 0.0)
    column_axes.set_xticks([])
    column_axes.set_ylabel("Depth [m]", fontsize=TEXT_SIZE_PT)
    column_axes.set_title("Soil column", fontsize=TITLE_SIZE_PT, loc="left")
    for axes in (fit_axes, column_axes):
        axes.tick_params(labelsize=SMALL_TEXT_SIZE_PT)
    fit_axes.grid(color=GRID_COLOR, linewidth=0.5)
    fit_axes.set_axisbelow(True)
    figure.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.24)
    return figure


_MODEL_STYLE: dict[ModelName, tuple[str, str]] = {
    "best": ("tab:green", "Best layered model"),
    "smooth_best": ("green", "Smooth best layered model"),
    "median": ("orange", "Median layered model"),
    "smooth_median": ("tab:orange", "Smooth median layered model"),
    "ensemble": ("tab:red", "Median ensemble model"),
}


def _hdi_levels(kernel_estimates: np.ndarray, probabilities: tuple[float, ...]) -> list[float]:
    """Thresholds of `kernel_estimates` (a density estimated at the grid's nodes) whose enclosed
    area contains each given probability mass, then its peak: the bounds of the filled bands,
    increasing. A mass the peak's node holds on its own (a density narrower than the grid's cells,
    a few far samples stretching the grid) has the peak for threshold and no band: left out, as a
    threshold two masses share is given once."""
    flat = np.sort(kernel_estimates.ravel())[::-1]
    cumulative = np.cumsum(flat)
    cumulative /= cumulative[-1]
    peak = flat[0]
    levels = {
        flat[min(int(np.searchsorted(cumulative, probability)), len(flat) - 1)]
        for probability in probabilities
    }
    return [*sorted(level for level in levels if level < peak), peak]


def _density_bands(
    x: np.ndarray,
    y: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    probabilities: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]] | None:
    """The 2D KDE of samples (x, y) on the grid, with its bands' bounds (_hdi_levels); None
    without a density (two values that move together) or a band to fill."""
    try:
        kde = gaussian_kde(np.vstack([x, y]))
    except np.linalg.LinAlgError:
        return None
    mesh_x, mesh_y = np.meshgrid(grid_x, grid_y)
    kernel_estimates = kde(np.vstack([mesh_x.ravel(), mesh_y.ravel()])).reshape(mesh_x.shape)
    levels = _hdi_levels(kernel_estimates, probabilities)
    return (mesh_x, mesh_y, kernel_estimates, levels) if len(levels) > 1 else None


def plot_posterior_marginals(
    samples: dict[str, np.ndarray],
    *,
    hdi_probabilities: tuple[float, ...] = (0.3, 0.6, 0.9),
    grid_point_count: int = 80,
    text_size: float = 9,
) -> Figure:
    """
    Corner plot of posterior samples.

    Diagonal: 1D KDE marginal for each parameter.
    Lower triangle: 2D KDE with highest-density-interval contours (hdi_probabilities); a pair
    whose peak's node holds every mass asked, no band to fill, its samples.
    """
    names = list(samples.keys())
    name_count = len(names)
    # A name's unit under it: long names side by side do not run into each other.
    labels = {name: name.replace(" [", "\n[") for name in names}

    figure, axes = plt.subplots(
        name_count,
        name_count,
        figsize=(0.032 * INCHES_PER_M * name_count, 0.03 * INCHES_PER_M * name_count),
        dpi=DISPLAY_DPI,
        squeeze=False,
    )

    grids = {
        name: np.linspace(values.min(), values.max(), grid_point_count)
        for name, values in samples.items()
    }

    for i, name_i in enumerate(names):
        for j, name_j in enumerate(names):
            panel_axes = axes[i, j]

            if j > i:
                panel_axes.axis("off")
                continue

            # Values without a density (two that move together, as the Vs at two depths one
            # layer spans), or whose density has no band to fill: the samples themselves.
            if i == j:
                try:
                    kde = gaussian_kde(samples[name_i])
                except np.linalg.LinAlgError:
                    panel_axes.hist(samples[name_i], bins=grid_point_count // 4, color="tab:blue")
                else:
                    grid = grids[name_i]
                    panel_axes.plot(grid, kde(grid), color="tab:blue", linewidth=1)
                panel_axes.set_yticks([])
            else:
                x, y = samples[name_j], samples[name_i]
                bands = _density_bands(x, y, grids[name_j], grids[name_i], hdi_probabilities)
                if bands is None:
                    panel_axes.scatter(x, y, s=2, color="tab:blue")
                else:
                    mesh_x, mesh_y, kernel_estimates, levels = bands
                    panel_axes.contourf(
                        mesh_x, mesh_y, kernel_estimates, levels=levels, cmap="Blues"
                    )

            # Three ticks an axis, whole numbers for a count of layers.
            panel_axes.xaxis.set_major_locator(MaxNLocator(3, integer=name_j == "Layers"))
            if i != j:
                panel_axes.yaxis.set_major_locator(MaxNLocator(3, integer=name_i == "Layers"))
            panel_axes.tick_params(labelsize=text_size - 1)
            if i == name_count - 1:
                panel_axes.set_xlabel(labels[name_j], fontsize=text_size)
                for tick in panel_axes.get_xticklabels():
                    tick.set_rotation(30)
                    tick.set_horizontalalignment("right")
            else:
                panel_axes.set_xticklabels([])

            if j == 0 and i != 0:
                panel_axes.set_ylabel(labels[name_i], fontsize=text_size)
            elif j == 0:
                panel_axes.set_ylabel("Density", fontsize=text_size)
            if j != 0:
                panel_axes.set_yticklabels([])

    figure.align_labels()
    figure.tight_layout()
    return figure


def plot_density_curves(result: InversionResult) -> Figure:
    """
    Dispersion fit (a panel per wave and velocity type the curves hold, in their order, titled by
    it) and sampled-models cloud (right) for one inversion run.

    Fit: each curve `result` inverted, named by its mode, the kept models' percentile band of its
    curve, and the 5 named models' curves (MODEL_NAMES), each of its own columns at the observed
    frequencies.
    Right: every kept model as a shear velocity step profile colored by its residuals' RMS
    (greyscale), plus the 5 named models, plus the ensemble's std band.
    """
    observed_curves = result.observed_curves
    models = result.models
    max_depth_m = max(float(np.sum(model.thicknesses_m)) for model in models.values())
    kinds: list[tuple[WaveType, VelocityType]] = list(
        dict.fromkeys((curve.wave_type, curve.velocity_type) for curve in observed_curves)
    )

    figure, panel_axes = plt.subplots(
        1,
        len(kinds) + 1,
        figsize=(DOUBLE_COLUMN_M * INCHES_PER_M * (len(kinds) + 1) / 2, 0.12 * INCHES_PER_M),
        dpi=DISPLAY_DPI,
        squeeze=False,
    )
    *kind_axes, profile_axes = panel_axes[0]
    panels = dict(zip(kinds, kind_axes, strict=True))

    labeled: set[tuple[Axes, str]] = set()

    def once(axes: Axes, text: str) -> str:
        """`text` the first time panel `axes` draws it, then no legend entry."""
        if (axes, text) in labeled:
            return "_nolegend_"
        labeled.add((axes, text))
        return text

    for index, observed_curve in enumerate(observed_curves):
        fit_axes = panels[observed_curve.wave_type, observed_curve.velocity_type]
        kind = (observed_curve.wave_type, observed_curve.velocity_type, observed_curve.mode)
        spread = result.dispersion_spreads[index] if result.dispersion_spreads else None
        if spread is not None and np.isfinite(spread.median_velocities_m_per_s).any():
            fit_axes.fill_between(
                observed_curve.frequencies_hz,
                spread.low_velocities_m_per_s,
                spread.high_velocities_m_per_s,
                color="k",
                alpha=0.2,
                label=once(fit_axes, "10th-90th percentiles"),
                zorder=1,
            )
            fit_axes.plot(
                observed_curve.frequencies_hz,
                spread.median_velocities_m_per_s,
                color="k",
                linewidth=0.2,
                linestyle="--",
                label=once(fit_axes, "50th percentile"),
                zorder=2,
            )

        # Observed data always renders behind the modeled markers below, so
        # it's never hidden by a model that fits closely on top of it.
        fit_axes.errorbar(
            observed_curve.frequencies_hz,
            observed_curve.velocities_m_per_s,
            yerr=observed_curve.velocity_stds_m_per_s,
            fmt="o",
            color="tab:blue",
            markersize=1.5,
            capsize=0,
            elinewidth=0.3,
            label=f"{mode_name(observed_curve.wave_type, observed_curve.mode)} picked",
            zorder=2,
        )

        for name, (color, model_label) in _MODEL_STYLE.items():
            modeled = next(
                (
                    curve
                    for curve in result.predicted_curves[name]
                    if (curve.wave_type, curve.velocity_type, curve.mode) == kind
                ),
                None,
            )
            if modeled is None:
                continue
            fit_axes.plot(
                modeled.frequencies_hz,
                modeled.velocities_m_per_s,
                "o",
                color=color,
                markersize=1.5,
                label=once(fit_axes, model_label),
                zorder=3,
            )

    for (wave_type, velocity_type), fit_axes in panels.items():
        fit_axes.set_title(kind_title(wave_type, velocity_type))
        fit_axes.set_xlabel("Frequency [Hz]")
        fit_axes.set_ylabel(VELOCITY_LABELS[velocity_type])
        fit_axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2))

    colormap = plt.get_cmap("Greys_r")
    kept_models = result.kept_models
    rms_m_per_s = kept_models.rms_m_per_s
    normalization = colors.LogNorm(
        vmin=max(float(np.min(rms_m_per_s)), 1e-12), vmax=float(np.max(rms_m_per_s))
    )
    worst_first = np.argsort(rms_m_per_s)[::-1]  # best (lowest RMS) drawn last, on top
    for model_index in worst_first:
        interfaces, shear_velocities_m_per_s = kept_models.layers(int(model_index))
        bottom_depth_m = max(max_depth_m, float(interfaces[-1]) if interfaces.size else 0.0)
        depths_m = np.concatenate(([0.0], interfaces, [bottom_depth_m]))
        stepped_m_per_s = np.append(shear_velocities_m_per_s, shear_velocities_m_per_s[-1])
        # where="pre": each layer's own Vs spans its own depth range (depths[i]
        # to depths[i+1]); where="post" would draw the *next* layer's Vs there
        # instead, collapsing the first layer to a zero-length point at depth 0.
        profile_axes.step(
            stepped_m_per_s,
            depths_m,
            where="pre",
            color=colormap(normalization(rms_m_per_s[model_index])),
            linewidth=0.5,
        )

    for name, (color, label) in _MODEL_STYLE.items():
        model = models[name]
        depths_m = np.insert(model.depths_m, 0, 0.0)
        stepped_m_per_s = np.append(
            model.shear_velocities_m_per_s, model.shear_velocities_m_per_s[-1]
        )
        profile_axes.step(
            stepped_m_per_s, depths_m, where="pre", color=color, label=label, linewidth=1
        )
        # The kept models' own spread at each depth, the ensemble's.
        shear_velocity_stds_m_per_s = model.shear_velocity_stds_m_per_s
        if name == "ensemble" and shear_velocity_stds_m_per_s is not None:
            stepped_stds_m_per_s = np.append(
                shear_velocity_stds_m_per_s, shear_velocity_stds_m_per_s[-1]
            )
            profile_axes.step(
                stepped_m_per_s - stepped_stds_m_per_s,
                depths_m,
                where="pre",
                color=color,
                linewidth=1,
                linestyle="dotted",
                label="Standard deviation",
            )
            profile_axes.step(
                stepped_m_per_s + stepped_stds_m_per_s,
                depths_m,
                where="pre",
                color=color,
                linewidth=1,
                linestyle="dotted",
                label="_nolegend_",
            )

    profile_axes.set_ylim(max_depth_m, 0)
    profile_axes.set_xlabel("Shear wave velocity $v_{S}$ [m/s]")
    profile_axes.set_ylabel("Depth [m]")
    profile_axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2))

    figure.tight_layout()
    return figure


# The window figure's colors.
_PICKED = BLUE
_MODELED = RED
_MODELED_SOFT = colors.to_rgba(RED, 0.2)
_PROFILE = BLUE
_PROFILE_SOFT = colors.to_rgba(BLUE, 0.18)
_UNCERTAINTY = "#b23200"  # afmhot_r at 0.65, as U's section
_INTERFACES = "#653e9b"  # Purples at 0.8, as the interfaces' section
_VEIL = (0.06, 0.06, 0.08, 0.06)
# Every kept model under the profile, in the saved figure only: grey, darker the better it fits.
_EXPLORED = "#8a8a8a"
# The chains' colors, in their order, and the prior bounds' grey.
_CHAIN_COLORS = (
    BLUE,
    ORANGE,
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
    "#e34948",
)
# The line summary's colors: the values, those past their limit (its limits': LIMIT_COLOR).
_VALUE = BLUE
_OFF = RED


def plot_inversion_window(
    result: InversionResult,
    measures: InversionMeasures,
    interface_depth_step_m: float = INTERFACE_DEPTH_STEP_M,
) -> Figure:
    """One window's inversion, `result`, as `measures` measure it, the median of the ensemble
    alone.

    Left: the picked curves with their uncertainties, the median of the ensemble's curves and the
    kept models' 10-90 % at the picked frequencies (their dispersion spreads, by mode number).
    Middle: the median of the ensemble's shear velocities with the kept models' 10-90 % (their
    shear velocity spread, and their relative uncertainty U = (P90 - P10) / (2 P50)); right, U on
    the same depths, then where the kept models place interfaces (the measures' interface
    fractions: the fraction of them per `interface_depth_step_m` m from the surface down). Below
    the depth informed (the measures' informed_depth_m; None: all of it), veiled. Every kept model
    under the profile, thin, grey, darker the better it fits, the best on top; the Vs axis framed
    on their 10-90 %.
    """
    observed_curves, modeled_curves = result.observed_curves, result.predicted_curves["ensemble"]
    curve_spreads_m_per_s = {
        band.mode: (band.low_velocities_m_per_s, band.high_velocities_m_per_s)
        for band in result.dispersion_spreads
    }
    ensemble, spread, explored = (
        result.models["ensemble"],
        result.shear_velocity_spread,
        result.kept_models,
    )
    informed_depth_m, interfaces = measures.informed_depth_m, measures.interface_fractions
    depths_m, uncertainties = spread.depths_m, spread.uncertainties()
    low_shear_velocities_m_per_s = spread.low_shear_velocities_m_per_s
    high_shear_velocities_m_per_s = spread.high_shear_velocities_m_per_s
    bottom_depth_m = (
        float(depths_m[-1] + (depths_m[1] - depths_m[0]) / 2) if depths_m.size > 1 else 1.0
    )
    figure = plt.figure(
        figsize=(DOUBLE_COLUMN_M * INCHES_PER_M, 0.115 * INCHES_PER_M), dpi=DISPLAY_DPI
    )
    # The curve, then the profile with U and the interfaces on its depths: room between the two
    # for the profile's depth axis.
    outer = figure.add_gridspec(1, 2, width_ratios=(1.3, 1.9), wspace=0.2)
    fit_axes = figure.add_subplot(outer[0])
    grid = outer[1].subgridspec(1, 3, width_ratios=(1.0, 0.45, 0.45), wspace=0.08)
    profile_axes = figure.add_subplot(grid[0])
    uncertainty_axes = figure.add_subplot(grid[1], sharey=profile_axes)
    interface_axes = figure.add_subplot(grid[2], sharey=profile_axes)

    # The curves: the models' band, the median of the ensemble's, the picks over them.
    for i, observed in enumerate(observed_curves):
        order = np.argsort(observed.frequencies_hz)
        frequencies_hz = np.asarray(observed.frequencies_hz)[order]
        band = curve_spreads_m_per_s.get(observed.mode)
        if band is not None:
            fit_axes.fill_between(
                frequencies_hz,
                band[0][order],
                band[1][order],
                color=_MODELED_SOFT,
                linewidth=0,
                label="10-90 % of the models" if i == 0 else "_nolegend_",
                zorder=1,
            )
        fit_axes.errorbar(
            frequencies_hz,
            np.asarray(observed.velocities_m_per_s)[order],
            yerr=None
            if observed.velocity_stds_m_per_s is None
            else np.asarray(observed.velocity_stds_m_per_s)[order],
            fmt="o",
            color=_PICKED,
            markersize=1.8,
            elinewidth=0.4,
            capsize=0,
            label="picked, ± its uncertainty" if i == 0 else "_nolegend_",
            zorder=2,
        )
    for i, modeled in enumerate(modeled_curves):
        order = np.argsort(modeled.frequencies_hz)
        fit_axes.plot(
            np.asarray(modeled.frequencies_hz)[order],
            np.asarray(modeled.velocities_m_per_s)[order],
            color=_MODELED,
            linestyle="--",
            linewidth=1.0,
            label="median of the ensemble" if i == 0 else "_nolegend_",
            zorder=3,
        )
    fit_axes.set_xlabel("Frequency [Hz]", fontsize=TEXT_SIZE_PT)
    velocity_type = observed_curves[0].velocity_type if observed_curves else "phase"
    fit_axes.set_ylabel(
        VELOCITY_LABELS[velocity_type], fontsize=TEXT_SIZE_PT
    )  # a window's, of one kind
    fit_axes.set_title("Picked and modeled curve", fontsize=TITLE_SIZE_PT, loc="left")

    # The profile: the band, the median of the ensemble, what the data inform.
    profile_axes.fill_betweenx(
        depths_m,
        low_shear_velocities_m_per_s,
        high_shear_velocities_m_per_s,
        color=_PROFILE_SOFT,
        linewidth=0,
        label="10-90 % of the models",
    )
    if explored.rms_m_per_s.size:
        rms_m_per_s = explored.rms_m_per_s
        lines = []
        for index in range(rms_m_per_s.size):
            boundaries, shear_velocities_m_per_s = explored.layers(index)
            edges = np.concatenate(([0.0], boundaries, [max(bottom_depth_m, *boundaries, 0.0)]))
            lines.append(
                np.column_stack(
                    (
                        np.repeat(shear_velocities_m_per_s, 2),
                        np.column_stack((edges[:-1], edges[1:])).ravel(),
                    )
                )
            )
        order = np.argsort(rms_m_per_s)[::-1]  # the best drawn last, on top
        normalization = colors.LogNorm(
            vmin=max(float(np.min(rms_m_per_s)), 1e-12),
            vmax=max(float(np.max(rms_m_per_s)), float(np.min(rms_m_per_s)) * 1.001, 1e-12),
        )
        colormap = plt.get_cmap("Greys_r")
        profile_axes.add_collection(
            LineCollection(
                [lines[i] for i in order],
                colors=[colormap(0.25 + 0.6 * float(normalization(rms_m_per_s[i]))) for i in order],
                linewidths=0.3,
                zorder=0.8,  # over the grid, under the band and the median
            )
        )
        profile_axes.plot([], [], color=_EXPLORED, linewidth=0.8, label="each kept model")
        span_m_per_s = (
            float(
                np.nanmax(high_shear_velocities_m_per_s) - np.nanmin(low_shear_velocities_m_per_s)
            )
            or 1.0
        )
        profile_axes.set_xlim(
            float(np.nanmin(low_shear_velocities_m_per_s)) - 0.25 * span_m_per_s,
            float(np.nanmax(high_shear_velocities_m_per_s)) + 0.25 * span_m_per_s,
        )
    profile_axes.step(
        ensemble.shear_velocities_m_per_s,
        ensemble.top_depths_m,
        where="post",
        color=_PROFILE,
        linewidth=1.2,
        label="median of the ensemble",
        zorder=3,
    )
    uncertainty_axes.plot(
        100 * uncertainties, depths_m, color=_UNCERTAINTY, linewidth=1.0, label="uncertainty"
    )
    if interfaces:
        fractions = 100 * np.asarray(interfaces)
        edges = np.arange(fractions.size + 1) * interface_depth_step_m
        interface_axes.stairs(
            fractions,
            edges,
            orientation="horizontal",
            color=_INTERFACES,
            linewidth=1.0,
            label="interfaces",
        )
    if informed_depth_m is not None and informed_depth_m < bottom_depth_m:
        for axes in (profile_axes, uncertainty_axes, interface_axes):
            axes.axhspan(informed_depth_m, bottom_depth_m, color=_VEIL, linewidth=0, zorder=0)
            axes.axhline(
                informed_depth_m, color=INFORMED_COLOR, linestyle="--", linewidth=0.8, zorder=4
            )
        profile_axes.text(
            0.98,
            informed_depth_m,
            f"informed to {informed_depth_m:g} m" if informed_depth_m > 0 else "not informed",
            transform=profile_axes.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=SMALL_TEXT_SIZE_PT,
            color=INFORMED_COLOR,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.0},
            zorder=4,
        )
        profile_axes.fill_between([], [], color=_VEIL, label="not informed by the data")
    else:  # said too when the data inform all of it: no line drawn is no depth left out
        profile_axes.text(
            0.98,
            bottom_depth_m,
            "informed to the whole model",
            transform=profile_axes.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=SMALL_TEXT_SIZE_PT,
            color=INFORMED_COLOR,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.0},
            zorder=4,
        )
    profile_axes.set_ylim(bottom_depth_m, 0)
    profile_axes.set_xlabel("Vs [m/s]", fontsize=TEXT_SIZE_PT)
    profile_axes.set_ylabel("Depth [m]", fontsize=TEXT_SIZE_PT)
    profile_axes.set_title("Vs profile", fontsize=TITLE_SIZE_PT, loc="left")
    uncertainty_axes.set_xlabel("Uncertainty [%]", fontsize=TEXT_SIZE_PT)
    uncertainty_axes.set_xlim(0, max(10.0, float(np.nanmax(100 * uncertainties)) * 1.08))
    uncertainty_axes.tick_params(labelleft=False)
    interface_axes.set_xlabel("Interfaces [%]", fontsize=TEXT_SIZE_PT)
    interface_axes.set_xlim(0, max(10.0, 100 * max(interfaces, default=0.0)) * 1.08)
    interface_axes.tick_params(labelleft=False)

    for axes in (fit_axes, profile_axes, uncertainty_axes, interface_axes):
        axes.tick_params(labelsize=SMALL_TEXT_SIZE_PT)
        axes.grid(color=GRID_COLOR, linewidth=0.5)
        axes.set_axisbelow(True)
    figure.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.3)
    # Each legend centerd under its plots: the curve's; the profile's, a column each: the profile,
    # its uncertainty and interfaces, the other medians, the best models.
    under = fit_axes.get_position().y0 - 0.12
    fit_axes.legend(
        loc="upper center",
        bbox_to_anchor=(fit_axes.get_position().x0 + fit_axes.get_position().width / 2, under),
        bbox_transform=figure.transFigure,
        fontsize=SMALL_TEXT_SIZE_PT,
        frameon=False,
        ncol=2,
    )
    found: dict[str, Any] = {}
    for axes in (profile_axes, uncertainty_axes, interface_axes):
        for handle, label in zip(*axes.get_legend_handles_labels(), strict=True):
            found[label] = handle
    first = ["each kept model", "10-90 % of the models", "median of the ensemble"]
    order = [*first, "not informed by the data", "uncertainty", "interfaces"]
    shown = [label for label in order if label in found]
    figure.legend(
        [found[label] for label in shown],
        shown,
        loc="upper center",
        bbox_to_anchor=(
            (profile_axes.get_position().x0 + interface_axes.get_position().x1) / 2,
            under,
        ),
        fontsize=SMALL_TEXT_SIZE_PT,
        frameon=False,
        ncol=3 if len(shown) > 5 else 2,
        columnspacing=1.2,
        handlelength=1.6,
    )
    return figure


def series_label(name: str) -> str:
    """A series's label: Vs at 2.5 m [m/s], Vs1 [m/s], H1 [m], Layers, Noise factor."""
    if name.startswith(DEPTH_SERIES_PREFIX):
        return f"Vs at {depth_of(name):g} m [m/s]"
    if name.startswith(LAYER_SHEAR_VELOCITY_PREFIX):
        return f"Vs{name.removeprefix(LAYER_SHEAR_VELOCITY_PREFIX)} [m/s]"
    if name.startswith(LAYER_THICKNESS_PREFIX):
        return f"H{name.removeprefix(LAYER_THICKNESS_PREFIX)} [m]"
    return {LAYER_COUNT: "Layers", NOISE_FACTOR: "Noise factor"}.get(name, name)


def plot_chains(chains: Chains) -> Figure:
    """Each chain's saved samples of each parameter along the run (`chains`' traces): a panel a
    parameter (by its label, series_label: chains x samples), each chain in its color (chains that
    agree overlap, a stuck chain stays flat), its prior's bounds dashed where in view (its
    marginal's)."""
    traces = {series_label(trace.parameter): np.array(trace.values) for trace in chains.traces}
    priors = {
        series_label(one.parameter): (one.min_value, one.max_value) for one in chains.marginals
    }
    labels = list(traces)
    columns = 2 if len(labels) > 1 else 1
    rows = max(1, -(-len(labels) // columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(DOUBLE_COLUMN_M * INCHES_PER_M, (0.034 * rows + 0.014) * INCHES_PER_M),
        dpi=DISPLAY_DPI,
        squeeze=False,
    )
    chain_count = max((values.shape[0] for values in traces.values()), default=0)
    for panel_axes, label in zip(axes.flat, labels, strict=False):
        values = np.asarray(traces[label])
        samples = np.arange(values.shape[1])
        for chain_index, chain in enumerate(values):
            color = _CHAIN_COLORS[chain_index % len(_CHAIN_COLORS)]
            panel_axes.plot(samples, chain, color=color, linewidth=0.5, alpha=0.85)
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        pad = (high - low) * 0.06 or abs(high) * 0.05 or 1.0
        panel_axes.set_ylim(low - pad, high + pad)
        panel_axes.set_xlim(0, max(1, values.shape[1] - 1))
        for bound in priors.get(label, ()):
            panel_axes.axhline(bound, color=LIMIT_COLOR, linestyle=DASHES, linewidth=0.8)
        panel_axes.set_title(label, fontsize=TEXT_SIZE_PT, loc="left")
        panel_axes.yaxis.set_major_locator(MaxNLocator(3))
        panel_axes.tick_params(labelsize=SMALL_TEXT_SIZE_PT)
        panel_axes.grid(color=GRID_COLOR, linewidth=0.5)
        panel_axes.set_axisbelow(True)
    for panel_axes in axes.flat[len(labels) :]:
        panel_axes.set_visible(False)
    # The saved sample under each column's lowest panel drawn.
    for column in range(columns):
        drawn = [axes[row, column] for row in range(rows) if axes[row, column].get_visible()]
        if drawn:
            drawn[-1].set_xlabel("Saved sample", fontsize=TEXT_SIZE_PT)
    handles = [
        Line2D(
            [],
            [],
            color=_CHAIN_COLORS[chain_index % len(_CHAIN_COLORS)],
            label=f"chain {chain_index + 1}",
        )
        for chain_index in range(chain_count)
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=max(1, chain_count),
        fontsize=SMALL_TEXT_SIZE_PT,
        frameon=False,
    )
    figure.tight_layout(rect=(0, 0.009 * INCHES_PER_M / figure.get_figheight(), 1, 1), h_pad=0.8)
    return figure


def plot_line_summary(
    positions_m: np.ndarray,
    informed_depths_m: np.ndarray,
    bottom_depths_m: np.ndarray,
    normalized_rms: np.ndarray,
    rhats: np.ndarray,
    layer_counts: np.ndarray,
    *,
    max_normalized_rms: float,
    max_rhat: float,
) -> Figure:
    """The line's inversions at a glance, a value per window along the line (`positions_m`,
    increasing; NaN where a window has none): the depth the data inform (`informed_depths_m`, its
    models' bottom, `bottom_depths_m`, beside it), the normalized RMS of the median of the
    ensemble (`normalized_rms`: its residuals' RMS in the picks' uncertainties;
    `max_normalized_rms` dashed), the largest split R-hat of Vs at the depths watched
    (`rhats`; `max_rhat` dashed), and the layered median's number of layers (`layer_counts`); a
    value past its limit in red."""
    figure, panel_axes = plt.subplots(
        4,
        1,
        figsize=(DOUBLE_COLUMN_M * INCHES_PER_M, 0.16 * INCHES_PER_M),
        dpi=DISPLAY_DPI,
        sharex=True,
        layout="constrained",
    )
    depth_axes, fit_axes, rhat_axes, layer_axes = panel_axes
    depth_axes.step(
        positions_m,
        bottom_depths_m,
        where="mid",
        color=LIMIT_COLOR,
        linewidth=0.8,
        linestyle=DASHES,
        label="the models' bottom",
    )
    depth_axes.plot(
        positions_m,
        informed_depths_m,
        "o-",
        color=_VALUE,
        markersize=2.5,
        linewidth=0.8,
        label="informed to",
    )
    depth_axes.set_ylim(float(np.nanmax(bottom_depths_m)) * 1.05, 0.0)
    depth_axes.set_ylabel("Depth informed [m]", fontsize=TEXT_SIZE_PT)
    depth_axes.legend(
        fontsize=SMALL_TEXT_SIZE_PT,
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        ncol=2,
    )
    for axes, values, limit, label in (
        (fit_axes, normalized_rms, max_normalized_rms, "Normalized RMS"),
        (rhat_axes, rhats, max_rhat, "R-hat"),
    ):
        off = values > limit
        axes.plot(positions_m, values, "-", color=_VALUE, linewidth=0.8)
        axes.plot(positions_m[~off], values[~off], "o", color=_VALUE, markersize=2.5)
        axes.plot(positions_m[off], values[off], "o", color=_OFF, markersize=3)
        axes.axhline(limit, color=LIMIT_COLOR, linestyle=DASHES, linewidth=0.8)
        axes.set_ylabel(label, fontsize=TEXT_SIZE_PT)
    layer_axes.step(positions_m, layer_counts, where="mid", color=_VALUE, linewidth=0.9)
    layer_axes.plot(positions_m, layer_counts, "o", color=_VALUE, markersize=2.5)
    layer_axes.set_ylabel("Layers", fontsize=TEXT_SIZE_PT)
    layer_axes.yaxis.get_major_locator().set_params(integer=True)
    layer_axes.set_xlabel("Position [m]", fontsize=TEXT_SIZE_PT)
    for axes in panel_axes:
        axes.tick_params(labelsize=SMALL_TEXT_SIZE_PT)
        axes.grid(color=GRID_COLOR, linewidth=0.5)
        axes.set_axisbelow(True)
    return figure
