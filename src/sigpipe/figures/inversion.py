"""An inversion: the fit and the kept models of its result, one window's figure of it, its chains
and the kept models' marginals; the line's inversions at a glance."""

from collections.abc import Sequence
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
    CM,
    DISP_DPI,
    DOUBLE_COLUMN_CM,
    VELOCITY_LABELS,
    WATER_TABLE_COLOR,
    kind_title,
    soil_colors,
)
from sigpipe.objects.dispersion.dispersion import DispersionCurve, VelocityType, WaveType, mode_name
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType, soil_name
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.inversion.chains import depth_of
from sigpipe.objects.inversion.inversion import (
    MODEL_NAMES,
    InversionResult,
    KeptModels,
    ModelName,
    ShearVelocitySpread,
)


def plot_petro_window(
    observed: DispersionCurve, modelled: DispersionCurve | None, model: PetroModel
) -> Figure:
    """Left, the picked fundamental mode with its uncertainties and the curve the soil column
    `model` gives back (`modelled`, none when it gave none back); right, the column to scale:
    each layer in its soil's colour with its N value, the water table dashed."""
    figure = plt.figure(figsize=(DOUBLE_COLUMN_CM * CM, 10.0 * CM), dpi=DISP_DPI)
    grid = figure.add_gridspec(1, 2, width_ratios=(1.5, 0.7), wspace=0.3)
    fit_axes = figure.add_subplot(grid[0])
    column_axes = figure.add_subplot(grid[1])

    order = np.argsort(observed.frequencies)
    fit_axes.errorbar(
        np.asarray(observed.frequencies)[order],
        np.asarray(observed.velocities)[order],
        yerr=None if observed.velocity_stds is None else np.asarray(observed.velocity_stds)[order],
        fmt="o",
        color=_PICKED,
        markersize=1.8,
        elinewidth=0.4,
        capsize=0,
        label="picked, ± its uncertainty",
    )
    if modelled is not None:
        order = np.argsort(modelled.frequencies)
        fit_axes.plot(
            np.asarray(modelled.frequencies)[order],
            np.asarray(modelled.velocities)[order],
            color=_MODELLED,
            linestyle="--",
            linewidth=1.0,
            label="given back by the soil column",
        )
    fit_axes.set_xlabel("Frequency [Hz]", fontsize=_SMALL)
    fit_axes.set_ylabel("Phase velocity [m/s]", fontsize=_SMALL)
    fit_axes.set_title("Picked and modelled curve", fontsize=_SMALL + 1, loc="left")
    fit_axes.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=_SMALL - 1, frameon=False, ncol=2
    )

    thicknesses = model.thicknesses
    top_depths = np.concatenate(([0.0], np.cumsum(thicknesses)[:-1]))
    total = float(thicknesses.sum())
    names = [soil_name(soil) for soil in model.soils]
    colours = soil_colors(names)
    for top_depth, thickness, soil, name, coordination_number in zip(
        top_depths, thicknesses, model.soils, names, model.coordination_numbers, strict=True
    ):
        column_axes.add_patch(
            Rectangle(
                (0.0, top_depth),
                1.0,
                thickness,
                facecolor=colours[name],
                edgecolor="white",
                linewidth=1,
            )
        )
        if thickness >= 0.035 * total:
            column_axes.text(
                0.5,
                top_depth + thickness / 2,
                # A soil of its own properties named briefly: its name does not fit.
                f"{soil.value if isinstance(soil, SoilType) else 'own soil'} · N {coordination_number:g}",
                ha="center",
                va="center",
                fontsize=_SMALL - 1,
                color="#1a1a1a",
            )
    column_axes.axhline(
        model.water_table_depth, color=WATER_TABLE_COLOR, linestyle=(0, (4, 3)), linewidth=1.0
    )
    column_axes.text(
        0.98,
        model.water_table_depth,
        f"water table {model.water_table_depth:.1f} m",
        ha="right",
        va="bottom",
        fontsize=_SMALL - 1,
        color=WATER_TABLE_COLOR,
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.0},
    )
    column_axes.set_xlim(0.0, 1.0)
    column_axes.set_ylim(total, 0.0)
    column_axes.set_xticks([])
    column_axes.set_ylabel("Depth [m]", fontsize=_SMALL)
    column_axes.set_title("Soil column", fontsize=_SMALL + 1, loc="left")
    for axes in (fit_axes, column_axes):
        axes.tick_params(labelsize=_SMALL - 1)
    fit_axes.grid(color="#ecebe6", linewidth=0.5)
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


def _hdi_levels(density: np.ndarray, probabilities: tuple[float, ...]) -> list[float]:
    """Density thresholds whose enclosed area contains each given probability mass, then the
    density's peak: the bounds of the filled bands, increasing. A mass the peak's node holds on
    its own (a density narrower than the grid's cells, a few far samples stretching the grid) has
    the peak for threshold and no band: left out, as a threshold two masses share is given once."""
    flat = np.sort(density.ravel())[::-1]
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
    density = kde(np.vstack([mesh_x.ravel(), mesh_y.ravel()])).reshape(mesh_x.shape)
    levels = _hdi_levels(density, probabilities)
    return (mesh_x, mesh_y, density, levels) if len(levels) > 1 else None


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
        figsize=(3.2 * CM * name_count, 3.0 * CM * name_count),
        dpi=DISP_DPI,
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
                    mesh_x, mesh_y, density, levels = bands
                    panel_axes.contourf(mesh_x, mesh_y, density, levels=levels, cmap="Blues")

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
    Right: every kept model as a misfit-colored (greyscale) shear velocity step
    profile, plus the 5 named models, plus the ensemble's std band.
    """
    observed_curves = result.observed_curves
    models = {name: result.model(name) for name in MODEL_NAMES}
    max_depth = max(float(np.sum(model.thicknesses)) for model in models.values())
    kinds: list[tuple[WaveType, VelocityType]] = list(
        dict.fromkeys((curve.wave_type, curve.velocity_type) for curve in observed_curves)
    )

    figure, panel_axes = plt.subplots(
        1,
        len(kinds) + 1,
        figsize=(DOUBLE_COLUMN_CM * CM * (len(kinds) + 1) / 2, 12 * CM),
        dpi=DISP_DPI,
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
        if spread is not None and np.isfinite(spread.median_velocities).any():
            fit_axes.fill_between(
                observed_curve.frequencies,
                spread.low_velocities,
                spread.high_velocities,
                color="k",
                alpha=0.2,
                label=once(fit_axes, "10th-90th percentiles"),
                zorder=1,
            )
            fit_axes.plot(
                observed_curve.frequencies,
                spread.median_velocities,
                color="k",
                linewidth=0.2,
                linestyle="--",
                label=once(fit_axes, "50th percentile"),
                zorder=2,
            )

        # Observed data always renders behind the modeled markers below, so
        # it's never hidden by a model that fits closely on top of it.
        fit_axes.errorbar(
            observed_curve.frequencies,
            observed_curve.velocities,
            yerr=observed_curve.velocity_stds,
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
                modeled.frequencies,
                modeled.velocities,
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
    misfits = kept_models.misfits
    normalization = colors.LogNorm(
        vmin=max(float(np.min(misfits)), 1e-12), vmax=float(np.max(misfits))
    )
    worst_first = np.argsort(misfits)[::-1]  # best (lowest misfit) drawn last, on top
    for model_index in worst_first:
        interfaces, shear_velocities = kept_models.model(int(model_index))
        bottom = max(max_depth, float(interfaces[-1]) if interfaces.size else 0.0)
        depths = np.concatenate(([0.0], interfaces, [bottom]))
        stepped = np.append(shear_velocities, shear_velocities[-1])
        # where="pre": each layer's own Vs spans its own depth range (depths[i]
        # to depths[i+1]); where="post" would draw the *next* layer's Vs there
        # instead, collapsing the first layer to a zero-length point at depth 0.
        profile_axes.step(
            stepped,
            depths,
            where="pre",
            color=colormap(normalization(misfits[model_index])),
            linewidth=0.5,
        )

    for name, (color, label) in _MODEL_STYLE.items():
        model = models[name]
        depths = np.insert(model.depths, 0, 0.0)
        stepped = np.append(model.shear_velocities, model.shear_velocities[-1])
        profile_axes.step(stepped, depths, where="pre", color=color, label=label, linewidth=1)
        # The kept models' own spread at each depth, the ensemble's.
        shear_velocity_stds = model.shear_velocity_stds
        if name == "ensemble" and shear_velocity_stds is not None:
            stepped_stds = np.append(shear_velocity_stds, shear_velocity_stds[-1])
            profile_axes.step(
                stepped - stepped_stds,
                depths,
                where="pre",
                color=color,
                linewidth=1,
                linestyle="dotted",
                label="Standard deviation",
            )
            profile_axes.step(
                stepped + stepped_stds,
                depths,
                where="pre",
                color=color,
                linewidth=1,
                linestyle="dotted",
                label="_nolegend_",
            )

    profile_axes.set_ylim(max_depth, 0)
    profile_axes.set_xlabel("Shear wave velocity $v_{S}$ [m/s]")
    profile_axes.set_ylabel("Depth [m]")
    profile_axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2))

    figure.tight_layout()
    return figure


# The window figure's colours.
_PICKED = "#2a78d6"
_MODELLED = "#d63c3c"
_MODELLED_SOFT = (214 / 255, 60 / 255, 60 / 255, 0.2)
_PROFILE = "#2a78d6"
_PROFILE_SOFT = (42 / 255, 120 / 255, 214 / 255, 0.18)
_UNCERTAINTY = "#b23200"  # afmhot_r at 0.65, as U's section
_INTERFACES = "#653e9b"  # Purples at 0.8, as the interfaces' section
_INFORMED = "#d98a04"
_VEIL = (0.06, 0.06, 0.08, 0.06)
# Every kept model under the profile, in the saved figure only: grey, darker the better it fits.
_EXPLORED = "#8a8a8a"
# The chains' colours, in their order, and the prior bounds' grey.
_CHAIN_COLOURS = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
    "#e34948",
)
_LIMIT = "#898781"
# The line summary's colours: the values, those past their limit; its limits' grey is _LIMIT.
_VALUE = "#2a78d6"
_OFF = "#d63c3c"
_SMALL = 7


def plot_inversion_window(
    observed_curves: Sequence[DispersionCurve],
    modelled_curves: Sequence[DispersionCurve],
    curve_spreads: dict[int, tuple[np.ndarray, np.ndarray]],
    ensemble: VelocityModel,
    spread: ShearVelocitySpread,
    informed_depth: float | None,
    interfaces: tuple[float, ...] = (),
    interface_depth_step: float = 0.5,
    explored: KeptModels | None = None,
) -> Figure:
    """One window's inversion, the median of the ensemble alone.

    Left: the picked curves with their uncertainties, the median of the ensemble's curves
    (`modelled_curves`) and the kept models' 10-90 % at the picked frequencies (`curve_spreads`,
    their 10th and 90th percentiles by mode number). Middle: the median of the ensemble's shear
    velocities with the kept models' 10-90 % (`spread`'s, and their relative uncertainty
    U = (P90 - P10) / (2 P50)); right, U on the same depths, then where the kept models place
    interfaces (`interfaces`: the share of them per `interface_depth_step` m from the surface
    down). Below the depth informed (`informed_depth`, m; None: all of it), veiled.
    Every kept model (`explored`) under the profile, thin, grey, darker the better it fits, the
    best on top; the Vs axis framed on their 10-90 %.
    """
    depths, uncertainties = spread.depths, spread.uncertainties()
    low_shear_velocities = spread.low_shear_velocities
    high_shear_velocities = spread.high_shear_velocities
    bottom = float(depths[-1] + (depths[1] - depths[0]) / 2) if depths.size > 1 else 1.0
    figure = plt.figure(figsize=(DOUBLE_COLUMN_CM * CM, 11.5 * CM), dpi=DISP_DPI)
    # The curve, then the profile with U and the interfaces on its depths: room between the two
    # for the profile's depth axis.
    outer = figure.add_gridspec(1, 2, width_ratios=(1.3, 1.9), wspace=0.2)
    fit_axes = figure.add_subplot(outer[0])
    grid = outer[1].subgridspec(1, 3, width_ratios=(1.0, 0.45, 0.45), wspace=0.08)
    profile_axes = figure.add_subplot(grid[0])
    uncertainty_axes = figure.add_subplot(grid[1], sharey=profile_axes)
    interface_axes = figure.add_subplot(grid[2], sharey=profile_axes)
    small = 7

    # The curves: the models' band, the median of the ensemble's, the picks over them.
    for i, observed in enumerate(observed_curves):
        order = np.argsort(observed.frequencies)
        frequencies = np.asarray(observed.frequencies)[order]
        band = curve_spreads.get(observed.mode)
        if band is not None:
            fit_axes.fill_between(
                frequencies,
                band[0][order],
                band[1][order],
                color=_MODELLED_SOFT,
                linewidth=0,
                label="10-90 % of the models" if i == 0 else "_nolegend_",
                zorder=1,
            )
        fit_axes.errorbar(
            frequencies,
            np.asarray(observed.velocities)[order],
            yerr=None
            if observed.velocity_stds is None
            else np.asarray(observed.velocity_stds)[order],
            fmt="o",
            color=_PICKED,
            markersize=1.8,
            elinewidth=0.4,
            capsize=0,
            label="picked, ± its uncertainty" if i == 0 else "_nolegend_",
            zorder=2,
        )
    for i, modelled in enumerate(modelled_curves):
        order = np.argsort(modelled.frequencies)
        fit_axes.plot(
            np.asarray(modelled.frequencies)[order],
            np.asarray(modelled.velocities)[order],
            color=_MODELLED,
            linestyle="--",
            linewidth=1.0,
            label="median of the ensemble" if i == 0 else "_nolegend_",
            zorder=3,
        )
    fit_axes.set_xlabel("Frequency [Hz]", fontsize=small)
    velocity_type = observed_curves[0].velocity_type if observed_curves else "phase"
    fit_axes.set_ylabel(VELOCITY_LABELS[velocity_type], fontsize=small)  # a window's, of one kind
    fit_axes.set_title("Picked and modelled curve", fontsize=small + 1, loc="left")

    # The profile: the band, the median of the ensemble, what the data inform.
    profile_axes.fill_betweenx(
        depths,
        low_shear_velocities,
        high_shear_velocities,
        color=_PROFILE_SOFT,
        linewidth=0,
        label="10-90 % of the models",
    )
    if explored is not None:
        misfits = explored.misfits
        lines = []
        for index in range(misfits.size):
            boundaries, shear_velocities = explored.model(index)
            edges = np.concatenate(([0.0], boundaries, [max(bottom, *boundaries, 0.0)]))
            lines.append(
                np.column_stack(
                    (
                        np.repeat(shear_velocities, 2),
                        np.column_stack((edges[:-1], edges[1:])).ravel(),
                    )
                )
            )
        order = np.argsort(misfits)[::-1]  # the best drawn last, on top
        normalization = colors.LogNorm(
            vmin=max(float(np.min(misfits)), 1e-12),
            vmax=max(float(np.max(misfits)), float(np.min(misfits)) * 1.001, 1e-12),
        )
        colormap = plt.get_cmap("Greys_r")
        profile_axes.add_collection(
            LineCollection(
                [lines[i] for i in order],
                colors=[colormap(0.25 + 0.6 * float(normalization(misfits[i]))) for i in order],
                linewidths=0.3,
                zorder=0.8,  # over the grid, under the band and the median
            )
        )
        profile_axes.plot([], [], color=_EXPLORED, linewidth=0.8, label="each kept model")
        span = float(np.nanmax(high_shear_velocities) - np.nanmin(low_shear_velocities)) or 1.0
        profile_axes.set_xlim(
            float(np.nanmin(low_shear_velocities)) - 0.25 * span,
            float(np.nanmax(high_shear_velocities)) + 0.25 * span,
        )
    top_depths = np.concatenate(([0.0], np.cumsum(ensemble.thicknesses)[:-1]))
    profile_axes.step(
        ensemble.shear_velocities,
        top_depths,
        where="post",
        color=_PROFILE,
        linewidth=1.2,
        label="median of the ensemble",
        zorder=3,
    )
    uncertainty_axes.plot(
        100 * uncertainties, depths, color=_UNCERTAINTY, linewidth=1.0, label="uncertainty"
    )
    if interfaces:
        shares = 100 * np.asarray(interfaces)
        edges = np.arange(shares.size + 1) * interface_depth_step
        interface_axes.stairs(
            shares,
            edges,
            orientation="horizontal",
            color=_INTERFACES,
            linewidth=1.0,
            label="interfaces",
        )
    if informed_depth is not None and informed_depth < bottom:
        for axes in (profile_axes, uncertainty_axes, interface_axes):
            axes.axhspan(informed_depth, bottom, color=_VEIL, linewidth=0, zorder=0)
            axes.axhline(informed_depth, color=_INFORMED, linestyle="--", linewidth=0.8, zorder=4)
        profile_axes.text(
            0.98,
            informed_depth,
            f"informed to {informed_depth:g} m" if informed_depth > 0 else "not informed",
            transform=profile_axes.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=small - 1,
            color=_INFORMED,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.0},
            zorder=4,
        )
        profile_axes.fill_between([], [], color=_VEIL, label="not informed by the data")
    else:  # said too when the data inform all of it: no line drawn is no depth left out
        profile_axes.text(
            0.98,
            bottom,
            "informed to the whole model",
            transform=profile_axes.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=small - 1,
            color=_INFORMED,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.0},
            zorder=4,
        )
    profile_axes.set_ylim(bottom, 0)
    profile_axes.set_xlabel("Vs [m/s]", fontsize=small)
    profile_axes.set_ylabel("Depth [m]", fontsize=small)
    profile_axes.set_title("Vs profile", fontsize=small + 1, loc="left")
    uncertainty_axes.set_xlabel("Uncertainty [%]", fontsize=small)
    uncertainty_axes.set_xlim(0, max(10.0, float(np.nanmax(100 * uncertainties)) * 1.08))
    uncertainty_axes.tick_params(labelleft=False)
    interface_axes.set_xlabel("Interfaces [%]", fontsize=small)
    interface_axes.set_xlim(0, max(10.0, 100 * max(interfaces, default=0.0)) * 1.08)
    interface_axes.tick_params(labelleft=False)

    for axes in (fit_axes, profile_axes, uncertainty_axes, interface_axes):
        axes.tick_params(labelsize=small - 1)
        axes.grid(color="#ecebe6", linewidth=0.5)
        axes.set_axisbelow(True)
    figure.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.3)
    # Each legend centred under its plots: the curve's; the profile's, a column each: the profile,
    # its uncertainty and interfaces, the other medians, the best models.
    under = fit_axes.get_position().y0 - 0.12
    fit_axes.legend(
        loc="upper center",
        bbox_to_anchor=(fit_axes.get_position().x0 + fit_axes.get_position().width / 2, under),
        bbox_transform=figure.transFigure,
        fontsize=small - 1,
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
        fontsize=small - 1,
        frameon=False,
        ncol=3 if len(shown) > 5 else 2,
        columnspacing=1.2,
        handlelength=1.6,
    )
    return figure


def series_label(name: str) -> str:
    """A series's label: Vs at 2.5 m [m/s], Vs1 [m/s], H1 [m], Layers, Noise factor."""
    if name.startswith("vs@"):
        return f"Vs at {depth_of(name):g} m [m/s]"
    if name.startswith("vs"):
        return f"Vs{name.removeprefix('vs')} [m/s]"
    if name.startswith("thick"):
        return f"H{name.removeprefix('thick')} [m]"
    return {"layers": "Layers", "noise": "Noise factor"}.get(name, name)


def plot_chains(traces: dict[str, np.ndarray], priors: dict[str, tuple[float, float]]) -> Figure:
    """Each chain's saved samples of each parameter along the run: a panel a parameter
    (`traces`, by its label: chains x samples), each chain in its colour (chains that agree
    overlap, a stuck chain stays flat), its prior's bounds dashed where in view (`priors`, by
    label)."""
    labels = list(traces)
    columns = 2 if len(labels) > 1 else 1
    rows = max(1, -(-len(labels) // columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(DOUBLE_COLUMN_CM * CM, (3.4 * rows + 1.4) * CM),
        dpi=DISP_DPI,
        squeeze=False,
    )
    small = 7
    chain_count = max((chains.shape[0] for chains in traces.values()), default=0)
    for panel_axes, label in zip(axes.flat, labels, strict=False):
        chains = np.asarray(traces[label])
        samples = np.arange(chains.shape[1])
        for chain_index, chain in enumerate(chains):
            colour = _CHAIN_COLOURS[chain_index % len(_CHAIN_COLOURS)]
            panel_axes.plot(samples, chain, color=colour, linewidth=0.5, alpha=0.85)
        low, high = float(np.nanmin(chains)), float(np.nanmax(chains))
        pad = (high - low) * 0.06 or abs(high) * 0.05 or 1.0
        panel_axes.set_ylim(low - pad, high + pad)
        panel_axes.set_xlim(0, max(1, chains.shape[1] - 1))
        for bound in priors.get(label, ()):
            panel_axes.axhline(bound, color=_LIMIT, linestyle=(0, (4, 3)), linewidth=0.8)
        panel_axes.set_title(label, fontsize=small, loc="left")
        panel_axes.yaxis.set_major_locator(MaxNLocator(3))
        panel_axes.tick_params(labelsize=small - 1)
        panel_axes.grid(color="#ecebe6", linewidth=0.5)
        panel_axes.set_axisbelow(True)
    for panel_axes in axes.flat[len(labels) :]:
        panel_axes.set_visible(False)
    # The saved sample under each column's lowest panel drawn.
    for column in range(columns):
        drawn = [axes[row, column] for row in range(rows) if axes[row, column].get_visible()]
        if drawn:
            drawn[-1].set_xlabel("Saved sample", fontsize=small)
    handles = [
        Line2D(
            [],
            [],
            color=_CHAIN_COLOURS[chain_index % len(_CHAIN_COLOURS)],
            label=f"chain {chain_index + 1}",
        )
        for chain_index in range(chain_count)
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=max(1, chain_count),
        fontsize=small - 1,
        frameon=False,
    )
    figure.tight_layout(rect=(0, 0.9 * CM / figure.get_figheight(), 1, 1), h_pad=0.8)
    return figure


def line_summary_figure(
    positions: np.ndarray,
    informed_depths: np.ndarray,
    bottom_depths: np.ndarray,
    misfits: np.ndarray,
    rhats: np.ndarray,
    layer_counts: np.ndarray,
    *,
    max_misfit: float,
    max_rhat: float,
) -> Figure:
    """The line's inversions at a glance, a value per window along the line (`positions`,
    increasing; NaN where a window has none): the depth the data inform (`informed_depths`, its
    models' bottom, `bottom_depths`, beside it), the RMS misfit of the median of the ensemble
    (`misfits`; `max_misfit` dashed), the largest split R-hat of Vs at the depths watched
    (`rhats`; `max_rhat` dashed), and the layered median's number of layers (`layer_counts`); a
    value past its limit in red."""
    figure, panel_axes = plt.subplots(
        4,
        1,
        figsize=(DOUBLE_COLUMN_CM * CM, 16.0 * CM),
        dpi=DISP_DPI,
        sharex=True,
        layout="constrained",
    )
    depth_axes, misfit_axes, rhat_axes, layer_axes = panel_axes
    depth_axes.step(
        positions,
        bottom_depths,
        where="mid",
        color=_LIMIT,
        linewidth=0.8,
        linestyle=(0, (4, 3)),
        label="the models' bottom",
    )
    depth_axes.plot(
        positions,
        informed_depths,
        "o-",
        color=_VALUE,
        markersize=2.5,
        linewidth=0.8,
        label="informed to",
    )
    depth_axes.set_ylim(float(np.nanmax(bottom_depths)) * 1.05, 0.0)
    depth_axes.set_ylabel("Depth informed [m]", fontsize=_SMALL)
    depth_axes.legend(
        fontsize=_SMALL - 1, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2
    )
    for axes, values, limit, label in (
        (misfit_axes, misfits, max_misfit, "Misfit (RMS)"),
        (rhat_axes, rhats, max_rhat, "R-hat"),
    ):
        off = values > limit
        axes.plot(positions, values, "-", color=_VALUE, linewidth=0.8)
        axes.plot(positions[~off], values[~off], "o", color=_VALUE, markersize=2.5)
        axes.plot(positions[off], values[off], "o", color=_OFF, markersize=3)
        axes.axhline(limit, color=_LIMIT, linestyle=(0, (4, 3)), linewidth=0.8)
        axes.set_ylabel(label, fontsize=_SMALL)
    layer_axes.step(positions, layer_counts, where="mid", color=_VALUE, linewidth=0.9)
    layer_axes.plot(positions, layer_counts, "o", color=_VALUE, markersize=2.5)
    layer_axes.set_ylabel("Layers", fontsize=_SMALL)
    layer_axes.yaxis.get_major_locator().set_params(integer=True)
    layer_axes.set_xlabel("Position [m]", fontsize=_SMALL)
    for axes in panel_axes:
        axes.tick_params(labelsize=_SMALL - 1)
        axes.grid(color="#ecebe6", linewidth=0.5)
        axes.set_axisbelow(True)
    return figure
