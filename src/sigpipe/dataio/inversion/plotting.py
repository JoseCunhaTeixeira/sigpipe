import warnings
from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde

from sigpipe.algorithms.forward.dispersion import mode_curve
from sigpipe.algorithms.inversion.measuring import ShearVelocitySpread
from sigpipe.base.inversion import InversionResult, LayeredSamples
from sigpipe.dataio.plot_config import (
    CM,
    DISP_DPI,
    DOUBLE_COLUMN_CM,
    VELOCITY_LABELS,
    kind_title,
)
from sigpipe.objects.dispersion import DispersionCurve, VelocityType, WaveType, mode_name
from sigpipe.objects.velocity_model import VelocityModel

_MODEL_STYLE: dict[str, tuple[str, str]] = {
    "best": ("tab:green", "Best layered model"),
    "smooth_best": ("green", "Smooth best layered model"),
    "median": ("orange", "Median layered model"),
    "smooth_median": ("tab:orange", "Smooth median layered model"),
    "ensemble": ("tab:red", "Median ensemble model"),
}


def _hdi_levels(density: np.ndarray, probs: tuple[float, ...]) -> list[float]:
    """Density thresholds whose enclosed area contains each given probability mass, then the
    density's peak: the bounds of the filled bands, increasing. A mass the peak's node holds on
    its own (a density narrower than the grid's cells, a few far samples stretching the grid) has
    the peak for threshold and no band: left out, as a threshold two masses share is given once."""
    flat = np.sort(density.ravel())[::-1]
    cumulative = np.cumsum(flat)
    cumulative /= cumulative[-1]
    peak = flat[0]
    levels = {flat[min(int(np.searchsorted(cumulative, p)), len(flat) - 1)] for p in probs}
    return [*sorted(level for level in levels if level < peak), peak]


def _density_bands(
    x: np.ndarray, y: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray, probs: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]] | None:
    """The 2D KDE of samples (x, y) on the grid, with its bands' bounds (_hdi_levels); None
    without a density (two values that move together) or a band to fill."""
    try:
        kde = gaussian_kde(np.vstack([x, y]))
    except np.linalg.LinAlgError:
        return None
    X, Y = np.meshgrid(grid_x, grid_y)
    density = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    levels = _hdi_levels(density, probs)
    return (X, Y, density, levels) if len(levels) > 1 else None


def plot_posterior_marginals(
    samples: dict[str, np.ndarray],
    *,
    hdi_probs: tuple[float, ...] = (0.3, 0.6, 0.9),
    n_grid: int = 80,
    textsize: float = 9,
) -> Figure:
    """
    Corner plot of posterior samples.

    Diagonal: 1D KDE marginal for each parameter.
    Lower triangle: 2D KDE with highest-density-interval contours (hdi_probs); a pair whose peak's
    node holds every mass asked, no band to fill, its samples.
    """
    names = list(samples.keys())
    n = len(names)
    # A name's unit under it: long names side by side do not run into each other.
    labels = {name: name.replace(" [", "\n[") for name in names}

    fig, axs = plt.subplots(n, n, figsize=(3.2 * CM * n, 3.0 * CM * n), dpi=DISP_DPI, squeeze=False)

    grids_1d = {
        name: np.linspace(values.min(), values.max(), n_grid) for name, values in samples.items()
    }

    for i, name_i in enumerate(names):
        for j, name_j in enumerate(names):
            ax = axs[i, j]

            if j > i:
                ax.axis("off")
                continue

            # Values without a density (two that move together, as the Vs at two depths one
            # layer spans), or whose density has no band to fill: the samples themselves.
            if i == j:
                try:
                    kde = gaussian_kde(samples[name_i])
                except np.linalg.LinAlgError:
                    ax.hist(samples[name_i], bins=n_grid // 4, color="tab:blue")
                else:
                    xs = grids_1d[name_i]
                    ax.plot(xs, kde(xs), color="tab:blue", linewidth=1)
                ax.set_yticks([])
            else:
                x, y = samples[name_j], samples[name_i]
                bands = _density_bands(x, y, grids_1d[name_j], grids_1d[name_i], hdi_probs)
                if bands is None:
                    ax.scatter(x, y, s=2, color="tab:blue")
                else:
                    X, Y, density, levels = bands
                    ax.contourf(X, Y, density, levels=levels, cmap="Blues")

            # Three ticks an axis, whole numbers for a count of layers.
            ax.xaxis.set_major_locator(MaxNLocator(3, integer=name_j == "Layers"))
            if i != j:
                ax.yaxis.set_major_locator(MaxNLocator(3, integer=name_i == "Layers"))
            ax.tick_params(labelsize=textsize - 1)
            if i == n - 1:
                ax.set_xlabel(labels[name_j], fontsize=textsize)
                for tick in ax.get_xticklabels():
                    tick.set_rotation(30)
                    tick.set_horizontalalignment("right")
            else:
                ax.set_xticklabels([])

            if j == 0 and i != 0:
                ax.set_ylabel(labels[name_i], fontsize=textsize)
            elif j == 0:
                ax.set_ylabel("Density", fontsize=textsize)
            if j != 0:
                ax.set_yticklabels([])

    fig.align_labels()
    fig.tight_layout()
    return fig


def plot_density_curves(
    result: InversionResult, observed_curves: Sequence[DispersionCurve]
) -> Figure:
    """
    Dispersion fit (a panel per wave and velocity type the curves hold, in their order, titled by
    it) and sampled-models cloud (right) for one inversion run.

    Fit: each observed curve (`observed_curves`, those `result` inverted, in their order), named
    by its mode, the kept models' percentile band of its curve, and all 5 named models (best,
    smooth_best, median, smooth_median, ensemble), each forward-modeled on its own columns at the
    observed frequencies.
    Right: every sampled model as a misfit-colored (greyscale) shear velocity step
    profile, plus the 5 named models, plus the smooth median's std band.
    """
    models = {name: getattr(result, name) for name in _MODEL_STYLE}
    max_depth = max(float(np.sum(model.thicknesses)) for model in models.values())
    kinds: list[tuple[WaveType, VelocityType]] = list(
        dict.fromkeys((curve.wave_type, curve.velocity_type) for curve in observed_curves)
    )

    fig, axes = plt.subplots(
        1,
        len(kinds) + 1,
        figsize=(DOUBLE_COLUMN_CM * CM * (len(kinds) + 1) / 2, 12 * CM),
        dpi=DISP_DPI,
        squeeze=False,
    )
    *fit_axes, ax_profiles = axes[0]
    panels = dict(zip(kinds, fit_axes, strict=True))

    labeled: set[tuple[Axes, str]] = set()

    def once(ax: Axes, text: str) -> str:
        """`text` the first time panel `ax` draws it, then no legend entry."""
        if (ax, text) in labeled:
            return "_nolegend_"
        labeled.add((ax, text))
        return text

    for observed_curve, predicted in zip(observed_curves, result.predicted_velocities, strict=True):
        ax_fit = panels[observed_curve.wave_type, observed_curve.velocity_type]
        if np.isfinite(predicted).any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # a frequency no model reaches
                p10, p50, p90 = np.nanpercentile(predicted, (10, 50, 90), axis=0)
            ax_fit.fill_between(
                observed_curve.frequencies,
                p10,
                p90,
                color="k",
                alpha=0.2,
                label=once(ax_fit, "10th-90th percentiles"),
                zorder=1,
            )
            ax_fit.plot(
                observed_curve.frequencies,
                p50,
                color="k",
                linewidth=0.2,
                linestyle="--",
                label=once(ax_fit, "50th percentile"),
                zorder=2,
            )

        # Observed data always renders behind the modeled markers below, so
        # it's never hidden by a model that fits closely on top of it.
        ax_fit.errorbar(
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
            modeled = mode_curve(
                models[name],
                observed_curve.frequencies,
                wave_type=observed_curve.wave_type,
                velocity_type=observed_curve.velocity_type,
                mode=observed_curve.mode,
            )
            if modeled is None:
                continue
            ax_fit.plot(
                modeled.frequencies,
                modeled.velocities,
                "o",
                color=color,
                markersize=1.5,
                label=once(ax_fit, model_label),
                zorder=3,
            )

    for (wave_type, velocity_type), ax_fit in panels.items():
        ax_fit.set_title(kind_title(wave_type, velocity_type))
        ax_fit.set_xlabel("Frequency [Hz]")
        ax_fit.set_ylabel(VELOCITY_LABELS[velocity_type])
        ax_fit.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2))

    cmap = plt.get_cmap("Greys_r")
    norm = colors.LogNorm(
        vmin=max(float(np.min(result.misfits)), 1e-12), vmax=float(np.max(result.misfits))
    )
    worst_first = np.argsort(result.misfits)[::-1]  # best (lowest misfit) drawn last, on top
    for s in worst_first if result.profiles is not None else ():
        interfaces, shear_velocities = result.profiles.model(int(s))  # pyright: ignore[reportOptionalMemberAccess]
        bottom = max(max_depth, float(interfaces[-1]) if interfaces.size else 0.0)
        depths = np.concatenate(([0.0], interfaces, [bottom]))
        stepped = np.append(shear_velocities, shear_velocities[-1])
        # where="pre": each layer's own Vs spans its own depth range (depths[i]
        # to depths[i+1]); where="post" would draw the *next* layer's Vs there
        # instead, collapsing the first layer to a zero-length point at depth 0.
        ax_profiles.step(
            stepped, depths, where="pre", color=cmap(norm(result.misfits[s])), linewidth=0.5
        )

    for name, (color, label) in _MODEL_STYLE.items():
        model = models[name]
        depths = np.insert(model.depths, 0, 0.0)
        stepped = np.append(model.shear_velocities, model.shear_velocities[-1])
        ax_profiles.step(stepped, depths, where="pre", color=color, label=label, linewidth=1)
        # The kept models' own spread at each depth, the ensemble's.
        stds = model.shear_velocity_stds
        if name == "ensemble" and stds is not None:
            stepped_stds = np.append(stds, stds[-1])
            ax_profiles.step(
                stepped - stepped_stds,
                depths,
                where="pre",
                color=color,
                linewidth=1,
                linestyle="dotted",
                label="Standard deviation",
            )
            ax_profiles.step(
                stepped + stepped_stds,
                depths,
                where="pre",
                color=color,
                linewidth=1,
                linestyle="dotted",
                label="_nolegend_",
            )

    ax_profiles.set_ylim(max_depth, 0)
    ax_profiles.set_xlabel("Shear wave velocity $v_{S}$ [m/s]")
    ax_profiles.set_ylabel("Depth [m]")
    ax_profiles.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2))

    fig.tight_layout()
    return fig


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


def plot_inversion_window(
    observed_curves: Sequence[DispersionCurve],
    modelled_curves: Sequence[DispersionCurve],
    curve_spreads: dict[int, tuple[np.ndarray, np.ndarray]],
    ensemble: VelocityModel,
    spread: ShearVelocitySpread,
    informed_depth: float | None,
    interfaces: tuple[float, ...] = (),
    interface_depth_step: float = 0.5,
    explored: tuple[LayeredSamples, np.ndarray] | None = None,
) -> Figure:
    """One window's inversion, the median of the ensemble alone.

    Left: the picked curves with their uncertainties, the median of the ensemble's curves
    (`modelled_curves`) and the kept models' 10-90 % at the picked frequencies (`curve_spreads`,
    their 10th and 90th percentiles by mode number). Middle: the median of the ensemble's shear
    velocities with the kept models' 10-90 % (`spread`'s, and their relative uncertainty
    U = (P90 - P10) / (2 P50)); right, U on the same depths, then where the kept models place
    interfaces (`interfaces`: the share of them per `interface_depth_step` m from the surface
    down). Below the depth informed (`informed_depth`, m; None: all of it), veiled.
    Every kept model (`explored`: the models and their misfits) under the profile, thin, grey,
    darker the better it fits, the best on top; the Vs axis framed on their 10-90 %.
    """
    depths, uncertainties = spread.depths, spread.uncertainties()
    low, high = spread.low_shear_velocities, spread.high_shear_velocities
    bottom = float(depths[-1] + (depths[1] - depths[0]) / 2) if depths.size > 1 else 1.0
    fig = plt.figure(figsize=(DOUBLE_COLUMN_CM * CM, 11.5 * CM), dpi=DISP_DPI)
    # The curve, then the profile with U and the interfaces on its depths: room between the two
    # for the profile's depth axis.
    outer = fig.add_gridspec(1, 2, width_ratios=(1.3, 1.9), wspace=0.2)
    ax_fit = fig.add_subplot(outer[0])
    grid = outer[1].subgridspec(1, 3, width_ratios=(1.0, 0.45, 0.45), wspace=0.08)
    ax_profile = fig.add_subplot(grid[0])
    ax_u = fig.add_subplot(grid[1], sharey=ax_profile)
    ax_i = fig.add_subplot(grid[2], sharey=ax_profile)
    small = 7

    # The curves: the models' band, the median of the ensemble's, the picks over them.
    for i, observed in enumerate(observed_curves):
        order = np.argsort(observed.frequencies)
        fs = np.asarray(observed.frequencies)[order]
        band = curve_spreads.get(observed.mode)
        if band is not None:
            ax_fit.fill_between(
                fs,
                band[0][order],
                band[1][order],
                color=_MODELLED_SOFT,
                linewidth=0,
                label="10-90 % of the models" if i == 0 else "_nolegend_",
                zorder=1,
            )
        ax_fit.errorbar(
            fs,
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
        ax_fit.plot(
            np.asarray(modelled.frequencies)[order],
            np.asarray(modelled.velocities)[order],
            color=_MODELLED,
            linestyle="--",
            linewidth=1.0,
            label="median of the ensemble" if i == 0 else "_nolegend_",
            zorder=3,
        )
    ax_fit.set_xlabel("Frequency [Hz]", fontsize=small)
    velocity_type = observed_curves[0].velocity_type if observed_curves else "phase"
    ax_fit.set_ylabel(VELOCITY_LABELS[velocity_type], fontsize=small)  # a window's, of one kind
    ax_fit.set_title("Picked and modelled curve", fontsize=small + 1, loc="left")

    # The profile: the band, the median of the ensemble, what the data inform.
    ax_profile.fill_betweenx(
        depths, low, high, color=_PROFILE_SOFT, linewidth=0, label="10-90 % of the models"
    )
    if explored is not None:
        profiles, misfits = explored
        lines = []
        for index in range(profiles.vs.shape[0]):
            boundaries, shear_velocities = profiles.model(index)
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
        fit = colors.LogNorm(
            vmin=max(float(np.min(misfits)), 1e-12),
            vmax=max(float(np.max(misfits)), float(np.min(misfits)) * 1.001, 1e-12),
        )
        greys = plt.get_cmap("Greys_r")
        ax_profile.add_collection(
            LineCollection(
                [lines[i] for i in order],
                colors=[greys(0.25 + 0.6 * float(fit(misfits[i]))) for i in order],
                linewidths=0.3,
                zorder=0.8,  # over the grid, under the band and the median
            )
        )
        ax_profile.plot([], [], color=_EXPLORED, linewidth=0.8, label="each kept model")
        span = float(np.nanmax(high) - np.nanmin(low)) or 1.0
        ax_profile.set_xlim(
            float(np.nanmin(low)) - 0.25 * span, float(np.nanmax(high)) + 0.25 * span
        )
    top_depths = np.concatenate(([0.0], np.cumsum(ensemble.thicknesses)[:-1]))
    ax_profile.step(
        ensemble.shear_velocities,
        top_depths,
        where="post",
        color=_PROFILE,
        linewidth=1.2,
        label="median of the ensemble",
        zorder=3,
    )
    ax_u.plot(100 * uncertainties, depths, color=_UNCERTAINTY, linewidth=1.0, label="uncertainty")
    if interfaces:
        shares = 100 * np.asarray(interfaces)
        edges = np.arange(shares.size + 1) * interface_depth_step
        ax_i.stairs(
            shares,
            edges,
            orientation="horizontal",
            color=_INTERFACES,
            linewidth=1.0,
            label="interfaces",
        )
    if informed_depth is not None and informed_depth < bottom:
        for ax in (ax_profile, ax_u, ax_i):
            ax.axhspan(informed_depth, bottom, color=_VEIL, linewidth=0, zorder=0)
            ax.axhline(informed_depth, color=_INFORMED, linestyle="--", linewidth=0.8, zorder=4)
        ax_profile.text(
            0.98,
            informed_depth,
            f"informed to {informed_depth:g} m" if informed_depth > 0 else "not informed",
            transform=ax_profile.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=small - 1,
            color=_INFORMED,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.0},
            zorder=4,
        )
        ax_profile.fill_between([], [], color=_VEIL, label="not informed by the data")
    else:  # said too when the data inform all of it: no line drawn is no depth left out
        ax_profile.text(
            0.98,
            bottom,
            "informed to the whole model",
            transform=ax_profile.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=small - 1,
            color=_INFORMED,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.0},
            zorder=4,
        )
    ax_profile.set_ylim(bottom, 0)
    ax_profile.set_xlabel("Vs [m/s]", fontsize=small)
    ax_profile.set_ylabel("Depth [m]", fontsize=small)
    ax_profile.set_title("Vs profile", fontsize=small + 1, loc="left")
    ax_u.set_xlabel("Uncertainty [%]", fontsize=small)
    ax_u.set_xlim(0, max(10.0, float(np.nanmax(100 * uncertainties)) * 1.08))
    ax_u.tick_params(labelleft=False)
    ax_i.set_xlabel("Interfaces [%]", fontsize=small)
    ax_i.set_xlim(0, max(10.0, 100 * max(interfaces, default=0.0)) * 1.08)
    ax_i.tick_params(labelleft=False)

    for ax in (ax_fit, ax_profile, ax_u, ax_i):
        ax.tick_params(labelsize=small - 1)
        ax.grid(color="#ecebe6", linewidth=0.5)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.3)
    # Each legend centred under its plots: the curve's; the profile's, a column each: the profile,
    # its uncertainty and interfaces, the other medians, the best models.
    under = ax_fit.get_position().y0 - 0.12
    ax_fit.legend(
        loc="upper center",
        bbox_to_anchor=(ax_fit.get_position().x0 + ax_fit.get_position().width / 2, under),
        bbox_transform=fig.transFigure,
        fontsize=small - 1,
        frameon=False,
        ncol=2,
    )
    found: dict[str, Any] = {}
    for ax in (ax_profile, ax_u, ax_i):
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            found[label] = handle
    first = ["each kept model", "10-90 % of the models", "median of the ensemble"]
    order = [*first, "not informed by the data", "uncertainty", "interfaces"]
    shown = [label for label in order if label in found]
    fig.legend(
        [found[label] for label in shown],
        shown,
        loc="upper center",
        bbox_to_anchor=((ax_profile.get_position().x0 + ax_i.get_position().x1) / 2, under),
        fontsize=small - 1,
        frameon=False,
        ncol=3 if len(shown) > 5 else 2,
        columnspacing=1.2,
        handlelength=1.6,
    )
    return fig


def plot_chains(traces: dict[str, np.ndarray], priors: dict[str, tuple[float, float]]) -> Figure:
    """Each chain's saved samples of each parameter along the run: a panel a parameter
    (`traces`, by its label: chains x samples), each chain in its colour (chains that agree
    overlap, a stuck chain stays flat), its prior's bounds dashed where in view (`priors`, by
    label)."""
    labels = list(traces)
    columns = 2 if len(labels) > 1 else 1
    rows = max(1, -(-len(labels) // columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(DOUBLE_COLUMN_CM * CM, (3.4 * rows + 1.4) * CM),
        dpi=DISP_DPI,
        squeeze=False,
    )
    small = 7
    n_chains = max((chains.shape[0] for chains in traces.values()), default=0)
    for ax, label in zip(axes.flat, labels, strict=False):
        chains = np.asarray(traces[label])
        samples = np.arange(chains.shape[1])
        for c, chain in enumerate(chains):
            colour = _CHAIN_COLOURS[c % len(_CHAIN_COLOURS)]
            ax.plot(samples, chain, color=colour, linewidth=0.5, alpha=0.85)
        low, high = float(np.nanmin(chains)), float(np.nanmax(chains))
        pad = (high - low) * 0.06 or abs(high) * 0.05 or 1.0
        ax.set_ylim(low - pad, high + pad)
        ax.set_xlim(0, max(1, chains.shape[1] - 1))
        for bound in priors.get(label, ()):
            ax.axhline(bound, color=_LIMIT, linestyle=(0, (4, 3)), linewidth=0.8)
        ax.set_title(label, fontsize=small, loc="left")
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(labelsize=small - 1)
        ax.grid(color="#ecebe6", linewidth=0.5)
        ax.set_axisbelow(True)
    for ax in axes.flat[len(labels) :]:
        ax.set_visible(False)
    # The saved sample under each column's lowest panel drawn.
    for column in range(columns):
        drawn = [axes[row, column] for row in range(rows) if axes[row, column].get_visible()]
        if drawn:
            drawn[-1].set_xlabel("Saved sample", fontsize=small)
    handles = [
        Line2D([], [], color=_CHAIN_COLOURS[c % len(_CHAIN_COLOURS)], label=f"chain {c + 1}")
        for c in range(n_chains)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=max(1, n_chains),
        fontsize=small - 1,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.9 * CM / fig.get_figheight(), 1, 1), h_pad=0.8)
    return fig
