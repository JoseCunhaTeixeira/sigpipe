from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from sigpipe.dataio.plot_config import (
    CM,
    DISP_DPI,
    HEIGHT_CM,
    SINGLE_COLUMN_CM,
    VELOCITY_LABELS,
)
from sigpipe.objects.dispersion import (
    DispersionCurve,
    DispersionSection,
    mode_name,
    of_one,
    of_one_kind,
)


def plot_dispersion_curves_section(pseudo_section: DispersionSection) -> Figure:
    """
    Velocity pseudo-section, built directly from dispersion curves (no inversion).

    X-axis: position [m]
    Y-axis: frequency [Hz]
    Color: phase/group velocity [m/s]
    """
    grid = pseudo_section.to_grid()
    fig, ax = plt.subplots(
        figsize=(SINGLE_COLUMN_CM * CM, HEIGHT_CM * CM),
        dpi=DISP_DPI,
    )
    pcm = ax.pcolormesh(
        grid.positions,
        grid.frequencies,
        grid.phase_velocities_by_frequency.T,
        shading="nearest",
        cmap="viridis",
    )

    ax.set_xlim(grid.positions[0], grid.positions[-1])

    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label(VELOCITY_LABELS["phase"])

    ax.set_xlabel("Position [m]")
    ax.set_ylabel("Frequency [Hz]")
    fig.tight_layout()

    return fig


def pseudo_section_comparison_grids(
    observed: DispersionSection,
    predicted: DispersionSection,
    along: Literal["frequency", "wavelength"] = "frequency",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the (positions, ys, obs_grid, pred_grid, residual) grids underlying
    a pseudo-section comparison, with no plotting -- for a JSON API and the
    figures a run saves (sigpipe.dataio.inversion.line.save_comparison_figures).

    `observed` and `predicted` must cover the same positions (one curve per
    position in each), of one wave, velocity type and mode. ys are frequencies, or with
    along="wavelength" wavelengths (each curve's velocity over its frequency),
    as many either way. obs_grid/pred_grid/residual have shape
    (n_positions, n_f). residual is (pred-obs)/pred*100.
    """
    of_one_kind("A comparison's sections", (observed, predicted))
    of_one(
        "A comparison's sections",
        "mode",
        (
            mode_name(observed.wave_type, observed.mode),
            mode_name(predicted.wave_type, predicted.mode),
        ),
    )
    positions = observed.positions
    if positions.shape != predicted.positions.shape or not np.allclose(
        positions, predicted.positions
    ):
        raise ValueError("observed and predicted sections must cover the same positions")

    f_min = min(
        min(float(dc.frequencies.min()) for dc in observed.curves),
        min(float(dc.frequencies.min()) for dc in predicted.curves),
    )
    f_max = max(
        max(float(dc.frequencies.max()) for dc in observed.curves),
        max(float(dc.frequencies.max()) for dc in predicted.curves),
    )
    n_f = round(f_max - f_min) + 1

    def along_curve(dc: DispersionCurve) -> tuple[np.ndarray, np.ndarray]:
        """The curve's abscissae along the axis, increasing, and its velocities with them."""
        xs = dc.frequencies if along == "frequency" else dc.velocities / dc.frequencies
        order = np.argsort(xs)
        return xs[order], dc.velocities[order]

    curves = [along_curve(dc) for dc in (*observed.curves, *predicted.curves)]
    ys = np.linspace(
        min(float(xs.min()) for xs, _ in curves),
        max(float(xs.max()) for xs, _ in curves),
        n_f,
    )

    pred_by_x = {float(dc.acquisition.xmid): dc for dc in predicted.curves}

    obs_grid = np.full((len(positions), n_f), np.nan, dtype=np.float32)
    pred_grid = np.full((len(positions), n_f), np.nan, dtype=np.float32)
    for i, obs_curve in enumerate(observed.curves):
        xs, vs = along_curve(obs_curve)
        mask = (ys >= xs.min()) & (ys <= xs.max())
        obs_grid[i, mask] = np.interp(ys[mask], xs, vs)

        xs, vs = along_curve(pred_by_x[float(obs_curve.acquisition.xmid)])
        mask_p = (ys >= xs.min()) & (ys <= xs.max())
        pred_grid[i, mask_p] = np.interp(ys[mask_p], xs, vs)

    if np.all(np.isnan(obs_grid)) or np.all(np.isnan(pred_grid)):
        residual = np.full_like(obs_grid, np.nan)
    else:
        residual = (pred_grid - obs_grid) / pred_grid * 100

    return positions, ys, obs_grid, pred_grid, residual
