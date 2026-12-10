"""Dispersion: an image by frequency and velocity with the curves picked and modeled over it, curves
alone, and a line's curves as a pseudo-section."""

from enum import StrEnum

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure

from sigpipe.figures.sections import SectionPanel, plot_sections
from sigpipe.figures.style import (
    DISPLAY_DPI,
    HEIGHT_M,
    INCHES_PER_M,
    SINGLE_COLUMN_M,
    VELOCITY_LABELS,
)
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    DispersionCurves,
    DispersionImage,
    mode_name,
)
from sigpipe.objects.dispersion.sections import ComparisonGrids, PseudoSection


class FrequencyUnit(StrEnum):
    """What a frequency axis counts in: Hz, kHz, or frequency times a thickness (kHz.mm)."""

    HZ = "Hz"
    KHZ = "kHz"
    KHZMM = "kH.mm"


def plot_dispersion_image(
    dispersion_image: DispersionImage,
    *,
    picked_curves: DispersionCurves | None = None,
    modeled_curves: DispersionCurves | None = None,
    full_modeled_curves: DispersionCurves | None = None,
    thickness_m: float | None = None,
    min_wavelength_m: float | None = None,
    max_wavelength_m: float | None = None,
    normalize: bool = False,
    show_colorbar: bool = False,
    show_legend: bool = False,
    show_errorbars: bool = False,
    frequency_unit: FrequencyUnit = FrequencyUnit.HZ,
) -> Figure:
    """
    Plot a frequency-velocity dispersion image on a figure of its own, as
    draw_dispersion_image draws it.
    """
    figure, axes = plt.subplots(
        figsize=(SINGLE_COLUMN_M * INCHES_PER_M, HEIGHT_M * INCHES_PER_M),
        dpi=DISPLAY_DPI,
    )
    mesh = draw_dispersion_image(
        axes,
        dispersion_image,
        picked_curves=picked_curves,
        modeled_curves=modeled_curves,
        full_modeled_curves=full_modeled_curves,
        thickness_m=thickness_m,
        min_wavelength_m=min_wavelength_m,
        max_wavelength_m=max_wavelength_m,
        normalize=normalize,
        show_legend=show_legend,
        show_errorbars=show_errorbars,
        frequency_unit=frequency_unit,
    )
    if show_colorbar:
        figure.colorbar(mesh, ax=axes, pad=0.02, aspect=40)
    figure.tight_layout()
    return figure


def draw_dispersion_image(
    axes: Axes,
    dispersion_image: DispersionImage,
    *,
    picked_curves: DispersionCurves | None = None,
    modeled_curves: DispersionCurves | None = None,
    full_modeled_curves: DispersionCurves | None = None,
    thickness_m: float | None = None,
    min_wavelength_m: float | None = None,
    max_wavelength_m: float | None = None,
    normalize: bool = False,
    show_legend: bool = False,
    show_errorbars: bool = False,
    frequency_unit: FrequencyUnit = FrequencyUnit.HZ,
) -> QuadMesh:
    """
    Draw a frequency-velocity dispersion image on `axes`, a panel of a larger
    figure, by phase velocity or, FTAN's, by group velocity; its mesh returned, for a colorbar.
    `normalize` scales each frequency's row from its least value to its largest.

    `picked_curves`/`modeled_curves` are drawn at their own frequencies
    (dots+line for picked, dots only for modeled). `full_modeled_curves` is
    for forward-modeled curves spanning the image's full frequency axis
    across every mode the model supports (drawn as a plain line, no markers)
    — e.g. to show all superior modes a model predicts, not just the picked
    ones. None: no such curves.
    """
    _validate_bounds(min_wavelength_m, max_wavelength_m)
    velocities_m_per_s = dispersion_image.velocities_m_per_s
    velocity_label = VELOCITY_LABELS[dispersion_image.velocity_type]
    energies = (
        _normalize_rows(dispersion_image.energies) if normalize else dispersion_image.energies
    )
    shown_frequencies_hz, x_label = _scale_frequency(
        frequencies_hz=dispersion_image.frequencies_hz,
        thickness_m=thickness_m,
        frequency_unit=frequency_unit,
    )
    mesh = axes.pcolormesh(
        shown_frequencies_hz,
        velocities_m_per_s,
        energies.T,
        cmap="gist_stern_r",
        shading="auto",
        vmin=0.0 if normalize else None,
        vmax=1.0 if normalize else None,
    )
    for bound_m in (min_wavelength_m, max_wavelength_m):
        if bound_m is not None:
            axes.plot(
                shown_frequencies_hz,
                shown_frequencies_hz * bound_m,
                color="grey",
                linestyle="--",
                linewidth=1.0,
                label="λ",
                zorder=1,
            )

    # Observed/picked curves always render behind modeled/full_modeled ones,
    # regardless of draw order, so they're never hidden by a curve drawn on
    # top of them.
    for picked_curve in _curves(picked_curves):
        picked_frequencies_hz, _ = _scale_frequency(
            frequencies_hz=picked_curve.frequencies_hz,
            thickness_m=thickness_m,
            frequency_unit=frequency_unit,
        )
        axes.errorbar(
            picked_frequencies_hz,
            picked_curve.velocities_m_per_s,
            yerr=picked_curve.velocity_stds_m_per_s if show_errorbars else None,
            fmt="o-",
            color="white",
            ms=0.5,
            linewidth=0.5,
            elinewidth=0.5,
            capsize=0,
            label=f"{mode_name(picked_curve.wave_type, picked_curve.mode)} picked",
            zorder=2,
        )
    for modeled_curve in _curves(modeled_curves):
        modeled_frequencies_hz, _ = _scale_frequency(
            frequencies_hz=modeled_curve.frequencies_hz,
            thickness_m=thickness_m,
            frequency_unit=frequency_unit,
        )
        axes.errorbar(
            modeled_frequencies_hz,
            modeled_curve.velocities_m_per_s,
            fmt="o",
            color="orange",
            ms=0.5,
            linewidth=1.0,
            elinewidth=0.5,
            label=f"{mode_name(modeled_curve.wave_type, modeled_curve.mode)} modeled",
            zorder=3,
        )

    for full_modeled_curve in _curves(full_modeled_curves):
        full_modeled_frequencies_hz, _ = _scale_frequency(
            frequencies_hz=full_modeled_curve.frequencies_hz,
            thickness_m=thickness_m,
            frequency_unit=frequency_unit,
        )
        axes.plot(
            full_modeled_frequencies_hz,
            full_modeled_curve.velocities_m_per_s,
            color="orange",
            linewidth=1.0,
            zorder=4,
        )
    axes.set_xlabel(x_label)
    axes.set_ylabel(velocity_label)
    axes.set_xlim(shown_frequencies_hz[0], shown_frequencies_hz[-1])
    axes.set_ylim(velocities_m_per_s[0], velocities_m_per_s[-1])
    if show_legend is True:
        axes.legend(frameon=False, fontsize=6)
    return mesh


def plot_dispersion_curves(
    picked_curves: DispersionCurves | None = None,
    *,
    modeled_curves: DispersionCurves | None = None,
    thickness_m: float | None = None,
    show_errorbars: bool = False,
    frequency_unit: FrequencyUnit = FrequencyUnit.HZ,
) -> Figure:
    """
    Plot dispersion curves.
    """
    figure, axes = plt.subplots(
        figsize=(SINGLE_COLUMN_M * INCHES_PER_M, HEIGHT_M * INCHES_PER_M),
        dpi=DISPLAY_DPI,
    )
    x_label = "Frequency [kHz]"
    picked, modeled = _curves(picked_curves), _curves(modeled_curves)
    colormap = plt.colormaps["viridis"]
    for i, picked_curve in enumerate(picked):
        picked_frequencies_hz, x_label = _scale_frequency(
            frequencies_hz=picked_curve.frequencies_hz,
            thickness_m=thickness_m,
            frequency_unit=frequency_unit,
        )
        axes.errorbar(
            picked_frequencies_hz,
            picked_curve.velocities_m_per_s,
            yerr=picked_curve.velocity_stds_m_per_s if show_errorbars else None,
            fmt="-",
            color=colormap(i / max(len(picked) - 1, 1)),
            linewidth=0.5,
            elinewidth=0.5,
            capsize=0,
            label=f"{mode_name(picked_curve.wave_type, picked_curve.mode)} picked",
            zorder=2,
        )
    for modeled_curve in modeled:
        modeled_frequencies_hz, x_label = _scale_frequency(
            frequencies_hz=modeled_curve.frequencies_hz,
            thickness_m=thickness_m,
            frequency_unit=frequency_unit,
        )
        axes.plot(
            modeled_frequencies_hz,
            modeled_curve.velocities_m_per_s,
            color="red",
            linewidth=0.5,
            label=f"{mode_name(modeled_curve.wave_type, modeled_curve.mode)} modeled",
            zorder=3,
        )
    axes.set_xlabel(x_label)
    shown = next(iter((*picked, *modeled)), None)
    axes.set_ylabel(VELOCITY_LABELS[shown.velocity_type if shown is not None else "phase"])
    axes.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    if axes.has_data():
        axes.legend(frameon=False, fontsize=6)
    figure.tight_layout()
    return figure


def plot_pseudo_section(section: PseudoSection) -> Figure:
    """`section`'s phase velocities (cividis) by frequency."""
    return _pseudo_section(
        section,
        "Frequency [Hz]",
        False,
        section.frequencies_hz,
        section.phase_velocities_by_frequency_m_per_s,
    )


def plot_pseudo_section_by_wavelength(section: PseudoSection) -> Figure:
    """`section`'s phase velocities (cividis) by wavelength, increasing downward."""
    return _pseudo_section(
        section,
        "Wavelength [m]",
        True,
        section.wavelengths_m,
        section.phase_velocities_by_wavelength_m_per_s,
    )


def _pseudo_section(
    section: PseudoSection, label: str, downward: bool, y_values: np.ndarray, values: np.ndarray
) -> Figure:
    """`section`'s `values` (cividis) over `y_values` (`label`), increasing downward when
    `downward`."""
    panel = SectionPanel(
        positions_m=section.positions_m,
        y_values=y_values,
        values=values,
        label="Phase velocity [m/s]",
        colormap="cividis",
    )
    return plot_sections([panel], label, downward)


def plot_comparison_grids(grids: ComparisonGrids) -> Figure:
    """`grids` drawn as pseudo-sections by frequency: picked and modeled on one cividis scale,
    the residual on bwr around 0."""
    return _comparison(
        grids,
        "Frequency [Hz]",
        False,
        grids.frequencies_hz,
        (
            grids.observed_phase_velocities_by_frequency_m_per_s,
            grids.predicted_phase_velocities_by_frequency_m_per_s,
            grids.phase_velocity_residual_fractions_by_frequency,
        ),
    )


def plot_comparison_grids_by_wavelength(grids: ComparisonGrids) -> Figure:
    """`grids` drawn as pseudo-sections by wavelength, increasing downward, as
    plot_comparison_grids draws them by frequency."""
    return _comparison(
        grids,
        "Wavelength [m]",
        True,
        grids.wavelengths_m,
        (
            grids.observed_phase_velocities_by_wavelength_m_per_s,
            grids.predicted_phase_velocities_by_wavelength_m_per_s,
            grids.phase_velocity_residual_fractions_by_wavelength,
        ),
    )


def _comparison(
    grids: ComparisonGrids,
    label: str,
    downward: bool,
    y_values: np.ndarray,
    grid_values: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> Figure:
    """`grid_values`, the picked and modeled phase velocities and the residual fractions over
    `y_values` (`label`), as three pseudo-sections, increasing downward when `downward`."""
    observed, predicted, residual_fractions = grid_values
    low = float(np.nanmin([np.nanmin(observed), np.nanmin(predicted)]))
    high = float(np.nanmax([np.nanmax(observed), np.nanmax(predicted)]))
    shared = colors.Normalize(vmin=low, vmax=max(high, low + 1.0))
    residual_percents = 100 * residual_fractions
    bound = (
        float(np.nanmax(np.abs(residual_percents))) if np.isfinite(residual_percents).any() else 1.0
    )
    panels = [
        SectionPanel(
            positions_m=grids.positions_m,
            y_values=y_values,
            values=observed,
            label="Picked phase velocity [m/s]",
            colormap="cividis",
            normalization=shared,
        ),
        SectionPanel(
            positions_m=grids.positions_m,
            y_values=y_values,
            values=predicted,
            label="Modeled phase velocity [m/s]",
            colormap="cividis",
            normalization=shared,
        ),
        SectionPanel(
            positions_m=grids.positions_m,
            y_values=y_values,
            values=residual_percents,
            label="Residual [%]",
            colormap="bwr",
            normalization=colors.Normalize(vmin=-max(bound, 0.1), vmax=max(bound, 0.1)),
        ),
    ]
    return plot_sections(panels, label, downward)


def _curves(curves: DispersionCurves | None) -> tuple[DispersionCurve, ...]:
    """`curves`' curves, none when None."""
    return curves.curves if curves is not None else ()


def _normalize_rows(array: np.ndarray) -> np.ndarray:
    """Normalize each row independently to [0, 1], a row without contrast to 0."""
    row_min = np.min(array, axis=1, keepdims=True)
    span = np.max(array, axis=1, keepdims=True) - row_min
    return np.divide(array - row_min, span, out=np.zeros_like(array), where=span > 0)


def _validate_bounds(
    min_wavelength_m: float | None,
    max_wavelength_m: float | None,
) -> None:
    """Validate lower-bound slope parameters."""
    if min_wavelength_m is not None and min_wavelength_m <= 0:
        raise ValueError(f"min_wavelength_m must be > 0, got {min_wavelength_m}")
    if max_wavelength_m is not None and max_wavelength_m <= 0:
        raise ValueError(f"max_wavelength_m must be > 0, got {max_wavelength_m}")
    if (
        min_wavelength_m is not None
        and max_wavelength_m is not None
        and min_wavelength_m >= max_wavelength_m
    ):
        raise ValueError(
            f"Expected min_wavelength_m < max_wavelength_m, got {min_wavelength_m} >= "
            f"{max_wavelength_m}"
        )


def _scale_frequency(
    frequencies_hz: np.ndarray,
    frequency_unit: FrequencyUnit = FrequencyUnit.HZ,
    thickness_m: float | None = None,
) -> tuple[np.ndarray, str]:
    """Scale frequency axis and return axis label."""
    if frequency_unit == FrequencyUnit.HZ:
        return frequencies_hz, "Frequency [Hz]"
    if frequency_unit == FrequencyUnit.KHZ:
        return frequencies_hz * 1e-3, "Frequency [kHz]"
    if frequency_unit == FrequencyUnit.KHZMM and thickness_m is not None:
        return frequencies_hz * thickness_m, "Frequency x Thickness [kHz.mm]"
    raise ValueError(
        f"frequency_unit and thickness combination not handled, got {frequency_unit} and "
        f"{thickness_m}"
    )
