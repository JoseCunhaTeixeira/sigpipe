"""Dispersion: an image by frequency and velocity with the curves picked and modelled over it, curves
alone, and a line's curves as a pseudo-section."""

from collections.abc import Sequence
from enum import StrEnum

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure

from sigpipe.figures.sections import SectionPanel, plot_sections
from sigpipe.figures.style import (
    CM,
    DISP_DPI,
    HEIGHT_CM,
    SINGLE_COLUMN_CM,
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
    picked_curves: Sequence[DispersionCurve] = (),
    modeled_curves: Sequence[DispersionCurve] = (),
    full_modeled_curves: Sequence[DispersionCurve] = (),
    thickness: float | None = None,
    min_wavelength: float | None = None,
    max_wavelength: float | None = None,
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
        figsize=(SINGLE_COLUMN_CM * CM, HEIGHT_CM * CM),
        dpi=DISP_DPI,
    )
    mesh = draw_dispersion_image(
        axes,
        dispersion_image,
        picked_curves=picked_curves,
        modeled_curves=modeled_curves,
        full_modeled_curves=full_modeled_curves,
        thickness=thickness,
        min_wavelength=min_wavelength,
        max_wavelength=max_wavelength,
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
    picked_curves: Sequence[DispersionCurve] = (),
    modeled_curves: Sequence[DispersionCurve] = (),
    full_modeled_curves: Sequence[DispersionCurve] = (),
    thickness: float | None = None,
    min_wavelength: float | None = None,
    max_wavelength: float | None = None,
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
    ones.
    """
    _validate_bounds(min_wavelength, max_wavelength)
    velocities = dispersion_image.velocities
    velocity_label = VELOCITY_LABELS[dispersion_image.velocity_type]
    energies = (
        _normalize_rows(dispersion_image.energies) if normalize else dispersion_image.energies
    )
    shown_frequencies, x_label = _scale_frequency(
        frequencies=dispersion_image.frequencies,
        thickness=thickness,
        frequency_unit=frequency_unit,
    )
    mesh = axes.pcolormesh(
        shown_frequencies,
        velocities,
        energies.T,
        cmap="gist_stern_r",
        shading="auto",
        vmin=0.0 if normalize else None,
        vmax=1.0 if normalize else None,
    )
    for bound in (min_wavelength, max_wavelength):
        if bound is not None:
            axes.plot(
                shown_frequencies,
                shown_frequencies * bound,
                color="grey",
                linestyle="--",
                linewidth=1.0,
                label="λ",
                zorder=1,
            )

    # Observed/picked curves always render behind modeled/full_modeled ones,
    # regardless of draw order, so they're never hidden by a curve drawn on
    # top of them.
    for picked_curve in picked_curves:
        picked_frequencies, _ = _scale_frequency(
            frequencies=picked_curve.frequencies,
            thickness=thickness,
            frequency_unit=frequency_unit,
        )
        axes.errorbar(
            picked_frequencies,
            picked_curve.velocities,
            yerr=picked_curve.velocity_stds if show_errorbars else None,
            fmt="o-",
            color="white",
            ms=0.5,
            linewidth=0.5,
            elinewidth=0.5,
            capsize=0,
            label=f"{mode_name(picked_curve.wave_type, picked_curve.mode)} picked",
            zorder=2,
        )
    for modeled_curve in modeled_curves:
        modeled_frequencies, _ = _scale_frequency(
            frequencies=modeled_curve.frequencies,
            thickness=thickness,
            frequency_unit=frequency_unit,
        )
        axes.errorbar(
            modeled_frequencies,
            modeled_curve.velocities,
            fmt="o",
            color="orange",
            ms=0.5,
            linewidth=1.0,
            elinewidth=0.5,
            label=f"{mode_name(modeled_curve.wave_type, modeled_curve.mode)} modelled",
            zorder=3,
        )

    for full_modeled_curve in full_modeled_curves:
        full_modeled_frequencies, _ = _scale_frequency(
            frequencies=full_modeled_curve.frequencies,
            thickness=thickness,
            frequency_unit=frequency_unit,
        )
        axes.plot(
            full_modeled_frequencies,
            full_modeled_curve.velocities,
            color="orange",
            linewidth=1.0,
            zorder=4,
        )
    axes.set_xlabel(x_label)
    axes.set_ylabel(velocity_label)
    axes.set_xlim(shown_frequencies[0], shown_frequencies[-1])
    axes.set_ylim(velocities[0], velocities[-1])
    if show_legend is True:
        axes.legend(frameon=False, fontsize=6)
    return mesh


def plot_dispersion_curves(
    picked_curves: DispersionCurves | None = None,
    *,
    modeled_curves: DispersionCurves | None = None,
    thickness: float | None = None,
    show_errorbars: bool = False,
    frequency_unit: FrequencyUnit = FrequencyUnit.HZ,
) -> Figure:
    """
    Plot dispersion curves.
    """
    figure, axes = plt.subplots(
        figsize=(SINGLE_COLUMN_CM * CM, HEIGHT_CM * CM),
        dpi=DISP_DPI,
    )
    x_label = "Frequency [kHz]"
    picked = picked_curves.curves if picked_curves is not None else ()
    modeled = modeled_curves.curves if modeled_curves is not None else ()
    colormap = plt.colormaps["viridis"]
    for i, picked_curve in enumerate(picked):
        picked_frequencies, x_label = _scale_frequency(
            frequencies=picked_curve.frequencies,
            thickness=thickness,
            frequency_unit=frequency_unit,
        )
        axes.errorbar(
            picked_frequencies,
            picked_curve.velocities,
            yerr=picked_curve.velocity_stds if show_errorbars else None,
            fmt="-",
            color=colormap(i / max(len(picked) - 1, 1)),
            linewidth=0.5,
            elinewidth=0.5,
            capsize=0,
            label=f"{mode_name(picked_curve.wave_type, picked_curve.mode)} picked",
            zorder=2,
        )
    for modeled_curve in modeled:
        modeled_frequencies, x_label = _scale_frequency(
            frequencies=modeled_curve.frequencies,
            thickness=thickness,
            frequency_unit=frequency_unit,
        )
        axes.plot(
            modeled_frequencies,
            modeled_curve.velocities,
            color="red",
            linewidth=0.5,
            label=f"{mode_name(modeled_curve.wave_type, modeled_curve.mode)} modelled",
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


def plot_pseudo_section(section: PseudoSection) -> tuple[Figure, Figure]:
    """`section`'s phase velocities (cividis), by frequency and by wavelength increasing
    downward."""
    views = (
        ("Frequency [Hz]", False, section.frequencies, section.phase_velocities_by_frequency),
        ("Wavelength [m]", True, section.wavelengths, section.phase_velocities_by_wavelength),
    )
    by_frequency, by_wavelength = (
        plot_sections(
            [
                SectionPanel(
                    positions=section.positions,
                    y_values=y_values,
                    values=values,
                    label="Phase velocity [m/s]",
                    colormap="cividis",
                )
            ],
            axis,
            downward,
        )
        for axis, downward, y_values, values in views
    )
    return by_frequency, by_wavelength


def plot_comparison_grids(grids: ComparisonGrids) -> tuple[Figure, Figure]:
    """`grids` drawn as pseudo-sections (picked and modelled on one cividis scale, the residual on
    bwr around 0), by frequency and by wavelength increasing downward."""
    views = (
        (
            "Frequency [Hz]",
            False,
            grids.frequencies,
            grids.observed_phase_velocities_by_frequency,
            grids.predicted_phase_velocities_by_frequency,
            grids.phase_velocity_residuals_by_frequency,
        ),
        (
            "Wavelength [m]",
            True,
            grids.wavelengths,
            grids.observed_phase_velocities_by_wavelength,
            grids.predicted_phase_velocities_by_wavelength,
            grids.phase_velocity_residuals_by_wavelength,
        ),
    )
    figures: list[Figure] = []
    for label, downward, y_values, observed, predicted, residual in views:
        low = float(np.nanmin([np.nanmin(observed), np.nanmin(predicted)]))
        high = float(np.nanmax([np.nanmax(observed), np.nanmax(predicted)]))
        shared = colors.Normalize(vmin=low, vmax=max(high, low + 1.0))
        bound = float(np.nanmax(np.abs(residual))) if np.isfinite(residual).any() else 1.0
        panels = [
            SectionPanel(
                positions=grids.positions,
                y_values=y_values,
                values=observed,
                label="Picked phase velocity [m/s]",
                colormap="cividis",
                normalization=shared,
            ),
            SectionPanel(
                positions=grids.positions,
                y_values=y_values,
                values=predicted,
                label="Modelled phase velocity [m/s]",
                colormap="cividis",
                normalization=shared,
            ),
            SectionPanel(
                positions=grids.positions,
                y_values=y_values,
                values=residual,
                label="Residual [%]",
                colormap="bwr",
                normalization=colors.Normalize(vmin=-max(bound, 0.1), vmax=max(bound, 0.1)),
            ),
        ]
        figures.append(plot_sections(panels, label, downward))
    by_frequency, by_wavelength = figures
    return by_frequency, by_wavelength


def _normalize_rows(array: np.ndarray) -> np.ndarray:
    """Normalize each row independently to [0, 1], a row without contrast to 0."""
    row_min = np.min(array, axis=1, keepdims=True)
    span = np.max(array, axis=1, keepdims=True) - row_min
    return np.divide(array - row_min, span, out=np.zeros_like(array), where=span > 0)


def _validate_bounds(
    min_wavelength: float | None,
    max_wavelength: float | None,
) -> None:
    """Validate lower-bound slope parameters."""
    if min_wavelength is not None and min_wavelength <= 0:
        raise ValueError(f"min_wavelength must be > 0, got {min_wavelength}")
    if max_wavelength is not None and max_wavelength <= 0:
        raise ValueError(f"max_wavelength must be > 0, got {max_wavelength}")
    if (
        min_wavelength is not None
        and max_wavelength is not None
        and min_wavelength >= max_wavelength
    ):
        raise ValueError(
            f"Expected min_wavelength < max_wavelength, got {min_wavelength} >= {max_wavelength}"
        )


def _scale_frequency(
    frequencies: np.ndarray,
    frequency_unit: FrequencyUnit = FrequencyUnit.HZ,
    thickness: float | None = None,
) -> tuple[np.ndarray, str]:
    """Scale frequency axis and return axis label."""
    if frequency_unit == FrequencyUnit.HZ:
        return frequencies, "Frequency [Hz]"
    if frequency_unit == FrequencyUnit.KHZ:
        return frequencies * 1e-3, "Frequency [kHz]"
    if frequency_unit == FrequencyUnit.KHZMM and thickness is not None:
        return frequencies * thickness, "Frequency x Thickness [kHz.mm]"
    raise ValueError(
        f"frequency_unit and thickness combination not handled, got {frequency_unit} and {thickness}"
    )
