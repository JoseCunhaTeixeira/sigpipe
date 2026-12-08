"""A line's picked curves against the curves a model gives back, on grids: by frequency and by
wavelength (`grids_of`), each built with no plotting (`pseudo_section_comparison_grids`), for the
figures a run saves."""

from typing import Literal

import numpy as np

from sigpipe.objects.dispersion import (
    DispersionCurve,
    DispersionSection,
    mode_name,
    of_one,
    of_one_kind,
)
from sigpipe.objects.products import ComparisonGrids


def pseudo_section_comparison_grids(
    observed: DispersionSection,
    predicted: DispersionSection,
    along: Literal["frequency", "wavelength"] = "frequency",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The (positions, axis, observed, predicted, residual) grids a pseudo-section comparison is
    drawn from, with no plotting.

    `observed` and `predicted` must cover the same positions (one curve per position in each),
    of one wave, velocity type and mode. The axis is frequencies, or with along="wavelength"
    wavelengths (each curve's velocity over its frequency), as many either way. The three grids
    have shape (positions, axis); the residual is (predicted - observed) / predicted * 100.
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

    min_frequency = min(
        min(float(curve.frequencies.min()) for curve in observed.curves),
        min(float(curve.frequencies.min()) for curve in predicted.curves),
    )
    max_frequency = max(
        max(float(curve.frequencies.max()) for curve in observed.curves),
        max(float(curve.frequencies.max()) for curve in predicted.curves),
    )
    # The axis has as many values along wavelengths as along frequencies.
    frequency_count = round(max_frequency - min_frequency) + 1

    def along_axis(curve: DispersionCurve) -> tuple[np.ndarray, np.ndarray]:
        """The curve's abscissae along the axis, increasing, and its velocities with them."""
        abscissae = (
            curve.frequencies if along == "frequency" else curve.velocities / curve.frequencies
        )
        order = np.argsort(abscissae)
        return abscissae[order], curve.velocities[order]

    curves = [along_axis(curve) for curve in (*observed.curves, *predicted.curves)]
    axis = np.linspace(
        min(float(abscissae.min()) for abscissae, _ in curves),
        max(float(abscissae.max()) for abscissae, _ in curves),
        frequency_count,
    )

    predicted_by_position = {float(curve.acquisition.xmid): curve for curve in predicted.curves}

    observed_grid = np.full((len(positions), frequency_count), np.nan, dtype=np.float32)
    predicted_grid = np.full((len(positions), frequency_count), np.nan, dtype=np.float32)
    for i, observed_curve in enumerate(observed.curves):
        abscissae, velocities = along_axis(observed_curve)
        inside = (axis >= abscissae.min()) & (axis <= abscissae.max())
        observed_grid[i, inside] = np.interp(axis[inside], abscissae, velocities)

        abscissae, velocities = along_axis(
            predicted_by_position[float(observed_curve.acquisition.xmid)]
        )
        inside = (axis >= abscissae.min()) & (axis <= abscissae.max())
        predicted_grid[i, inside] = np.interp(axis[inside], abscissae, velocities)

    if np.all(np.isnan(observed_grid)) or np.all(np.isnan(predicted_grid)):
        residual = np.full_like(observed_grid, np.nan)
    else:
        residual = (predicted_grid - observed_grid) / predicted_grid * 100

    return positions, axis, observed_grid, predicted_grid, residual


def grids_of(observed: DispersionSection, predicted: DispersionSection) -> ComparisonGrids:
    """`observed` against `predicted` on both grids; ValueError for sections of two kinds
    (pseudo_section_comparison_grids)."""
    (
        positions,
        frequencies,
        observed_by_frequency,
        predicted_by_frequency,
        residuals_by_frequency,
    ) = pseudo_section_comparison_grids(observed, predicted)
    _, wavelengths, observed_by_wavelength, predicted_by_wavelength, residuals_by_wavelength = (
        pseudo_section_comparison_grids(observed, predicted, along="wavelength")
    )
    return ComparisonGrids(
        wave_type=observed.wave_type,
        mode=observed.mode,
        positions=positions,
        frequencies=frequencies,
        wavelengths=wavelengths,
        observed_phase_velocities_by_frequency=observed_by_frequency,
        predicted_phase_velocities_by_frequency=predicted_by_frequency,
        phase_velocity_residuals_by_frequency=residuals_by_frequency,
        observed_phase_velocities_by_wavelength=observed_by_wavelength,
        predicted_phase_velocities_by_wavelength=predicted_by_wavelength,
        phase_velocity_residuals_by_wavelength=residuals_by_wavelength,
    )
