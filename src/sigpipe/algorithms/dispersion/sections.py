"""A line's picked curves against the curves a model gives back, on grids: by frequency and by
wavelength (`grids_of`), each built with no plotting (`pseudo_section_comparison_grids`), for the
figures a run saves."""

from collections.abc import Sequence
from typing import Literal

import numpy as np

from sigpipe.objects.dispersion.dispersion import DispersionCurve, mode_name, of_one, of_one_kind
from sigpipe.objects.dispersion.sections import ComparisonGrids, DispersionSection, PseudoSection

# The frequencies, and the wavelengths, of a pseudo-section's grids.
PSEUDO_SECTION_POINTS = 200


def pseudo_section(
    positions_m: Sequence[float],
    curves: Sequence[DispersionCurve | None],
    points: int = PSEUDO_SECTION_POINTS,
) -> PseudoSection:
    """The pseudo-section of `curves`, one wave's mode's phase velocities one per position (None
    where a window has none), on grids of `points` frequencies and wavelengths spanning them
    all."""
    picked = [curve for curve in curves if curve is not None]
    if not picked:
        raise ValueError("A pseudo-section needs at least one curve")
    of_one("A pseudo-section's curves", "wave", (curve.wave_type for curve in picked))
    of_one(
        "A pseudo-section's curves",
        "mode",
        (mode_name(curve.wave_type, curve.mode) for curve in picked),
    )
    if any(curve.velocity_type != "phase" for curve in picked):
        raise ValueError(
            "A pseudo-section is of phase velocities: a wavelength is a phase velocity over its "
            "frequency"
        )
    frequencies_hz = np.linspace(
        min(float(curve.frequencies_hz.min()) for curve in picked),
        max(float(curve.frequencies_hz.max()) for curve in picked),
        points,
    )
    phase_velocities_by_frequency_m_per_s = np.full(
        (len(positions_m), points), np.nan, dtype=np.float32
    )
    curve_wavelengths_m = [
        None if curve is None else curve.velocities_m_per_s / curve.frequencies_hz
        for curve in curves
    ]
    wavelengths_m = np.linspace(
        min(float(one.min()) for one in curve_wavelengths_m if one is not None),
        max(float(one.max()) for one in curve_wavelengths_m if one is not None),
        points,
    )
    phase_velocities_by_wavelength_m_per_s = np.full(
        (len(positions_m), points), np.nan, dtype=np.float32
    )
    for i, (curve, curve_wavelength_m) in enumerate(zip(curves, curve_wavelengths_m, strict=True)):
        if curve is None or curve_wavelength_m is None:
            continue
        within = (frequencies_hz >= curve.frequencies_hz.min()) & (
            frequencies_hz <= curve.frequencies_hz.max()
        )
        phase_velocities_by_frequency_m_per_s[i, within] = np.interp(
            frequencies_hz[within], curve.frequencies_hz, curve.velocities_m_per_s
        )
        order = np.argsort(curve_wavelength_m)
        ordered_m, velocities_m_per_s = curve_wavelength_m[order], curve.velocities_m_per_s[order]
        within = (wavelengths_m >= ordered_m.min()) & (wavelengths_m <= ordered_m.max())
        phase_velocities_by_wavelength_m_per_s[i, within] = np.interp(
            wavelengths_m[within], ordered_m, velocities_m_per_s
        )
    return PseudoSection(
        wave_type=picked[0].wave_type,
        mode=picked[0].mode,
        positions_m=np.asarray(positions_m),
        frequencies_hz=frequencies_hz,
        phase_velocities_by_frequency_m_per_s=phase_velocities_by_frequency_m_per_s,
        wavelengths_m=wavelengths_m,
        phase_velocities_by_wavelength_m_per_s=phase_velocities_by_wavelength_m_per_s,
    )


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
    have shape (positions, axis); the residual is (predicted - observed) / predicted.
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
    positions_m = observed.positions_m
    if positions_m.shape != predicted.positions_m.shape or not np.allclose(
        positions_m, predicted.positions_m
    ):
        raise ValueError("observed and predicted sections must cover the same positions")

    min_frequency_hz = min(
        min(float(curve.frequencies_hz.min()) for curve in observed.curves),
        min(float(curve.frequencies_hz.min()) for curve in predicted.curves),
    )
    max_frequency_hz = max(
        max(float(curve.frequencies_hz.max()) for curve in observed.curves),
        max(float(curve.frequencies_hz.max()) for curve in predicted.curves),
    )
    # The axis has as many values along wavelengths as along frequencies.
    frequency_count = round(max_frequency_hz - min_frequency_hz) + 1

    def along_axis(curve: DispersionCurve) -> tuple[np.ndarray, np.ndarray]:
        """The curve's abscissae along the axis, increasing, and its velocities with them."""
        abscissae = (
            curve.frequencies_hz
            if along == "frequency"
            else curve.velocities_m_per_s / curve.frequencies_hz
        )
        order = np.argsort(abscissae)
        return abscissae[order], curve.velocities_m_per_s[order]

    curves = [along_axis(curve) for curve in (*observed.curves, *predicted.curves)]
    axis = np.linspace(
        min(float(abscissae.min()) for abscissae, _ in curves),
        max(float(abscissae.max()) for abscissae, _ in curves),
        frequency_count,
    )

    predicted_by_position = {float(curve.acquisition.xmid_m): curve for curve in predicted.curves}

    observed_grid = np.full((len(positions_m), frequency_count), np.nan, dtype=np.float32)
    predicted_grid = np.full((len(positions_m), frequency_count), np.nan, dtype=np.float32)
    for i, observed_curve in enumerate(observed.curves):
        abscissae, velocities_m_per_s = along_axis(observed_curve)
        inside = (axis >= abscissae.min()) & (axis <= abscissae.max())
        observed_grid[i, inside] = np.interp(axis[inside], abscissae, velocities_m_per_s)

        abscissae, velocities_m_per_s = along_axis(
            predicted_by_position[float(observed_curve.acquisition.xmid_m)]
        )
        inside = (axis >= abscissae.min()) & (axis <= abscissae.max())
        predicted_grid[i, inside] = np.interp(axis[inside], abscissae, velocities_m_per_s)

    if np.all(np.isnan(observed_grid)) or np.all(np.isnan(predicted_grid)):
        residual_fractions = np.full_like(observed_grid, np.nan)
    else:
        residual_fractions = (predicted_grid - observed_grid) / predicted_grid

    return positions_m, axis, observed_grid, predicted_grid, residual_fractions


def grids_of(observed: DispersionSection, predicted: DispersionSection) -> ComparisonGrids:
    """`observed` against `predicted` on both grids; ValueError for sections of two kinds
    (pseudo_section_comparison_grids)."""
    (
        positions_m,
        frequencies_hz,
        observed_velocities_by_frequency_m_per_s,
        predicted_velocities_by_frequency_m_per_s,
        residual_fractions_by_frequency,
    ) = pseudo_section_comparison_grids(observed, predicted)
    (
        _,
        wavelengths_m,
        observed_velocities_by_wavelength_m_per_s,
        predicted_velocities_by_wavelength_m_per_s,
        residual_fractions_by_wavelength,
    ) = pseudo_section_comparison_grids(observed, predicted, along="wavelength")
    return ComparisonGrids(
        wave_type=observed.wave_type,
        mode=observed.mode,
        positions_m=positions_m,
        frequencies_hz=frequencies_hz,
        wavelengths_m=wavelengths_m,
        observed_phase_velocities_by_frequency_m_per_s=observed_velocities_by_frequency_m_per_s,
        predicted_phase_velocities_by_frequency_m_per_s=predicted_velocities_by_frequency_m_per_s,
        phase_velocity_residual_fractions_by_frequency=residual_fractions_by_frequency,
        observed_phase_velocities_by_wavelength_m_per_s=observed_velocities_by_wavelength_m_per_s,
        predicted_phase_velocities_by_wavelength_m_per_s=predicted_velocities_by_wavelength_m_per_s,
        phase_velocity_residual_fractions_by_wavelength=residual_fractions_by_wavelength,
    )
