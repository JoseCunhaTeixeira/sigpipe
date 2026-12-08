"""Picking curves within a box: each mode's brightest peak of every column within the
bounds it is given (frequency, velocity, wavelength, or a band around a modeled curve), as a box
tool picks them."""

import numpy as np

from sigpipe.algorithms.dispersion.picking.peaks import (
    brightest_peaks,
    clean_picks,
    curve_from_picks,
    resample_runs,
)
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    DispersionCurves,
    DispersionImage,
    mode_name,
)


def pick_box(
    image: DispersionImage,
    *,
    modes: list[int],
    min_frequencies_hz: list[float | None] | None = None,
    max_frequencies_hz: list[float | None] | None = None,
    min_velocities_m_per_s: list[float | None] | None = None,
    max_velocities_m_per_s: list[float | None] | None = None,
    min_wavelengths_m: list[float | None] | None = None,
    max_wavelengths_m: list[float | None] | None = None,
    modeled_curves: list[DispersionCurve | None] | None = None,
    modeled_velocity_margins_m_per_s: list[float | None] | None = None,
    resample_over_wavelength: bool = False,
) -> DispersionCurves | None:
    """The curves of `modes` picked on `image`, each the per-frequency maximum of its energies
    within whatever bounds that mode is given (Hz, m/s, m; None for none): the brightest peak of
    each column within them (brightest_peaks), so that a column whose ridge a bound cuts gives no
    pick; resampled over wavelength run by run when `resample_over_wavelength` (resample_runs).

    `modeled_curves` and `modeled_velocity_margins_m_per_s` restrict a mode's search to a band
    around a known reference curve: at each frequency, only velocities within the margin of the
    modeled curve's own velocity there are eligible. Use it when the global maximum lands on the
    wrong mode (or on noise) but the curve's rough shape is known in advance. Outside the modeled
    curve's own frequency range there is no band to search, so nothing is picked there.

    None when no mode is given. ValueError for bounds of other lengths than `modes`, or leaving
    a mode fewer than 2 frequencies to pick.
    """
    count = len(modes)
    min_frequencies_hz = [None for _ in modes] if min_frequencies_hz is None else min_frequencies_hz
    max_frequencies_hz = [None for _ in modes] if max_frequencies_hz is None else max_frequencies_hz
    min_velocities_m_per_s = (
        [None for _ in modes] if min_velocities_m_per_s is None else min_velocities_m_per_s
    )
    max_velocities_m_per_s = (
        [None for _ in modes] if max_velocities_m_per_s is None else max_velocities_m_per_s
    )
    min_wavelengths_m = [None for _ in modes] if min_wavelengths_m is None else min_wavelengths_m
    max_wavelengths_m = [None for _ in modes] if max_wavelengths_m is None else max_wavelengths_m
    modeled_curves = [None for _ in modes] if modeled_curves is None else modeled_curves
    modeled_velocity_margins_m_per_s = (
        [None for _ in modes]
        if modeled_velocity_margins_m_per_s is None
        else modeled_velocity_margins_m_per_s
    )
    bounds = (
        min_frequencies_hz,
        max_frequencies_hz,
        min_velocities_m_per_s,
        max_velocities_m_per_s,
        min_wavelengths_m,
        max_wavelengths_m,
        modeled_curves,
        modeled_velocity_margins_m_per_s,
    )
    if any(len(values) != count for values in bounds):
        raise ValueError(
            "requires the same length for min_frequencies_hz, max_frequencies_hz, "
            "min_velocities_m_per_s, "
            "max_velocities_m_per_s, min_wavelengths_m, max_wavelengths_m, modeled_curves, "
            "modeled_velocity_margins_m_per_s and modes"
        )

    frequencies_hz = image.frequencies_hz
    velocities_m_per_s = image.velocities_m_per_s
    grid_frequencies_hz, grid_velocities_m_per_s = np.meshgrid(
        frequencies_hz, velocities_m_per_s, indexing="ij"
    )
    wavelengths_m = grid_velocities_m_per_s / (grid_frequencies_hz + 1e-12)
    picked_curves: list[DispersionCurve] = []
    for (
        mode,
        min_frequency_hz,
        max_frequency_hz,
        min_velocity_m_per_s,
        max_velocity_m_per_s,
        min_wavelength_m,
        max_wavelength_m,
        modeled_curve,
        modeled_velocity_margin_m_per_s,
    ) in zip(modes, *bounds, strict=True):
        named = mode_name(image.wave_type, mode)
        if (modeled_curve is None) != (modeled_velocity_margin_m_per_s is None):
            raise ValueError(
                "modeled_curves and modeled_velocity_margins_m_per_s must both be set or both be "
                "None "
                f"per mode, got modeled_curve={modeled_curve!r}, "
                f"modeled_velocity_margin_m_per_s={modeled_velocity_margin_m_per_s!r} for {named}"
            )
        if modeled_velocity_margin_m_per_s is not None and modeled_velocity_margin_m_per_s <= 0:
            raise ValueError(
                f"modeled_velocity_margins_m_per_s must be > 0, got "
                f"{modeled_velocity_margin_m_per_s} for {named}"
            )

        within = np.isfinite(image.energies)
        if min_wavelength_m is not None:
            within &= wavelengths_m >= min_wavelength_m
        if max_wavelength_m is not None:
            within &= wavelengths_m <= max_wavelength_m

        if modeled_curve is not None and modeled_velocity_margin_m_per_s is not None:
            # np.interp would clamp to the modeled curve's endpoint velocities outside its own
            # frequency range, turning "no model here" into a flat band at an arbitrary velocity:
            # those frequencies are masked out entirely instead, so nothing is picked where the
            # modeled curve says nothing.
            modeled_velocities_m_per_s = np.interp(
                frequencies_hz, modeled_curve.frequencies_hz, modeled_curve.velocities_m_per_s
            )
            in_modeled_range = (frequencies_hz >= modeled_curve.frequencies_hz.min()) & (
                frequencies_hz <= modeled_curve.frequencies_hz.max()
            )
            lowest_m_per_s = (modeled_velocities_m_per_s - modeled_velocity_margin_m_per_s)[:, None]
            highest_m_per_s = (modeled_velocities_m_per_s + modeled_velocity_margin_m_per_s)[
                :, None
            ]
            within &= (lowest_m_per_s <= grid_velocities_m_per_s) & (
                highest_m_per_s >= grid_velocities_m_per_s
            )
            within &= in_modeled_range[:, None]

        if min_frequency_hz is not None:
            within &= min_frequency_hz <= grid_frequencies_hz
        if max_frequency_hz is not None:
            within &= max_frequency_hz >= grid_frequencies_hz
        if min_velocity_m_per_s is not None:
            within &= min_velocity_m_per_s <= grid_velocities_m_per_s
        if max_velocity_m_per_s is not None:
            within &= max_velocity_m_per_s >= grid_velocities_m_per_s

        row_count = int(np.count_nonzero(within.any(axis=1)))
        if row_count < 2:
            raise ValueError(
                f"{named}: bounds leave {row_count} frequencies with any energy, too few to pick "
                "a curve -- widen the frequencies, velocities, wavelengths or the modeled "
                "velocity margin"
            )
        rows, peaks = brightest_peaks(image.energies, velocities_m_per_s, within)
        if rows.size < 2:
            raise ValueError(
                f"{named}: the image peaks within the bounds at {rows.size} frequencies, too few "
                "to pick a curve (where a bound cuts a ridge, its column has no peak within "
                "them) -- widen the frequencies, velocities, wavelengths or the modeled velocity "
                "margin"
            )
        picked_frequencies_hz = frequencies_hz[rows]
        picked_velocities_m_per_s = clean_picks(picked_frequencies_hz, peaks)
        picked = curve_from_picks(image, picked_frequencies_hz, picked_velocities_m_per_s, mode)
        picked_curves.append(resample_runs(picked, rows) if resample_over_wavelength else picked)

    return DispersionCurves(curves=tuple(picked_curves)) if picked_curves else None
