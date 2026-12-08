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
    min_frequencies: list[float | None] | None = None,
    max_frequencies: list[float | None] | None = None,
    min_velocities: list[float | None] | None = None,
    max_velocities: list[float | None] | None = None,
    min_wavelengths: list[float | None] | None = None,
    max_wavelengths: list[float | None] | None = None,
    modeled_curves: list[DispersionCurve | None] | None = None,
    modeled_velocity_margins: list[float | None] | None = None,
    resample_over_wavelength: bool = False,
) -> DispersionCurves | None:
    """The curves of `modes` picked on `image`, each the per-frequency maximum of its energies
    within whatever bounds that mode is given (Hz, m/s, m; None for none): the brightest peak of
    each column within them (brightest_peaks), so that a column whose ridge a bound cuts gives no
    pick; resampled over wavelength run by run when `resample_over_wavelength` (resample_runs).

    `modeled_curves` and `modeled_velocity_margins` restrict a mode's search to a band around a
    known reference curve: at each frequency, only velocities within the margin of the modeled
    curve's own velocity there are eligible. Use it when the global maximum lands on the wrong
    mode (or on noise) but the curve's rough shape is known in advance. Outside the modeled
    curve's own frequency range there is no band to search, so nothing is picked there.

    None when no mode is given. ValueError for bounds of other lengths than `modes`, or leaving
    a mode fewer than 2 frequencies to pick.
    """
    count = len(modes)
    min_frequencies = [None for _ in modes] if min_frequencies is None else min_frequencies
    max_frequencies = [None for _ in modes] if max_frequencies is None else max_frequencies
    min_velocities = [None for _ in modes] if min_velocities is None else min_velocities
    max_velocities = [None for _ in modes] if max_velocities is None else max_velocities
    min_wavelengths = [None for _ in modes] if min_wavelengths is None else min_wavelengths
    max_wavelengths = [None for _ in modes] if max_wavelengths is None else max_wavelengths
    modeled_curves = [None for _ in modes] if modeled_curves is None else modeled_curves
    modeled_velocity_margins = (
        [None for _ in modes] if modeled_velocity_margins is None else modeled_velocity_margins
    )
    bounds = (
        min_frequencies,
        max_frequencies,
        min_velocities,
        max_velocities,
        min_wavelengths,
        max_wavelengths,
        modeled_curves,
        modeled_velocity_margins,
    )
    if any(len(values) != count for values in bounds):
        raise ValueError(
            "requires the same length for min_frequencies, max_frequencies, min_velocities, "
            "max_velocities, min_wavelengths, max_wavelengths, modeled_curves, "
            "modeled_velocity_margins and modes"
        )

    frequencies = image.frequencies
    velocities = image.velocities
    grid_frequencies, grid_velocities = np.meshgrid(frequencies, velocities, indexing="ij")
    wavelengths = grid_velocities / (grid_frequencies + 1e-12)
    picked_curves: list[DispersionCurve] = []
    for (
        mode,
        min_frequency,
        max_frequency,
        min_velocity,
        max_velocity,
        min_wavelength,
        max_wavelength,
        modeled_curve,
        modeled_velocity_margin,
    ) in zip(modes, *bounds, strict=True):
        named = mode_name(image.wave_type, mode)
        if (modeled_curve is None) != (modeled_velocity_margin is None):
            raise ValueError(
                "modeled_curves and modeled_velocity_margins must both be set or both be None "
                f"per mode, got modeled_curve={modeled_curve!r}, "
                f"modeled_velocity_margin={modeled_velocity_margin!r} for {named}"
            )
        if modeled_velocity_margin is not None and modeled_velocity_margin <= 0:
            raise ValueError(
                f"modeled_velocity_margins must be > 0, got {modeled_velocity_margin} for {named}"
            )

        within = np.isfinite(image.energies)
        if min_wavelength is not None:
            within &= wavelengths >= min_wavelength
        if max_wavelength is not None:
            within &= wavelengths <= max_wavelength

        if modeled_curve is not None and modeled_velocity_margin is not None:
            # np.interp would clamp to the modeled curve's endpoint velocities outside its own
            # frequency range, turning "no model here" into a flat band at an arbitrary velocity:
            # those frequencies are masked out entirely instead, so nothing is picked where the
            # modeled curve says nothing.
            modeled_velocities = np.interp(
                frequencies, modeled_curve.frequencies, modeled_curve.velocities
            )
            in_modeled_range = (frequencies >= modeled_curve.frequencies.min()) & (
                frequencies <= modeled_curve.frequencies.max()
            )
            lowest = (modeled_velocities - modeled_velocity_margin)[:, None]
            highest = (modeled_velocities + modeled_velocity_margin)[:, None]
            within &= (lowest <= grid_velocities) & (highest >= grid_velocities)
            within &= in_modeled_range[:, None]

        if min_frequency is not None:
            within &= min_frequency <= grid_frequencies
        if max_frequency is not None:
            within &= max_frequency >= grid_frequencies
        if min_velocity is not None:
            within &= min_velocity <= grid_velocities
        if max_velocity is not None:
            within &= max_velocity >= grid_velocities

        row_count = int(np.count_nonzero(within.any(axis=1)))
        if row_count < 2:
            raise ValueError(
                f"{named}: bounds leave {row_count} frequencies with any energy, too few to pick "
                "a curve -- widen the frequencies, velocities, wavelengths or the modeled "
                "velocity margin"
            )
        rows, peaks = brightest_peaks(image.energies, velocities, within)
        if rows.size < 2:
            raise ValueError(
                f"{named}: the image peaks within the bounds at {rows.size} frequencies, too few "
                "to pick a curve (where a bound cuts a ridge, its column has no peak within "
                "them) -- widen the frequencies, velocities, wavelengths or the modeled velocity "
                "margin"
            )
        picked_frequencies = frequencies[rows]
        picked_velocities = clean_picks(picked_frequencies, peaks)
        picked = curve_from_picks(image, picked_frequencies, picked_velocities, mode)
        picked_curves.append(resample_runs(picked, rows) if resample_over_wavelength else picked)

    return DispersionCurves(curves=tuple(picked_curves)) if picked_curves else None
