"""Picking curves within a box: each mode's brightest peak of every column within the
bounds it is given (frequency, velocity, wavelength, or a band around a modeled curve), as a box
tool picks them."""

from collections.abc import Sequence

import numpy as np

from sigpipe.algorithms.dispersion.picking.peaks import (
    brightest_peaks,
    curve_from_picks,
    replace_outliers,
    resample_runs,
)
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    DispersionCurves,
    DispersionImage,
    mode_name,
)
from sigpipe.objects.dispersion.picking import MIN_POINT_COUNT, Box


def pick_box(
    image: DispersionImage, boxes: Sequence[Box], *, resample_over_wavelength: bool = False
) -> DispersionCurves | None:
    """The curves of `boxes`' modes picked on `image`, each the per-frequency maximum of its
    energies within its box's bounds (Box: Hz, m/s, m; None for none): the brightest peak of each
    column within them (brightest_peaks), so that a column whose ridge a bound cuts gives no pick;
    resampled over wavelength run by run when `resample_over_wavelength` (resample_runs, a narrow
    curve finer to keep MIN_POINT_COUNT points).

    A box's modeled curve restricts its search to a band around it: at each frequency, only
    velocities within its margin of the modeled curve's own velocity there are eligible. Use it
    when the global maximum lands on the wrong mode (or on noise) but the curve's rough shape is
    known in advance. Outside the modeled curve's own frequency range there is no band to search,
    so nothing is picked there.

    None when no box is given. ValueError for a box leaving its mode fewer than 2 frequencies to
    pick, or, resampled, fewer than MIN_POINT_COUNT points even at the finest step.
    """
    frequencies_hz = image.frequencies_hz
    velocities_m_per_s = image.velocities_m_per_s
    grid_frequencies_hz, grid_velocities_m_per_s = np.meshgrid(
        frequencies_hz, velocities_m_per_s, indexing="ij"
    )
    # 0 Hz has no wavelength: an infinite one, past any bound.
    wavelengths_m = np.divide(
        grid_velocities_m_per_s,
        grid_frequencies_hz,
        out=np.full(grid_velocities_m_per_s.shape, np.inf),
        where=grid_frequencies_hz > 0,
    )
    picked_curves: list[DispersionCurve] = []
    for box in boxes:
        named = mode_name(image.wave_type, box.mode)
        within = np.isfinite(image.energies)
        if box.min_wavelength_m is not None:
            within &= wavelengths_m >= box.min_wavelength_m
        if box.max_wavelength_m is not None:
            within &= wavelengths_m <= box.max_wavelength_m

        if box.modeled_curve is not None and box.modeled_velocity_margin_m_per_s is not None:
            # np.interp would clamp to the modeled curve's endpoint velocities outside its own
            # frequency range, turning "no model here" into a flat band at an arbitrary velocity:
            # those frequencies are masked out entirely instead, so nothing is picked where the
            # modeled curve says nothing.
            modeled_velocities_m_per_s = np.interp(
                frequencies_hz,
                box.modeled_curve.frequencies_hz,
                box.modeled_curve.velocities_m_per_s,
            )
            low_hz, high_hz = box.modeled_curve.frequency_band_hz
            in_modeled_range = (frequencies_hz >= low_hz) & (frequencies_hz <= high_hz)
            margin_m_per_s = box.modeled_velocity_margin_m_per_s
            lowest_m_per_s = (modeled_velocities_m_per_s - margin_m_per_s)[:, None]
            highest_m_per_s = (modeled_velocities_m_per_s + margin_m_per_s)[:, None]
            within &= (lowest_m_per_s <= grid_velocities_m_per_s) & (
                highest_m_per_s >= grid_velocities_m_per_s
            )
            within &= in_modeled_range[:, None]

        if box.min_frequency_hz is not None:
            within &= box.min_frequency_hz <= grid_frequencies_hz
        if box.max_frequency_hz is not None:
            within &= box.max_frequency_hz >= grid_frequencies_hz
        if box.min_velocity_m_per_s is not None:
            within &= box.min_velocity_m_per_s <= grid_velocities_m_per_s
        if box.max_velocity_m_per_s is not None:
            within &= box.max_velocity_m_per_s >= grid_velocities_m_per_s

        row_count = int(np.count_nonzero(within.any(axis=1)))
        if row_count < 2:
            raise ValueError(
                f"{named}: the bounds leave only {row_count} frequencies with any energy, too few "
                "to pick a curve. Widen the frequencies, velocities, wavelengths or the modeled "
                "velocity margin."
            )
        rows, peaks = brightest_peaks(image.energies, velocities_m_per_s, within)
        if rows.size < 2:
            raise ValueError(
                f"{named}: the image peaks within the bounds at only {rows.size} frequencies, too "
                "few to pick a curve. A column has no peak where a bound cuts a ridge. Widen the "
                "frequencies, velocities, wavelengths or the modeled velocity margin."
            )
        picked_frequencies_hz = frequencies_hz[rows]
        picked_velocities_m_per_s = replace_outliers(picked_frequencies_hz, peaks)
        picked = curve_from_picks(image, picked_frequencies_hz, picked_velocities_m_per_s, box.mode)
        if not resample_over_wavelength:
            picked_curves.append(picked)
            continue
        resampled = resample_runs(picked, rows, min_point_count=MIN_POINT_COUNT)
        if resampled.frequencies_hz.size < MIN_POINT_COUNT:
            raise ValueError(
                f"{named}: the bounds keep only {resampled.frequencies_hz.size} points of the "
                f"curve, too few (at least {MIN_POINT_COUNT}). Widen the frequencies, velocities, "
                "wavelengths or the modeled velocity margin."
            )
        picked_curves.append(resampled)

    return DispersionCurves(curves=tuple(picked_curves)) if picked_curves else None
