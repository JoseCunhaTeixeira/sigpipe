"""What an acquisition resolves: the wavelengths between the shortest and the longest its
receivers' spacing and aperture allow, the level random phases sum to through its receivers in a
phase-shift image (its noise floor: no point under it is picked), and the columns a perfect
plane wave gives there (where it resolves velocity at all: the picker keeps no point where it
does not; the reference a pick's sharpness and prominence are measured against)."""

import math
from itertools import pairwise

import numpy as np

from sigpipe.algorithms.dispersion.imaging.phase_shift import summed_traces
from sigpipe.objects.acquisition.acquisition import Acquisition, known_acquisition
from sigpipe.objects.dispersion.dispersion import DispersionImage
from sigpipe.objects.dispersion.picking import (
    PICKED_WAVELENGTH_IN_SPACINGS,
    REACHED_WAVELENGTH_IN_WINDOW_LENGTHS,
)


def receiver_spacings(acquisition: Acquisition | None) -> list[float] | None:
    """Distances between consecutive receivers of a profile (ordered by x),
    along the ground (x, z), or None when the array geometry isn't known.
    """
    if acquisition is None or len(acquisition.receivers) < 2:
        return None

    receivers = sorted(acquisition.receivers, key=lambda receiver: receiver.x_m)
    return [
        math.hypot(after.x_m - before.x_m, after.z_m - before.z_m)
        for before, after in pairwise(receivers)
    ]


def min_resolvable_wavelength(acquisition: Acquisition | None) -> float | None:
    """Smallest wavelength a profile's receivers can reliably resolve: twice
    their smallest spacing (the spatial Nyquist limit), or None when the array
    geometry isn't known. Below it, picks are spatially aliased.
    """
    spacings_m = receiver_spacings(acquisition)
    return 2 * min(spacings_m) if spacings_m else None


def shortest_picked_wavelength(
    acquisition: Acquisition | None, wavelength_in_spacings: float = PICKED_WAVELENGTH_IN_SPACINGS
) -> float | None:
    """The shortest wavelength the picker searches: `wavelength_in_spacings` of the profile's
    smallest receiver spacing (the picking's min_wavelength_in_spacings, one by default:
    PICKED_WAVELENGTH_IN_SPACINGS), or None when the array geometry isn't known."""
    spacings_m = receiver_spacings(acquisition)
    return wavelength_in_spacings * min(spacings_m) if spacings_m else None


def max_resolvable_wavelength(acquisition: Acquisition | None) -> float | None:
    """Longest wavelength a profile's receivers resolve: their length along
    the ground (the aperture), or None when the array geometry isn't known.
    """
    spacings_m = receiver_spacings(acquisition)
    return sum(spacings_m) if spacings_m else None


def told_from_infinite(
    frequencies_hz: np.ndarray,
    velocities_m_per_s: np.ndarray | float,
    acquisition: Acquisition | None,
) -> np.ndarray:
    """Whether a window under `acquisition` tells each velocity from an infinite one at its
    frequency: a window of aperture L resolves slowness to about 1 / (f L), so only where its
    wavelength is under L (f L above the velocity); past it, a peak there is energy with no
    moveout (noise common to every trace). None told when the array geometry isn't known."""
    aperture_m = max_resolvable_wavelength(acquisition) or 0.0
    return np.asarray(frequencies_hz) * aperture_m > np.asarray(velocities_m_per_s)


def longest_reached_wavelength(
    acquisition: Acquisition | None,
    wavelength_in_window_lengths: float = REACHED_WAVELENGTH_IN_WINDOW_LENGTHS,
) -> float | None:
    """The longest wavelength a window reaches: `wavelength_in_window_lengths` of its length
    along the ground, or None when the array geometry isn't known. Beyond it, a pick's points
    are flagged as beyond the window's reach."""
    aperture = max_resolvable_wavelength(acquisition)
    return wavelength_in_window_lengths * aperture if aperture else None


def noise_floor(image: DispersionImage) -> float:
    """The level random phases sum to on a phase-shift image of `image`'s receivers, their root
    mean square 1 / sqrt(N) over the N traces its phase shift sums (summed_traces: a trace at
    its source is not one): the picker's floor, under which a maximum is noise, which the
    tracking picker, the profile's picker and the image's measures read. ValueError where its
    receivers are not known, where none is off its source, or for an image of group velocities
    (check_phase_image)."""
    check_phase_image(image)
    summed_count = int(summed_traces(known_acquisition(image.acquisition).offsets_m).sum())
    if summed_count == 0:
        raise ValueError(
            "No trace has an offset from its source. The phase shift has nothing to sum."
        )
    return 1 / math.sqrt(summed_count)


def check_phase_image(image: DispersionImage) -> None:
    """ValueError for an image of group velocities (FTAN's, a trace's): it has no phase-shift
    noise floor nor plane wave's peaks, which the tracking picker, the profile's picker and the
    image's measures read; the box and lasso pickers pick it."""
    if image.velocity_type != "phase":
        raise ValueError(
            f"An image of {image.velocity_type} velocities has no phase-shift noise floor or "
            "plane-wave peaks. Its measures need a phase-shift image. Pick it by box or lasso."
        )


def plane_wave_columns(
    image: DispersionImage, frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray
) -> np.ndarray:
    """The phase-shift columns a perfect plane wave from `image`'s source would give at each
    (frequency, velocity): its phase-shift image through the distances the phase shift sums
    (its acquisition's offsets along the ground, the traces off the source: summed_traces), on
    `image`'s velocity grid, above its noise floor (noise_floor). ValueError where its receivers
    are not known."""
    offsets_m = known_acquisition(image.acquisition).offsets_m
    offsets_m = offsets_m[summed_traces(offsets_m)]
    slowness_s_per_m = 1 / image.velocities_m_per_s
    columns = np.empty((frequencies_hz.size, slowness_s_per_m.size))
    for column_index, (frequency_hz, velocity_m_per_s) in enumerate(
        zip(frequencies_hz, velocities_m_per_s, strict=True)
    ):
        phases = (
            2j * np.pi * frequency_hz * np.outer(offsets_m, slowness_s_per_m - 1 / velocity_m_per_s)
        )
        columns[column_index] = np.abs(np.exp(phases).mean(axis=0))
    return np.clip(columns - noise_floor(image), 0, None)
