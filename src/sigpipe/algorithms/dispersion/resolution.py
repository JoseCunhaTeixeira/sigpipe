"""What an acquisition resolves: the wavelengths between the shortest and the longest its
receivers' spacing and aperture allow, the level random phases sum to through its receivers in a
phase-shift image (its noise floor: no point under it is picked), and the columns a perfect
plane wave gives there (where it resolves velocity at all: the picker keeps no point where it
does not; the reference a pick's sharpness and prominence are measured against)."""

import math
from itertools import pairwise

import numpy as np

from sigpipe.objects.acquisition.acquisition import Acquisition
from sigpipe.objects.dispersion.dispersion import DispersionImage
from sigpipe.objects.dispersion.picking import PICKED_SPACINGS


def receiver_spacings(acquisition: Acquisition) -> list[float] | None:
    """Distances between consecutive receivers of a line (ordered by x),
    along the ground (x, z), or None when the array geometry isn't known.
    """
    if acquisition.is_unknown or len(acquisition.receivers) < 2:
        return None

    receivers = sorted(acquisition.receivers, key=lambda receiver: receiver.x)
    return [math.hypot(b.x - a.x, b.z - a.z) for a, b in pairwise(receivers)]


def min_resolvable_wavelength(acquisition: Acquisition) -> float | None:
    """Smallest wavelength a receiver line can reliably resolve: twice its
    smallest spacing (the spatial Nyquist limit), or None when the array
    geometry isn't known. Below it, picks are spatially aliased.
    """
    spacings = receiver_spacings(acquisition)
    return 2 * min(spacings) if spacings else None


def shortest_picked_wavelength(
    acquisition: Acquisition, wavelength_in_spacings: float = PICKED_SPACINGS
) -> float | None:
    """The shortest wavelength the picker searches: `wavelength_in_spacings` of the line's
    smallest receiver spacing (the picking's min_wavelength_in_spacings, one by default:
    PICKED_SPACINGS), or None when the array geometry isn't known."""
    spacings = receiver_spacings(acquisition)
    return wavelength_in_spacings * min(spacings) if spacings else None


def max_resolvable_wavelength(acquisition: Acquisition) -> float | None:
    """Longest wavelength a receiver line resolves: its length along the
    ground (the aperture), or None when the array geometry isn't known.
    """
    spacings = receiver_spacings(acquisition)
    return sum(spacings) if spacings else None


# The longest wavelength the checks trust, in window lengths: three. The picker follows a ridge
# beyond it, where its points are flagged, not cut.
REACHED_LENGTHS = 3.0


def longest_reached_wavelength(
    acquisition: Acquisition, wavelength_in_window_lengths: float = REACHED_LENGTHS
) -> float | None:
    """The longest wavelength a window reaches: `wavelength_in_window_lengths` of its length
    along the ground, or None when the array geometry isn't known. Beyond it, a pick's points
    are flagged as beyond the window's reach."""
    aperture = max_resolvable_wavelength(acquisition)
    return wavelength_in_window_lengths * aperture if aperture else None


def noise_floor(image: DispersionImage) -> float:
    """The level random phases sum to on a phase-shift image of `image`'s receivers, about
    1 / sqrt(N): the picker's floor, under which a maximum is noise."""
    return 1 / math.sqrt(len(image.acquisition.receivers))


def plane_wave_columns(
    image: DispersionImage, frequencies: np.ndarray, velocities: np.ndarray
) -> np.ndarray:
    """The phase-shift columns a perfect plane wave would give at each (frequency, velocity),
    through `image`'s receivers and on its velocity grid, above its noise floor (noise_floor).
    The shots' offsets add a phase common to every receiver, which the magnitude drops, so
    every shot gives the same columns."""
    positions = np.array([receiver.x for receiver in image.acquisition.receivers])
    positions -= positions[0]
    slowness = 1 / image.velocities
    columns = np.empty((frequencies.size, slowness.size))
    for column_index, (frequency, velocity) in enumerate(zip(frequencies, velocities, strict=True)):
        phases = 2j * np.pi * frequency * np.outer(positions, slowness - 1 / velocity)
        columns[column_index] = np.abs(np.exp(phases).mean(axis=0))
    return np.clip(columns - noise_floor(image), 0, None)
