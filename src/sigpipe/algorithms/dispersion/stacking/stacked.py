"""Stacks of dispersion images: their energies combined into one image, on the axes, the wave
and the velocity type they share, under the first one's receivers."""

import warnings
from collections.abc import Sequence

import numpy as np

from sigpipe.objects.dispersion.dispersion import DispersionImage, of_one_kind


def stack_reference(images: Sequence[DispersionImage]) -> DispersionImage:
    """The first of `images`, the one their stack is made on, each checked to stack
    with it: ValueError for none, or for an image of other energies' shape, frequencies,
    velocities, wave or velocity type; a warning for one under other receivers (the stack being
    under the first's), not for one under the same in another order (a far shot's, from the
    last)."""
    if not images:
        raise ValueError("list cannot be empty.")
    of_one_kind("A stack's images", images)
    reference = images[0]
    for image in images[1:]:
        if image.energies.shape != reference.energies.shape:
            raise ValueError("All images' energies must have the same shape.")
        if not np.allclose(image.frequencies_hz, reference.frequencies_hz):
            raise ValueError("All frequency axes must match.")
        if not np.allclose(image.velocities_m_per_s, reference.velocities_m_per_s):
            raise ValueError("All velocity axes must match.")
        if set(image.acquisition.receivers) != set(reference.acquisition.receivers):
            warnings.warn(
                "Dispersion images have different acquisitions. "
                "Resulting image will only include acquisition from the first image "
                "with first receiver as source.",
                UserWarning,
                stacklevel=3,
            )
    return reference


def stacked_image(reference: DispersionImage, energies: np.ndarray) -> DispersionImage:
    """The stack whose energies are `energies` of images like `reference` (stack_reference):
    on its axes, of its wave and velocity type, under its receivers, the first one as the
    source."""
    receivers = reference.acquisition.receivers
    acquisition = type(reference.acquisition)(source=receivers[0], receivers=receivers)
    return reference.replace(energies=energies, acquisition=acquisition)
