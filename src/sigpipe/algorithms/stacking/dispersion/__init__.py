"""Stacks of dispersion images: their energies combined into one image, on the axes and the
velocity type they share, under the first one's receivers."""

import warnings
from collections.abc import Sequence

import numpy as np

from sigpipe.objects.dispersion import DispersionImage


def stack_reference(dispersion_images: Sequence[DispersionImage]) -> DispersionImage:
    """The first of `dispersion_images`, the one their stack is made on, each checked to stack
    with it: ValueError for none, or for an image of other energies' shape, frequencies,
    velocities or velocity type; a warning for one under other receivers (the stack being under
    the first's)."""
    if not dispersion_images:
        raise ValueError("list cannot be empty.")
    reference = dispersion_images[0]
    for disp in dispersion_images[1:]:
        if disp.energies.shape != reference.energies.shape:
            raise ValueError("All images' energies must have the same shape.")
        if not np.allclose(disp.frequencies, reference.frequencies):
            raise ValueError("All frequency axes must match.")
        if not np.allclose(disp.velocities, reference.velocities):
            raise ValueError("All velocity axes must match.")
        if disp.velocity_type != reference.velocity_type:
            raise ValueError("All images must be of one velocity type.")
        if disp.acquisition.receivers != reference.acquisition.receivers:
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
    on its axes, of its velocity type, under its receivers, the first one as the source."""
    receivers = reference.acquisition.receivers
    acquisition = type(reference.acquisition)(source=receivers[0], receivers=receivers)
    return reference.replace(energies=energies, acquisition=acquisition)
