"""A window's dispersion images stacked into one: their energies' mean; call stack_images_linear."""

import numpy as np

from sigpipe.algorithms.dispersion.stacking.stacked import stack_reference, stacked_image
from sigpipe.objects.dispersion.dispersion import DispersionImage


def stack_images_linear(images: list[DispersionImage]) -> DispersionImage:
    """The mean of `images`' energies, as one image (stacked_image); one image as it is, its
    acquisition with it (a window whose records are stacked in one geometry)."""
    reference = stack_reference(images)
    if len(images) == 1:
        return reference
    return stacked_image(
        reference, np.mean(np.stack([image.energies for image in images], axis=0), axis=0)
    )
