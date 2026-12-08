"""A window's dispersion images stacked into one: their energies' mean; call stack_images_linear."""

import numpy as np

from sigpipe.algorithms.dispersion.stacking.stacked import stack_reference, stacked_image
from sigpipe.objects.dispersion.dispersion import DispersionImage


def stack_images_linear(images: list[DispersionImage]) -> DispersionImage:
    """The mean of `images`' energies, as one image (stacked_image)."""
    reference = stack_reference(images)
    return stacked_image(
        reference, np.mean(np.stack([image.energies for image in images], axis=0), axis=0)
    )
