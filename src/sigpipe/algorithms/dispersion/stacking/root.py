"""A window's dispersion images stacked into one: their energies' root mean; call
stack_images_root."""

import numpy as np

from sigpipe.algorithms.dispersion.stacking.stacked import stack_reference, stacked_image
from sigpipe.objects.dispersion.dispersion import DispersionImage


def stack_images_root(
    images: list[DispersionImage],
    *,
    root_order: int = 2,
) -> DispersionImage:
    """Root stack of dispersion images' energies: each is raised to the power 1/`root_order`,
    averaged, then the average is raised back to the power `root_order`.

    This is the same family as the records' `processing.stacking.root.stack_root` (Schimmel and
    Paulssen, 1997), but *not* the same mechanism: that version signs the
    root (`sign(amplitudes) * |amplitudes|**(1/root_order)`) because its noise-suppression relies
    on randomly-signed noise partially cancelling under averaging, which
    only makes sense for a signed time-domain waveform. `energies` is a
    non-negative amplitude/energy map (no sign to exploit), so raising it
    straight to a fractional power instead pulls the average toward a
    power/geometric mean of the stacked values, which is much more
    sensitive to a value being *inconsistently* present than the
    arithmetic mean is. In practice that suppresses whatever energy only
    shows up in a minority of the stacked images -- incoherent noise, or
    a shot-specific artifact -- more than it suppresses energy that's
    consistently present across (most of) them, i.e. the true dispersion
    ridge shared by every shot.

    The corollary: this assumes the stacked images are genuinely
    independent looks at the *same* underlying dispersion characteristic.
    If some contributing images have a real but weak version of the
    signal (e.g. a low-SNR shot, not just noise), a high `root_order` will
    attenuate that real signal along with the noise -- `root_order` should be
    picked with the actual spread of input quality in mind, not maxed
    out by default.
    """
    if root_order < 1:
        raise ValueError(f"root_order must be at least 1. Got {root_order}.")
    reference = stack_reference(images)
    mean_root = np.mean(
        np.stack([image.energies ** (1.0 / root_order) for image in images], axis=0), axis=0
    )
    return stacked_image(reference, mean_root**root_order)
