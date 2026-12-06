import numpy as np

from sigpipe.objects.dispersion import DispersionImage

from . import stack_reference, stacked_image


def stack_linear(
    dispersion_images: list[DispersionImage],
) -> DispersionImage:
    reference = stack_reference(dispersion_images)

    fv_stack = np.mean(
        np.stack(
            [disp.energies for disp in dispersion_images],
            axis=0,
        ),
        axis=0,
    )

    return stacked_image(reference, fv_stack)
