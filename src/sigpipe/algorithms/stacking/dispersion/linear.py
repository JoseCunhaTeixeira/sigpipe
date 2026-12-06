import warnings

import numpy as np

from sigpipe.objects.dispersion import DispersionImage


def stack_linear(
    dispersion_images: list[DispersionImage],
) -> DispersionImage:
    if not dispersion_images:
        raise ValueError("list cannot be empty.")
    reference = dispersion_images[0]

    for disp in dispersion_images[1:]:
        if disp.energies.shape != reference.energies.shape:
            raise ValueError("All images' energies must have the same shape.")

        if not np.allclose(disp.frequencies, reference.frequencies):
            raise ValueError("All frequency axes must match.")

        if not np.allclose(disp.phase_velocities, reference.phase_velocities):
            raise ValueError("All velocity axes must match.")

        if disp.acquisition.receivers != reference.acquisition.receivers:
            warnings.warn(
                "Dispersion images have different acquisitions. "
                "Resulting image will only include acquisition from the first image "
                "with first receiver as source.",
                UserWarning,
                stacklevel=2,
            )

    fv_stack = np.mean(
        np.stack(
            [disp.energies for disp in dispersion_images],
            axis=0,
        ),
        axis=0,
    )

    acquisition = type(reference.acquisition)(
        source=reference.acquisition.receivers[0], receivers=reference.acquisition.receivers
    )

    return DispersionImage(
        energies=fv_stack,
        frequencies=reference.frequencies,
        phase_velocities=reference.phase_velocities,
        acquisition=acquisition,
    )
