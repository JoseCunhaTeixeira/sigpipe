"""Stacks of dispersion images: their energies combined into one image, on the axes, the wave
and the velocity type they share, under the first one's receivers."""

import warnings
from collections.abc import Sequence

import numpy as np

from sigpipe.algorithms.records.processing.stacking.stacked import offset_margin_m
from sigpipe.objects.acquisition.acquisition import Acquisition
from sigpipe.objects.dispersion.dispersion import (
    AXIS_MARGIN_IN_STEPS,
    DispersionImage,
    of_one_kind,
)


def stack_reference(images: Sequence[DispersionImage]) -> DispersionImage:
    """The first of `images`, the one their stack is made on, each checked to stack
    with it: ValueError for none, or for an image of other energies' shape, frequencies,
    velocities (each within AXIS_MARGIN_IN_STEPS), wave or velocity type; a warning for one under
    other receivers (the stack being under the first's), not for one under the same in another
    order (a far shot's, from the last), each within offset_margin_m."""
    if not images:
        raise ValueError("list cannot be empty.")
    of_one_kind("A stack's images", images)
    reference = images[0]
    for image in images[1:]:
        if image.energies.shape != reference.energies.shape:
            raise ValueError("All images' energies must have the same shape.")
        if not _same_axis(image.frequencies_hz, reference.frequencies_hz):
            raise ValueError("All frequency axes must match.")
        if not _same_axis(image.velocities_m_per_s, reference.velocities_m_per_s):
            raise ValueError("All velocity axes must match.")
        if not _same_receivers(image.acquisition, reference.acquisition):
            warnings.warn(
                "Dispersion images have different acquisitions. "
                "Resulting image will only include acquisition from the first image "
                "with first receiver as source.",
                UserWarning,
                stacklevel=3,
            )
    return reference


def _same_axis(values: np.ndarray, reference: np.ndarray) -> bool:
    """Whether `values` are `reference`'s, an axis, each within AXIS_MARGIN_IN_STEPS of its
    smallest step."""
    steps = np.abs(np.diff(reference))
    margin = AXIS_MARGIN_IN_STEPS * float(steps.min()) if steps.size else 0.0
    return values.shape == reference.shape and bool(np.all(np.abs(values - reference) <= margin))


def _same_receivers(acquisition: Acquisition | None, reference: Acquisition | None) -> bool:
    """Whether `acquisition`'s receivers are `reference`'s, in any order, each within
    offset_margin_m of its own; where either is not known, whether neither is."""
    if acquisition is None or reference is None:
        return acquisition is reference
    if len(acquisition.receivers) != len(reference.receivers):
        return False
    points = np.array(sorted(receiver.to_tuple() for receiver in acquisition.receivers))
    reference_points = np.array(sorted(receiver.to_tuple() for receiver in reference.receivers))
    return bool(np.all(np.abs(points - reference_points) <= offset_margin_m(reference)))


def stacked_image(reference: DispersionImage, energies: np.ndarray) -> DispersionImage:
    """The stack whose energies are `energies` of images like `reference` (stack_reference):
    on its axes, of its wave and velocity type, at its position, under its receivers, the first
    one as the source (none where its receivers are not known)."""
    acquisition = reference.acquisition
    if acquisition is not None:
        receivers = acquisition.receivers
        acquisition = type(acquisition)(source=receivers[0], receivers=receivers)
    return reference.replace(energies=energies, acquisition=acquisition)
