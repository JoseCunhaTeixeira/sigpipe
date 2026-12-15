"""The dispersion steps: streams imaged (phase shift, FTAN), images stacked, curves picked
(sigpipe.algorithms.dispersion's imaging, stacking and picking)."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, override

from pydantic import Field

from sigpipe.algorithms.dispersion.imaging.ftan import dispersion_ftan
from sigpipe.algorithms.dispersion.imaging.phase_shift import dispersion_phase_shift
from sigpipe.algorithms.dispersion.picking.box import pick_box
from sigpipe.algorithms.dispersion.picking.lasso import pick_lasso
from sigpipe.algorithms.dispersion.picking.tracking.modes import pick_modes
from sigpipe.algorithms.dispersion.stacking.entropy import stack_images_ridge_entropy
from sigpipe.algorithms.dispersion.stacking.linear import stack_images_linear
from sigpipe.algorithms.dispersion.stacking.root import stack_images_root
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurves,
    DispersionImage,
    WaveType,
)
from sigpipe.objects.dispersion.picking import Box, Picking
from sigpipe.objects.model import NonNegative, Positive
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.step import EachStep, Step


class PickBox(Step):
    """The curves of its boxes' modes picked on each image, each within its box's bounds
    (pick_box): the brightest peak of each column within them."""

    TAKES = DispersionImage

    step: Literal["PickBox"] = "PickBox"
    boxes: tuple[Box, ...] = Field(min_length=1, description="A box a mode, its bounds (Box)")
    resample_over_wavelength: bool = False

    def __call__(self, item: DispersionImage) -> DispersionCurves | None:
        return pick_box(item, self.boxes, resample_over_wavelength=self.resample_over_wavelength)

    @override
    def run(
        self, items: Sequence[DispersionImage], folder: Path | None = None
    ) -> list[DispersionCurves]:
        return [curves for item in items if (curves := self(item)) is not None]


class PickLasso(EachStep[DispersionImage, DispersionCurves]):
    """Each image's curve of `mode` picked inside `lasso_vertices`, its (frequency, velocity)
    vertices (pick_lasso), as its DispersionCurves."""

    step: Literal["PickLasso"] = "PickLasso"
    lasso_vertices: tuple[tuple[float, float], ...] = Field(
        min_length=3, description="(Hz, m/s) vertices"
    )
    mode: int = Field(ge=0)

    @override
    def __call__(self, item: DispersionImage) -> DispersionCurves:
        return DispersionCurves(
            curves=(pick_lasso(item, lasso_vertices=self.lasso_vertices, mode=self.mode),)
        )


class PickModes(Step):
    """The curves of the modes the ridge tracker finds on each image, from mode 0 up
    (pick_modes)."""

    TAKES = DispersionImage

    step: Literal["PickModes"] = "PickModes"
    picking: Picking = Picking()
    resampled: bool = True

    def __call__(self, item: DispersionImage) -> DispersionCurves | None:
        return pick_modes(item, self.picking, self.resampled)

    @override
    def run(
        self, items: Sequence[DispersionImage], folder: Path | None = None
    ) -> list[DispersionCurves]:
        return [curves for item in items if (curves := self(item)) is not None]


class DispersionPhaseShift(EachStep[Stream, DispersionImage]):
    """Each stream's dispersion image by phase shift (dispersion_phase_shift)."""

    step: Literal["DispersionPhaseShift"] = "DispersionPhaseShift"
    wave_type: WaveType
    min_frequency_hz: NonNegative = Field(description="Hz")
    max_frequency_hz: Positive = Field(description="Hz")
    min_velocity_m_per_s: Positive = Field(description="m/s")
    max_velocity_m_per_s: Positive = Field(description="m/s")
    velocity_count: int = Field(default=1_000, gt=0)

    @override
    def __call__(self, item: Stream) -> DispersionImage:
        return dispersion_phase_shift(
            item,
            wave_type=self.wave_type,
            min_frequency_hz=self.min_frequency_hz,
            max_frequency_hz=self.max_frequency_hz,
            min_velocity_m_per_s=self.min_velocity_m_per_s,
            max_velocity_m_per_s=self.max_velocity_m_per_s,
            velocity_count=self.velocity_count,
        )


class DispersionFTAN(Step):
    """Each stream's group-velocity images by frequency-time analysis (dispersion_ftan), every
    image of every stream given on."""

    TAKES = Stream

    step: Literal["DispersionFTAN"] = "DispersionFTAN"
    wave_type: WaveType
    min_frequency_hz: NonNegative = Field(description="Hz")
    max_frequency_hz: Positive = Field(description="Hz")
    min_velocity_m_per_s: Positive = Field(description="m/s")
    max_velocity_m_per_s: Positive = Field(description="m/s")
    frequency_count: int = Field(default=1_000, gt=0)
    velocity_count: int = Field(default=1_000, gt=0)
    filter_sharpness: Positive = 10.0
    normalize: bool = False

    def __call__(self, item: Stream) -> list[DispersionImage]:
        return dispersion_ftan(
            item,
            wave_type=self.wave_type,
            min_frequency_hz=self.min_frequency_hz,
            max_frequency_hz=self.max_frequency_hz,
            min_velocity_m_per_s=self.min_velocity_m_per_s,
            max_velocity_m_per_s=self.max_velocity_m_per_s,
            frequency_count=self.frequency_count,
            velocity_count=self.velocity_count,
            filter_sharpness=self.filter_sharpness,
            normalize=self.normalize,
        )

    @override
    def run(self, items: Sequence[Stream], folder: Path | None = None) -> list[DispersionImage]:
        return [image for item in items for image in self(item)]


class StackImagesLinear(Step):
    """The images stacked into one: their energies' mean (stack_images_linear)."""

    TAKES = DispersionImage

    step: Literal["StackImagesLinear"] = "StackImagesLinear"

    def __call__(self, items: Sequence[DispersionImage]) -> DispersionImage:
        return stack_images_linear(list(items))

    @override
    def run(
        self, items: Sequence[DispersionImage], folder: Path | None = None
    ) -> list[DispersionImage]:
        return [self(items)]


class StackImagesRoot(Step):
    """The images stacked into one: their energies' root mean (stack_images_root)."""

    TAKES = DispersionImage

    step: Literal["StackImagesRoot"] = "StackImagesRoot"
    root_order: int = Field(default=2, ge=1)

    def __call__(self, items: Sequence[DispersionImage]) -> DispersionImage:
        return stack_images_root(list(items), root_order=self.root_order)

    @override
    def run(
        self, items: Sequence[DispersionImage], folder: Path | None = None
    ) -> list[DispersionImage]:
        return [self(items)]


class StackImagesRidgeEntropy(Step):
    """The images stacked into one, each weighted by how sharp its ridge is
    (stack_images_ridge_entropy)."""

    TAKES = DispersionImage

    step: Literal["StackImagesRidgeEntropy"] = "StackImagesRidgeEntropy"
    weight_sharpness: NonNegative = 5.0

    def __call__(self, items: Sequence[DispersionImage]) -> DispersionImage:
        return stack_images_ridge_entropy(list(items), weight_sharpness=self.weight_sharpness)

    @override
    def run(
        self, items: Sequence[DispersionImage], folder: Path | None = None
    ) -> list[DispersionImage]:
        return [self(items)]
