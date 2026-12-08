"""The steps of sigpipe.algorithms.imaging: streams imaged, images stacked, a beam formed."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, override

from pydantic import Field

from sigpipe.algorithms.imaging.ftan import dispersion_ftan
from sigpipe.algorithms.imaging.phase_shift import dispersion_phase_shift
from sigpipe.algorithms.imaging.stacking.entropy import stack_images_ridge_entropy
from sigpipe.algorithms.imaging.stacking.linear import stack_images_linear
from sigpipe.algorithms.imaging.stacking.root import stack_images_root
from sigpipe.objects.beam import Beam
from sigpipe.objects.dispersion import DispersionCurve, DispersionImage, WaveType
from sigpipe.objects.stream import Stream
from sigpipe.pipelines.step import EachStep, Step


class DispersionPhaseShift(EachStep[Stream, DispersionImage]):
    """Each stream's dispersion image by phase shift (dispersion_phase_shift)."""

    step: Literal["DispersionPhaseShift"] = "DispersionPhaseShift"
    wave_type: WaveType
    min_frequency: float = Field(ge=0, description="Hz")
    max_frequency: float = Field(gt=0, description="Hz")
    min_velocity: float = Field(gt=0, description="m/s")
    max_velocity: float = Field(gt=0, description="m/s")
    velocity_count: int = Field(default=1_000, gt=0)

    @override
    def __call__(self, item: Stream) -> DispersionImage:
        return dispersion_phase_shift(
            item,
            wave_type=self.wave_type,
            min_frequency=self.min_frequency,
            max_frequency=self.max_frequency,
            min_velocity=self.min_velocity,
            max_velocity=self.max_velocity,
            velocity_count=self.velocity_count,
        )


class DispersionFTAN(Step):
    """Each stream's group-velocity images by frequency-time analysis (dispersion_ftan), every
    image of every stream given on."""

    step: Literal["DispersionFTAN"] = "DispersionFTAN"
    wave_type: WaveType
    min_frequency: float = Field(ge=0, description="Hz")
    max_frequency: float = Field(gt=0, description="Hz")
    min_velocity: float = Field(gt=0, description="m/s")
    max_velocity: float = Field(gt=0, description="m/s")
    frequency_count: int = Field(default=1_000, gt=0)
    velocity_count: int = Field(default=1_000, gt=0)
    filter_sharpness: float = Field(default=10.0, gt=0)
    normalize: bool = False

    def __call__(self, item: Stream) -> list[DispersionImage]:
        return dispersion_ftan(
            item,
            wave_type=self.wave_type,
            min_frequency=self.min_frequency,
            max_frequency=self.max_frequency,
            min_velocity=self.min_velocity,
            max_velocity=self.max_velocity,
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

    step: Literal["StackImagesRidgeEntropy"] = "StackImagesRidgeEntropy"
    weight_sharpness: float = Field(default=5.0, ge=0)

    def __call__(self, items: Sequence[DispersionImage]) -> DispersionImage:
        return stack_images_ridge_entropy(list(items), weight_sharpness=self.weight_sharpness)

    @override
    def run(
        self, items: Sequence[DispersionImage], folder: Path | None = None
    ) -> list[DispersionImage]:
        return [self(items)]


class BeamformCross(EachStep[Stream, Beam]):
    """Each stream's cross-correlation beam over a grid of points (beamform_cross; torch, which
    it runs on, imported when it runs)."""

    step: Literal["BeamformCross"] = "BeamformCross"
    medium_velocity: float | DispersionCurve = Field(
        description="m/s, or a dispersion curve's velocities"
    )
    min_x: float = Field(description="m")
    max_x: float = Field(description="m")
    min_y: float = Field(description="m")
    max_y: float = Field(description="m")
    grid_step: float = Field(gt=0, description="m")
    min_frequency: float | None = Field(ge=0, description="Hz; None: the stream's lowest")
    max_frequency: float | None = Field(gt=0, description="Hz; None: the stream's highest")

    @override
    def __call__(self, item: Stream) -> Beam:
        from sigpipe.algorithms.imaging.beamforming import beamform_cross

        return beamform_cross(
            item,
            medium_velocity=self.medium_velocity,
            min_x=self.min_x,
            max_x=self.max_x,
            min_y=self.min_y,
            max_y=self.max_y,
            grid_step=self.grid_step,
            min_frequency=self.min_frequency,
            max_frequency=self.max_frequency,
        )
