"""The steps of beams: streams beamformed (sigpipe.algorithms.beams)."""

from typing import Literal, override

from pydantic import Field

from sigpipe.objects.beams.beam import Beam
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.step import EachStep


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
        from sigpipe.algorithms.beams.beamforming import beamform_cross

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
