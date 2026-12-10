"""The steps of beams: streams beamformed (sigpipe.algorithms.beams)."""

from typing import Literal, override

from pydantic import Field

from sigpipe.objects.beams.beam import Beam
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.model import NonNegative, Positive
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.step import EachStep


class BeamformCross(EachStep[Stream, Beam]):
    """Each stream's cross-correlation beam over a grid of points (beamform_cross; torch, which
    it runs on, imported when it runs)."""

    step: Literal["BeamformCross"] = "BeamformCross"
    medium_velocity_m_per_s: float | DispersionCurve = Field(
        description="m/s, or a dispersion curve's velocities"
    )
    min_x_m: float = Field(description="m")
    max_x_m: float = Field(description="m")
    min_y_m: float = Field(description="m")
    max_y_m: float = Field(description="m")
    grid_step_m: Positive = Field(description="m")
    min_frequency_hz: NonNegative | None = Field(description="Hz; None: the stream's lowest")
    max_frequency_hz: Positive | None = Field(description="Hz; None: the stream's highest")

    @override
    def __call__(self, item: Stream) -> Beam:
        from sigpipe.algorithms.beams.beamforming import beamform_cross

        return beamform_cross(
            item,
            medium_velocity_m_per_s=self.medium_velocity_m_per_s,
            min_x_m=self.min_x_m,
            max_x_m=self.max_x_m,
            min_y_m=self.min_y_m,
            max_y_m=self.max_y_m,
            grid_step_m=self.grid_step_m,
            min_frequency_hz=self.min_frequency_hz,
            max_frequency_hz=self.max_frequency_hz,
        )
