"""The steps of sigpipe.algorithms.forward: a soil column's elastic column, and a column's curve
of one mode."""

from typing import Literal, override

from pydantic import Field

from sigpipe.algorithms.forward.dispersion import Method, mode_curve
from sigpipe.algorithms.forward.rock_physics import elastic_column
from sigpipe.objects.dispersion import DispersionCurve, VelocityType, WaveType, mode_name
from sigpipe.objects.model import Float64Array
from sigpipe.objects.petro_model import PetroModel
from sigpipe.objects.rock_physics import RockPhysics
from sigpipe.objects.velocity_model import VelocityModel
from sigpipe.pipelines.step import EachStep


class ElasticColumn(EachStep[PetroModel, VelocityModel]):
    """Each soil column's elastic column: its rock physics sampled every `depth_step` under
    `constants`, over its substratum (elastic_column)."""

    step: Literal["ElasticColumn"] = "ElasticColumn"
    depth_step: float = Field(default=0.01, gt=0, description="m")
    constants: RockPhysics = RockPhysics()

    @override
    def __call__(self, item: PetroModel) -> VelocityModel:
        return elastic_column(item, depth_step=self.depth_step, constants=self.constants)


class ModeCurve(EachStep[VelocityModel, DispersionCurve]):
    """Each column's curve of mode `mode` of `wave_type` waves, phase or group velocities as
    `velocity_type` says, at `frequencies` where the mode exists (mode_curve). ValueError for a
    column where it exists at none of them."""

    step: Literal["ModeCurve"] = "ModeCurve"
    frequencies: Float64Array = Field(description="Hz")
    wave_type: WaveType
    velocity_type: VelocityType
    mode: int = Field(ge=0)
    method: Method = "count"

    @override
    def __call__(self, item: VelocityModel) -> DispersionCurve:
        curve = mode_curve(
            item,
            self.frequencies,
            wave_type=self.wave_type,
            velocity_type=self.velocity_type,
            mode=self.mode,
            method=self.method,
        )
        if curve is None:
            raise ValueError(
                f"{mode_name(self.wave_type, self.mode)} exists at none of the frequencies"
            )
        return curve
