from collections.abc import Sequence

from pydantic import Field

from sigpipe.algorithms.forward.dispersion import Method, mode_curve
from sigpipe.algorithms.forward.rock_physics import elastic_column
from sigpipe.base.transformer import Transformer
from sigpipe.objects.dispersion import DispersionCurve, VelocityType, WaveType, mode_name
from sigpipe.objects.model import Float64Array
from sigpipe.objects.petro_model import PetroModel
from sigpipe.objects.rock_physics import RockPhysics
from sigpipe.objects.velocity_model import VelocityModel


class Forward(Transformer[PetroModel | VelocityModel, DispersionCurve]):
    """Each model's curve of mode `mode` of `wave_type` waves, phase or group velocities as
    `velocity_type` says, at `frequencies` (Hz) where the mode exists (forward.dispersion, by
    `method`): a VelocityModel's of its own columns, a PetroModel's of its elastic column (its rock
    physics sampled every `depth_step` m under `constants`, over its substratum). ValueError for a
    model where the mode exists at none of the frequencies."""

    frequencies: Float64Array
    mode: int = Field(ge=0)
    wave_type: WaveType
    velocity_type: VelocityType
    method: Method = "count"
    depth_step: float = Field(default=0.01, gt=0)
    constants: RockPhysics = RockPhysics()

    def transform(self, data: Sequence[PetroModel | VelocityModel]) -> list[DispersionCurve]:
        self.validate_sequence(data, PetroModel, VelocityModel)
        curves: list[DispersionCurve] = []
        for model in data:
            column = (
                model
                if isinstance(model, VelocityModel)
                else elastic_column(model, depth_step=self.depth_step, constants=self.constants)
            )
            curve = mode_curve(
                column,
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
            curves.append(curve)
        return curves
