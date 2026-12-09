"""The steps of grounds: a soil column's elastic one (sigpipe.algorithms.grounds)."""

from typing import Literal, override

from pydantic import Field

from sigpipe.algorithms.grounds.rock_physics import elastic_column
from sigpipe.objects.grounds.petro_model import PetroModel
from sigpipe.objects.grounds.rock_physics import SOIL_DEPTH_STEP_M, RockPhysics
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.model import Positive
from sigpipe.pipelines.step import EachStep


class ElasticColumn(EachStep[PetroModel, VelocityModel]):
    """Each soil column's elastic column: its rock physics sampled every `depth_step_m` under
    `constants`, over its substratum (elastic_column)."""

    step: Literal["ElasticColumn"] = "ElasticColumn"
    depth_step_m: Positive = Field(default=SOIL_DEPTH_STEP_M, description="m")
    constants: RockPhysics = RockPhysics()

    @override
    def __call__(self, item: PetroModel) -> VelocityModel:
        return elastic_column(item, depth_step_m=self.depth_step_m, constants=self.constants)
