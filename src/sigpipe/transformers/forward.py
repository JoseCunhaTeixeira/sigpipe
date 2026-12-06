from collections.abc import Sequence
from typing import Any

from pydantic import Field

from sigpipe.algorithms.inversion.registry import FORWARD_METHODS
from sigpipe.base.dispersion_curve import DispersionCurve
from sigpipe.base.transformer import Transformer
from sigpipe.objects.petro_model import PetroModel
from sigpipe.objects.velocity_model import VelocityModel


class Forward(Transformer[PetroModel | VelocityModel, DispersionCurve]):
    """Each model's dispersion curve: its rock physics for a PetroModel (petro.rock_physics), a
    fixed Vp/Vs ratio for a VelocityModel, or its own Vp and density (FORWARD_METHODS, by the
    item's type).

    `params` go to the function of each item's type: mode and fs for every type, then
    dz/constants (its RockPhysics) for a PetroModel, over its own under column, Vp_Vs_ratio (None:
    the model's own Vp and density) and method ("count", the default, or "thin_layers": see
    seismic.forward) for a VelocityModel. A sequence of both types takes only what both functions
    take."""

    params: dict[str, Any] = Field(default_factory=dict)

    def transform(self, data: Sequence[PetroModel | VelocityModel]) -> list[DispersionCurve]:
        self.validate_sequence(data, PetroModel, VelocityModel)
        curves: list[DispersionCurve] = []
        for item in data:
            algorithm = FORWARD_METHODS.get(type(item))
            if algorithm is None:
                raise TypeError(
                    f"No forward method registered for {type(item).__name__}. "
                    f"Available: {[t.__name__ for t in FORWARD_METHODS]}"
                )
            curves.append(algorithm(item, **self.params))
        return curves
