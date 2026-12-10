"""A beam: a beamforming map, its powers at each position of a grid over its planar
acquisition's array, written as HDF5 (`Model.save`)."""

from typing import Annotated, ClassVar, Self

from pydantic import model_validator

from sigpipe.objects.acquisition.acquisition import PlanarAcquisition
from sigpipe.objects.model import Float32Array, Float64Array, Model, array_schema


class Beam(Model):
    """A beamforming map: its `powers` at each position of its grid, by x (`x_positions_m`, m) and
    y (`y_positions_m`, m), over its `acquisition`, an array scattered over a plane."""

    HDF5: ClassVar[bool] = True

    powers: Annotated[Float32Array, array_schema(2)]
    x_positions_m: Float64Array
    y_positions_m: Float64Array
    acquisition: PlanarAcquisition

    @model_validator(mode="after")
    def _one_power_a_position(self) -> Self:
        positions_m = (self.x_positions_m.size, self.y_positions_m.size)
        if self.x_positions_m.ndim != 1 or self.y_positions_m.ndim != 1:
            raise ValueError("A beam's x and y positions are one an axis' point, 1D")
        if self.powers.shape != positions_m:
            raise ValueError(
                f"A beam's powers are one a position: {positions_m[0]} by {positions_m[1]} "
                f"positions, powers of shape {self.powers.shape}"
            )
        return self
