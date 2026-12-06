from typing import Self

from pydantic import field_validator, model_validator

from sigpipe.objects.acquisition import PlanarAcquisition
from sigpipe.objects.model import Float32Array, Float64Array, Model

from ._repr import array_repr


class Beam(Model):
    xy_map: Float32Array
    xs: Float64Array
    ys: Float64Array
    acquisition: PlanarAcquisition

    @field_validator("acquisition", mode="before")
    @classmethod
    def _planar(cls, acquisition: object) -> object:
        if not isinstance(acquisition, PlanarAcquisition):
            raise TypeError(
                "Beam requires a PlanarAcquisition (beamforming is over a scattered "
                f"(x, y) array, not a profiled line), got {type(acquisition).__name__}"
            )
        return acquisition

    @model_validator(mode="after")
    def _shapes(self) -> Self:
        if self.xy_map.shape != (len(self.xs), len(self.ys)):
            raise ValueError(
                f"xy_map shape {self.xy_map.shape} does not match xs and ys lengths "
                f"{(len(self.xs), len(self.ys))}"
            )
        return self

    def __repr__(self) -> str:
        return (
            f"Beam(xy_map={array_repr(self.xy_map)}, xs={array_repr(self.xs)}, "
            f"ys={array_repr(self.ys)}, acquisition={self.acquisition!r})"
        )
