from typing import Self

from pydantic import model_validator

from sigpipe.base.dispersion_curve import DispersionCurvesImage, VelocityType
from sigpipe.objects.acquisition import AnyAcquisition
from sigpipe.objects.model import Float32Array, Model

from ._repr import array_repr


class DispersionImage(Model):
    fv_map: Float32Array
    fs: Float32Array
    vs: Float32Array
    type: VelocityType
    acquisition: AnyAcquisition
    dispersion_curves: DispersionCurvesImage | None = None

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if self.fv_map.shape != (len(self.fs), len(self.vs)):
            raise ValueError(
                f"fv_map shape {self.fv_map.shape} does not match fs and vs lengths {(len(self.fs), len(self.vs))}"
            )
        return self

    @property
    def has_curves(self) -> bool:
        return self.dispersion_curves is not None

    def __repr__(self) -> str:
        return (
            f"DispersionImage(fv_map={array_repr(self.fv_map)}, fs={array_repr(self.fs)}, "
            f"vs={array_repr(self.vs)}, type={self.type!r}, acquisition={self.acquisition!r}, "
            f"dispersion_curves={self.dispersion_curves!r})"
        )
