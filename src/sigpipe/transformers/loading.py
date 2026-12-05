from pathlib import Path
from typing import Any

from pydantic import Field, ValidationInfo, field_validator

from sigpipe.base.beamforming import Beam
from sigpipe.base.dispersion_curve import DispersionCurves
from sigpipe.base.dispersion_image import DispersionImage
from sigpipe.base.methods import parameters_model
from sigpipe.base.petro_model import PetroModels
from sigpipe.base.stream import Stream
from sigpipe.base.transformer import Transformer
from sigpipe.base.velocity_model import VelocityModels
from sigpipe.dataio.registry import LOAD_HANDLERS


class Load(
    Transformer[
        object, Stream | DispersionImage | DispersionCurves | VelocityModels | Beam | PetroModels
    ]
):
    """Files read as data of a kind (`data_type`: stream, dispersion_image, dispersion_curves,
    seismic, gero_active, gero_passive, velocity_models, beam, petro_models), with the reader's
    parameters, checked when built."""

    file_paths: list[Path] = Field(min_length=1)
    data_type: str
    params: dict[str, Any] = Field(default_factory=dict, validate_default=True)

    @field_validator("data_type", mode="after")
    @classmethod
    def _known(cls, data_type: str) -> str:
        if data_type.lower() not in LOAD_HANDLERS:
            raise ValueError(f"no reader for {data_type!r} (readers: {', '.join(LOAD_HANDLERS)})")
        return data_type.lower()

    @field_validator("params")
    @classmethod
    def _fit(cls, params: dict[str, Any], info: ValidationInfo) -> dict[str, Any]:
        data_type = info.data.get("data_type")
        if data_type is not None:
            # Raised here, pydantic places its problems under `params`.
            parameters_model(LOAD_HANDLERS[data_type]).model_validate(params)
        return params

    def transform(
        self,
        data: object = None,  # noqa: ARG002
    ) -> (
        list[Stream]
        | list[DispersionImage]
        | list[DispersionCurves]
        | list[VelocityModels]
        | list[Beam]
        | list[PetroModels]
    ):
        return LOAD_HANDLERS[self.data_type](file_paths=self.file_paths, **self.params)
