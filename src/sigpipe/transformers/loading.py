from pathlib import Path
from typing import Any

from pydantic import Field, ValidationInfo, field_validator

from sigpipe.base.beamforming import Beam
from sigpipe.base.methods import refused_parameters
from sigpipe.base.stream import Stream
from sigpipe.base.transformer import Transformer
from sigpipe.dataio.registry import LOAD_HANDLERS
from sigpipe.objects.dispersion import DispersionCurves, DispersionImage, GroupDispersionImage
from sigpipe.objects.petro_model import PetroModel
from sigpipe.objects.velocity_model import VelocityModel


class Load(
    Transformer[
        object,
        Stream
        | DispersionImage
        | GroupDispersionImage
        | DispersionCurves
        | VelocityModel
        | Beam
        | PetroModel,
    ]
):
    """Files read as data of a kind (`data_type`: stream, dispersion_image,
    group_dispersion_image, dispersion_curves, seismic, gero_active, gero_passive,
    velocity_models, beam, petro_models), with the reader's parameters, checked when built."""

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
        if data_type is not None and (
            problems := refused_parameters(LOAD_HANDLERS[data_type], params)
        ):
            raise ValueError(" ".join(problems))
        return params

    def transform(
        self,
        data: object = None,  # noqa: ARG002
    ) -> (
        list[Stream]
        | list[DispersionImage]
        | list[GroupDispersionImage]
        | list[DispersionCurves]
        | list[VelocityModel]
        | list[Beam]
        | list[PetroModel]
    ):
        return LOAD_HANDLERS[self.data_type](file_paths=self.file_paths, **self.params)
