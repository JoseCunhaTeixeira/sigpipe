"""A stream's spectra: each trace's amplitude spectrum at its receiver along the profile, and the
band drawn over them, written as HDF5 (`Model.save`)."""

from typing import Annotated, ClassVar, Self

from pydantic import model_validator

from sigpipe.objects.model import Float32Array, Float64Array, Model, array_schema


class TraceSpectra(Model):
    """Each trace's amplitude spectrum (`amplitudes`, a row a trace, 0 to 1 of its own largest) at
    its receiver's position along the profile (`positions_m`, m), at `frequencies_hz` (Hz, 0 to
    Nyquist); the band drawn over them (`min_frequency_hz` to `max_frequency_hz`, Hz: the usable
    band its stream's measures found), none when neither is given."""

    HDF5: ClassVar[bool] = True

    positions_m: Float64Array
    frequencies_hz: Float64Array
    amplitudes: Annotated[Float32Array, array_schema(2)]
    min_frequency_hz: float | None = None
    max_frequency_hz: float | None = None

    @model_validator(mode="after")
    def _a_spectrum_a_position(self) -> Self:
        shape = (self.positions_m.size, self.frequencies_hz.size)
        if self.amplitudes.shape != shape:
            raise ValueError(
                f"A stream's spectra must be positions by frequencies, {shape}. Got "
                f"{self.amplitudes.shape}."
            )
        if self.min_frequency_hz is None or self.max_frequency_hz is None:
            if self.min_frequency_hz is not None or self.max_frequency_hz is not None:
                raise ValueError(
                    "A stream's spectra band needs both min_frequency_hz and max_frequency_hz, or "
                    "neither."
                )
        elif self.max_frequency_hz <= self.min_frequency_hz:
            raise ValueError(
                f"max_frequency_hz ({self.max_frequency_hz:g}) must be greater than "
                "min_frequency_hz "
                f"({self.min_frequency_hz:g})"
            )
        return self
