"""A stream's spectra: each trace's amplitude spectrum at its receiver along the line, and the band
drawn over them, written as HDF5 (`Model.save`)."""

from typing import ClassVar, Self

from pydantic import model_validator

from sigpipe.objects.model import Float32Array, Float64Array, Model


class TraceSpectra(Model):
    """Each trace's amplitude spectrum (`amplitudes`, a row a trace, 0 to 1 of its own largest) at
    its receiver's position along the line (`positions`, m), at `frequencies` (Hz, 0 to
    Nyquist); the band drawn over them (`min_frequency` to `max_frequency`, Hz: the usable band
    its stream's measures found), none when neither is given."""

    HDF5: ClassVar[bool] = True

    positions: Float64Array
    frequencies: Float64Array
    amplitudes: Float32Array
    min_frequency: float | None = None
    max_frequency: float | None = None

    @model_validator(mode="after")
    def _a_spectrum_a_position(self) -> Self:
        shape = (self.positions.size, self.frequencies.size)
        if self.amplitudes.shape != shape:
            raise ValueError(
                f"A stream's spectra are positions x frequencies, {shape}: "
                f"got {self.amplitudes.shape}"
            )
        if self.min_frequency is None or self.max_frequency is None:
            if self.min_frequency is not None or self.max_frequency is not None:
                raise ValueError("The band over a stream's spectra is both its bounds or none")
        elif self.max_frequency <= self.min_frequency:
            raise ValueError(
                f"max_frequency ({self.max_frequency:g}) must be greater than min_frequency "
                f"({self.min_frequency:g})"
            )
        return self
