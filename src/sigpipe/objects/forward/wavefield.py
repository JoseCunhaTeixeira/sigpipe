"""A shot's waves over the section, frame by frame (Wavefield): the motion of the ground on a
regular grid, as a shot's own SPECFEM2D run dumps it (algorithms.forward.waveform.fullwave)."""

from typing import Annotated, ClassVar, Self

from pydantic import model_validator

from sigpipe.objects.model import Float32Array, Float64Array, Model, array_schema
from sigpipe.objects.records.stream import MotionQuantity


class Wavefield(Model):
    """A shot's waves over the section on a regular grid, frame by frame: `positions_m` (its
    columns, m along the profile, increasing), `elevations_m` (its rows, m, from the top down),
    `times_s` (each frame's time in the shot's record, s), and the ground's motion there,
    `vertical_amplitudes` (downward positive, as the records') and `horizontal_amplitudes` (along
    the profile, toward its increasing positions), each (frames, rows, columns), of the motion
    `quantity` (a displacement in m, a velocity in m/s or an acceleration in m/s²), NaN at the
    grid points above the ground's surface. Saved and loaded as HDF5."""

    HDF5: ClassVar[bool] = True

    positions_m: Float64Array
    elevations_m: Float64Array
    times_s: Float64Array
    vertical_amplitudes: Annotated[Float32Array, array_schema(3, nullable=True)]
    horizontal_amplitudes: Annotated[Float32Array, array_schema(3, nullable=True)]
    quantity: MotionQuantity

    @model_validator(mode="after")
    def _on_its_grid(self) -> Self:
        shape = (self.times_s.size, self.elevations_m.size, self.positions_m.size)
        for name, amplitudes in (
            ("vertical_amplitudes", self.vertical_amplitudes),
            ("horizontal_amplitudes", self.horizontal_amplitudes),
        ):
            if amplitudes.shape != shape:
                raise ValueError(
                    f"{name} must be (frames, rows, columns), {shape} here, got {amplitudes.shape}"
                )
        return self
