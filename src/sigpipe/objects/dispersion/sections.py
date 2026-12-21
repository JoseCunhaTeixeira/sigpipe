"""Dispersion along a profile: the curves of one mode picked along it (DispersionSection),
their pseudo-section on grids (PseudoSection), and the picked curves against those a
model gives back (ComparisonGrids)."""

from typing import Annotated, ClassVar, Self

import numpy as np
from pydantic import Field, field_validator, model_validator

from sigpipe.objects.coordinate import position_order
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    VelocityType,
    WaveType,
    mode_name,
    of_one,
    of_one_kind,
)
from sigpipe.objects.model import Float32Array, Float64Array, Model, array_schema, check_shapes

# The grids a comparison holds by frequency and by wavelength: each name's start and its unit.
_COMPARED = (
    ("observed_phase_velocities", "_m_per_s"),
    ("predicted_phase_velocities", "_m_per_s"),
    ("phase_velocity_residual_fractions", ""),
)


class ComparisonGrids(Model):
    """The pseudo-section comparison of mode `mode` of `wave_type` waves' phase velocities on
    grids: observed (picked), predicted and their residual (a fraction of the predicted), by
    position and frequency, and by position and wavelength (as a pseudo-section's)."""

    HDF5: ClassVar[bool] = True

    wave_type: WaveType
    mode: int = Field(ge=0)
    positions_m: Float64Array
    frequencies_hz: Float64Array
    wavelengths_m: Float64Array
    observed_phase_velocities_by_frequency_m_per_s: Annotated[
        Float32Array, array_schema(2, nullable=True)
    ]
    predicted_phase_velocities_by_frequency_m_per_s: Annotated[
        Float32Array, array_schema(2, nullable=True)
    ]
    phase_velocity_residual_fractions_by_frequency: Annotated[
        Float32Array, array_schema(2, nullable=True)
    ]
    observed_phase_velocities_by_wavelength_m_per_s: Annotated[
        Float32Array, array_schema(2, nullable=True)
    ]
    predicted_phase_velocities_by_wavelength_m_per_s: Annotated[
        Float32Array, array_schema(2, nullable=True)
    ]
    phase_velocity_residual_fractions_by_wavelength: Annotated[
        Float32Array, array_schema(2, nullable=True)
    ]

    @model_validator(mode="after")
    def _on_its_axes(self) -> Self:
        positions = self.positions_m.size
        by_frequency = tuple(f"{one}_by_frequency{unit}" for one, unit in _COMPARED)
        by_wavelength = tuple(f"{one}_by_wavelength{unit}" for one, unit in _COMPARED)
        check_shapes(
            self, (positions, self.frequencies_hz.size), by_frequency, "positions and frequencies"
        )
        check_shapes(
            self, (positions, self.wavelengths_m.size), by_wavelength, "positions and wavelengths"
        )
        return self


class DispersionSection(Model):
    """A mode's curves along a profile, of one wave and one velocity type, one a position (each
    curve's own, known; position_order's), in the positions' order."""

    curves: tuple[DispersionCurve, ...] = Field(min_length=1)

    @field_validator("curves")
    @classmethod
    def _a_curve_a_position(
        cls, curves: tuple[DispersionCurve, ...]
    ) -> tuple[DispersionCurve, ...]:
        of_one_kind("A section's curves", curves)
        of_one(
            "A section's curves",
            "mode",
            (mode_name(curve.wave_type, curve.mode) for curve in curves),
        )
        positions_m: list[float] = []
        for curve in curves:
            if curve.position is None:
                raise ValueError("A section's curves each need a position. One has none.")
            positions_m.append(curve.position.x_m)
        return tuple(curves[index] for index in position_order(positions_m, "A section's curves"))

    @property
    def wave_type(self) -> WaveType:
        return self.curves[0].wave_type

    @property
    def velocity_type(self) -> VelocityType:
        return self.curves[0].velocity_type

    @property
    def mode(self) -> int:
        return self.curves[0].mode

    @property
    def positions_m(self) -> np.ndarray:
        """Its curves' positions (m), in order."""
        return np.array([curve.position.x_m for curve in self.curves if curve.position is not None])


class PseudoSection(Model):
    """Mode `mode`'s phase velocities of `wave_type` waves along the profile, on common grids: by
    position and frequency, and by position and wavelength (NaN where a window's curve does not
    reach)."""

    HDF5: ClassVar[bool] = True

    wave_type: WaveType
    mode: int = Field(ge=0)
    positions_m: Float64Array
    frequencies_hz: Float64Array
    phase_velocities_by_frequency_m_per_s: Annotated[Float32Array, array_schema(2, nullable=True)]
    wavelengths_m: Float64Array
    phase_velocities_by_wavelength_m_per_s: Annotated[Float32Array, array_schema(2, nullable=True)]

    @model_validator(mode="after")
    def _on_its_axes(self) -> Self:
        positions = self.positions_m.size
        check_shapes(
            self,
            (positions, self.frequencies_hz.size),
            ("phase_velocities_by_frequency_m_per_s",),
            "positions and frequencies",
        )
        check_shapes(
            self,
            (positions, self.wavelengths_m.size),
            ("phase_velocities_by_wavelength_m_per_s",),
            "positions and wavelengths",
        )
        return self
