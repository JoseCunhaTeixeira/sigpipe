"""Dispersion: the energies recorded under an acquisition by frequency and velocity, phase or
group velocity as it says (`DispersionImage`; FTAN's by group velocity); a mode (`Mode`), a curve
of its velocities at its frequencies under an acquisition, phase or group velocities as it says
(`DispersionCurve`), a window's curves, a mode each (`DispersionCurves`), a mode's curves along a
line (`DispersionSection`), and its phase velocities on grids by frequency and by wavelength
(`PseudoSection`)."""

from collections.abc import Sequence
from functools import total_ordering
from typing import ClassVar, Literal, Self

import numpy as np
from pydantic import Field, field_validator, model_validator

from sigpipe.objects.acquisition import AnyAcquisition
from sigpipe.objects.model import Array, Float32Array, Model

# The frequencies, and the wavelengths, of a pseudo-section's grids.
PSEUDO_SECTION_POINTS = 200
# Which velocities a curve or an image holds: the waves' phase velocities, or their group
# velocities (FTAN's).
type VelocityType = Literal["phase", "group"]


class DispersionImage(Model):
    """The energies (normalized, no unit) of the waves recorded under `acquisition`, by
    frequency (Hz) and velocity (m/s), phase velocity or group velocity as `velocity_type` says
    (FTAN's by group velocity, a trace each): `energies[i, j]` at `frequencies[i]` and
    `velocities[j]`. Its file is HDF5."""

    HDF5: ClassVar[bool] = True

    energies: Float32Array
    frequencies: Float32Array
    velocities: Float32Array
    velocity_type: VelocityType = "phase"
    acquisition: AnyAcquisition

    @model_validator(mode="after")
    def _a_row_a_frequency(self) -> Self:
        shape = (len(self.frequencies), len(self.velocities))
        if self.energies.shape != shape:
            raise ValueError(
                f"energies of shape {self.energies.shape} for {shape[0]} frequencies and "
                f"{shape[1]} velocities: a row a frequency, a column a velocity"
            )
        return self


@total_ordering
class Mode(Model):
    """Wave type (e.g. "R" for Rayleigh, "L" for Love, "SH") and mode number; ordered and hashed
    as the tuple (wave, number)."""

    wave: str = Field(min_length=1)
    number: int = Field(ge=0)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Mode):
            return NotImplemented
        return (self.wave, self.number) < (other.wave, other.number)

    @property
    def label(self) -> str:
        """The mode as a label, its wave then its number: "M0", "R1"."""
        return f"{self.wave}{self.number}"

    @classmethod
    def from_label(cls, label: str) -> Mode:
        """The mode a label names: "M0" is Mode(wave="M", number=0)."""
        wave = label.rstrip("0123456789")
        if not wave or wave == label:
            raise ValueError(f"A mode label is a wave then a number, e.g. M0; got {label!r}")
        return cls(wave=wave, number=int(label[len(wave) :]))


class DispersionCurve(Model):
    """The velocities (m/s) of `mode` at its frequencies (Hz), phase velocities or group
    velocities as `velocity_type` says, and their spread when known (m/s, one a frequency), under
    `acquisition`."""

    frequencies: Float32Array
    velocities: Float32Array
    velocity_stds: Float32Array | None = None
    velocity_type: VelocityType = "phase"
    mode: Mode
    acquisition: AnyAcquisition

    @model_validator(mode="after")
    def _a_value_a_frequency(self) -> Self:
        n = len(self.frequencies)
        if len(self.velocities) != n:
            raise ValueError(f"velocities has {len(self.velocities)} values for {n} frequencies")
        if self.velocity_stds is not None and len(self.velocity_stds) != n:
            raise ValueError(
                f"velocity_stds has {len(self.velocity_stds)} values for {n} frequencies"
            )
        return self


def _of_one_velocity_type(curves: tuple[DispersionCurve, ...]) -> None:
    """Raises ValueError unless `curves` are all phase velocities, or all group velocities."""
    if len({curve.velocity_type for curve in curves}) > 1:
        raise ValueError("A window's curves, and a section's, are of one velocity type")


class DispersionCurves(Model):
    """A window's curves, of one velocity type, one a mode, in the modes' order."""

    curves: tuple[DispersionCurve, ...] = Field(min_length=1)

    @field_validator("curves")
    @classmethod
    def _a_curve_a_mode(cls, curves: tuple[DispersionCurve, ...]) -> tuple[DispersionCurve, ...]:
        _of_one_velocity_type(curves)
        modes = [curve.mode for curve in curves]
        if twice := sorted({mode.label for mode in modes if modes.count(mode) > 1}):
            raise ValueError(f"A window holds one curve a mode; given twice: {', '.join(twice)}")
        return tuple(sorted(curves, key=lambda curve: curve.mode))


class DispersionSection(Model):
    """A mode's curves along a line, of one velocity type, one a position (its acquisition's
    middle), in the positions' order."""

    curves: tuple[DispersionCurve, ...] = Field(min_length=1)

    @field_validator("curves")
    @classmethod
    def _a_curve_a_position(
        cls, curves: tuple[DispersionCurve, ...]
    ) -> tuple[DispersionCurve, ...]:
        if len({curve.mode for curve in curves}) != 1:  # pyright: ignore[reportUnhashable]
            raise ValueError("A section holds the curves of one mode")
        _of_one_velocity_type(curves)
        positions = [curve.acquisition.xmid for curve in curves]
        if len(positions) != len(set(positions)):
            raise ValueError("A section holds one curve a position")
        return tuple(sorted(curves, key=lambda curve: curve.acquisition.xmid))

    @property
    def positions(self) -> np.ndarray:
        """Its curves' positions (m), in order."""
        return np.array([curve.acquisition.xmid for curve in self.curves], dtype=np.float32)

    def to_grid(self, points: int = PSEUDO_SECTION_POINTS) -> PseudoSection:
        """The section on grids of `points` frequencies and wavelengths (pseudo_section)."""
        return pseudo_section(self.positions.tolist(), self.curves, points)


class PseudoSection(Model):
    """A mode's phase velocities along the line, on common grids: by position and frequency, and
    by position and wavelength (NaN where a window's curve does not reach)."""

    positions: Array
    frequencies: Array
    phase_velocities_by_frequency: Array
    wavelengths: Array
    phase_velocities_by_wavelength: Array


def pseudo_section(
    positions: Sequence[float],
    curves: Sequence[DispersionCurve | None],
    points: int = PSEUDO_SECTION_POINTS,
) -> PseudoSection:
    """The pseudo-section of `curves`, phase velocities one per position (None where a window
    has none), on grids of `points` frequencies and wavelengths spanning them all."""
    picked = [curve for curve in curves if curve is not None]
    if not picked:
        raise ValueError("A pseudo-section needs at least one curve")
    if any(curve.velocity_type != "phase" for curve in picked):
        raise ValueError(
            "A pseudo-section is of phase velocities: a wavelength is a phase velocity over its "
            "frequency"
        )
    frequencies = np.linspace(
        min(float(curve.frequencies.min()) for curve in picked),
        max(float(curve.frequencies.max()) for curve in picked),
        points,
        dtype=np.float32,
    )
    by_frequency = np.full((len(positions), points), np.nan, dtype=np.float32)
    lengths = [None if curve is None else curve.velocities / curve.frequencies for curve in curves]
    wavelengths = np.linspace(
        min(float(one.min()) for one in lengths if one is not None),
        max(float(one.max()) for one in lengths if one is not None),
        points,
        dtype=np.float32,
    )
    by_wavelength = np.full((len(positions), points), np.nan, dtype=np.float32)
    for i, (curve, length) in enumerate(zip(curves, lengths, strict=True)):
        if curve is None or length is None:
            continue
        within = (frequencies >= curve.frequencies.min()) & (frequencies <= curve.frequencies.max())
        by_frequency[i, within] = np.interp(
            frequencies[within], curve.frequencies, curve.velocities
        )
        order = np.argsort(length)
        ordered, velocities = length[order], curve.velocities[order]
        within = (wavelengths >= ordered.min()) & (wavelengths <= ordered.max())
        by_wavelength[i, within] = np.interp(wavelengths[within], ordered, velocities)
    return PseudoSection(
        positions=np.asarray(positions, dtype=np.float32),
        frequencies=frequencies,
        phase_velocities_by_frequency=by_frequency,
        wavelengths=wavelengths,
        phase_velocities_by_wavelength=by_wavelength,
    )
