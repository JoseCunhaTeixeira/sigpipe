"""Dispersion: the energies of one wave (Rayleigh or Love) recorded under an acquisition, by
frequency and velocity, phase or group velocity as it says (`DispersionImage`; FTAN's by group
velocity); a curve of a mode's velocities at its frequencies (a mode a number, named with its wave
by `mode_name`: rayleigh_0 the fundamental mode of Rayleigh waves), of one wave, phase or group
velocities as it says (`DispersionCurve`); a window's curves, a mode each (`DispersionCurves`); a
mode's motion and stress with depth at a frequency (`Eigenfunctions`) and its energy integrals
(`EnergyIntegrals`). No object mixes kinds: waves, velocity types, or a curve's modes
(`of_one`)."""

from collections.abc import Iterable, Mapping
from typing import Annotated, ClassVar, Literal, Protocol, Self

import numpy as np
from pydantic import Field, field_validator, model_validator

from sigpipe.objects.acquisition.acquisition import AnyAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.model import Float32Array, Float64Array, Model, Positive, array_schema

AXIS_MARGIN_IN_STEPS = 0.01
"""How far apart two frequencies (or velocities) of an image's axis may be and be one, in the
axis' step: 1 % of a step, so axes computed apart and a band's edge on a grid frequency to float
noise (rfftfreq's 50.00000000000001 Hz) are one, while a value a part of a step off, between the
grid's, is another."""

# Which wave a curve or an image is of: Rayleigh waves, or Love waves.
type WaveType = Literal["rayleigh", "love"]
# Which velocities a curve or an image holds: the waves' phase velocities, or their group
# velocities (FTAN's).
type VelocityType = Literal["phase", "group"]


def mode_name(wave_type: WaveType, mode: int) -> str:
    """A mode's name, of its wave and its number: rayleigh_0 the fundamental mode of Rayleigh
    waves, love_1 the first higher mode of Love waves."""
    return f"{wave_type}_{mode}"


def of_one(subject: str, kind: str, values: Iterable[str]) -> None:
    """Raises ValueError naming `values` unless they are all one: "`subject` are of one `kind`:
    rayleigh and love given"."""
    given = list(dict.fromkeys(values))
    if len(given) > 1:
        raise ValueError(f"{subject} must be of one {kind}. Got {' and '.join(given)}.")


class DispersionImage(Model):
    """The energies (normalized, no unit) of `wave_type` waves recorded under `acquisition` (None:
    its source and receivers not known), by frequency (Hz) and velocity (m/s), phase velocity or
    group velocity as `velocity_type` says (FTAN's by group velocity, a trace each):
    `energies[i, j]` at `frequencies[i]` and `velocities[j]`; the place it describes, `position`
    (its receivers' middle; None: not known). Its file is HDF5."""

    HDF5: ClassVar[bool] = True

    energies: Annotated[Float32Array, array_schema(2)]
    frequencies_hz: Float64Array
    velocities_m_per_s: Float64Array
    wave_type: WaveType
    velocity_type: VelocityType
    acquisition: AnyAcquisition | None
    position: Coordinate | None

    @model_validator(mode="after")
    def _a_row_a_frequency(self) -> Self:
        shape = (len(self.frequencies_hz), len(self.velocities_m_per_s))
        if self.energies.shape != shape:
            raise ValueError(
                f"energies has shape {self.energies.shape}. It needs {shape[0]} rows (frequencies) "
                f"and {shape[1]} columns (velocities)."
            )
        return self


class DispersionCurve(Model):
    """The velocities (m/s) of mode `mode` (0 the fundamental mode) of `wave_type` waves at its
    frequencies (Hz), phase velocities or group velocities as `velocity_type` says, and their
    spread when known (m/s, one a frequency), under `acquisition` (None: picked under no known
    receivers, or modeled), at `position`, the place it describes (its image's, its column's;
    None: not known). A picked curve keeps the points it was made from (`picked_frequencies_hz`,
    `picked_velocities_m_per_s`: each column's peak, its outliers replaced, before the curve was
    smoothed and resampled; None where not known: modeled, inverted, or saved before)."""

    frequencies_hz: Float64Array
    velocities_m_per_s: Float64Array
    velocity_stds_m_per_s: Float64Array | None = None
    wave_type: WaveType
    velocity_type: VelocityType
    mode: int = Field(ge=0)
    acquisition: AnyAcquisition | None
    position: Coordinate | None
    picked_frequencies_hz: Float64Array | None = None
    picked_velocities_m_per_s: Float64Array | None = None

    @model_validator(mode="after")
    def _a_value_a_frequency(self) -> Self:
        frequency_count = len(self.frequencies_hz)
        if len(self.velocities_m_per_s) != frequency_count:
            raise ValueError(
                f"velocities_m_per_s has {len(self.velocities_m_per_s)} values for {frequency_count} frequencies"
            )
        if (
            self.velocity_stds_m_per_s is not None
            and len(self.velocity_stds_m_per_s) != frequency_count
        ):
            raise ValueError(
                f"velocity_stds_m_per_s has {len(self.velocity_stds_m_per_s)} values for {frequency_count} "
                "frequencies"
            )
        if (self.picked_frequencies_hz is None) != (self.picked_velocities_m_per_s is None):
            raise ValueError(
                "picked_frequencies_hz and picked_velocities_m_per_s go together: both or neither"
            )
        if (
            self.picked_frequencies_hz is not None
            and self.picked_velocities_m_per_s is not None
            and len(self.picked_velocities_m_per_s) != len(self.picked_frequencies_hz)
        ):
            raise ValueError(
                f"picked_velocities_m_per_s has {len(self.picked_velocities_m_per_s)} values "
                f"for {len(self.picked_frequencies_hz)} picked frequencies"
            )
        return self

    @property
    def wavelengths_m(self) -> np.ndarray:
        """Each point's wavelength (m), its velocity over its frequency."""
        return self.velocities_m_per_s / self.frequencies_hz

    @property
    def frequency_band_hz(self) -> tuple[float, float]:
        """Its lowest and its highest frequency (Hz)."""
        return float(self.frequencies_hz.min()), float(self.frequencies_hz.max())

    @property
    def wavelength_band_m(self) -> tuple[float, float]:
        """Its shortest and its longest wavelength (m)."""
        wavelengths_m = self.wavelengths_m
        return float(wavelengths_m.min()), float(wavelengths_m.max())


class Eigenfunctions(Model):
    """Mode `mode` (0 the fundamental mode) of `wave_type` waves at `frequency_hz` (Hz), where it
    travels at `phase_velocity_m_per_s` (m/s): its displacements and stresses (Pa) at each layer's
    top, `top_depths_m` (m) under the ground, as CPS normalizes them, the surface's displacement 1
    (the vertical one for Rayleigh waves). Rayleigh waves' horizontal and vertical; Love waves'
    horizontal alone (None the vertical ones)."""

    frequency_hz: Positive
    wave_type: WaveType
    mode: int = Field(ge=0)
    phase_velocity_m_per_s: Positive
    top_depths_m: Float64Array
    horizontal_displacements: Float64Array
    horizontal_stresses_pa: Float64Array
    vertical_displacements: Float64Array | None = None
    vertical_stresses_pa: Float64Array | None = None

    @model_validator(mode="after")
    def _columns_of_its_wave(self) -> Self:
        vertical = (self.vertical_displacements, self.vertical_stresses_pa)
        held = sum(column is not None for column in vertical)
        if self.wave_type == "rayleigh" and held < 2:
            raise ValueError(
                "Rayleigh eigenfunctions must hold vertical displacements and stresses."
            )
        if self.wave_type == "love" and held > 0:
            raise ValueError("Love eigenfunctions must hold no vertical displacement or stress.")
        columns = {
            "horizontal_displacements": self.horizontal_displacements,
            "horizontal_stresses_pa": self.horizontal_stresses_pa,
            "vertical_displacements": self.vertical_displacements,
            "vertical_stresses_pa": self.vertical_stresses_pa,
        }
        sizes = {name: len(values) for name, values in columns.items() if values is not None}
        if any(size != len(self.top_depths_m) for size in sizes.values()):
            raise ValueError(
                f"Each column needs one value per depth. Got {len(self.top_depths_m)} depths and "
                f"{sizes}."
            )
        return self


class EnergyIntegrals(Model):
    """Mode `mode`'s energy integrals of `wave_type` waves at its frequencies (Hz), where it travels
    at its phase velocities (m/s), for its eigenfunctions as Eigenfunctions holds them, per m² of
    the surface's displacement: Aki and Richards' (2002, §7.4) I1 to I4, CPS's I0 to I3, which
    Rayleigh's principle ties at the mode's root, w²·I0 = k²·I1 + k·I2 + I3. For Rayleigh waves,
    r1 and r2 the horizontal and vertical displacements (Aki and Richards' signs, z down) and r'
    their derivatives in depth:
    - `kinetic_energies_kg_per_m2`, I0 = ½∫rho(r1² + r2²)dz (kg/m²);
    - `horizontal_strain_energies_n_per_m`, I1 = ½∫[(λ + 2μ)r1² + μr2²]dz (N/m), the strain's part in k²;
    - `mixed_strain_energies_n_per_m2`, I2 = ∫[λr1r2' - μr2r1']dz (N/m²), its part in k;
    - `vertical_strain_energies_n_per_m3`, I3 = ½∫[(λ + 2μ)r2'² + μr1'²]dz (N/m³).
    For Love waves, l1 the displacement: I0 = ½∫rho·l1²dz, I1 = ½∫μl1²dz, I2 = 0, I3 =
    ½∫μl1'²dz."""

    frequencies_hz: Float64Array
    wave_type: WaveType
    mode: int = Field(ge=0)
    phase_velocities_m_per_s: Float64Array
    kinetic_energies_kg_per_m2: Float64Array
    horizontal_strain_energies_n_per_m: Float64Array
    mixed_strain_energies_n_per_m2: Float64Array
    vertical_strain_energies_n_per_m3: Float64Array

    @model_validator(mode="after")
    def _a_value_a_frequency(self) -> Self:
        frequency_count = len(self.frequencies_hz)
        for name in (
            "phase_velocities_m_per_s",
            "kinetic_energies_kg_per_m2",
            "horizontal_strain_energies_n_per_m",
            "mixed_strain_energies_n_per_m2",
            "vertical_strain_energies_n_per_m3",
        ):
            if len(getattr(self, name)) != frequency_count:
                raise ValueError(
                    f"{name} has {len(getattr(self, name))} values for {frequency_count} frequencies"
                )
        return self

    @property
    def wavenumbers_rad_per_m(self) -> np.ndarray:
        """k = 2πf / c (rad/m), one a frequency."""
        return 2 * np.pi * self.frequencies_hz / self.phase_velocities_m_per_s

    @property
    def group_velocities_m_per_s(self) -> np.ndarray:
        """U = (I1 + I2 / 2k) / (c·I0) (m/s), one a frequency: exact at the mode's root, as
        mode_velocities' group velocities, which the core computes so."""
        return (
            self.horizontal_strain_energies_n_per_m
            + self.mixed_strain_energies_n_per_m2 / (2 * self.wavenumbers_rad_per_m)
        ) / (self.phase_velocities_m_per_s * self.kinetic_energies_kg_per_m2)


class OfAKind(Protocol):
    """A dispersion object of one wave and one velocity type (an image, a curve, a section)."""

    @property
    def wave_type(self) -> WaveType: ...

    @property
    def velocity_type(self) -> VelocityType: ...


def of_one_kind(subject: str, objects: Iterable[OfAKind]) -> None:
    """Raises ValueError unless `objects` (images, curves, sections) are of one wave and one
    velocity type (of_one)."""
    given = list(objects)
    of_one(subject, "wave", (one.wave_type for one in given))
    of_one(subject, "velocity type", (one.velocity_type for one in given))


def known_position(curve: DispersionCurve) -> Coordinate:
    """The place `curve` describes, where it is known; ValueError where it is not (None): what
    stands at a place (an inversion's column) cannot stand without it."""
    if curve.position is None:
        raise ValueError("The curve has no position, and it is needed here.")
    return curve.position


class DispersionCurves(Model):
    """A window's curves, of one wave and one velocity type, one a mode, in the modes' order."""

    curves: tuple[DispersionCurve, ...] = Field(min_length=1)

    @field_validator("curves")
    @classmethod
    def _a_curve_a_mode(cls, curves: tuple[DispersionCurve, ...]) -> tuple[DispersionCurve, ...]:
        of_one_kind("A window's curves", curves)
        modes = [curve.mode for curve in curves]
        if twice := sorted({mode for mode in modes if modes.count(mode) > 1}):
            given = ", ".join(mode_name(curves[0].wave_type, mode) for mode in twice)
            raise ValueError(f"A window holds one curve per mode. Given twice: {given}.")
        return tuple(sorted(curves, key=lambda curve: curve.mode))


class OfAMode(Protocol):
    """A product of one wave's mode along a profile (a pseudo-section, a comparison's grids)."""

    @property
    def wave_type(self) -> WaveType: ...

    @property
    def mode(self) -> int: ...


def under_mode_names(subject: str, products: Mapping[str, OfAMode]) -> None:
    """Raises ValueError unless each of `products` is under its mode's name (mode_name) and all
    are of one wave."""
    for name, product in products.items():
        named = mode_name(product.wave_type, product.mode)
        if name != named:
            raise ValueError(
                f"{subject}: the one under {name} is {named}. Each must be under its own mode's "
                "name."
            )
    of_one(subject, "wave", (product.wave_type for product in products.values()))
