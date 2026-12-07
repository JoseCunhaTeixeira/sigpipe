"""Dispersion: the energies of one wave (Rayleigh or Love) recorded under an acquisition, by
frequency and velocity, phase or group velocity as it says (`DispersionImage`; FTAN's by group
velocity); a curve of a mode's velocities at its frequencies (a mode a number, named with its wave
by `mode_name`: rayleigh_0 the fundamental mode of Rayleigh waves), of one wave, phase or group
velocities as it says (`DispersionCurve`); a window's curves, a mode each (`DispersionCurves`); a
mode's motion and stress with depth at a frequency (`Eigenfunctions`) and its energy integrals
(`EnergyIntegrals`); a mode's curves along a line (`DispersionSection`), and its phase velocities on
grids by frequency and by wavelength (`PseudoSection`). No object mixes kinds: waves, velocity
types, or a section's modes (`of_one`)."""

from collections.abc import Iterable, Mapping, Sequence
from typing import ClassVar, Literal, Protocol, Self

import numpy as np
from pydantic import Field, field_validator, model_validator

from sigpipe.objects.acquisition import AnyAcquisition
from sigpipe.objects.model import Array, Float32Array, Float64Array, Model

# The frequencies, and the wavelengths, of a pseudo-section's grids.
PSEUDO_SECTION_POINTS = 200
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
        raise ValueError(f"{subject} are of one {kind}: {' and '.join(given)} given")


class DispersionImage(Model):
    """The energies (normalized, no unit) of `wave_type` waves recorded under `acquisition`, by
    frequency (Hz) and velocity (m/s), phase velocity or group velocity as `velocity_type` says
    (FTAN's by group velocity, a trace each): `energies[i, j]` at `frequencies[i]` and
    `velocities[j]`. Its file is HDF5."""

    HDF5: ClassVar[bool] = True

    energies: Float32Array
    frequencies: Float64Array
    velocities: Float64Array
    wave_type: WaveType
    velocity_type: VelocityType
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


class DispersionCurve(Model):
    """The velocities (m/s) of mode `mode` (0 the fundamental mode) of `wave_type` waves at its
    frequencies (Hz), phase velocities or group velocities as `velocity_type` says, and their
    spread when known (m/s, one a frequency), under `acquisition`."""

    frequencies: Float64Array
    velocities: Float64Array
    velocity_stds: Float64Array | None = None
    wave_type: WaveType
    velocity_type: VelocityType
    mode: int = Field(ge=0)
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


class Eigenfunctions(Model):
    """Mode `mode` (0 the fundamental mode) of `wave_type` waves at `frequency` (Hz), where it
    travels at `phase_velocity` (m/s): its displacements and stresses (Pa) at each layer's top,
    `depths` (m) under the ground, as CPS normalizes them, the surface's displacement 1 (the
    vertical one for Rayleigh waves). Rayleigh waves' horizontal and vertical; Love waves'
    horizontal alone (None the vertical ones)."""

    frequency: float = Field(gt=0, allow_inf_nan=False)
    wave_type: WaveType
    mode: int = Field(ge=0)
    phase_velocity: float = Field(gt=0, allow_inf_nan=False)
    depths: Float64Array
    horizontal_displacements: Float64Array
    horizontal_stresses: Float64Array
    vertical_displacements: Float64Array | None = None
    vertical_stresses: Float64Array | None = None

    @model_validator(mode="after")
    def _columns_of_its_wave(self) -> Self:
        vertical = (self.vertical_displacements, self.vertical_stresses)
        held = sum(column is not None for column in vertical)
        if self.wave_type == "rayleigh" and held < 2:
            raise ValueError(
                "Rayleigh waves' eigenfunctions hold vertical displacements and stresses"
            )
        if self.wave_type == "love" and held > 0:
            raise ValueError("Love waves' eigenfunctions hold no vertical displacement nor stress")
        columns = {
            "horizontal_displacements": self.horizontal_displacements,
            "horizontal_stresses": self.horizontal_stresses,
            "vertical_displacements": self.vertical_displacements,
            "vertical_stresses": self.vertical_stresses,
        }
        sizes = {name: len(values) for name, values in columns.items() if values is not None}
        if any(size != len(self.depths) for size in sizes.values()):
            raise ValueError(
                f"one value a depth in each column, got {len(self.depths)} depths and {sizes}"
            )
        return self


class EnergyIntegrals(Model):
    """Mode `mode`'s energy integrals of `wave_type` waves at its frequencies (Hz), where it travels
    at its phase velocities (m/s), for its eigenfunctions as Eigenfunctions holds them, per m² of
    the surface's displacement: Aki and Richards' (2002, §7.4) I1 to I4, CPS's I0 to I3, which
    Rayleigh's principle ties at the mode's root, w²·I0 = k²·I1 + k·I2 + I3. For Rayleigh waves,
    r1 and r2 the horizontal and vertical displacements (Aki and Richards' signs, z down) and r'
    their derivatives in depth:
    - `kinetic_energies`, I0 = ½∫rho(r1² + r2²)dz (kg/m²);
    - `horizontal_strain_energies`, I1 = ½∫[(λ + 2μ)r1² + μr2²]dz (N/m), the strain's part in k²;
    - `mixed_strain_energies`, I2 = ∫[λr1r2' - μr2r1']dz (N/m²), its part in k;
    - `vertical_strain_energies`, I3 = ½∫[(λ + 2μ)r2'² + μr1'²]dz (N/m³).
    For Love waves, l1 the displacement: I0 = ½∫rho·l1²dz, I1 = ½∫μl1²dz, I2 = 0, I3 =
    ½∫μl1'²dz."""

    frequencies: Float64Array
    wave_type: WaveType
    mode: int = Field(ge=0)
    phase_velocities: Float64Array
    kinetic_energies: Float64Array
    horizontal_strain_energies: Float64Array
    mixed_strain_energies: Float64Array
    vertical_strain_energies: Float64Array

    @model_validator(mode="after")
    def _a_value_a_frequency(self) -> Self:
        n = len(self.frequencies)
        for name in (
            "phase_velocities",
            "kinetic_energies",
            "horizontal_strain_energies",
            "mixed_strain_energies",
            "vertical_strain_energies",
        ):
            if len(getattr(self, name)) != n:
                raise ValueError(
                    f"{name} has {len(getattr(self, name))} values for {n} frequencies"
                )
        return self

    @property
    def wavenumbers(self) -> np.ndarray:
        """k = 2πf / c (rad/m), one a frequency."""
        return 2 * np.pi * self.frequencies / self.phase_velocities

    @property
    def group_velocities(self) -> np.ndarray:
        """U = (I1 + I2 / 2k) / (c·I0) (m/s), one a frequency: exact at the mode's root, where a
        difference of phase velocities is not."""
        return (
            self.horizontal_strain_energies + self.mixed_strain_energies / (2 * self.wavenumbers)
        ) / (self.phase_velocities * self.kinetic_energies)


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
            raise ValueError(f"A window holds one curve a mode; given twice: {given}")
        return tuple(sorted(curves, key=lambda curve: curve.mode))


class DispersionSection(Model):
    """A mode's curves along a line, of one wave and one velocity type, one a position (its
    acquisition's middle), in the positions' order."""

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
        positions = [curve.acquisition.xmid for curve in curves]
        if len(positions) != len(set(positions)):
            raise ValueError("A section holds one curve a position")
        return tuple(sorted(curves, key=lambda curve: curve.acquisition.xmid))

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
    def positions(self) -> np.ndarray:
        """Its curves' positions (m), in order."""
        return np.array([curve.acquisition.xmid for curve in self.curves])

    def to_grid(self, points: int = PSEUDO_SECTION_POINTS) -> PseudoSection:
        """The section on grids of `points` frequencies and wavelengths (pseudo_section)."""
        return pseudo_section(self.positions.tolist(), self.curves, points)


class PseudoSection(Model):
    """Mode `mode`'s phase velocities of `wave_type` waves along the line, on common grids: by
    position and frequency, and by position and wavelength (NaN where a window's curve does not
    reach)."""

    wave_type: WaveType
    mode: int = Field(ge=0)
    positions: Array
    frequencies: Array
    phase_velocities_by_frequency: Float32Array
    wavelengths: Array
    phase_velocities_by_wavelength: Float32Array


class OfAMode(Protocol):
    """A product of one wave's mode along a line (a pseudo-section, a comparison's grids)."""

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
            raise ValueError(f"{subject}: the one under {name} is of {named}")
    of_one(subject, "wave", (product.wave_type for product in products.values()))


def pseudo_section(
    positions: Sequence[float],
    curves: Sequence[DispersionCurve | None],
    points: int = PSEUDO_SECTION_POINTS,
) -> PseudoSection:
    """The pseudo-section of `curves`, one wave's mode's phase velocities one per position (None
    where a window has none), on grids of `points` frequencies and wavelengths spanning them
    all."""
    picked = [curve for curve in curves if curve is not None]
    if not picked:
        raise ValueError("A pseudo-section needs at least one curve")
    of_one("A pseudo-section's curves", "wave", (curve.wave_type for curve in picked))
    of_one(
        "A pseudo-section's curves",
        "mode",
        (mode_name(curve.wave_type, curve.mode) for curve in picked),
    )
    if any(curve.velocity_type != "phase" for curve in picked):
        raise ValueError(
            "A pseudo-section is of phase velocities: a wavelength is a phase velocity over its "
            "frequency"
        )
    frequencies = np.linspace(
        min(float(curve.frequencies.min()) for curve in picked),
        max(float(curve.frequencies.max()) for curve in picked),
        points,
    )
    by_frequency = np.full((len(positions), points), np.nan, dtype=np.float32)
    lengths = [None if curve is None else curve.velocities / curve.frequencies for curve in curves]
    wavelengths = np.linspace(
        min(float(one.min()) for one in lengths if one is not None),
        max(float(one.max()) for one in lengths if one is not None),
        points,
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
        wave_type=picked[0].wave_type,
        mode=picked[0].mode,
        positions=np.asarray(positions),
        frequencies=frequencies,
        phase_velocities_by_frequency=by_frequency,
        wavelengths=wavelengths,
        phase_velocities_by_wavelength=by_wavelength,
    )
