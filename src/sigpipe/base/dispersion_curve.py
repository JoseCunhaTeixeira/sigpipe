from collections.abc import Iterator, Sequence
from enum import StrEnum
from functools import total_ordering
from typing import Self

import numpy as np
from pydantic import field_validator, model_validator

from sigpipe.objects.acquisition import AnyAcquisition
from sigpipe.objects.model import Array, Float32Array, Model

from ._repr import array_repr

# The frequencies, and the wavelengths, of a pseudo-section's grids.
PSEUDO_SECTION_POINTS = 200


class VelocityType(StrEnum):
    UNKNOWN = ""
    PHASE = "phase"
    GROUP = "group"


@total_ordering
class Mode(Model):
    """Wave type (e.g. "R" for Rayleigh, "L" for Love, "SH") and mode number; ordered and hashed
    as the tuple (wave, number)."""

    wave: str
    number: int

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
    fs: Float32Array
    vs: Float32Array
    mode: Mode
    acquisition: AnyAcquisition
    vs_err: Float32Array | None = None
    type: VelocityType = VelocityType.UNKNOWN

    @model_validator(mode="after")
    def _checks(self) -> Self:
        if len(self.fs) != len(self.vs):
            raise ValueError(
                f"fs and vs arrays must have the same length, got {len(self.fs)} and {len(self.vs)}"
            )
        if not self.mode.wave:
            raise ValueError("Mode wave type must be a non-empty string")
        if self.mode.number < 0:
            raise ValueError(f"Mode number must be non-negative, got {self.mode.number}")
        return self

    def __repr__(self) -> str:
        return (
            f"DispersionCurve(fs={array_repr(self.fs)}, vs={array_repr(self.vs)}, "
            f"mode={self.mode!r}, acquisition={self.acquisition!r}, "
            f"vs_err={array_repr(self.vs_err)}, type={self.type!r})"
        )


class DispersionCurves(Model):
    dispersion_curves: tuple[DispersionCurve, ...]

    @field_validator("dispersion_curves", mode="before")
    @classmethod
    def _curves(cls, curves: Sequence[object]) -> Sequence[object]:
        if len(curves) == 0:
            raise ValueError("At least one dispersion curve is required")

        if not all(isinstance(curve, DispersionCurve) for curve in curves):
            raise TypeError(
                "All elements of dispersion_curves must be instances of DispersionCurve"
            )
        return curves

    def __iter__(self) -> Iterator[DispersionCurve]:  # pyright: ignore[reportIncompatibleMethodOverride]
        return iter(self.dispersion_curves)

    def __len__(self) -> int:
        return len(self.dispersion_curves)

    def __getitem__(self, item: int) -> DispersionCurve:
        return self.dispersion_curves[item]


class DispersionCurvesImage(DispersionCurves):
    """
    Dispersion curves extracted from a dispersion image. The modes should be unique.
    """

    @field_validator("dispersion_curves", mode="after")
    @classmethod
    def _by_mode(cls, curves: tuple[DispersionCurve, ...]) -> tuple[DispersionCurve, ...]:
        modes = [dispersion_curve.mode for dispersion_curve in curves]
        if len(modes) != len(set(modes)):
            raise ValueError(f"Duplicate modes found in dispersion curves: {modes}")

        # Sort by mode name and number
        return tuple(
            sorted(
                curves,
                key=lambda dc: (dc.mode.wave, dc.mode.number),
            )
        )


class DispersionCurvesSection(DispersionCurves):
    """
    Dispersion curves as a pseudo section. All modes should be the same, each with an unique x coordinate.
    """

    @field_validator("dispersion_curves", mode="after")
    @classmethod
    def _by_xmid(cls, curves: tuple[DispersionCurve, ...]) -> tuple[DispersionCurve, ...]:
        modes = {dc.mode for dc in curves}  # pyright: ignore[reportUnhashable]
        if len(modes) != 1:
            raise ValueError(
                "All dispersion curves in a DispersionCurvesSection must have the same mode"
            )

        xs = [dc.acquisition.xmid for dc in curves]
        if len(xs) != len(set(xs)):
            raise ValueError("All dispersion curves must have unique x coordinate")

        return tuple(
            sorted(
                curves,
                key=lambda dc: dc.acquisition.xmid,
            )
        )

    @property
    def xs(self) -> np.ndarray:
        return np.array(
            [dc.acquisition.xmid for dc in self.dispersion_curves],
            dtype=np.float32,
        )

    def to_grid(self, points: int = PSEUDO_SECTION_POINTS) -> PseudoSection:
        """The section on grids of `points` frequencies and wavelengths (pseudo_section)."""
        return pseudo_section(self.xs.tolist(), self.dispersion_curves, points)


class PseudoSection(Model):
    """A mode's picked curves along the line, on common grids: velocity by position and
    frequency, and by position and wavelength (NaN where a window's curve does not reach)."""

    positions: Array
    fs_grid: Array
    velocities_by_frequency: Array
    lambdas_grid: Array
    velocities_by_wavelength: Array


def pseudo_section(
    positions: Sequence[float],
    curves: Sequence[DispersionCurve | None],
    points: int = PSEUDO_SECTION_POINTS,
) -> PseudoSection:
    """The pseudo-section of `curves`, one per position (None where a window has none), on
    grids of `points` frequencies and wavelengths spanning them all."""
    picked = [curve for curve in curves if curve is not None]
    if not picked:
        raise ValueError("A pseudo-section needs at least one curve")
    fs_grid = np.linspace(
        min(float(curve.fs.min()) for curve in picked),
        max(float(curve.fs.max()) for curve in picked),
        points,
        dtype=np.float32,
    )
    by_frequency = np.full((len(positions), points), np.nan, dtype=np.float32)
    lambdas = [None if curve is None else curve.vs / curve.fs for curve in curves]
    lambdas_grid = np.linspace(
        min(float(lbd.min()) for lbd in lambdas if lbd is not None),
        max(float(lbd.max()) for lbd in lambdas if lbd is not None),
        points,
        dtype=np.float32,
    )
    by_wavelength = np.full((len(positions), points), np.nan, dtype=np.float32)
    for i, (curve, lbd) in enumerate(zip(curves, lambdas, strict=True)):
        if curve is None or lbd is None:
            continue
        mask = (fs_grid >= curve.fs.min()) & (fs_grid <= curve.fs.max())
        by_frequency[i, mask] = np.interp(fs_grid[mask], curve.fs, curve.vs)
        order = np.argsort(lbd)
        lbd_sorted, vs_sorted = lbd[order], curve.vs[order]
        mask = (lambdas_grid >= lbd_sorted.min()) & (lambdas_grid <= lbd_sorted.max())
        by_wavelength[i, mask] = np.interp(lambdas_grid[mask], lbd_sorted, vs_sorted)
    return PseudoSection(
        positions=np.asarray(positions, dtype=np.float32),
        fs_grid=fs_grid,
        velocities_by_frequency=by_frequency,
        lambdas_grid=lambdas_grid,
        velocities_by_wavelength=by_wavelength,
    )
