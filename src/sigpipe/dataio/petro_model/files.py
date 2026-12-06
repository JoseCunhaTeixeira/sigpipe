"""A window's soil column as saved beside its picks: what it is made from (the window's
fundamental mode, as Silex takes it), its files' names, and what reads each (the soil column,
the curve it gives back, its rock physics with depth). A run's soil columns from before their
objects saved their own files (PetroInversion_Model_0000.csv) read as none."""

from pathlib import Path
from typing import Literal

from sigpipe.dataio.dispersion.picks import load_curves
from sigpipe.objects.dispersion import DispersionCurve, DispersionCurves, Mode
from sigpipe.objects.model import Model
from sigpipe.objects.petro_model import PetroModel
from sigpipe.objects.rock_physics import RockPhysicsProfile

MODEL_FILE = "PetroInversion_Model_0000.json"
MODELED_CURVE_FILE = "PetroInversion_DispersionCurves_0000.json"
ROCK_PHYSICS_FILE = "PetroInversion_RockPhysics_0000.hdf5"
# Silex takes the fundamental mode as Mode("R", 0): a pick of mode number 0 is relabelled so,
# whatever its letter (the pickers label it M0).
FUNDAMENTAL = Mode(wave="R", number=0)

type Quantity = Literal["shear_modulus", "shear_velocity"]


class RockPhysicsQuantity(Model):
    """A quantity of a window's rock physics, and how the line's section shows it."""

    field: str  # the RockPhysicsProfile's, in SI units
    scale: float  # from SI units to the section's
    label: str  # the section's colour bar
    cmap: str


QUANTITIES: dict[Quantity, RockPhysicsQuantity] = {
    "shear_modulus": RockPhysicsQuantity(
        field="frame_shear_moduli",
        scale=1e-9,  # Pa to GPa
        label="Shear modulus [GPa]",
        cmap="viridis",
    ),
    "shear_velocity": RockPhysicsQuantity(
        field="shear_velocities", scale=1.0, label="Vs [m/s]", cmap="terrain"
    ),
}


def fundamental_curve(folder: Path) -> DispersionCurve:
    """The fundamental mode picked in window folder `folder`, labelled as Silex takes it."""
    curve = next((one for one in load_curves(folder) if one.mode.number == 0), None)
    if curve is None:
        raise ValueError(f"No fundamental-mode (mode number 0) pick in {folder.name}")
    return curve if curve.mode == FUNDAMENTAL else curve.replace(mode=FUNDAMENTAL)


def load_petro_model(folder: Path) -> PetroModel | None:
    """The petrophysical model of window folder `folder`; None when it has none."""
    path = folder / MODEL_FILE
    return PetroModel.load(path) if path.exists() else None


def load_rock_physics(folder: Path) -> RockPhysicsProfile | None:
    """The rock physics of window folder `folder`'s soil column; None when it has none."""
    path = folder / ROCK_PHYSICS_FILE
    return RockPhysicsProfile.load(path) if path.exists() else None


def load_modeled_curve(folder: Path) -> DispersionCurve | None:
    """The curve the model of window folder `folder` gives back; None when it has none."""
    path = folder / MODELED_CURVE_FILE
    return DispersionCurves.load(path).curves[0] if path.exists() else None
