"""A window's soil column as saved beside its picks: what it is made from (the window's
fundamental mode, as Silex takes it), its files' names, and what reads each (the soil column,
the curve it gives back, its rock physics with depth). A run's soil columns from before their
objects saved their own files (PetroInversion_Model_0000.csv) read as none."""

from pathlib import Path

from sigpipe.objects.dispersion import DispersionCurve, DispersionCurves
from sigpipe.objects.model import Model
from sigpipe.objects.petro_model import PetroModel
from sigpipe.objects.products import RockPhysicsQuantity
from sigpipe.objects.rock_physics import RockPhysicsProfile

MODEL_FILE = "PetroInversion_Model_0000.json"
MODELED_CURVE_FILE = "PetroInversion_DispersionCurves_0000.json"
ROCK_PHYSICS_FILE = "PetroInversion_RockPhysics_0000.hdf5"


class SectionQuantity(Model):
    """A rock-physics quantity as the line's section shows it: the profile's field it is read
    from, its scale to the section's units, its colour bar's label and its colour map."""

    field: str  # the RockPhysicsProfile's, in SI units
    scale: float  # from SI units to the section's
    label: str  # the section's colour bar
    colormap: str


QUANTITIES: dict[RockPhysicsQuantity, SectionQuantity] = {
    "shear_modulus": SectionQuantity(
        field="frame_shear_moduli",
        scale=1e-9,  # Pa to GPa
        label="Shear modulus [GPa]",
        colormap="viridis",
    ),
    "shear_velocity": SectionQuantity(
        field="shear_velocities", scale=1.0, label="Vs [m/s]", colormap="terrain"
    ),
}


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
