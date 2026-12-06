"""A window's soil column as saved beside its picks: what it is made from (the window's
fundamental mode, as Silex takes it), its files' names, and what writes and reads each (the
soil column, the curve it gives back, its rock physics with depth)."""

import json
from pathlib import Path
from typing import Literal

import numpy as np

from sigpipe.base.dispersion_curve import DispersionCurve, Mode
from sigpipe.base.petro_model import PetroModel
from sigpipe.dataio.dispersion.loading import load_dispersion_curves
from sigpipe.dataio.dispersion.picks import load_curves
from sigpipe.dataio.petro_model.loading import load_petro_models
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.model import Model

MODEL_FILE = "PetroInversion_Model_0000.csv"
MODELED_CURVE_FILE = "PetroInversion_DispersionCurves_0000.csv"
# Silex takes the fundamental mode as Mode("R", 0): a pick of mode number 0 is relabelled so,
# whatever its letter (the pickers label it M0).
FUNDAMENTAL = Mode(wave="R", number=0)

type Quantity = Literal["shear_modulus", "vs"]


class RockPhysicsQuantity(Model):
    """A rock-physics profile a window saves, and how the line's section shows it."""

    file: str  # the window's profile: a `position:` line, then `thickness_m,<column>` rows
    column: str  # in SI units
    scale: float  # from SI units to the section's
    label: str  # the section's colour bar
    cmap: str
    dataset: str  # its name in the section's HDF5 file
    section_file: str


QUANTITIES: dict[Quantity, RockPhysicsQuantity] = {
    "shear_modulus": RockPhysicsQuantity(
        file="PetroInversion_ShearModulus_0000.csv",
        column="mu_hm_pa",
        scale=1e-9,  # Pa to GPa
        label="Shear modulus [GPa]",
        cmap="viridis",
        dataset="mu",
        section_file="PetroInversion_ShearModulusSection_0000.hdf5",
    ),
    "vs": RockPhysicsQuantity(
        file="PetroInversion_Vs_0000.csv",
        column="vs_m_s",
        scale=1.0,
        label="Vs [m/s]",
        cmap="terrain",
        dataset="vs",
        section_file="PetroInversion_VsSection_0000.hdf5",
    ),
}


def fundamental_curve(folder: Path) -> DispersionCurve:
    """The fundamental mode picked in window folder `folder`, labelled as Silex takes it."""
    curves = load_curves(folder)
    curve = None if curves is None else next((one for one in curves if one.mode.number == 0), None)
    if curve is None:
        raise ValueError(f"No fundamental-mode (mode number 0) pick in {folder.name}")
    return curve if curve.mode == FUNDAMENTAL else curve.replace(mode=FUNDAMENTAL)


def load_petro_model(folder: Path) -> PetroModel | None:
    """The petrophysical model of window folder `folder`; None when it has none."""
    path = folder / MODEL_FILE
    return load_petro_models([path])[0][0] if path.exists() else None


def load_modeled_curve(folder: Path) -> DispersionCurve | None:
    """The curve the model of window folder `folder` gives back; None when it has none."""
    path = folder / MODELED_CURVE_FILE
    if not path.exists():
        return None
    (curves,) = load_dispersion_curves([path])
    return curves[0]


def save_profile(
    folder: Path, quantity: Quantity, position: Coordinate, dz: float, values: np.ndarray
) -> None:
    """The shape of sigpipe's VelocityModel CSVs: every row's thickness is the rock physics'
    sampling step, since the values vary continuously with depth."""
    found = QUANTITIES[quantity]
    with (folder / found.file).open("w", encoding="utf-8") as file:
        file.write(f"position: {json.dumps(position.to_tuple())}\n")
        file.write(f"thickness_m,{found.column}\n")
        for value in values:
            file.write(f"{float(dz):.6f},{float(value):.6f}\n")


def load_profile(folder: Path, quantity: Quantity) -> tuple[np.ndarray, np.ndarray] | None:
    """(elevations, values) of window folder `folder`'s profile of `quantity`, in SI units,
    deepest last; None when it has none."""
    path = folder / QUANTITIES[quantity].file
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as file:
        position_line = file.readline()
    top = json.loads(position_line.removeprefix("position:").strip())[2]
    data = np.loadtxt(path, delimiter=",", skiprows=2, dtype=np.float32, ndmin=2, encoding="utf-8")
    thicknesses, values = data[:, 0], data[:, 1]
    return top - np.cumsum(thicknesses), values
