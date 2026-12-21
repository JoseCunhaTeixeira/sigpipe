"""The objects of grids: each saved alone as HDF5, as every object of large arrays; their axes
float64; each array refused off its axes, saying which and why."""

import re

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.objects.dispersion.sections import ComparisonGrids, PseudoSection
from sigpipe.objects.forward.mesh import Mesh, MeshedRun
from sigpipe.objects.grounds.drawing import DrawnGround
from sigpipe.objects.grounds.sections import AlongProfile, ProfileSection, RockPhysicsGrid
from sigpipe.objects.grounds.velocity_model import VelocityGrid
from sigpipe.objects.model import Model

POSITIONS_M = np.array([0.0, 1.0, 2.0])
ELEVATIONS_M = np.array([0.0, -1.0])
FREQUENCIES_HZ = np.array([10.0, 20.0, 30.0, 40.0])
WAVELENGTHS_M = np.array([5.0, 10.0])


def _grid(**changes: object) -> VelocityGrid:
    values: dict[str, object] = {
        "positions_m": POSITIONS_M,
        "elevations_m": ELEVATIONS_M,
        "shear_velocities_m_per_s": np.full((3, 2), 200.0),
        "ground_elevations_m": np.zeros(3),
        "floor_elevations_m": np.full(3, -1.0),
    }
    return VelocityGrid.model_validate(values | changes)


def _pseudo_section(**changes: object) -> PseudoSection:
    values: dict[str, object] = {
        "wave_type": "rayleigh",
        "mode": 0,
        "positions_m": POSITIONS_M,
        "frequencies_hz": FREQUENCIES_HZ,
        "phase_velocities_by_frequency_m_per_s": np.full((3, 4), 200.0),
        "wavelengths_m": WAVELENGTHS_M,
        "phase_velocities_by_wavelength_m_per_s": np.full((3, 2), 200.0),
    }
    return PseudoSection.model_validate(values | changes)


def _comparison(**changes: object) -> ComparisonGrids:
    by_frequency, by_wavelength = np.full((3, 4), 200.0), np.full((3, 2), 200.0)
    values: dict[str, object] = {
        "wave_type": "rayleigh",
        "mode": 0,
        "positions_m": POSITIONS_M,
        "frequencies_hz": FREQUENCIES_HZ,
        "wavelengths_m": WAVELENGTHS_M,
        "observed_phase_velocities_by_frequency_m_per_s": by_frequency,
        "predicted_phase_velocities_by_frequency_m_per_s": by_frequency,
        "phase_velocity_residual_fractions_by_frequency": by_frequency,
        "observed_phase_velocities_by_wavelength_m_per_s": by_wavelength,
        "predicted_phase_velocities_by_wavelength_m_per_s": by_wavelength,
        "phase_velocity_residual_fractions_by_wavelength": by_wavelength,
    }
    return ComparisonGrids.model_validate(values | changes)


def _rock_physics(**changes: object) -> RockPhysicsGrid:
    values: dict[str, object] = {
        "positions_m": POSITIONS_M,
        "elevations_m": ELEVATIONS_M,
        "values": np.full((3, 2), 1.0),
        "quantity": "shear_modulus_pa",
    }
    return RockPhysicsGrid.model_validate(values | changes)


def _section(**changes: object) -> ProfileSection:
    values: dict[str, object] = {
        "grid": _grid(),
        "windows": (),
        "informed_elevations_m": np.full(3, -1.0),
        "interface_fractions": np.zeros((3, 2)),
        "shear_velocity_uncertainties": np.zeros((3, 2)),
    }
    return ProfileSection.model_validate(values | changes)


@pytest.mark.parametrize(
    "model",
    [
        PseudoSection,
        ComparisonGrids,
        RockPhysicsGrid,
        ProfileSection,
        AlongProfile,
        Mesh,
        MeshedRun,
        DrawnGround,
    ],
    ids=lambda one: one.__name__,
)
def test_an_object_of_grids_is_saved_as_hdf5(model: type[Model]) -> None:
    assert model.HDF5


@pytest.mark.parametrize(
    ("made", "axes"),
    [
        (
            lambda: _grid(positions_m=[0, 1, 2], elevations_m=[0, -1]),
            ("positions_m", "elevations_m"),
        ),
        (
            lambda: _pseudo_section(positions_m=[0, 1, 2]),
            ("positions_m", "frequencies_hz", "wavelengths_m"),
        ),
        (
            lambda: _comparison(positions_m=[0, 1, 2]),
            ("positions_m", "frequencies_hz", "wavelengths_m"),
        ),
        (
            lambda: _rock_physics(positions_m=[0, 1, 2], elevations_m=[0, -1]),
            ("positions_m", "elevations_m"),
        ),
    ],
    ids=["VelocityGrid", "PseudoSection", "ComparisonGrids", "RockPhysicsGrid"],
)
def test_a_grids_axes_are_float64_and_read_only(made: object, axes: tuple[str, ...]) -> None:
    grid = made()  # pyright: ignore[reportCallIssue]
    for name in axes:
        axis = getattr(grid, name)
        assert axis.dtype == np.float64 and not axis.flags.writeable, name


@pytest.mark.parametrize(
    ("made", "said"),
    [
        (
            lambda: _grid(shear_velocities_m_per_s=np.full((2, 3), 200.0)),
            "shear_velocities_m_per_s of shape (2, 3)",
        ),
        (
            lambda: _grid(densities_kg_per_m3=np.full((3, 3), 2_000.0)),
            "densities_kg_per_m3 of shape (3, 3)",
        ),
        (lambda: _grid(ground_elevations_m=np.zeros(2)), "ground_elevations_m of shape (2,)"),
        (
            lambda: _pseudo_section(phase_velocities_by_frequency_m_per_s=np.full((3, 2), 1.0)),
            "phase_velocities_by_frequency_m_per_s of shape (3, 2)",
        ),
        (
            lambda: _pseudo_section(phase_velocities_by_wavelength_m_per_s=np.full((2, 2), 1.0)),
            "phase_velocities_by_wavelength_m_per_s of shape (2, 2)",
        ),
        (
            lambda: _comparison(
                predicted_phase_velocities_by_frequency_m_per_s=np.full((3, 3), 1.0)
            ),
            "predicted_phase_velocities_by_frequency_m_per_s of shape (3, 3)",
        ),
        (
            lambda: _comparison(
                phase_velocity_residual_fractions_by_wavelength=np.full((3, 4), 1.0)
            ),
            "phase_velocity_residual_fractions_by_wavelength of shape (3, 4)",
        ),
        (lambda: _rock_physics(values=np.full((2, 3), 1.0)), "values of shape (2, 3)"),
        (
            lambda: _section(interface_fractions=np.zeros((2, 2))),
            "interface_fractions of shape (2, 2)",
        ),
        (
            lambda: _section(informed_elevations_m=np.zeros(2)),
            "informed_elevations_m of shape (2,)",
        ),
    ],
    ids=[
        "Vs",
        "densities",
        "ground",
        "by frequency",
        "by wavelength",
        "predicted",
        "residual",
        "rock physics",
        "interfaces",
        "informed",
    ],
)
def test_a_grid_refuses_an_array_off_its_axes(made: object, said: str) -> None:
    with pytest.raises(ValidationError, match=re.escape(said)):
        made()  # pyright: ignore[reportCallIssue]
