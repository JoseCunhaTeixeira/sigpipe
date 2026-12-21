"""The profile's soil section on a grid (petro_grid), on columns made by hand."""

import numpy as np
import pytest

from sigpipe.algorithms.grounds.rock_physics import rock_physics
from sigpipe.algorithms.grounds.sections.petro import petro_grid, rock_physics_grid
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.petro_model import PetroModel, PetroSection, SoilType


def _column(x: float, depth_m: float) -> PetroModel:
    return PetroModel(
        thicknesses_m=np.array([2.0, depth_m - 2.0]),
        soils=(SoilType.SAND, SoilType.CLAY),
        coordination_numbers=np.array([9, 6]),
        non_slipping_fractions=np.array([0.3, 0.3]),
        water_table_depth_m=1.5,
        position=Coordinate(x_m=x, y_m=0.0, z_m=0.0),
    )


def test_columns_of_unequal_depths_give_both_grids() -> None:
    # A cell below a shallower column once did not smooth: the active P2 profile's soil sections
    # were never saved.
    section = PetroSection(models=(_column(0.0, 4.0), _column(12.0, 8.0), _column(24.0, 4.0)))

    plain = petro_grid(section)
    smooth = petro_grid(section, lateral_smoothing=True, window_length_m=12.0)

    assert "" in plain.soil_names[0].tolist() and "" not in plain.soil_names[1].tolist()
    assert set(smooth.soil_names.ravel().tolist()) <= {"", "sand", "clay"}
    assert smooth.positions_m.size > 3
    assert smooth.coordination_numbers.shape == smooth.soil_names.shape


def test_n_smoothed_along_the_profile_as_the_soils_holds_only_the_classes_its_windows_hold() -> (
    None
):
    # N 9 over 6 under one window, 6 over 9 under the next: averaged as the shear velocities, the
    # cells between them passed through 7 and 8, classes neither window holds.
    second = _column(12.0, 4.0).replace(coordination_numbers=np.array([6.0, 9.0]))
    section = PetroSection(models=(_column(0.0, 4.0), second))

    smooth = petro_grid(section, lateral_smoothing=True, window_length_m=12.0)

    held = smooth.coordination_numbers[np.isfinite(smooth.coordination_numbers)]
    assert set(held.tolist()) == {6.0, 9.0}


def test_a_grid_reaches_the_deepest_floor_whatever_the_sums_rounding() -> None:
    # Grounds at 0.3 and 0 m over 3 m: 3.3 m, 33 steps of 0.1 m (its float quotient
    # 32.99999999999999): the grid's last elevation is the deeper floor.
    section = PetroSection(
        models=tuple(
            _column(x, 3.0).replace(
                thicknesses_m=np.array([1.0, 2.0]), position=Coordinate(x_m=x, y_m=0.0, z_m=z)
            )
            for x, z in ((0.0, 0.3), (12.0, 0.0))
        )
    )

    assert petro_grid(section).elevations_m[-1] == pytest.approx(-3.0)


def test_a_rock_physics_grid_is_in_si_units_by_its_quantity() -> None:
    columns = (_column(0.0, 4.0), _column(12.0, 8.0))
    rock_physics_columns = [rock_physics(column) for column in columns]

    moduli = rock_physics_grid(columns, rock_physics_columns, "shear_modulus_pa")
    velocities = rock_physics_grid(columns, rock_physics_columns, "shear_velocity_m_per_s")

    assert moduli is not None and velocities is not None
    assert (moduli.quantity, velocities.quantity) == ("shear_modulus_pa", "shear_velocity_m_per_s")
    # As the columns hold them, Pa and m/s: no scale to the section's units (GPa).
    assert np.nanmedian(moduli.values[0]) == pytest.approx(
        np.median(rock_physics_columns[0].frame_shear_moduli_pa), rel=0.01
    )
    assert np.nanmedian(velocities.values[1]) == pytest.approx(
        np.median(rock_physics_columns[1].shear_velocities_m_per_s), rel=0.01
    )
    assert np.nanmin(moduli.values) > 1e6 and np.nanmax(moduli.values) < 1e11
