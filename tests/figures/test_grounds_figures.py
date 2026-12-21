"""The grounds' shear velocities are drawn in terrain's colors up to its brown, its white top left
out (a light page hides it): a profile's section and a soil section's rock physics alike."""

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from sigpipe.figures.grounds import plot_profile_section, plot_rock_physics_grids
from sigpipe.objects.grounds.sections import ProfileSection, RockPhysicsGrid
from sigpipe.objects.grounds.velocity_model import VelocityGrid

POSITIONS_M = np.array([0.0, 10.0])
ELEVATIONS_M = np.array([0.0, -1.0])
SHEAR_VELOCITIES_M_PER_S = np.array([[200.0, 400.0], [200.0, 400.0]], dtype=np.float32)


def _profile_section() -> Figure:
    return plot_profile_section(
        ProfileSection(
            grid=VelocityGrid(
                positions_m=POSITIONS_M,
                elevations_m=ELEVATIONS_M,
                shear_velocities_m_per_s=SHEAR_VELOCITIES_M_PER_S,
                ground_elevations_m=np.zeros(2),
                floor_elevations_m=np.full(2, -1.0),
            ),
            windows=(),
            informed_elevations_m=np.full(2, -1.0),
            interface_fractions=np.full((2, 2), np.nan, dtype=np.float32),
            shear_velocity_uncertainties=np.full((2, 2), np.nan, dtype=np.float32),
        )
    )


def _rock_physics() -> Figure:
    grid = RockPhysicsGrid(
        positions_m=POSITIONS_M,
        elevations_m=ELEVATIONS_M,
        values=SHEAR_VELOCITIES_M_PER_S,
        quantity="shear_velocity_m_per_s",
    )
    return plot_rock_physics_grids({"shear_velocity_m_per_s": grid})


@pytest.mark.parametrize(
    "drawn", [_profile_section, _rock_physics], ids=["profile", "rock_physics"]
)
def test_ground_colours_end_in_brown(drawn: Callable[[], Figure]) -> None:
    figure = drawn()
    colors = figure.axes[0].collections[0].get_cmap()
    terrain = plt.get_cmap("terrain")
    assert colors(0.0) == pytest.approx(terrain(0.0))
    assert colors(1.0) == pytest.approx(terrain(0.75))  # its brown
    plt.close(figure)
