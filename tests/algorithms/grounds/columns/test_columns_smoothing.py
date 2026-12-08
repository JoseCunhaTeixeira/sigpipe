"""A column smoothed (algorithms/grounds/columns/smoothing.py): its layers' values a continuous
profile, its boundaries softened, sampled every depth step."""

import numpy as np
from layered_grounds import layered

from sigpipe.algorithms.grounds.columns.smoothing import smoothed_column
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.velocity_model import VelocityModel

# Two layers, with a spread of their shear velocities (zeros).
COLUMN = layered((2.0, 3.0), (200.0, 400.0), (600.0, 1_200.0), (1_800.0, 2_000.0))


def test_a_smoothed_column_keeps_its_spread_or_its_lack_of_one() -> None:
    spread = smoothed_column(COLUMN, depth_step=0.1, max_depth=8.0)
    bare = smoothed_column(COLUMN.replace(shear_velocity_stds=None), depth_step=0.1, max_depth=8.0)
    assert spread.shear_velocity_stds is not None and bare.shear_velocity_stds is None
    np.testing.assert_array_equal(spread.shear_velocities, bare.shear_velocities)
    assert np.all(spread.thicknesses == 0.1)


def test_a_column_without_densities_is_smoothed_without_them() -> None:
    smooth = smoothed_column(COLUMN.replace(densities=None), depth_step=0.1, max_depth=8.0)

    assert smooth.densities is None
    np.testing.assert_array_equal(
        smooth.shear_velocities,
        smoothed_column(COLUMN, depth_step=0.1, max_depth=8.0).shear_velocities,
    )


def test_a_smoothed_column_keeps_its_values() -> None:
    # Pinned at plan 1b+'s start, before the ground's fields were named in full.
    model = VelocityModel(
        thicknesses=np.array([2.0, 3.0, 4.0]),
        shear_velocities=np.array([200.0, 300.0, 500.0]),
        compressional_velocities=np.array([400.0, 600.0, 1_000.0]),
        densities=np.array([1_800.0, 1_900.0, 2_000.0]),
        shear_velocity_stds=np.array([10.0, 20.0, 30.0]),
        position=Coordinate(x=0.0, y=0.0, z=0.0),
    )
    smoothed = smoothed_column(model, depth_step=0.1, max_depth=20.0)
    assert smoothed.layer_count == 200 and smoothed.thicknesses[0] == 0.1
    at = [0, 10, 25, 50, 100, -1]
    pinned = {
        "shear_velocities": [200.0, 200.0, 267.0337, 400.0, 500.0, 500.0],
        "compressional_velocities": [400.0, 400.0, 534.067401, 800.0, 1_000.0, 1_000.0],
        "densities": [1_800.0, 1_800.0, 1_868.268268, 1_950.0, 2_000.0, 2_000.0],
        "shear_velocity_stds": [10.0, 10.0, 16.826827, 25.0, 30.0, 30.0],
    }
    for name, values in pinned.items():
        np.testing.assert_allclose(getattr(smoothed, name)[at], values, rtol=0, atol=1e-6)
