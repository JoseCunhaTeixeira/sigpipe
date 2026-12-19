"""A column smoothed (algorithms/grounds/columns/smoothing.py): its layers' values a continuous
profile, its boundaries softened, sampled every depth step."""

import numpy as np
from layered_grounds import layered

from sigpipe.algorithms.grounds.columns.smoothing import smoothed_column
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.velocity_model import VelocityModel

# Two layers, with a spread of their shear velocities.
COLUMN = layered((2.0, 3.0), (200.0, 400.0), (600.0, 1_200.0), (1_800.0, 2_000.0)).replace(
    shear_velocity_stds_m_per_s=np.array([10.0, 20.0])
)


def test_a_smoothed_column_keeps_its_spread_or_its_lack_of_one() -> None:
    spread = smoothed_column(COLUMN, depth_step_m=0.1, max_depth_m=8.0)
    bare = smoothed_column(
        COLUMN.replace(shear_velocity_stds_m_per_s=None), depth_step_m=0.1, max_depth_m=8.0
    )
    assert (
        spread.shear_velocity_stds_m_per_s is not None and bare.shear_velocity_stds_m_per_s is None
    )
    np.testing.assert_array_equal(spread.shear_velocities_m_per_s, bare.shear_velocities_m_per_s)
    assert np.all(spread.thicknesses_m == 0.1)


def test_a_column_without_densities_is_smoothed_without_them() -> None:
    smooth = smoothed_column(
        COLUMN.replace(densities_kg_per_m3=None), depth_step_m=0.1, max_depth_m=8.0
    )

    assert smooth.densities_kg_per_m3 is None
    np.testing.assert_array_equal(
        smooth.shear_velocities_m_per_s,
        smoothed_column(COLUMN, depth_step_m=0.1, max_depth_m=8.0).shear_velocities_m_per_s,
    )


def test_a_smoothed_column_keeps_its_values() -> None:
    # Pinned before the ground's fields were named in full: the renaming changed no value.
    model = VelocityModel(
        thicknesses_m=np.array([2.0, 3.0, 4.0]),
        shear_velocities_m_per_s=np.array([200.0, 300.0, 500.0]),
        compressional_velocities_m_per_s=np.array([400.0, 600.0, 1_000.0]),
        densities_kg_per_m3=np.array([1_800.0, 1_900.0, 2_000.0]),
        shear_velocity_stds_m_per_s=np.array([10.0, 20.0, 30.0]),
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )
    smoothed = smoothed_column(model, depth_step_m=0.1, max_depth_m=20.0)
    assert smoothed.layer_count == 200 and smoothed.thicknesses_m[0] == 0.1
    at = [0, 10, 25, 50, 100, -1]
    pinned = {
        "shear_velocities_m_per_s": [200.0, 200.0, 267.0337, 400.0, 500.0, 500.0],
        "compressional_velocities_m_per_s": [400.0, 400.0, 534.067401, 800.0, 1_000.0, 1_000.0],
        "densities_kg_per_m3": [1_800.0, 1_800.0, 1_868.268268, 1_950.0, 2_000.0, 2_000.0],
        "shear_velocity_stds_m_per_s": [10.0, 10.0, 16.826827, 25.0, 30.0, 30.0],
    }
    for name, values in pinned.items():
        np.testing.assert_allclose(getattr(smoothed, name)[at], values, rtol=0, atol=1e-6)


def test_a_column_carried_down_to_a_whole_number_of_steps_is_smoothed() -> None:
    # One layer 1.58 m thick, its middle at 0.79 m, carried flat down to 3.16 m every 0.01 m: the
    # steps' last depth lands on the bottom to float noise, and the bottom is not taken twice.
    column = layered((1.58,), (200.0,), (400.0,), (1_800.0,))

    smooth = smoothed_column(column, depth_step_m=0.01, max_depth_m=3.16)

    np.testing.assert_allclose(smooth.shear_velocities_m_per_s, 200.0)


def test_a_column_smoothed_down_to_its_bottom_is_as_deep() -> None:
    # Smoothed every 0.01 m down to 1.11 m, 1.11 / 0.01 a hair over 111 in floats: 111 layers.
    column = layered((0.5,), (200.0,), (400.0,), (1_800.0,))

    smooth = smoothed_column(column, depth_step_m=0.01, max_depth_m=1.11)

    assert smooth.layer_count == 111
