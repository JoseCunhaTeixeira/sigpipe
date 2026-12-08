"""A shear velocity profile thinned to the points a view draws: its layers and the kept models'
spread, one point in n and the last."""

import numpy as np
import pytest

from sigpipe.figures.grounds import PROFILE_POINT_COUNT, thinned_profile
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.inversion.inversion import ShearVelocitySpread


def _column(layer_count: int) -> VelocityModel:
    """Layers 1 m thick, their Vs rising a layer, over a half-space drawn to 0 m."""
    return VelocityModel(
        thicknesses_m=np.append(np.ones(layer_count - 1), 0.0),
        shear_velocities_m_per_s=100.0 + np.arange(layer_count),
        compressional_velocities_m_per_s=400.0 + np.arange(layer_count),
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )


def _spread(depth_count: int) -> ShearVelocitySpread:
    """A spread 90 to 110 m/s about 100 m/s, its low rising with depth, at depths 0.5 m apart."""
    return ShearVelocitySpread(
        depths_m=0.5 * (1.0 + np.arange(depth_count)),
        low_shear_velocities_m_per_s=90.0 + np.arange(depth_count),
        median_shear_velocities_m_per_s=np.full(depth_count, 100.0),
        high_shear_velocities_m_per_s=np.full(depth_count, 110.0),
    )


def test_a_profile_within_the_points_a_view_draws_is_kept_whole() -> None:
    column, spread = _column(30), _spread(60)

    profile = thinned_profile(column, spread)

    assert PROFILE_POINT_COUNT == 400
    np.testing.assert_array_equal(profile.top_depths_m, column.top_depths_m)
    np.testing.assert_array_equal(profile.shear_velocities_m_per_s, column.shear_velocities_m_per_s)
    np.testing.assert_array_equal(profile.spread_depths_m, spread.depths_m)
    np.testing.assert_array_equal(
        profile.spread_low_shear_velocities_m_per_s, spread.low_shear_velocities_m_per_s
    )
    np.testing.assert_array_equal(
        profile.spread_high_shear_velocities_m_per_s, spread.high_shear_velocities_m_per_s
    )
    np.testing.assert_array_equal(profile.relative_uncertainties, spread.uncertainties())


def test_a_longer_profile_keeps_one_point_in_n_and_its_last() -> None:
    column, spread = _column(1_000), _spread(1_000)

    profile = thinned_profile(column, spread, max_point_count=100)

    # One in ten (the least that keeps at most 100), and the half-space's top as the 1_000th.
    kept = [*range(0, 1_000, 10), 999]
    assert len(kept) == 101
    np.testing.assert_array_equal(profile.top_depths_m, column.top_depths_m[kept])
    np.testing.assert_array_equal(profile.shear_velocities_m_per_s, 100.0 + np.array(kept))
    np.testing.assert_array_equal(profile.spread_depths_m, spread.depths_m[kept])
    np.testing.assert_array_equal(
        profile.spread_low_shear_velocities_m_per_s, 90.0 + np.array(kept)
    )
    np.testing.assert_array_equal(profile.relative_uncertainties, spread.uncertainties()[kept])


def test_a_profile_whose_last_point_is_one_in_n_has_it_once() -> None:
    profile = thinned_profile(_column(991), _spread(991), max_point_count=100)

    # 991 points, one in 10: the last, at 990 m, is one of them.
    assert profile.top_depths_m.size == profile.spread_depths_m.size == 100
    assert profile.top_depths_m[-1] == 990.0


def test_a_profile_keeping_no_point_is_refused() -> None:
    with pytest.raises(ValueError, match=r"max_point_count \(0\) must be at least 1"):
        thinned_profile(_column(3), _spread(3), max_point_count=0)
