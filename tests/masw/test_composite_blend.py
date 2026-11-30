import numpy as np
import pytest

from sigpipe.masw.composite.blend import (
    blend,
    columns_agree,
    ladder,
    lateral_median,
    rung_weights,
    scaled,
    top_rung,
)


def test_ladder_doubles_odd_receivers_up_to_half_the_line() -> None:
    assert ladder(96, 0.5) == (5, 9, 17, 33)
    assert ladder(130, 0.5) == (5, 9, 17, 33, 65)


def test_ladder_of_a_short_line_keeps_its_one_rung() -> None:
    assert ladder(12, 0.5) == (5,)
    assert ladder(9, 1.0) == (5, 9)


def test_scaled_maps_the_noise_floor_to_zero_and_a_plane_wave_to_one() -> None:
    n = 16  # floor 0.25
    values = np.array([[0.1, 0.25, 0.625, 1.0]])
    assert np.allclose(scaled(values, n), [[0.0, 0.0, 0.5, 1.0]])


def test_rung_weights_favour_the_longest_rung_at_low_frequencies_and_a_shorter_one_above() -> None:
    fs = np.array([2.0, 60.0])
    lengths = np.array([6.0, 12.0, 24.0, 48.0])
    weights = rung_weights(fs, lengths, v_ref=250.0, beta=6.0, sigma=0.35)
    assert weights.shape == (4, 2)
    assert np.argmax(weights[:, 0]) == 3  # 2 Hz: lambda 125 m, past the longest rung's band
    assert np.argmax(weights[:, 1]) == 2  # 60 Hz: lambda 4.2 m, 6 of it is 25 m


def test_rung_weights_hold_the_shortest_rung_above_its_band() -> None:
    weights = rung_weights(np.array([500.0]), np.array([6.0, 12.0]), 250.0, 6.0, 0.35)
    assert weights[0, 0] == pytest.approx(1.0)


def test_blend_of_one_rung_is_that_rung() -> None:
    image = np.arange(12, dtype=float).reshape(3, 4)
    assert np.allclose(blend([image], np.ones((1, 3))), image)


def test_blend_weighs_each_frequency_row_by_its_rung_weight() -> None:
    short, long = np.zeros((2, 3)), np.ones((2, 3))
    weights = np.array([[1.0, 0.0], [0.0, 1.0]])  # row 0 the short rung, row 1 the long one
    assert np.allclose(blend([short, long], weights), [[0, 0, 0], [1, 1, 1]])


def test_columns_agree_is_one_for_the_same_column_and_low_for_a_shifted_ridge() -> None:
    vs = np.linspace(1, 1000, 400)
    ridge = np.exp(-0.5 * ((vs - 300) / 20) ** 2)
    moved = np.exp(-0.5 * ((vs - 500) / 20) ** 2)
    a = np.vstack([ridge, ridge])
    b = np.vstack([ridge, moved])
    agree = columns_agree(a, b, vs, vmin=30.0)
    assert agree[0] == pytest.approx(1.0)
    assert agree[1] < 0.2


def test_top_rung_stops_at_the_first_rung_whose_halves_disagree() -> None:
    agreements = {9: 0.95, 17: 0.9, 33: 0.4}
    assert top_rung((5, 9, 17, 33), agreements, rho=0.8) == 17
    assert top_rung((5, 9, 17, 33), {9: 0.5, 17: 0.99}, rho=0.8) == 5


def test_top_rung_stops_where_a_rung_has_no_halves_to_compare() -> None:
    assert top_rung((5, 9, 17), {9: 0.9}, rho=0.8) == 9


def test_lateral_median_smooths_a_lone_longer_rung_away() -> None:
    assert lateral_median([17, 17, 33, 17, 17], size=5) == [17, 17, 17, 17, 17]


def test_lateral_median_takes_the_lower_of_two_middle_rungs_and_clips_at_the_ends() -> None:
    assert lateral_median([9, 17, 33], size=5) == [17, 17, 17]
    assert lateral_median([5, 9], size=5) == [5, 5]
