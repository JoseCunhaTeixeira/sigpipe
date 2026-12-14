import math

import pytest

from sigpipe.algorithms.acquisition.window_length import window_length_m, window_receiver_count


def test_a_window_s_length_spans_its_receivers_spacings() -> None:
    assert window_length_m(13, 2.0) == pytest.approx(24.0)


def test_a_length_in_metres_is_the_receivers_it_spans() -> None:
    assert window_receiver_count(24.0, 2.0) == 13
    assert window_receiver_count(16.0, 2.0) == 9
    # Within a tenth of a spacing of a whole number of them: that number.
    assert window_receiver_count(24.19, 2.0) == 13
    assert window_receiver_count(23.81, 2.0) == 13


def test_a_length_off_the_spacings_is_refused_with_the_two_nearest() -> None:
    with pytest.raises(ValueError, match=r"25 m .*24 m \(13 receivers\) or 26 m \(14 receivers\)"):
        window_receiver_count(25.0, 2.0)
    with pytest.raises(ValueError, match=r"24\.3 m"):
        window_receiver_count(24.3, 2.0)
    # Under a spacing: the nearest lengths one spacing and two.
    with pytest.raises(ValueError, match=r"2 m \(2 receivers\) or 4 m \(3 receivers\)"):
        window_receiver_count(0.9, 2.0)


def test_a_length_or_a_spacing_not_positive_and_finite_is_refused() -> None:
    # JSON as Python reads it carries NaN and Infinity.
    for length_m in (0.0, -4.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="positive"):
            window_receiver_count(length_m, 2.0)
    for spacing_m in (0.0, math.inf):
        with pytest.raises(ValueError, match="positive"):
            window_receiver_count(24.0, spacing_m)
