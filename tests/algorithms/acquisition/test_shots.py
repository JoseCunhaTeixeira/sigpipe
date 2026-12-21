"""A profile's shots (algorithms.acquisition.shots): where they stand along the receivers, each end
shot whole spacings out, and when each fires."""

import math

import numpy as np
import pytest

from sigpipe.algorithms.acquisition.receivers import median_spacing_m, row_positions_m
from sigpipe.algorithms.acquisition.shots import (
    END_SHOT_SPACING_COUNTS,
    interior_shot_positions_m,
    shot_positions_m,
    trigger_errors_s,
)

RECEIVERS_M = row_positions_m(12, 1.0)
# Receivers placed unevenly: their spacing the gaps' median, 1.5 m.
UNEVEN_M = (0.0, 1.0, 2.5, 4.0, 6.0, 7.0, 9.5, 12.0)


def positions(
    receivers_m: tuple[float, ...],
    every: int | None,
    between: bool,
    seed: int = 1,
    end_spacing_count: int | None = None,
) -> tuple[float, ...]:
    """The shots' positions (m) for the receivers, as the profile places them, its end shots
    `end_spacing_count` spacings out or drawn from `seed`."""
    return shot_positions_m(
        receivers_m,
        median_spacing_m(receivers_m),
        every,
        between,
        end_spacing_count,
        np.random.default_rng(seed),
    )


def test_a_row_of_receivers_stands_a_spacing_apart_from_zero() -> None:
    assert row_positions_m(4, 5.0) == (0.0, 5.0, 10.0, 15.0)
    assert median_spacing_m(row_positions_m(24, 2.0)) == 2.0
    assert median_spacing_m((0.0, 1.5, 4.0, 7.0, 12.0)) == 2.75  # the gaps' median: 1.5, 2.5, 3, 5


def test_the_end_shots_stand_a_whole_number_of_spacings_one_to_ten_past_the_ends() -> None:
    assert END_SHOT_SPACING_COUNTS == (1, 10)
    seen: set[tuple[float, float]] = set()
    for seed in range(16):
        left, right = positions(RECEIVERS_M, None, False, seed)
        before, after = -left / 1.0, right - 11.0
        assert before == round(before) and after == round(after)  # on the receivers' lattice
        assert 1 <= before <= 10 and 1 <= after <= 10
        seen.add((before, after))
    assert len({b for b, _ in seen}) > 4 and len({a for _, a in seen}) > 4  # drawn
    assert any(before != after for before, after in seen)  # per end


def test_shots_every_adds_shots_at_the_receivers_inside_the_profile() -> None:
    xs = positions(RECEIVERS_M, 4, False)
    assert list(xs[1:-1]) == [4.0, 8.0]  # at receivers 4 and 8 (1 m apart); the 12th is not there
    assert xs == tuple(sorted(xs)) and xs[0] < 0 and xs[-1] > RECEIVERS_M[-1]  # in order of x
    assert len(positions(RECEIVERS_M, 1, False)) == 2 + 10  # every receiver inside
    assert len(positions(RECEIVERS_M, 11, False)) == 2  # the last is the end
    assert len(positions(RECEIVERS_M, 12, False)) == 2  # none inside
    assert len(positions(RECEIVERS_M, None, False)) == 2  # the two ends only


@pytest.mark.parametrize(
    ("between", "inside"), [(False, [UNEVEN_M[3], UNEVEN_M[6]]), (True, [3.25, 8.25])]
)
def test_shots_every_stand_at_or_between_uneven_receivers(
    between: bool, inside: list[float]
) -> None:
    xs = positions(UNEVEN_M, 3, between)
    assert list(xs[1:-1]) == inside
    spacing = median_spacing_m(UNEVEN_M)  # 1.5, the gaps' median: the end shots' unit
    half = 0.5 if between else 0.0
    for out in (half - xs[0] / spacing, half + (xs[-1] - 12.0) / spacing):
        assert 1 <= out <= 10 and math.isclose(out % 1.0, 0.0, abs_tol=1e-9)


def test_shots_between_every_gap_put_one_in_each_gap() -> None:
    receivers_m = row_positions_m(96, 1.5)
    xs = positions(receivers_m, 1, True)
    inside = xs[1:-1]
    assert len(inside) == 95
    np.testing.assert_allclose(inside, 0.75 + 1.5 * np.arange(95))  # 0.75, 2.25 … 141.75
    last = 95 * 1.5
    for out in (-xs[0] / 1.5, (xs[-1] - last) / 1.5):  # the ends: (k - 1/2) spacings out
        assert 0.5 <= out <= 9.5 and math.isclose(out % 1.0, 0.5)


def test_shots_at_receivers_stand_on_receivers() -> None:
    receivers_m = row_positions_m(24, 2.0)
    xs = positions(receivers_m, 3, False)
    np.testing.assert_allclose(np.asarray(xs[1:-1]) / 2.0, [3, 6, 9, 12, 15, 18, 21])
    for out in (-xs[0] / 2.0, (xs[-1] - 23 * 2.0) / 2.0):  # the ends: whole spacings out
        assert 1 <= out <= 10 and math.isclose(out % 1.0, 0.0)
    assert interior_shot_positions_m(receivers_m, 3, False) == tuple(xs[1:-1])


@pytest.mark.parametrize("between", [False, True])
def test_shots_every_at_least_the_receivers_leaves_the_end_shots(between: bool) -> None:
    receivers_m = row_positions_m(24, 2.0)
    for every in (24, 30):
        xs = positions(receivers_m, every, between)
        assert len(xs) == 2 and xs[0] < 0 < 46.0 < xs[1]
        nearest = min(abs(x - r) for x in xs for r in receivers_m)
        assert nearest >= 1.0  # half a spacing at least


def test_a_seed_draws_the_same_end_shots_and_another_draws_others() -> None:
    assert positions(RECEIVERS_M, 4, False, seed=3) == positions(RECEIVERS_M, 4, False, seed=3)
    assert len({positions(RECEIVERS_M, None, False, seed)[0] for seed in range(8)}) > 1


def test_trigger_errors_are_drawn_between_their_bounds() -> None:
    errors_s = trigger_errors_s(5, 0.01, 0.02, np.random.default_rng(1))
    assert len(errors_s) == 5 and all(0.01 <= error_s <= 0.02 for error_s in errors_s)
    assert len(set(errors_s)) == 5  # drawn from shot to shot
    assert errors_s == trigger_errors_s(5, 0.01, 0.02, np.random.default_rng(1))
    assert trigger_errors_s(3, 0.015, 0.015, np.random.default_rng(1)) == (0.015,) * 3
    assert trigger_errors_s(3, 0.0, 0.0, np.random.default_rng(1)) == (0.0,) * 3


@pytest.mark.parametrize(
    ("between", "ends_m"),
    [
        (False, {1: (-1.0, 12.0), 3: (-3.0, 14.0)}),
        (True, {1: (-0.5, 11.5), 3: (-2.5, 13.5)}),
    ],
)
def test_end_shots_stand_the_given_spacings_out(
    between: bool, ends_m: dict[int, tuple[float, float]]
) -> None:
    # Next to the profile: that many spacings past each end, half a spacing less between receivers;
    # nothing drawn, whatever the seed.
    for count, (first_m, last_m) in ends_m.items():
        for seed in range(3):
            xs = positions(RECEIVERS_M, 4, between, seed, end_spacing_count=count)
            assert (xs[0], xs[-1]) == (first_m, last_m)
            assert xs[1:-1] == interior_shot_positions_m(RECEIVERS_M, 4, between)


# The shots UNEVEN_M's receivers had every 3 receivers, at them and between them, for seeds 0 to
# 9 before the end shots could stand a given number of spacings out: drawn as they were.
DRAWN_M = {
    False: [
        (-13.5, 4.0, 9.5, 22.5), (-7.5, 4.0, 9.5, 21.0), (-13.5, 4.0, 9.5, 16.5),
        (-13.5, 4.0, 9.5, 13.5), (-12.0, 4.0, 9.5, 27.0), (-10.5, 4.0, 9.5, 25.5),
        (-7.5, 4.0, 9.5, 21.0), (-15.0, 4.0, 9.5, 22.5), (-12.0, 4.0, 9.5, 18.0),
        (-7.5, 4.0, 9.5, 25.5),
    ],
    True: [
        (-12.75, 3.25, 8.25, 21.75), (-6.75, 3.25, 8.25, 20.25), (-12.75, 3.25, 8.25, 15.75),
        (-12.75, 3.25, 8.25, 12.75), (-11.25, 3.25, 8.25, 26.25), (-9.75, 3.25, 8.25, 24.75),
        (-6.75, 3.25, 8.25, 20.25), (-14.25, 3.25, 8.25, 21.75), (-11.25, 3.25, 8.25, 17.25),
        (-6.75, 3.25, 8.25, 24.75),
    ],
}  # fmt: skip


@pytest.mark.parametrize("between", [False, True])
def test_drawn_end_shots_are_unchanged(between: bool) -> None:
    drawn = [positions(UNEVEN_M, 3, between, seed) for seed in range(10)]
    assert drawn == DRAWN_M[between]
