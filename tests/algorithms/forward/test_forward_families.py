"""Grounds drawn at random (sigpipe.algorithms.forward.families): layered grounds drawn from
their families, and a line's ground along its length, unchanged or varying, under a water table
or dry."""

import json
import math
from collections.abc import Callable, Iterable, Sequence
from itertools import pairwise

import numpy as np
import pytest
from data_folder import DATA
from layered_grounds import layered, layers_of

from sigpipe.algorithms.forward import families
from sigpipe.algorithms.forward.families import (
    Family,
    draw_ground,
    draw_line_ground,
    draw_variation,
)
from sigpipe.algorithms.forward.waveform.modal.paths import GRID_FREQUENCIES_HZ, phase_velocities
from sigpipe.objects.grounds.ground import LateralChange, LineGround, Variation
from sigpipe.objects.grounds.velocity_model import (
    WATER_COMPRESSIONAL_VELOCITY_M_PER_S,
    VelocityModel,
)

# Interfaces at 2 and 6 m; the half-space's thickness (the last) is ignored.
SOIL = layered(
    thicknesses_m=(2.0, 4.0, 10.0),
    shear_velocities_m_per_s=(150.0, 250.0, 600.0),
    compressional_velocities_m_per_s=(400.0, 600.0, 1_400.0),
    densities_kg_per_m3=(1_700.0, 1_800.0, 2_000.0),
)


def draws(family: Family, count: int = 200) -> list[VelocityModel]:
    rng = np.random.default_rng(42)
    return [draw_ground(family, rng) for _ in range(count)]


def ratios(values: Iterable[float]) -> list[float]:
    """Each value over the one above it."""
    return [lower / upper for upper, lower in pairwise(values)]


def inside(values: Iterable[float], low: float, high: float) -> bool:
    """Every value within [low, high], to the rounding of a product."""
    return all(low * (1 - 1e-9) <= v <= high * (1 + 1e-9) for v in values)


def test_every_family_draws_a_valid_ground() -> None:
    rng = np.random.default_rng(1)
    for family in Family:
        for _ in range(20):
            g = draw_ground(family, rng)
            assert g.densities_kg_per_m3 is not None  # a drawn ground's are its own
            assert (
                len(g.shear_velocities_m_per_s)
                == len(g.compressional_velocities_m_per_s)
                == len(g.densities_kg_per_m3)
                == len(g.thicknesses_m)
                >= 2
            )
            assert all(v > 0 for v in g.shear_velocities_m_per_s) and all(
                p > s * 2**0.5
                for p, s in zip(
                    g.compressional_velocities_m_per_s, g.shear_velocities_m_per_s, strict=True
                )
            )


def test_draws_are_deterministic() -> None:
    a = [draw_ground(f, np.random.default_rng(7)) for f in Family]
    b = [draw_ground(f, np.random.default_rng(7)) for f in Family]
    assert [g.model_dump_json() for g in a] == [g.model_dump_json() for g in b]


def test_vp_vs_ratio_and_density_stay_in_their_ranges() -> None:
    for family in Family:
        for g in draws(family, 50):
            assert inside(
                (
                    p / s
                    for p, s in zip(
                        g.compressional_velocities_m_per_s, g.shear_velocities_m_per_s, strict=True
                    )
                ),
                1.7,
                3.5,
            )
            assert g.densities_kg_per_m3 is not None and inside(g.densities_kg_per_m3, 1_600, 2_200)


def test_a_drawn_half_space_has_sigpipes_forward_models_thickness() -> None:
    assert all(g.thicknesses_m[-1] == 1_000.0 for f in Family for g in draws(f, 20))


def test_gradient_rises_layer_by_layer_to_its_half_space() -> None:
    grounds = draws(Family.GRADIENT)
    assert {g.layer_count - 1 for g in grounds} == {4, 5, 6, 7}
    for g in grounds:
        assert inside(g.shear_velocities_m_per_s[:1], 100, 250) and inside(
            g.shear_velocities_m_per_s[-1:], 400, 1_200
        )
        assert inside(ratios(g.shear_velocities_m_per_s), 1.15, 1.5)  # the half-space one more step
        assert inside(g.thicknesses_m[:-1], 1, 6)


def test_steps_jump_from_a_soft_top_to_a_stiff_half_space() -> None:
    grounds = draws(Family.STEPS)
    assert {g.layer_count - 1 for g in grounds} == {2, 3, 4}
    for g in grounds:
        assert inside(g.shear_velocities_m_per_s[:1], 100, 300) and inside(
            g.shear_velocities_m_per_s[-1:], 500, 1_500
        )
        assert inside(ratios(g.shear_velocities_m_per_s), 1.5, 3.0)
        assert inside(g.thicknesses_m[:-1], 1, 6)


def test_inversion_has_a_softer_layer_between_a_stiffer_one_and_the_half_space() -> None:
    for g in draws(Family.INVERSION, 5_000):  # a half-space under the softer layer is rare
        assert g.layer_count == 4
        top_m_per_s, stiff_m_per_s, soft_m_per_s, half_space_m_per_s = g.shear_velocities_m_per_s
        assert inside([top_m_per_s], 100, 250) and inside([half_space_m_per_s], 400, 1_000)
        assert inside([stiff_m_per_s / top_m_per_s], 1.5, 2.5) and inside(
            [soft_m_per_s / stiff_m_per_s], 0.5, 0.8
        )
        assert half_space_m_per_s > soft_m_per_s
        assert inside(g.thicknesses_m[:-1], 1, 6)


def test_stiff_crust_lies_over_soft_soil() -> None:
    for g in draws(Family.STIFF_CRUST):
        assert g.layer_count == 3
        assert inside(g.shear_velocities_m_per_s[:1], 300, 600) and inside(
            g.thicknesses_m[:1], 0.5, 2
        )
        assert inside(g.shear_velocities_m_per_s[1:2], 100, 200) and inside(
            g.thicknesses_m[1:2], 3, 8
        )
        assert inside(g.shear_velocities_m_per_s[2:], 400, 900)


def test_thin_layers_alternate_around_a_gradient_from_150_to_500() -> None:
    grounds = draws(Family.THIN_LAYERS)
    assert {g.layer_count - 1 for g in grounds} == set(range(6, 11))
    for g in grounds:
        n = g.layer_count - 1
        swing = np.array(g.shear_velocities_m_per_s[:n]) / np.linspace(150.0, 500.0, n + 1)[:n] - 1
        assert inside(np.abs(swing), 0.10, 0.25)
        assert np.all(np.sign(swing[1:]) == -np.sign(swing[:-1]))
        assert g.shear_velocities_m_per_s[-1] == 500.0
        assert inside(g.thicknesses_m[:-1], 0.5, 1.5)


def test_shallow_bedrock_is_soft_soil_a_few_metres_thick() -> None:
    for g in draws(Family.SHALLOW_BEDROCK):
        assert g.layer_count == 2
        assert inside(g.shear_velocities_m_per_s[:1], 150, 300) and inside(
            g.shear_velocities_m_per_s[1:], 800, 2_000
        )
        assert inside(g.thicknesses_m[:1], 2, 8)


def test_deep_bedrock_is_a_gradient_over_bedrock_tens_of_metres_down() -> None:
    grounds = draws(Family.DEEP_BEDROCK)
    assert {g.layer_count - 1 for g in grounds} == {4, 5, 6, 7}
    for g in grounds:
        assert inside(g.shear_velocities_m_per_s[:1], 100, 250) and inside(
            g.shear_velocities_m_per_s[-1:], 800, 2_000
        )
        assert inside(ratios(g.shear_velocities_m_per_s[:-1]), 1.15, 1.5)
        assert g.shear_velocities_m_per_s[-1] >= 1.15 * g.shear_velocities_m_per_s[-2]
        assert inside([sum(g.thicknesses_m[:-1])], 15, 40)


@pytest.mark.parametrize(
    ("family", "counts"),
    [
        (Family.GRADIENT, range(5, 9)),
        (Family.STEPS, range(3, 6)),
        (Family.INVERSION, [4]),
        (Family.STIFF_CRUST, [3]),
        (Family.THIN_LAYERS, range(7, 12)),
        (Family.SHALLOW_BEDROCK, [2]),
        (Family.DEEP_BEDROCK, range(5, 9)),
    ],
)
def test_a_layer_count_is_kept_and_any_other_refused(family: Family, counts: Sequence[int]) -> None:
    rng = np.random.default_rng(0)
    for n in counts:
        assert all(draw_ground(family, rng, layer_count=n).layer_count == n for _ in range(10))
    for n in (1, counts[0] - 1, counts[-1] + 1, 50):
        with pytest.raises(ValueError, match="layers"):
            draw_ground(family, rng, layer_count=n)


def unvaried(line: LineGround) -> LineGround:
    """`line` without its variation: its grounds as the change puts them."""
    return line.replace(variation=None)


def test_the_kinds_of_change_of_a_line_ground() -> None:
    rng = np.random.default_rng(5)
    line = unvaried(draw_line_ground(Family.STEPS, LateralChange.FAULT, 100.0, rng))
    assert layers_of(line.column(line.change_start_m - 1)) == layers_of(line.left)
    assert layers_of(line.column(line.change_start_m + 1)) == layers_of(line.right)
    flat = draw_line_ground(Family.STEPS, LateralChange.NONE, 100.0, rng)
    assert layers_of(flat.column(0.0)) == layers_of(flat.column(100.0))


def test_an_unchanged_line_has_one_ground() -> None:
    line = draw_line_ground(Family.INVERSION, LateralChange.NONE, 60.0, np.random.default_rng(1))
    assert line.right == line.left and line.variation is None
    assert all(
        layers_of(line.column(x)) == layers_of(line.left) for x in (-5.0, 0.0, 30.0, 60.0, 80.0)
    )


def test_a_fault_and_a_channel_lie_at_least_a_metre_inside_the_line() -> None:
    rng = np.random.default_rng(11)
    for length in (10.0, 24.0, 100.0):
        for change in (LateralChange.FAULT, LateralChange.CHANNEL):
            for _ in range(10):
                line = draw_line_ground(Family.GRADIENT, change, length, rng)
                assert 1.0 <= line.change_start_m <= line.change_end_m <= length - 1.0


VARYING_KINDS = (LateralChange.VARYING, LateralChange.FAULT, LateralChange.CHANNEL)


def factors_along(
    line: LineGround, path_step_m: float = 1.0
) -> list[tuple[np.ndarray, np.ndarray]]:
    """`line`'s variation factors (thickness, velocity) at its lattice points."""
    assert line.variation is not None
    length_m = line.variation.span_m[1]
    return [
        tuple(np.asarray(f) for f in line.variation.factors(x))  # type: ignore[misc]
        for x in [*np.arange(0.0, length_m, path_step_m).tolist(), length_m]
    ]


def test_a_varying_line_spans_the_whole_line() -> None:
    rng = np.random.default_rng(12)
    for length in (10.0, 24.0, 100.0):
        line = draw_line_ground(Family.GRADIENT, LateralChange.VARYING, length, rng)
        assert (line.change_start_m, line.change_end_m) == (0.0, length) and line.right == line.left
        assert line.variation is not None and line.variation.span_m == (0.0, length)


@pytest.mark.parametrize("change", VARYING_KINDS)
def test_a_varying_line_stays_within_its_drawn_size(change: LateralChange) -> None:
    rng = np.random.default_rng(21)
    for family in Family:
        line = draw_line_ground(family, change, 80.0, rng)
        assert line.variation is not None
        bound_t, bound_v = _drawn_bounds(line.variation.strength)
        bound_t *= math.exp(abs(line.variation.trend) / 2)  # the trend, half of it either end
        deep = _deeper(line.left.layer_count)
        for thickness_factors, velocity_factors in factors_along(line):
            assert thickness_factors[-1] == 1.0
            for i, factor in enumerate(thickness_factors[:-1]):
                limit = bound_t if i in deep else 1.5
                assert 1 / limit - 1e-12 <= factor <= limit + 1e-12
            for i, factor in enumerate(velocity_factors):
                limit = bound_v if i in deep else 1.25
                assert 1 / limit - 1e-12 <= factor <= limit + 1e-12


@pytest.mark.parametrize("family", list(Family))
def test_a_varying_line_keeps_its_family_everywhere(family: Family) -> None:
    rng = np.random.default_rng(22)
    low_m_per_s, high_m_per_s = families._HALF_SPACE_SHEAR_VELOCITY_M_PER_S[family]  # pyright: ignore[reportPrivateUsage]
    for change in VARYING_KINDS:
        line = draw_line_ground(family, change, 60.0, rng)
        for x in np.arange(0.0, 60.5, 1.0).tolist():
            base, ground = unvaried(line).column(x), line.column(x)
            for (b, c), (v, w) in zip(
                pairwise(base.shear_velocities_m_per_s),
                pairwise(ground.shear_velocities_m_per_s),
                strict=True,
            ):
                assert np.sign(c - b) == np.sign(w - v), (change, x)
            assert low_m_per_s <= ground.shear_velocities_m_per_s[-1] <= high_m_per_s
            assert all(
                p > s * math.sqrt(2)
                for p, s in zip(
                    ground.compressional_velocities_m_per_s,
                    ground.shear_velocities_m_per_s,
                    strict=True,
                )
            )


def _deeper(layer_count: int) -> range:
    """The deeper layers' indices: the nearer half of the layers above the half-space, one at
    least."""
    above = layer_count - 1
    count = min(above, max(1, math.ceil(above / 2)))
    return range(above - count, above)


def _drawn_bounds(strength: float) -> tuple[float, float]:
    """The deeper layers' thickness and velocity bounds at `strength`: 1.5 to 3, 1.25 to 1.6."""
    return (
        math.exp(math.log(1.5) + strength * math.log(2.0)),
        math.exp(math.log(1.25) + strength * math.log(1.28)),
    )


def test_the_deeper_layers_vary_within_their_drawn_bound() -> None:
    rng = np.random.default_rng(31)
    for _ in range(400):
        n = int(rng.integers(2, 9))
        variation = draw_variation(n, (0.0, 200.0), rng)
        bound_t, bound_v = _drawn_bounds(variation.strength)
        deep = _deeper(n)
        for x in np.linspace(0.0, 200.0, 101).tolist():
            thickness_factors, velocity_factors = variation.factors(x)
            for i in range(n - 1):
                limit = bound_t if i in deep else 1.5
                assert 1 / limit - 1e-12 <= thickness_factors[i] <= limit + 1e-12, (n, i, x)
            for i in range(n):
                limit = bound_v if i in deep else 1.25
                assert 1 / limit - 1e-12 <= velocity_factors[i] <= limit + 1e-12, (n, i, x)


def test_the_strength_spans_gentle_to_strong() -> None:
    rng = np.random.default_rng(32)
    strengths: list[float] = []
    widest = 1.0
    for _ in range(400):
        n = int(rng.integers(2, 9))
        variation = draw_variation(n, (0.0, 200.0), rng)
        strengths.append(variation.strength)
        for x in np.linspace(0.0, 200.0, 101).tolist():
            thickness_factors, _ = variation.factors(x)
            widest = max(
                widest, *(max(thickness_factors[i], 1 / thickness_factors[i]) for i in _deeper(n))
            )
    assert min(strengths) < 0.1 and max(strengths) > 0.9
    assert widest > 2.5


def test_the_variation_is_smooth() -> None:
    # The largest size (3 times in thickness, a deeper layer's) over the shortest wavelength
    # (10 m), a metre apart, and the largest trend (4 times over the line's 100 m).
    bound = 2 * math.pi * math.log(3.0) / 10 + math.log(4.0) / 100
    rng = np.random.default_rng(23)
    for family in Family:
        line = draw_line_ground(family, LateralChange.VARYING, 100.0, rng)
        logs = [np.log(np.concatenate(f)) for f in factors_along(line)]
        for before, after in pairwise(logs):
            assert np.abs(after - before).max() <= bound


def test_a_varying_line_trends_its_deeper_layers_a_fault_and_a_channel_do_not() -> None:
    rng = np.random.default_rng(33)
    trends = []
    for _ in range(300):
        line = draw_line_ground(Family.GRADIENT, LateralChange.VARYING, 60.0, rng)
        assert line.variation is not None
        trends.append(line.variation.trend)
    # Up to 4 times end to end, thickening or thinning, from none (log-uniform from 1 to 4).
    assert all(abs(t) <= math.log(4.0) + 1e-12 for t in trends)
    assert min(trends) < -1.2 and max(trends) > 1.2
    assert min(abs(t) for t in trends) < 0.05
    for change in (LateralChange.FAULT, LateralChange.CHANNEL):
        line = draw_line_ground(Family.GRADIENT, change, 60.0, rng)
        assert line.variation is not None and line.variation.trend == 0.0


def test_the_trend_thickens_the_deeper_layers_from_one_end_to_the_other() -> None:
    # Four layers over the half-space, no wiggle: the deeper two thicken 4 times end to end,
    # half the change either side of the line's middle; the shallower ones and every velocity
    # stay.
    still = (0.0, ((10.0, 0.0, 1.0),))
    variation = Variation(
        span_m=(0.0, 40.0),
        thickness_curves=(still,) * 4,
        velocity_curves=(still,) * 5,
        trend=math.log(4.0),
    )

    for x, expected in ((0.0, 0.5), (20.0, 1.0), (40.0, 2.0), (-5.0, 0.5), (50.0, 2.0)):
        thickness_factors, velocity_factors = variation.factors(x)
        assert thickness_factors == pytest.approx((1.0, 1.0, expected, expected, 1.0)), x
        assert velocity_factors == pytest.approx((1.0,) * 5)
    thinning = variation.replace(trend=-math.log(4.0))
    assert thinning.factors(0.0)[0] == pytest.approx((1.0, 1.0, 2.0, 2.0, 1.0))


@pytest.mark.parametrize("change", [LateralChange.FAULT, LateralChange.CHANNEL])
def test_a_fault_and_a_channel_vary_on_both_sides(change: LateralChange) -> None:
    line = draw_line_ground(Family.GRADIENT, change, 100.0, np.random.default_rng(25))
    before = [
        layers_of(line.column(x)) for x in np.arange(0.0, line.change_start_m - 0.5, 1.0).tolist()
    ]
    after = [
        layers_of(line.column(x)) for x in np.arange(line.change_end_m + 1.0, 100.5, 1.0).tolist()
    ]
    assert len(set(before)) == len(before) and len(set(after)) == len(after)


@pytest.mark.parametrize("change", VARYING_KINDS)
def test_beyond_the_line_the_ground_is_its_ends(change: LateralChange) -> None:
    line = draw_line_ground(Family.STEPS, change, 50.0, np.random.default_rng(26))
    assert layers_of(line.column(-7.0)) == layers_of(line.column(0.0))
    assert layers_of(line.column(57.0)) == layers_of(line.column(50.0))


def test_mode_0_exists_at_every_lattice_point_of_a_varying_line() -> None:
    rng = np.random.default_rng(27)
    for family in Family:
        line = draw_line_ground(family, LateralChange.VARYING, 40.0, rng)
        for x in range(41):
            assert np.isfinite(
                phase_velocities(line.column(float(x)), 0, GRID_FREQUENCIES_HZ)
            ).all(), (family, x)


def test_a_variation_draw_is_hashable_and_its_own() -> None:
    a, b = (draw_variation(4, (0.0, 30.0), np.random.default_rng(3)) for _ in range(2))
    assert a == b and hash(a) == hash(b) and isinstance(a, Variation)
    assert a != draw_variation(4, (0.0, 30.0), np.random.default_rng(4))


def test_a_fault_changes_the_ground_at_its_change_start_between_two_grounds_of_one_family() -> None:
    line = draw_line_ground(
        Family.SHALLOW_BEDROCK, LateralChange.FAULT, 80.0, np.random.default_rng(3)
    )
    assert line.left.model_dump_json() != line.right.model_dump_json()
    assert line.left.layer_count == line.right.layer_count
    assert layers_of(unvaried(line).column(0.0)) == layers_of(line.left)
    assert layers_of(unvaried(line).column(80.0)) == layers_of(line.right)


def test_a_channel_is_a_softer_lens_between_its_change_start_and_end() -> None:
    rng = np.random.default_rng(4)
    for family in (Family.GRADIENT, Family.DEEP_BEDROCK, Family.THIN_LAYERS):
        for _ in range(8):
            line = unvaried(draw_line_ground(family, LateralChange.CHANNEL, 100.0, rng))
            left, right = layers_of(line.left), layers_of(line.right)
            assert (
                layers_of(line.column(line.change_start_m - 1.0))
                == left
                == layers_of(line.column(line.change_end_m + 1.0))
            )
            assert layers_of(line.column((line.change_start_m + line.change_end_m) / 2)) == right
            lens, ground = line.right, line.left
            assert all(
                a < b
                for a, b in zip(
                    lens.shear_velocities_m_per_s[:-1],
                    ground.shear_velocities_m_per_s[:-1],
                    strict=True,
                )
            )
            assert all(
                a < b
                for a, b in zip(
                    lens.compressional_velocities_m_per_s[:-1],
                    ground.compressional_velocities_m_per_s[:-1],
                    strict=True,
                )
            )
            # Cut into the layers, not the half-space under them.
            assert lens.shear_velocities_m_per_s[-1] == ground.shear_velocities_m_per_s[-1]
            assert lens.thicknesses_m.tolist() == ground.thicknesses_m.tolist()


def test_a_line_too_short_to_hold_a_change_is_refused() -> None:
    with pytest.raises(ValueError, match="long"):
        draw_line_ground(Family.STEPS, LateralChange.FAULT, 6.0, np.random.default_rng(0))


@pytest.mark.parametrize("change", list(LateralChange))
def test_line_grounds_are_deterministic(change: LateralChange) -> None:
    a, b = (
        draw_line_ground(Family.THIN_LAYERS, change, 60.0, np.random.default_rng(9))
        for _ in range(2)
    )
    assert a.model_dump_json() == b.model_dump_json()


def below_the_table(ground: VelocityModel, depth_m: float) -> list[int]:
    """The layers of `ground` that lie wholly under a water table `depth_m` down."""
    tops_m = np.concatenate(([0.0], np.cumsum(ground.thicknesses_m[:-1])))
    return [i for i, top in enumerate(tops_m.tolist()) if top >= depth_m - 1e-9]


def vs_by_depth(ground: VelocityModel, depths_m: Sequence[float]) -> list[float]:
    """The Vs of `ground` at each of `depths_m` (m)."""
    tops = np.cumsum([0.0, *ground.thicknesses_m[:-1]])
    return [
        ground.shear_velocities_m_per_s[int(np.searchsorted(tops, z, side="right")) - 1]
        for z in depths_m
    ]


@pytest.mark.parametrize("change", list(LateralChange))
def test_a_water_table_applies_to_every_ground_a_line_gives(change: LateralChange) -> None:
    line = draw_line_ground(
        Family.GRADIENT, change, 60.0, np.random.default_rng(6), water_table_depth_m=3.0
    )
    dry = line.replace(water_table_depth_m=None)
    # Past both ends, a change's two sides, a lens's middle and the varied grounds between.
    for x_m in (
        -5.0,
        0.0,
        1.0,
        line.change_start_m,
        (line.change_start_m + line.change_end_m) / 2,
        line.change_end_m,
        30.0,
        59.0,
        60.0,
        75.0,
    ):
        ground = line.column(x_m)
        assert ground.model_dump_json() == dry.column(x_m).with_water_table(3.0).model_dump_json()
        depths_m = (0.0, 1.0, 2.9, 3.1, 8.0, 20.0, 60.0)
        assert vs_by_depth(ground, depths_m) == vs_by_depth(
            dry.column(x_m), depths_m
        )  # the table moves no Vs
        assert all(
            ground.compressional_velocities_m_per_s[i] >= WATER_COMPRESSIONAL_VELOCITY_M_PER_S
            for i in below_the_table(ground, 3.0)
        )


def test_a_channel_s_lens_is_saturated_after_it_is_cut_not_before() -> None:
    # The lens has 0.5 to 0.85 of the ground's Vp: the water under the table lifts it back to at
    # least WATER_COMPRESSIONAL_VELOCITY_M_PER_S, which a saturated ground cut into would not give
    # it.
    rng = np.random.default_rng(8)
    for _ in range(10):
        line = draw_line_ground(
            Family.GRADIENT, LateralChange.CHANNEL, 100.0, rng, water_table_depth_m=2.0
        )
        lens = line.column((line.change_start_m + line.change_end_m) / 2)
        assert (
            lens.shear_velocities_m_per_s[:-1].tolist()
            != line.column(0.0).shear_velocities_m_per_s[:-1].tolist()
        )  # the lens is there
        assert all(
            lens.compressional_velocities_m_per_s[i] >= WATER_COMPRESSIONAL_VELOCITY_M_PER_S
            for i in below_the_table(lens, 2.0)
        )


def test_a_varying_line_is_saturated_point_by_point() -> None:
    line = draw_line_ground(
        Family.STEPS, LateralChange.VARYING, 80.0, np.random.default_rng(3), water_table_depth_m=2.5
    )
    for x_m in np.linspace(line.change_start_m, line.change_end_m, 11).tolist():
        ground = line.column(x_m)
        assert all(
            ground.compressional_velocities_m_per_s[i] >= WATER_COMPRESSIONAL_VELOCITY_M_PER_S
            for i in below_the_table(ground, 2.5)
        )
        assert (
            sum(ground.thicknesses_m[:-1]) >= 2.5 or ground.thicknesses_m[-1] > 0
        )  # a valid ground


@pytest.mark.parametrize("change", list(LateralChange))
def test_the_fundamental_mode_is_checked_on_the_saturated_grounds(
    change: LateralChange, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked: list[VelocityModel] = []
    real = families._has_mode_0  # pyright: ignore[reportPrivateUsage]

    def spy(ground: VelocityModel) -> bool:
        checked.append(ground)
        return real(ground)

    monkeypatch.setattr(families, "_has_mode_0", spy)
    length = 40.0
    draw_line_ground(
        Family.GRADIENT, change, length, np.random.default_rng(2), water_table_depth_m=1.0
    )
    metres = int(length) + 1  # the last check of the line kept: every metre, and its end
    assert len(checked) >= metres
    assert all(
        ground.compressional_velocities_m_per_s[i] >= WATER_COMPRESSIONAL_VELOCITY_M_PER_S
        for ground in checked[-metres:]
        for i in below_the_table(ground, 1.0)
    )


def test_a_dry_line_is_what_a_line_without_a_table_always_was() -> None:
    dry = draw_line_ground(Family.INVERSION, LateralChange.FAULT, 60.0, np.random.default_rng(4))
    assert dry.water_table_depth_m is None and layers_of(unvaried(dry).column(0.0)) == layers_of(
        dry.left
    )
    wet = dry.replace(water_table_depth_m=2.0)
    assert wet.model_dump_json() != dry.model_dump_json()
    assert (
        wet.column(0.0).model_dump_json() == dry.column(0.0).with_water_table(2.0).model_dump_json()
    )
    assert wet.replace().model_dump_json() == wet.model_dump_json()


def flat_line(water_table_depth_m: float) -> LineGround:
    """A line of SOIL alone, a water table `water_table_depth_m` down."""
    return LineGround(
        change=LateralChange.NONE,
        left=SOIL,
        right=SOIL,
        change_start_m=0.0,
        change_end_m=0.0,
        water_table_depth_m=water_table_depth_m,
    )


def test_a_water_table_above_the_surface_is_refused_for_a_line() -> None:
    with pytest.raises(ValueError, match="depth"):
        flat_line(water_table_depth_m=-1.0)
    with pytest.raises(ValueError, match="depth"):
        flat_line(water_table_depth_m=math.nan)
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    with pytest.raises(ValueError, match="depth"):
        draw_line_ground(Family.STEPS, LateralChange.NONE, 30.0, rng, water_table_depth_m=-0.5)
    assert rng.bit_generator.state == state  # refused before any draw


def lattice(length_m: float, path_step_m: float) -> list[float]:
    """The positions `path_step_m` apart from the start of a line `length_m` long, its end too."""
    return [*np.arange(0.0, length_m, path_step_m).tolist(), length_m]


def test_a_ground_lacking_mode_0_only_between_metres_is_found_on_a_finer_lattice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def varying(seed: int) -> LineGround:
        variation = draw_variation(SOIL.layer_count, (0.0, 50.0), np.random.default_rng(seed))
        return LineGround(
            change=LateralChange.VARYING,
            left=SOIL,
            right=SOIL,
            change_start_m=0.0,
            change_end_m=50.0,
            variation=variation,
        )

    first, second = varying(0), varying(1)  # no ground of the second is the first's
    lacking = layers_of(first.column(7.5))  # a ground that no whole metre of the first line gives
    assert all(layers_of(first.column(float(m))) != lacking for m in range(51))
    for path_step_m in (0.5, 0.75):  # the lattices that 7.5 m lies on
        assert 7.5 in lattice(50.0, path_step_m)
        assert all(layers_of(second.column(x)) != lacking for x in lattice(50.0, path_step_m))
    monkeypatch.setattr(families, "_has_mode_0", lambda ground: layers_of(ground) != lacking)  # pyright: ignore[reportUnknownLambdaType]

    def draw(**keywords: float) -> tuple[LineGround, int]:
        drawn = [first, second]
        monkeypatch.setattr(families, "_draw_line", lambda *_: drawn.pop(0))  # pyright: ignore[reportUnknownLambdaType]
        line = draw_line_ground(
            Family.STEPS, LateralChange.VARYING, 50.0, np.random.default_rng(0), **keywords
        )
        return line, len(drawn)

    assert draw() == (first, 1)  # whole metres by default: it is not looked at
    assert draw(path_step_m=1.0) == (first, 1)
    assert draw(path_step_m=0.5) == (second, 0)  # on the lattice, it is: the line is drawn again
    assert draw(path_step_m=0.75) == (second, 0)


@pytest.mark.parametrize("path_step_m", [0.5, 0.75, 1.0])
@pytest.mark.parametrize("change", list(LateralChange))
def test_every_point_of_the_lattice_has_mode_0_on_grid_with_the_water_table_in_it(
    change: LateralChange, path_step_m: float
) -> None:
    length_m = (
        46 * path_step_m + 0.3
    )  # the line's end is off the lattice: it is a point of it all the same
    points = lattice(length_m, path_step_m)
    assert points == [*(k * path_step_m for k in range(47)), length_m]
    rng = np.random.default_rng(14)
    for family in (Family.GRADIENT, Family.THIN_LAYERS, Family.STIFF_CRUST):
        line = draw_line_ground(
            family, change, length_m, rng, water_table_depth_m=1.5, path_step_m=path_step_m
        )
        for x in points:
            assert np.isfinite(phase_velocities(line.column(x), 0, GRID_FREQUENCIES_HZ)).all(), (
                family,
                x,
            )


@pytest.mark.parametrize("path_step_m", [0.0, -0.5, math.nan, math.inf])
def test_a_lattice_step_must_be_positive_and_finite(path_step_m: float) -> None:
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    with pytest.raises(ValueError, match="path_step_m"):
        draw_line_ground(Family.STEPS, LateralChange.NONE, 30.0, rng, path_step_m=path_step_m)
    assert rng.bit_generator.state == state  # refused before any draw


def positions_a_metre_apart(length_m: float) -> list[float]:
    """The positions a metre apart along a line `length_m` (m) long, from its start to its end."""
    return [*np.arange(0.0, length_m, 1.0).tolist(), length_m]


def has_mode_0(ground: VelocityModel) -> bool:
    return bool(np.isfinite(phase_velocities(ground, 0, GRID_FREQUENCIES_HZ)).all())


def test_every_draw_has_mode_0_on_the_whole_grid() -> None:
    rng = np.random.default_rng(1)
    for family in Family:
        for _ in range(100):
            assert has_mode_0(draw_ground(family, rng))


@pytest.mark.parametrize("change", list(LateralChange))
def test_every_ground_along_a_line_has_mode_0_on_the_whole_grid(change: LateralChange) -> None:
    rng = np.random.default_rng(2)
    for family in Family:
        for length in (12.0, 30.5):
            for _ in range(4):
                line = draw_line_ground(family, change, length, rng)
                assert all(
                    has_mode_0(line.column(position))
                    for position in positions_a_metre_apart(length)
                ), (family, length)


def missing_mode_0_where(
    monkeypatch: pytest.MonkeyPatch, missing: Callable[[VelocityModel], bool]
) -> None:
    """Have the grounds module find no fundamental mode in the grounds that are `missing` it."""
    real = families.phase_velocities

    def phase_velocities_without(
        ground: VelocityModel, mode: int, frequencies_hz: np.ndarray
    ) -> np.ndarray:
        return (
            np.full(frequencies_hz.shape, np.nan)
            if missing(ground)
            else real(ground, mode, frequencies_hz)
        )

    monkeypatch.setattr(families, "phase_velocities", phase_velocities_without)


def top_3_to_4_m_thick(ground: VelocityModel) -> bool:
    return 3.0 < ground.thicknesses_m[0] < 4.0


def top_100_to_150_m_s(ground: VelocityModel) -> bool:
    return 100.0 < ground.shear_velocities_m_per_s[0] < 150.0


def test_a_ground_without_mode_0_is_drawn_again(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(8)
    assert any(top_3_to_4_m_thick(draw_ground(Family.GRADIENT, rng)) for _ in range(50))

    missing_mode_0_where(monkeypatch, top_3_to_4_m_thick)
    rng = np.random.default_rng(8)
    assert not any(top_3_to_4_m_thick(draw_ground(Family.GRADIENT, rng)) for _ in range(50))


def test_a_ground_drawn_again_keeps_the_layers_it_was_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_mode_0_where(monkeypatch, top_3_to_4_m_thick)
    rng = np.random.default_rng(9)
    for layer_count in (5, 8):
        for _ in range(30):
            ground = draw_ground(Family.GRADIENT, rng, layer_count=layer_count)
            assert ground.layer_count == layer_count and not top_3_to_4_m_thick(ground)


@pytest.mark.parametrize(
    ("change", "missing"),
    [
        pytest.param(LateralChange.CHANNEL, top_100_to_150_m_s, id="a channel's lens"),
        pytest.param(LateralChange.VARYING, top_3_to_4_m_thick, id="a varying line's grounds"),
    ],
)
def test_a_line_with_a_ground_lacking_mode_0_along_it_is_drawn_again(
    monkeypatch: pytest.MonkeyPatch,
    change: LateralChange,
    missing: Callable[[VelocityModel], bool],
) -> None:
    length = 40.0

    def draw(seed: int) -> LineGround:
        return draw_line_ground(Family.GRADIENT, change, length, np.random.default_rng(seed))

    def reaches_missing(line: LineGround) -> bool:
        return any(missing(line.column(position)) for position in positions_a_metre_apart(length))

    assert any(reaches_missing(draw(seed)) for seed in range(20))  # not yet redrawn: some do

    missing_mode_0_where(monkeypatch, missing)
    for seed in range(20):
        line = draw(seed)
        assert not reaches_missing(line), seed
        # The same seed, the same line, redrawn or not.
        assert line.model_dump_json() == draw(seed).model_dump_json()


REFERENCES = DATA / "references" / "specs.json"


def test_the_references_grounds_are_drawn_again() -> None:
    # The old generator's lines (data/references): each receiver's column drawn again from
    # the line's seed, to the rounding of a product; a varying line's densities its layers' own
    # as drawn (the old generator scaled them with the velocities).
    for name, entry in json.loads(REFERENCES.read_text()).items():
        spec, receivers_x = entry["spec"], entry["receivers_x"]
        line = draw_line_ground(
            Family(spec["family"]),
            LateralChange(spec["lateral"]),
            receivers_x[-1],
            np.random.default_rng(spec["seed"]),
            water_table_depth_m=spec["water_table_m"],
            path_step_m=entry["step_m"],
        )
        for position, expected in zip(receivers_x, entry["columns"], strict=True):
            for values, wanted in zip(layers_of(line.column(position)), expected, strict=True):
                np.testing.assert_allclose(
                    values, wanted, rtol=1e-12, atol=0, err_msg=f"{name} at {position} m"
                )
