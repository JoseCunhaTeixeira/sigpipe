"""The samplers' forward model (sigpipe-core's rayleigh_phase): each Rayleigh root located from
the roots at the period before by the modes below a velocity, the period scanned where that count
cannot vouch for them. Below the half-space's Vs it is the count's (mode_curves) on models drawn
as the samplers propose them, Vp following Vs by the inversion's default ratio and by the highest
it is checked at, and the Vs drops the inversion allows, and on the fixture's grounds where modes
crowd; the inversion's forward model is the one these models are drawn in. Where a mode's branch
folds back, which took a high Vp/Vs and a deep Vs drop together, it can skip the pair, mode 0 too,
which is why the synthetic truth and the forward models keep the count."""

import json
from pathlib import Path

import numpy as np
import pytest
import sigpipe_core
from drawn_grounds import GRID

from sigpipe.algorithms.forward.surf96 import vp_rho_from_vs
from sigpipe.algorithms.inversion.seismic import data
from sigpipe.algorithms.inversion.seismic.parameters import (
    HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO,
    InversionParameters,
)

# The inversion's Vp/Vs ratio, unless a person chooses theirs.
COMPRESSIONAL_TO_SHEAR_RATIO = InversionParameters().compressional_to_shear_ratio

TOLERANCE = sigpipe_core.TOLERANCE
DC_KM_S = 0.005  # the samplers' step
# The samplers' axis: 30 frequencies log-spaced from 5 to 60 Hz, by increasing period.
PERIODS = np.sort(1.0 / np.geomspace(5.0, 60.0, 30))
STACKS = 1_000
# A layer's Vs over the one above it, at least, as the inversion allows by default.
LEAST_RATIO = InversionParameters().least_ratio
CROWDED = json.loads(
    (Path(__file__).parent / "data" / "crowded_grounds.json").read_text(encoding="utf-8")
)

type Model = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _following(
    thickness_m: np.ndarray, vs_m_s: np.ndarray, ratio: float = COMPRESSIONAL_TO_SHEAR_RATIO
) -> Model:
    """Layers of Vs `vs_m_s`, Vp following it by `ratio` (the inversion's by default) and
    Gardner's density, in km, km/s and g/cm³."""
    vp, rho = vp_rho_from_vs(vs_m_s, ratio)
    return thickness_m / 1_000, vp / 1_000, vs_m_s / 1_000, rho / 1_000


def _draw(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A model as the samplers may propose one, its thicknesses (m) and Vs (m/s): 2 to 8 layers,
    interfaces from 0.5 to 50 m, Vs from 80 to 2,500 m/s, each layer at least LEAST_RATIO of the
    one above."""
    layers = int(rng.integers(2, 9))
    depths = np.sort(rng.uniform(0.5, 50.0, layers - 1))
    thickness = np.append(np.diff(np.concatenate(([0.0], depths))), 1_000.0)
    vs = np.empty(layers)
    vs[0] = rng.uniform(80.0, 600.0)
    for i in range(1, layers):
        vs[i] = np.clip(vs[i - 1] * rng.uniform(LEAST_RATIO, 2.5), 80.0, 2_500.0)
    return thickness, vs


def _assert_counts_below_the_half_space(
    periods: np.ndarray, model: Model, highest: int, what: str
) -> None:
    """`rayleigh_phase`'s mode 0 to `highest` are `mode_curves`' to 4 tolerances, 0 alike, wherever
    both lie below 0.9999 of the half-space's Vs. At or above a slower half-space's Vs (a layer
    faster than it), each search scans at its step from where it starts (the count from the
    floor, the shortcut above the roots it located), and either can miss a pair of roots there."""
    top = 0.9999 * model[2][-1]
    count = sigpipe_core.mode_curves(periods, *model, highest)  # NaN where a mode is missing
    for mode in range(highest + 1):
        located = sigpipe_core.rayleigh_phase(periods, *model, mode, DC_KM_S)

        if located is None:
            assert not np.isfinite(count[0]).all(), what
            continue
        expected = np.where(np.isfinite(count[mode]), count[mode], 0.0)
        below = (located < top) & (expected < top)
        np.testing.assert_allclose(
            located[below],
            expected[below],
            rtol=4 * TOLERANCE,
            atol=0.0,
            err_msg=f"{what}, M{mode}",
        )


@pytest.mark.parametrize(
    "ratio", [COMPRESSIONAL_TO_SHEAR_RATIO, HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO]
)
def test_the_samplers_curves_are_the_counts_where_vp_follows_vs(ratio: float) -> None:
    # Seed 2's stack 337 holds three roots within 0.06 m/s at its slower half-space's Vs at
    # 46.4 Hz, which the count finds and the shortcut leaves out but mode 0.
    rng = np.random.default_rng(2)
    for stack in range(STACKS):
        model = _following(*_draw(rng), ratio)
        _assert_counts_below_the_half_space(PERIODS, model, 2, f"stack {stack}")


@pytest.mark.parametrize("ground", CROWDED, ids=lambda ground: ground["name"])
def test_the_samplers_curves_are_the_counts_where_modes_crowd(ground: dict[str, object]) -> None:
    # The fixture's grounds, where the old search derailed and modes lie a fraction of a m/s
    # apart, by increasing period on GRID, on 0.1 Hz from 10 Hz and on the samplers' axis.
    d, a, b, r = (
        np.asarray(ground[key], dtype=np.float64)
        for key in ("thickness_km", "vp_km_s", "vs_km_s", "rho_g_cm3")
    )
    model = (d, a, b, r)
    fine = np.arange(100, 601) / 10.0
    for periods in (np.sort(1.0 / np.asarray(GRID)), np.sort(1.0 / fine), PERIODS):
        _assert_counts_below_the_half_space(
            periods, model, 2, f"{ground['name']}, {periods.size} periods"
        )


def test_the_inversions_forward_is_the_model_the_shortcut_is_checked_on() -> None:
    # data.phase_velocities, the inversion's forward model (as the samplers' data.rs), is
    # rayleigh_phase on Vp following Vs by COMPRESSIONAL_TO_SHEAR_RATIO and Gardner's density, the
    # model the tests above check the shortcut on: a change of it (Vp/Vs free by layer, say) is to
    # be checked as they check this one.
    rng = np.random.default_rng(0)
    for _ in range(50):
        thickness, vs = _draw(rng)
        curve = data.Curve(
            mode=0,
            periods=PERIODS,
            observed=np.zeros(PERIODS.size),
            sigma=np.ones(PERIODS.size),
            order=np.arange(PERIODS.size),
        )
        located = sigpipe_core.rayleigh_phase(PERIODS, *_following(thickness, vs), 0, DC_KM_S)

        predicted = data.phase_velocities([curve], thickness, vs, COMPRESSIONAL_TO_SHEAR_RATIO)

        assert (predicted is None) == (located is None)
        if predicted is not None and located is not None:
            np.testing.assert_array_equal(predicted[0], located * 1_000)


def test_the_samplers_shortcut_can_skip_a_folded_pair_where_vp_vs_is_high() -> None:
    # 5.6, 0.9 and 7.3 m of Vs 755, 394 and 113 m/s (Vp 1345, 1253 and 385) over 1058 m/s (Vp
    # 2337): Vs drops of 0.52 and 0.29, Vp/Vs to 3.4. At 5.4 Hz the period equation changes sign
    # at 328.7, 490.6, 702.0 and 955.9 m/s, mode 0's branch folding back past the first. The modes
    # below a velocity are 0 again between the second and third roots: asked alone, as a curve
    # starts, the shortcut takes a root above for mode 0. With Vp following the same Vs by the
    # inversion's ratio, nothing folds there and the two agree.
    thickness = np.array([5.6, 0.9, 7.3, 1_000.0])
    vs = np.array([755.0, 394.0, 113.0, 1_058.0])
    period = np.array([1.0 / 5.4])
    high = (thickness / 1_000, np.array([1.345, 1.253, 0.385, 2.337]), vs / 1_000, np.full(4, 1.9))

    roots = sigpipe_core.mode_curves(period, *high, 3)[:, 0]
    located = sigpipe_core.rayleigh_phase(period, *high, 0, DC_KM_S)

    assert located is not None
    assert not np.isclose(located[0], roots[0], rtol=0.01)  # not the slowest root, 328.7 m/s
    assert np.isclose(located[0], roots[1:], rtol=4 * TOLERANCE, atol=0.0).any()

    following = _following(thickness, vs)
    count = sigpipe_core.mode_curves(period, *following, 0)[0]
    located = sigpipe_core.rayleigh_phase(period, *following, 0, DC_KM_S)

    assert located is not None
    np.testing.assert_allclose(located, count, rtol=4 * TOLERANCE, atol=0.0)


def test_the_samplers_periods_must_increase() -> None:
    model = _following(*_draw(np.random.default_rng(0)))
    with pytest.raises(ValueError, match="sorted"):
        sigpipe_core.rayleigh_phase(np.ascontiguousarray(PERIODS[::-1]), *model, 0, DC_KM_S)
