"""The samplers' forward model (sigpipe-core's rayleigh_phase): each Rayleigh root located from
the roots at the period before by the modes below a velocity, the period scanned where that count
cannot vouch for them. It is the count's (mode_curves) wherever no mode's branch folds back among
the roots asked, which takes high Vp/Vs: on models drawn as the samplers propose them, Vp
following Vs by the inversion's own ratio, it is the count's. Where a soft layer's Vp/Vs is high
it can skip a folded pair, M0 too, which is why the synthetic truth and the forward models keep
the count."""

import numpy as np
import pytest
import sigpipe_core

from sigpipe.algorithms.inversion.rayleigh.seismic.forward import vp_rho_from_vs
from sigpipe.masw.inversion.window import VP_VS_RATIO

TOLERANCE = sigpipe_core.TOLERANCE
DC_KM_S = 0.005  # the samplers' step
# The samplers' axis: 30 frequencies log-spaced from 5 to 60 Hz, by increasing period.
PERIODS = np.sort(1.0 / np.geomspace(5.0, 60.0, 30))
STACKS = 1_000

type Model = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _following(thickness_m: np.ndarray, vs_m_s: np.ndarray) -> Model:
    """Layers of Vs `vs_m_s`, Vp following it by the inversion's ratio and Gardner's density, in
    km, km/s and g/cm³."""
    vp, rho = vp_rho_from_vs(vs_m_s, VP_VS_RATIO)
    return thickness_m / 1_000, vp / 1_000, vs_m_s / 1_000, rho / 1_000


def _stack(rng: np.random.Generator) -> Model:
    """A model as the samplers may propose one: 2 to 8 layers, interfaces from 0.5 to 50 m, Vs
    from 80 to 2,500 m/s, each layer at least 0.8 of the one above (the prior's largest drop)."""
    layers = int(rng.integers(2, 9))
    depths = np.sort(rng.uniform(0.5, 50.0, layers - 1))
    thickness = np.append(np.diff(np.concatenate(([0.0], depths))), 1_000.0)
    vs = np.empty(layers)
    vs[0] = rng.uniform(80.0, 600.0)
    for i in range(1, layers):
        vs[i] = np.clip(vs[i - 1] * rng.uniform(0.8, 2.5), 80.0, 2_500.0)
    return _following(thickness, vs)


def test_the_samplers_curves_are_the_counts_where_vp_follows_vs() -> None:
    rng = np.random.default_rng(2026)
    for stack in range(STACKS):
        model = _stack(rng)
        count = sigpipe_core.mode_curves(PERIODS, *model, 2)  # NaN where a mode is missing
        for mode in range(3):
            located = sigpipe_core.rayleigh_phase(PERIODS, *model, mode, DC_KM_S)

            if located is None:
                assert not np.isfinite(count[0]).all(), stack
                continue
            expected = np.where(np.isfinite(count[mode]), count[mode], 0.0)
            np.testing.assert_allclose(
                located, expected, rtol=4 * TOLERANCE, atol=0.0, err_msg=f"stack {stack}, M{mode}"
            )


def test_the_samplers_shortcut_can_skip_a_folded_pair_where_vp_vs_is_high() -> None:
    # 5.6, 0.9 and 7.3 m of Vs 755, 394 and 113 m/s (Vp 1345, 1253 and 385) over 1058 m/s (Vp
    # 2337): at 5.4 Hz the period equation changes sign at 328.7, 490.6, 702.0 and 955.9 m/s, M0's
    # branch folding back past the first. The modes below a velocity are 0 again between the
    # second and third roots: asked alone, the shortcut takes a root above for M0. With Vp
    # following the same Vs by the inversion's ratio, nothing folds there and the two agree.
    thickness = np.array([5.6, 0.9, 7.3, 1000.0])
    vs = np.array([755.0, 394.0, 113.0, 1058.0])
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
    model = _stack(np.random.default_rng(0))
    with pytest.raises(ValueError, match="sorted"):
        sigpipe_core.rayleigh_phase(np.ascontiguousarray(PERIODS[::-1]), *model, 0, DC_KM_S)
