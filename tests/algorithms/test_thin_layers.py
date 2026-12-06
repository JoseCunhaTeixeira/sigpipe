"""The core's thin-layer method (sigpipe-core's thin_layer_curves): every mode of a layered ground
at once, checked against answers that owe nothing to the core: a half-space's Rayleigh velocity,
a soft top layer's at high frequencies, disba's Rayleigh and Love curves (disba_reference.json),
and the Love waves of a layer over a half-space from their equation, each within the accuracy
asked. The core's count of roots (mode_curves) checked against it, on crowded grounds and drawn
ones."""

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sigpipe_core
from drawn_grounds import FAMILIES, GRID, drawn

from sigpipe.objects.dispersion import WaveType

REFERENCE: dict[str, Any] = json.loads(
    (Path(__file__).parent / "disba_reference.json").read_text(encoding="utf-8")
)
# The crowded grounds (m, m/s, kg/m³, the half-space last), and two drawn of each family.
CROWDED: dict[str, dict[str, Any]] = {
    ground["name"]: ground
    for ground in json.loads(
        (Path(__file__).parent / "data" / "crowded_grounds.json").read_text(encoding="utf-8")
    )
}
DRAWN = {f"{family}_{seed}": (family, seed) for family in FAMILIES for seed in (0, 1)}
# The frequencies (Hz) the count is checked at: all of GRID, which holds those where reviews of
# the count found it missing roots.
REVIEWED_HZ = (49.0, 59.5, 63.0, 63.5, 64.0, 68.0, 71.5, 96.0, 96.5, 109.0)
assert set(REVIEWED_HZ) <= set(GRID.tolist())
CHECKED_HZ = GRID
# The method's error (relative), as its own tests bound it.
ERROR = 1e-4
# The least share of the count's values a ground's check judges by their velocity. It is set from
# the drawn grounds' (the least 0.9497).
JUDGED = 0.9

type Model = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _model(
    thicknesses: list[float],
    compressional_velocities: list[float],
    shear_velocities: list[float],
    densities: list[float],
) -> Model:
    """A layered model as the core takes it (m, m/s, kg/m³, the half-space last)."""
    return (
        np.array(thicknesses),
        np.array(compressional_velocities),
        np.array(shear_velocities),
        np.array(densities),
    )


# 10 m over a half-space of the same rock; 5 m of soft soil over a stiff half-space.
HALF_SPACE = _model([10.0, 1_000.0], [600.0, 600.0], [300.0, 300.0], [2_000.0, 2_000.0])
SOFT_TOP = _model([5.0, 1_000.0], [300.0, 1_200.0], [150.0, 600.0], [1_800.0, 2_200.0])
HALF_SPACE_HZ = np.array([10.0, 50.0, 100.0])
SOFT_TOP_HZ = np.array([150.0, 200.0])


def _rayleigh_velocity(vs: float, vp: float) -> float:
    """The Rayleigh velocity (m/s) of a half-space, by bisection on the Rayleigh function in c/Vs:
    (2 - x²)² - 4 √(1 - x² Vs²/Vp²) √(1 - x²) changes sign once between 0.5 and 1."""
    gamma = vs / vp

    def rayleigh(x: float) -> float:
        return (2 - x * x) ** 2 - 4 * math.sqrt(1 - (gamma * x) ** 2) * math.sqrt(1 - x * x)

    low, high = 0.5, 1.0
    while (middle := 0.5 * (low + high)) not in (low, high):
        low, high = (
            (middle, high) if (rayleigh(middle) < 0) == (rayleigh(low) < 0) else (low, middle)
        )
    return low * vs


def _love_roots(frequency: float, modes: int) -> list[float]:
    """The Love modes (m/s) of 10 m of Vs 200 m/s and density 1,800 kg/m³ over a half-space of Vs
    500 m/s and density 2,200 kg/m³ at `frequency` (Hz): the roots of tan(ωh q₁) = μ₂ q₂ / (μ₁ q₁), where
    q₁ = √(1/β₁² - 1/c²) and q₂ = √(1/c² - 1/β₂²), mode n on the tangent's branch
    nπ < ωh q₁ < nπ + π/2, by bisection in ωh q₁; NaN where the branch lies beyond the
    half-space's Vs (cut off)."""
    h, (b1, rho1), (b2, rho2) = 10.0, (200.0, 1_800.0), (500.0, 2_200.0)
    mu1, mu2 = rho1 * b1 * b1, rho2 * b2 * b2
    omega_h = 2 * math.pi * frequency * h
    q1_max = math.sqrt(1 / b1**2 - 1 / b2**2)  # at c = β₂

    def equation(phase: float) -> float:
        q1 = phase / omega_h
        return math.tan(phase) - mu2 * math.sqrt(max(q1_max**2 - q1**2, 0.0)) / (mu1 * q1)

    roots: list[float] = []
    for n in range(modes):
        low, high = n * math.pi, min(n * math.pi + math.pi / 2, omega_h * q1_max)
        if low >= high:
            roots.append(math.nan)
            continue
        while (middle := 0.5 * (low + high)) not in (low, high):
            low, high = (middle, high) if equation(middle) < 0 else (low, middle)
        roots.append(1 / math.sqrt(1 / b1**2 - (low / omega_h) ** 2))
    return roots


def _reference_model(entry: dict[str, Any]) -> Model:
    """A model of disba_reference.json as the core takes it."""
    return _model(
        entry["thicknesses"],
        entry["compressional_velocities"],
        entry["shear_velocities"],
        entry["densities"],
    )


def _rayleigh_phase(
    periods: np.ndarray, model: Model, max_mode: int, accuracy: float = 1e-4
) -> np.ndarray:
    """The method's Rayleigh phase velocities of `model`, modes 0 to `max_mode`."""
    return sigpipe_core.thin_layer_curves(
        periods, *model, max_mode, wave_type="rayleigh", velocity_type="phase", accuracy=accuracy
    )


@pytest.mark.parametrize("accuracy", [1e-4, 1e-3])
def test_the_accuracy_asked_is_met(accuracy: float) -> None:
    half_space = _rayleigh_phase(1 / HALF_SPACE_HZ, HALF_SPACE, 1, accuracy=accuracy)
    soft_top = _rayleigh_phase(1 / SOFT_TOP_HZ, SOFT_TOP, 0, accuracy=accuracy)

    np.testing.assert_allclose(
        half_space[0], _rayleigh_velocity(300.0, 600.0), rtol=accuracy, atol=0
    )
    assert np.isnan(half_space[1]).all(), half_space[1]
    np.testing.assert_allclose(soft_top[0], _rayleigh_velocity(150.0, 300.0), rtol=accuracy, atol=0)


def test_a_half_space_gives_its_rayleigh_velocity() -> None:
    curves = _rayleigh_phase(1 / HALF_SPACE_HZ, HALF_SPACE, 1)

    assert curves.shape == (2, HALF_SPACE_HZ.size)
    np.testing.assert_allclose(curves[0], _rayleigh_velocity(300.0, 600.0), rtol=1e-4, atol=0)
    assert np.isnan(curves[1]).all(), curves[1]


def test_mode_0_tends_to_the_top_layers_rayleigh_velocity() -> None:
    mode_0 = _rayleigh_phase(1 / SOFT_TOP_HZ, SOFT_TOP, 0)[0]

    np.testing.assert_allclose(mode_0, _rayleigh_velocity(150.0, 300.0), rtol=1e-4, atol=0)


@pytest.mark.parametrize("entry", REFERENCE["models"], ids=lambda entry: entry["name"])
def test_the_reference_curves(entry: dict[str, Any]) -> None:
    # Every value of disba's, Rayleigh and Love, that the method resolves is within 1e-4 of it,
    # and it resolves every one clear of its limit; it finds no mode where disba has none.
    model = _reference_model(entry)
    periods = np.array(REFERENCE["periods"])
    curves = {
        wave_type: sigpipe_core.thin_layer_curves(
            periods, *model, 2, wave_type=wave_type, velocity_type="phase"
        )
        for wave_type in ("rayleigh", "love")
    }
    limit = sigpipe_core.THIN_LAYER_SHEAR_VELOCITY_FRACTION * float(model[2][-1])

    for curve in entry["curves"]:
        if curve["velocity_type"] != "phase":
            continue
        found = curves[curve["wave_type"]][curve["mode"]]
        at = np.isin(periods, curve["periods"])
        expected = np.array(curve["velocities"])
        resolved = np.isfinite(found[at])
        what = (curve["wave_type"], curve["mode"], found[at], expected)
        np.testing.assert_allclose(
            found[at][resolved], expected[resolved], rtol=1e-4, atol=0, err_msg=str(what)
        )
        assert resolved[expected < limit * (1 - 1e-3)].all(), what
        assert np.isnan(found[~at]).all(), (curve["wave_type"], curve["mode"], found[~at])


def test_love_waves_in_a_layer_over_a_half_space_match_their_equation() -> None:
    model = _model([10.0, 1_000.0], [400.0, 1_000.0], [200.0, 500.0], [1_800.0, 2_200.0])
    frequencies = np.arange(10.0, 101.0, 10.0)
    curves = sigpipe_core.thin_layer_curves(
        1 / frequencies, *model, 5, wave_type="love", velocity_type="phase"
    )

    expected = np.array([_love_roots(float(f), 6) for f in frequencies]).T
    # False where a mode is cut off (NaN) or lies beyond the method's limit.
    resolvable = expected < sigpipe_core.THIN_LAYER_SHEAR_VELOCITY_FRACTION * 500.0
    assert resolvable.sum() > 30, expected
    np.testing.assert_allclose(curves[resolvable], expected[resolvable], rtol=1e-4, atol=0)
    assert np.isnan(curves[~resolvable]).all(), curves


def test_a_layer_without_shear_is_refused() -> None:
    thicknesses, compressional_velocities, shear_velocities, densities = (
        column.copy() for column in SOFT_TOP
    )
    shear_velocities[0] = 0.0

    with pytest.raises(ValueError, match=r"solid: shear_velocities\[0\] is 0"):
        _rayleigh_phase(
            np.array([0.05]),
            (thicknesses, compressional_velocities, shear_velocities, densities),
            1,
        )


@pytest.mark.parametrize("accuracy", [0.0, -1e-4, 0.011, math.nan])
def test_an_accuracy_out_of_range_is_refused(accuracy: float) -> None:
    with pytest.raises(ValueError, match="accuracy"):
        _rayleigh_phase(np.array([0.05]), SOFT_TOP, 1, accuracy=accuracy)


def test_the_largest_accuracy_is_taken() -> None:
    curves = _rayleigh_phase(1 / SOFT_TOP_HZ, SOFT_TOP, 0, accuracy=0.01)

    np.testing.assert_allclose(curves[0], _rayleigh_velocity(150.0, 300.0), rtol=0.01, atol=0)


def _ground(name: str) -> Model:
    """A crowded ground, or a drawn one ("<family>_<seed>")."""
    if name in CROWDED:
        return _reference_model(CROWDED[name])
    return _model(*drawn(*DRAWN[name]))


def _judged(
    method: np.ndarray, count: np.ndarray, limit: float
) -> tuple[list[str], list[tuple[int, float]], list[tuple[int, float]]]:
    """The count's modes (`count`, 0 to 5, NaN where missing) at a period judged by the method's
    (`method`, 0 to 6, NaN where not resolved, at or above `limit`, m/s), ERROR their error:
    the mismatches; and the count's values (mode, velocity) judged for order only, inside a
    cluster of the method's modes or that close to the limit, and those not judged, at or above
    the limit less twice the error.

    - Order: the count's values come first, NaN after them, and never decrease.
    - Counts in every gap: wherever the method's modes, and its limit above the last, leave a gap
      wider than 4 ERROR, the count has as many roots below the gap, within twice the error of
      its ends, as the method has modes (all six it holds, above the method's seventh mode).
      Where the gap above the method's last mode is narrower, the count has at least as many
      roots below that mode and twice the error.
    - Velocities where isolated: where the method's mode n lies more than 4 ERROR from its
      neighbours (the limit above the last), the count's mode n lies within 2 ERROR of it."""
    found = method[np.isfinite(method)]
    roots = count[np.isfinite(count)]
    top = limit * (1 - 2 * ERROR)
    mismatches: list[str] = []
    finite = np.isfinite(count)
    if (finite[1:] & ~finite[:-1]).any() or (np.diff(roots) < 0).any():
        mismatches.append(f"the count's modes out of order: {np.round(count, 3).tolist()}")
    edges = [0.0, *found.tolist(), limit]
    for below, (low, high) in enumerate(itertools.pairwise(edges)):
        inside = (low * (1 + 2 * ERROR), min(high * (1 - 2 * ERROR), top))
        expected = min(below, count.size)
        if inside[0] < inside[1]:
            counted = [int((roots < c).sum()) for c in inside]
            if counted != [expected, expected]:
                mismatches.append(
                    f"{expected} modes below {inside[0]:.3f} to {inside[1]:.3f} m/s, the count "
                    f"{counted[0]} and {counted[1]} roots: {np.round(roots, 3).tolist()}"
                )
        elif below == found.size and (roots < inside[0]).sum() < expected:
            mismatches.append(
                f"{expected} modes below {inside[0]:.3f} m/s, by the limit, the count "
                f"{int((roots < inside[0]).sum())} roots: {np.round(roots, 3).tolist()}"
            )
    judged: set[int] = set()
    for n in range(min(found.size, count.size)):
        upper = found[n + 1] if n + 1 < found.size else limit
        isolated = (
            (n == 0 or found[n] - found[n - 1] > 4 * ERROR * found[n])
            and upper - found[n] > 4 * ERROR * found[n]
            and found[n] * (1 + 2 * ERROR) < top
        )
        if isolated:
            judged.add(n)
            if not abs(count[n] - found[n]) <= 2 * ERROR * found[n]:
                mismatches.append(
                    f"mode {n}: the method {found[n]:.3f}, the count {count[n]:.3f} m/s"
                )
    values = [(n, float(c)) for n, c in enumerate(count) if np.isfinite(c)]
    order_only = [(n, c) for n, c in values if c < top and n not in judged]
    not_judged = [(n, c) for n, c in values if c >= top]
    return mismatches, order_only, not_judged


@pytest.mark.parametrize("wave_type", ["rayleigh", "love"])
@pytest.mark.parametrize("name", [*CROWDED, *DRAWN])
def test_the_count_matches_the_thin_layer_method(name: str, wave_type: WaveType) -> None:
    # The method to mode 6, so that mode 5's neighbour above is known.
    model = _ground(name)
    periods = 1 / CHECKED_HZ
    count = sigpipe_core.mode_curves(periods, *model, 5, wave_type=wave_type, velocity_type="phase")
    method = sigpipe_core.thin_layer_curves(
        periods, *model, 6, wave_type=wave_type, velocity_type="phase"
    )
    limit = sigpipe_core.THIN_LAYER_SHEAR_VELOCITY_FRACTION * float(model[2][-1])

    judgements = [
        _judged(at_method, at_count, limit)
        for at_method, at_count in zip(method.T, count.T, strict=True)
    ]
    mismatches = [
        f"{frequency:g} Hz, {mismatch}"
        for frequency, (wrong, _, _) in zip(CHECKED_HZ, judgements, strict=True)
        for mismatch in wrong
    ]
    unjudged = sum(len(order_only) + len(not_judged) for _, order_only, not_judged in judgements)

    assert not mismatches, "\n".join(mismatches)
    # Judged by their velocity, nearly all, so that the check cannot pass by judging none.
    values = int(np.isfinite(count).sum())
    assert unjudged <= (1 - JUDGED) * values, (unjudged, values)


# The method's modes of the judge's own tests (below a limit of 10): a cluster at 2, and
# the rest isolated; seven resolved, the last two a cluster; and the last within 4 ERROR of the
# limit.
SPREAD = [1.0, 2.0, 2.0001, 3.0, 4.0, 5.0, np.nan]
CROWNED = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.0002]
AT_THE_LIMIT = [1.0, 2.0, 3.0, 9.999, np.nan, np.nan, np.nan]
NONE = [np.nan] * 3


@pytest.mark.parametrize(
    ("method", "count", "flagged"),
    [
        pytest.param(SPREAD, [1.0, 2.0, 2.0001, 3.0, 4.0, 5.0], False, id="right"),
        pytest.param(SPREAD, [1.0, 2.0001, 2.0, 3.0, 4.0, 5.0], True, id="a pair swapped"),
        pytest.param(SPREAD, [1.0, np.nan, 2.0, 2.0001, 3.0, 4.0], True, id="NaN below a value"),
        pytest.param(SPREAD, [1.0, 3.0, 4.0, 5.0, 6.0, 7.0], True, id="a pair skipped"),
        pytest.param(SPREAD, [1.0, 2.0, 2.0001, 3.0, 3.0, 4.0], True, id="a duplicate"),
        pytest.param(
            SPREAD, [1.0, 2.0, 2.0001, 3.0 * (1 + 3 * ERROR), 4.0, 5.0], True, id="3 errors off"
        ),
        pytest.param(
            SPREAD,
            [1.0, 2.0, 2.0001, 3.0 * (1 + 1.5 * ERROR), 4.0, 5.0],
            False,
            id="1.5 errors off",
        ),
        pytest.param(CROWNED, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], False, id="seven modes, right"),
        pytest.param(
            CROWNED,
            [1.0, 2.0, 3.0, 4.0, 5.0, np.nan],
            True,
            id="seven modes, the top pair's lower missing",
        ),
        pytest.param(
            AT_THE_LIMIT, [1.0, 2.0, 3.0, 9.999, *NONE[:2]], False, id="a mode by the limit, right"
        ),
        pytest.param(AT_THE_LIMIT, [1.0, 2.0, 3.0, *NONE], True, id="a mode by the limit missing"),
    ],
)
def test_the_judge_flags_what_the_count_gets_wrong(
    method: list[float], count: list[float], flagged: bool
) -> None:
    mismatches = _judged(np.array(method), np.array(count), limit=10.0)[0]

    assert bool(mismatches) == flagged, mismatches
