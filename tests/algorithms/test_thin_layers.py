"""The core's thin-layer method (sigpipe-core's thin_layer_curves): every mode of a layered ground
at once, checked against answers that owe nothing to the core: a half-space's Rayleigh velocity,
a soft top layer's at high frequencies, disba's curves (surf96_reference.json), and the Love
waves of a layer over a half-space from their equation, each within the accuracy asked."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sigpipe_core

REFERENCE: dict[str, Any] = json.loads(
    (Path(__file__).parent / "surf96_reference.json").read_text(encoding="utf-8")
)

type Model = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _model(thickness: list[float], vp: list[float], vs: list[float], rho: list[float]) -> Model:
    """A layered model as the core takes it (km, km/s, g/cm³, the half-space last)."""
    return np.array(thickness), np.array(vp), np.array(vs), np.array(rho)


# 10 m over a half-space of the same rock; 5 m of soft soil over a stiff half-space.
HALF_SPACE = _model([0.010, 1.0], [0.6, 0.6], [0.3, 0.3], [2.0, 2.0])
SOFT_TOP = _model([0.005, 1.0], [0.3, 1.2], [0.15, 0.6], [1.8, 2.2])
HALF_SPACE_HZ = np.array([10.0, 50.0, 100.0])
SOFT_TOP_HZ = np.array([150.0, 200.0])


def _rayleigh_velocity(vs: float, vp: float) -> float:
    """The Rayleigh velocity (km/s) of a half-space, by bisection on the Rayleigh function in c/Vs:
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
    """The Love modes (km/s) of 10 m of Vs 0.2 and density 1.8 over a half-space of Vs 0.5 and
    density 2.2 at `frequency` (Hz): the roots of tan(ωh q₁) = μ₂ q₂ / (μ₁ q₁), where
    q₁ = √(1/β₁² - 1/c²) and q₂ = √(1/c² - 1/β₂²), mode n on the tangent's branch
    nπ < ωh q₁ < nπ + π/2, by bisection in ωh q₁; NaN where the branch lies beyond the
    half-space's Vs (cut off)."""
    h, (b1, rho1), (b2, rho2) = 0.010, (0.2, 1.8), (0.5, 2.2)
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
    """A model of surf96_reference.json in the core's units: Vp from Vs, Gardner's densities."""
    vs = np.asarray(entry["vs"], dtype=float)  # m/s
    vp = vs * REFERENCE["vp_vs"]
    rho = 0.32 * vp + 770.0  # kg/m³
    return np.asarray(entry["thickness_m"]) / 1000, vp / 1000, vs / 1000, rho / 1000


@pytest.mark.parametrize("accuracy", [1e-4, 1e-3])
def test_the_accuracy_asked_is_met(accuracy: float) -> None:
    half_space = sigpipe_core.thin_layer_curves(
        1 / HALF_SPACE_HZ, *HALF_SPACE, 1, accuracy=accuracy
    )
    soft_top = sigpipe_core.thin_layer_curves(1 / SOFT_TOP_HZ, *SOFT_TOP, 0, accuracy=accuracy)

    np.testing.assert_allclose(half_space[0], _rayleigh_velocity(0.3, 0.6), rtol=accuracy, atol=0)
    assert np.isnan(half_space[1]).all(), half_space[1]
    np.testing.assert_allclose(soft_top[0], _rayleigh_velocity(0.15, 0.3), rtol=accuracy, atol=0)


def test_a_half_space_gives_its_rayleigh_velocity() -> None:
    curves = sigpipe_core.thin_layer_curves(1 / HALF_SPACE_HZ, *HALF_SPACE, 1)

    assert curves.shape == (2, HALF_SPACE_HZ.size)
    np.testing.assert_allclose(curves[0], _rayleigh_velocity(0.3, 0.6), rtol=1e-4, atol=0)
    assert np.isnan(curves[1]).all(), curves[1]


def test_m0_tends_to_the_top_layers_rayleigh_velocity() -> None:
    m0 = sigpipe_core.thin_layer_curves(1 / SOFT_TOP_HZ, *SOFT_TOP, 0)[0]

    np.testing.assert_allclose(m0, _rayleigh_velocity(0.15, 0.3), rtol=1e-4, atol=0)


@pytest.mark.parametrize("entry", REFERENCE["models"], ids=lambda entry: entry["name"])
def test_the_reference_curves(entry: dict[str, Any]) -> None:
    # Every Rayleigh value of disba's the method resolves is within 1e-4 of it, and it resolves
    # every one clear of its limit; it finds no mode where disba has none.
    model = _reference_model(entry)
    periods = np.array(REFERENCE["periods"])
    curves = sigpipe_core.thin_layer_curves(periods, *model, 2)
    limit = sigpipe_core.THIN_LAYER_VS_FRACTION * float(model[2][-1])

    for curve in (curve for curve in entry["curves"] if curve["wave"] == "rayleigh"):
        found = curves[curve["mode"]]
        at = np.isin(periods, curve["periods"])
        expected = np.array(curve["velocity_km_s"])
        resolved = np.isfinite(found[at])
        np.testing.assert_allclose(found[at][resolved], expected[resolved], rtol=1e-4, atol=0)
        assert resolved[expected < limit * (1 - 1e-3)].all(), (curve["mode"], found[at], expected)
        assert np.isnan(found[~at]).all(), (curve["mode"], found[~at])


def test_love_waves_in_a_layer_over_a_half_space_match_their_equation() -> None:
    model = _model([0.010, 1.0], [0.4, 1.0], [0.2, 0.5], [1.8, 2.2])
    frequencies = np.arange(10.0, 101.0, 10.0)
    curves = sigpipe_core.thin_layer_curves(1 / frequencies, *model, 5, wave="love")

    expected = np.array([_love_roots(float(f), 6) for f in frequencies]).T
    # False where a mode is cut off (NaN) or lies beyond the method's limit.
    resolvable = expected < sigpipe_core.THIN_LAYER_VS_FRACTION * 0.5
    assert resolvable.sum() > 30, expected
    np.testing.assert_allclose(curves[resolvable], expected[resolvable], rtol=1e-4, atol=0)
    assert np.isnan(curves[~resolvable]).all(), curves


def test_a_layer_without_shear_is_refused() -> None:
    thickness, vp, vs, rho = (column.copy() for column in SOFT_TOP)
    vs[0] = 0.0

    with pytest.raises(ValueError, match="Vs"):
        sigpipe_core.thin_layer_curves(np.array([0.05]), thickness, vp, vs, rho, 1)


@pytest.mark.parametrize("accuracy", [0.0, -1e-4, 0.011, math.nan])
def test_an_accuracy_out_of_range_is_refused(accuracy: float) -> None:
    with pytest.raises(ValueError, match="accuracy"):
        sigpipe_core.thin_layer_curves(np.array([0.05]), *SOFT_TOP, 1, accuracy=accuracy)


def test_the_largest_accuracy_is_taken() -> None:
    curves = sigpipe_core.thin_layer_curves(1 / SOFT_TOP_HZ, *SOFT_TOP, 0, accuracy=0.01)

    np.testing.assert_allclose(curves[0], _rayleigh_velocity(0.15, 0.3), rtol=0.01, atol=0)
