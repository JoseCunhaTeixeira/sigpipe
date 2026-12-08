"""sigpipe-core's eigenfunctions: a mode's motion and stress at each layer's top, at its root
refined to the float, as CPS normalizes them (the surface's displacement 1, the vertical one for
Rayleigh waves), the stresses in Pa. Rayleigh waves' are disba's at its root refined
(disba_reference.json). Love waves', which disba's are not (disba_reference.py says why), are the
layered ground's own solution, carried up from the half-space's decaying wave."""

import json
from typing import Any

import numpy as np
import pytest
import sigpipe_core
from data_folder import DATA

from sigpipe.objects.dispersion.dispersion import WaveType

REFERENCE = json.loads((DATA / "disba_reference.json").read_text(encoding="utf-8"))
MODELS: list[dict[str, Any]] = REFERENCE["models"]
TOLERANCE = sigpipe_core.TOLERANCE
WAVE_TYPES: tuple[WaveType, ...] = ("rayleigh", "love")
RAYLEIGH_COLUMNS = (
    "horizontal_displacements",
    "vertical_displacements",
    "vertical_stresses",
    "horizontal_stresses",
)
RAYLEIGH_CASES = [(model, entry) for model in MODELS for entry in model["eigenfunctions"]]
LOVE_CASES = [
    (model, period, mode)
    for model in MODELS
    for period in REFERENCE["eigenfunction_periods"]
    for mode in (0, 1)
]

type Columns = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _columns(model: dict[str, Any]) -> Columns:
    """A reference model's thicknesses, compressional and shear velocities and densities."""
    return (
        np.array(model["thicknesses"]),
        np.array(model["compressional_velocities"]),
        np.array(model["shear_velocities"]),
        np.array(model["densities"]),
    )


def _love_rows(
    period: float, phase_velocity: float, model: dict[str, Any]
) -> tuple[np.ndarray, float]:
    """A Love mode's displacement and stress (Pa) at each layer's top, the layered ground's own at
    `phase_velocity`: the half-space's wave decaying with depth, (1, -mu nu), carried up through
    each layer by its propagator's inverse, then scaled to a displacement of 1 at the surface;
    and the stress left at the surface over mu k, 0 at a root (the free surface)."""
    omega = 2 * np.pi / period
    k = omega / phase_velocity
    thicknesses, _, shear_velocities, densities = _columns(model)
    rigidities = densities * shear_velocities**2
    # Each layer's vertical wavenumber: real where the wave propagates, imaginary where it decays.
    vertical = np.sqrt(((omega / shear_velocities) ** 2 - k**2).astype(complex))
    rows = [np.array([1.0, -rigidities[-1] * abs(vertical[-1])])]
    for layer in reversed(range(len(thicknesses) - 1)):
        nu, mu = vertical[layer], rigidities[layer]
        cosine, sine = np.cos(nu * thicknesses[layer]), np.sin(nu * thicknesses[layer])
        u, stress = rows[-1]
        rows.append(
            np.array(
                [
                    (cosine * u - sine / (mu * nu) * stress).real,
                    (mu * nu * sine * u + cosine * stress).real,
                ]
            )
        )
    found = np.array(rows[::-1])
    return found / found[0, 0], found[0, 1] / (rigidities[0] * k * found[0, 0])


@pytest.mark.parametrize(
    ("model", "entry"),
    RAYLEIGH_CASES,
    ids=[f"{m['name']}, mode {e['mode']} at {e['period']} s" for m, e in RAYLEIGH_CASES],
)
def test_rayleigh_eigenfunctions_are_disbas(model: dict[str, Any], entry: dict[str, Any]) -> None:
    # The count's root refined, disba's own refined; each column within 1e-9 of its largest
    # value.
    columns = _columns(model)
    period, mode = entry["period"], entry["mode"]
    found = sigpipe_core.eigenfunctions(period, *columns, mode, wave_type="rayleigh")
    assert found is not None
    phase_velocity, rows = found
    counted = sigpipe_core.mode_curves(
        [period], *columns, mode, wave_type="rayleigh", velocity_type="phase"
    )
    assert phase_velocity == pytest.approx(counted[mode, 0], rel=TOLERANCE)
    assert phase_velocity == pytest.approx(entry["phase_velocity"], rel=1e-10)
    assert rows.shape == (len(model["thicknesses"]), 4)
    for column, name in enumerate(RAYLEIGH_COLUMNS):
        expected = np.array(entry[name])
        np.testing.assert_allclose(
            rows[:, column], expected, rtol=0.0, atol=1e-9 * np.abs(expected).max(), err_msg=name
        )


@pytest.mark.parametrize(
    ("model", "period", "mode"),
    LOVE_CASES,
    ids=[f"{m['name']}, mode {mode} at {period} s" for m, period, mode in LOVE_CASES],
)
def test_love_eigenfunctions_are_the_layered_grounds_own(
    model: dict[str, Any], period: float, mode: int
) -> None:
    # The layered solution at the core's phase velocity, the count's root refined, leaves the free
    # surface without stress, and the core's rows are it, each column within 1e-8 of its largest
    # value; none where the count finds no mode.
    columns = _columns(model)
    found = sigpipe_core.eigenfunctions(period, *columns, mode, wave_type="love")
    counted = sigpipe_core.mode_curves(
        [period], *columns, mode, wave_type="love", velocity_type="phase"
    )[mode, 0]
    if np.isnan(counted):
        assert found is None
        return
    assert found is not None
    phase_velocity, rows = found
    assert phase_velocity == pytest.approx(counted, rel=TOLERANCE)
    expected, stress_left = _love_rows(period, phase_velocity, model)
    assert abs(stress_left) < 1e-8
    assert rows.shape == (len(model["thicknesses"]), 2)
    for column in range(2):
        np.testing.assert_allclose(
            rows[:, column],
            expected[:, column],
            rtol=0.0,
            atol=1e-8 * np.abs(expected[:, column]).max(),
        )


def test_a_mode_missing_at_the_period_has_no_eigenfunctions() -> None:
    # The reference's two layers hold mode 2 of neither wave at 0.1 s.
    columns = _columns(MODELS[0])
    for wave_type in WAVE_TYPES:
        counted = sigpipe_core.mode_curves(
            [0.1], *columns, 2, wave_type=wave_type, velocity_type="phase"
        )
        assert np.isnan(counted[2, 0])
        assert sigpipe_core.eigenfunctions(0.1, *columns, 2, wave_type=wave_type) is None


def test_a_fluid_layer_is_refused() -> None:
    thicknesses, compressional_velocities, shear_velocities, densities = _columns(MODELS[0])
    shear_velocities[0] = 0.0
    for wave_type in WAVE_TYPES:
        with pytest.raises(ValueError, match=r"solid: shear_velocities_m_per_s\[0\] is 0"):
            sigpipe_core.eigenfunctions(
                0.05,
                thicknesses,
                compressional_velocities,
                shear_velocities,
                densities,
                0,
                wave_type=wave_type,
            )
