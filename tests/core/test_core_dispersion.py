"""sigpipe-core's dispersion, in m, m/s and kg/m³: disba's phase and group velocities of Rayleigh
and Love waves (disba_reference.json); every Rayleigh velocity counted a root of its period
equation (the Love waves' equation, a product of normalized propagators, may also change sign
across a pole, which the search takes for a root, as surf96 does); the located search's curves and
the thin layers' group velocities the count's; a mode missing below its cut-off for both velocity
types; any float array taken; and a half-space's Rayleigh wave at its known velocity."""

import json
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
import sigpipe_core
from data_folder import DATA
from numpy.typing import ArrayLike

from sigpipe.objects.dispersion.dispersion import VelocityType, WaveType

REFERENCE: dict[str, Any] = json.loads((DATA / "disba_reference.json").read_text(encoding="utf-8"))
TOLERANCE = sigpipe_core.TOLERANCE
# A group velocity's tolerance: the errors of its two phase velocities, each a TOLERANCE of it,
# over the periods 5 % apart they are computed at, about 40 times as large.
GROUP_TOLERANCE = 1e-4
VELOCITY_STEP = 5.0  # m/s, the core's default and disba's
PERIODS = np.sort(1 / np.geomspace(4.0, 80.0, 30))  # s, increasing
# The samplers' axis: 30 frequencies log-spaced from 5 to 60 Hz, by increasing period.
SAMPLERS_PERIODS = np.sort(1.0 / np.geomspace(5.0, 60.0, 30))
WAVE_TYPES: tuple[WaveType, ...] = ("rayleigh", "love")
VELOCITY_TYPES: tuple[VelocityType, ...] = ("phase", "group")

type Model = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
type Columns = tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike]


def _model(entry: dict[str, Any]) -> Model:
    """A reference model's columns as the core takes them: thicknesses (m), compressional and
    shear velocities (m/s), densities (kg/m³)."""
    return (
        np.array(entry["thicknesses"]),
        np.array(entry["compressional_velocities"]),
        np.array(entry["shear_velocities"]),
        np.array(entry["densities"]),
    )


def _layers(
    thicknesses: Sequence[float] | np.ndarray,
    shear_velocities: Sequence[float] | np.ndarray,
    compressional_to_shear_ratio: float,
) -> Model:
    """Layers of `thicknesses` (m) and `shear_velocities` (m/s), their compressional velocities
    `compressional_to_shear_ratio` times those, every layer's density the same, as the samplers
    take them."""
    shear = np.asarray(shear_velocities, dtype=float)
    densities = np.full(shear.size, sigpipe_core.EQUAL_DENSITY_KG_PER_M3)
    return (
        np.asarray(thicknesses, dtype=float),
        compressional_to_shear_ratio * shear,
        shear,
        densities,
    )


def _random(rng: np.random.Generator, layer_count: int) -> Model:
    """A layered model as the samplers may propose one: interfaces down to 40 m, shear velocities
    of 80 to 1,500 m/s, each layer down to half or up to two and a half times as fast as the one
    above it, Vp/Vs of 1.6 to 3."""
    depths = np.sort(rng.uniform(0.3, 40.0, layer_count - 1))
    thicknesses = np.append(np.diff(np.concatenate(([0.0], depths))), 1_000.0)
    shear_velocities = np.empty(layer_count)
    shear_velocities[0] = rng.uniform(80.0, 600.0)
    for i in range(1, layer_count):
        shear_velocities[i] = min(shear_velocities[i - 1] * rng.uniform(0.5, 2.5), 1_500.0)
    return _layers(thicknesses, shear_velocities, rng.uniform(1.6, 3.0))


def _each(model: Model, change: Callable[[np.ndarray], ArrayLike]) -> Columns:
    """`model`'s four columns, each changed by `change`."""
    thicknesses, compressional_velocities, shear_velocities, densities = model
    return (
        change(thicknesses),
        change(compressional_velocities),
        change(shear_velocities),
        change(densities),
    )


def _near_the_half_space(
    model: Model, periods: np.ndarray, wave_type: WaveType, mode: int
) -> np.ndarray:
    """Where mode `mode`'s phase velocity at `periods` lies within disba's step of the
    half-space's shear velocity: there disba, scanning by its step from below, may step past it."""
    phase = sigpipe_core.mode_curves(
        periods, *model, mode, wave_type=wave_type, velocity_type="phase"
    )[mode]
    return phase > model[2][-1] - VELOCITY_STEP


def _assert_disbas(entry: dict[str, Any], velocity_type: VelocityType, rtol: float) -> None:
    """The count's modes 0 to 2 of both waves are disba's to `rtol`, found wherever disba's are,
    and missing where disba's are but where disba steps past a root (its own, or for a group
    velocity one at either period it is computed from)."""
    model = _model(entry)
    periods = np.array(REFERENCE["periods"])
    shifts = (1.0,) if velocity_type == "phase" else (1.0 + 0.025, 1.0 - 0.025)
    for wave_type in WAVE_TYPES:
        counted = sigpipe_core.mode_curves(
            periods, *model, 2, wave_type=wave_type, velocity_type=velocity_type
        )
        for curve in entry["curves"]:
            if (curve["wave_type"], curve["velocity_type"]) != (wave_type, velocity_type):
                continue
            what = f"{entry['name']}, {wave_type} {velocity_type} mode {curve['mode']}"
            row = counted[curve["mode"]]
            theirs = np.isin(periods, curve["periods"])
            np.testing.assert_allclose(
                row[theirs], curve["velocities"], rtol=rtol, atol=0.0, err_msg=what
            )
            stepped_past = np.any(
                [
                    _near_the_half_space(model, periods / shift, wave_type, curve["mode"])
                    for shift in shifts
                ],
                axis=0,
            )
            ours_alone = np.isfinite(row) & ~theirs
            assert not (ours_alone & ~stepped_past).any(), (what, periods[ours_alone])


@pytest.mark.parametrize("entry", REFERENCE["models"], ids=lambda entry: entry["name"])
def test_phase_velocities_are_disbas(entry: dict[str, Any]) -> None:
    _assert_disbas(entry, "phase", 2 * TOLERANCE)


@pytest.mark.parametrize("entry", REFERENCE["models"], ids=lambda entry: entry["name"])
def test_group_velocities_are_disbas(entry: dict[str, Any]) -> None:
    _assert_disbas(entry, "group", GROUP_TOLERANCE)


@pytest.mark.parametrize("velocity_type", VELOCITY_TYPES)
@pytest.mark.parametrize("wave_type", WAVE_TYPES)
def test_located_curves_are_the_counts_for_both_waves(
    wave_type: WaveType, velocity_type: VelocityType
) -> None:
    # The samplers' axis on the reference models, a soft layer under a stiffer one among them,
    # modes 0 to 2: missing alike, each root found to 4 tolerances, each group velocity to what
    # its formula makes of them.
    rtol = 4 * TOLERANCE if velocity_type == "phase" else GROUP_TOLERANCE
    for entry in REFERENCE["models"]:
        model = _model(entry)
        counted = sigpipe_core.mode_curves(
            SAMPLERS_PERIODS, *model, 2, wave_type=wave_type, velocity_type=velocity_type
        )
        located = sigpipe_core.located_curves(
            SAMPLERS_PERIODS, *model, 2, wave_type=wave_type, velocity_type=velocity_type
        )
        np.testing.assert_allclose(
            located, counted, rtol=rtol, atol=0.0, equal_nan=True, err_msg=entry["name"]
        )


@pytest.mark.parametrize("velocity_type", VELOCITY_TYPES)
@pytest.mark.parametrize("wave_type", WAVE_TYPES)
def test_refined_curves_are_the_counts_roots_to_the_float(
    wave_type: WaveType, velocity_type: VelocityType
) -> None:
    # Each root bisected on the period equation's sign: the count's within its tolerance, missing
    # alike, the equation changing sign within 1e-12 of each phase velocity.
    rtol = TOLERANCE if velocity_type == "phase" else GROUP_TOLERANCE
    for entry in REFERENCE["models"]:
        model = _model(entry)
        counted, refined = (
            sigpipe_core.mode_curves(
                PERIODS, *model, 2, wave_type=wave_type, velocity_type=velocity_type, refined=on
            )
            for on in (False, True)
        )
        np.testing.assert_allclose(
            refined, counted, rtol=rtol, atol=0.0, equal_nan=True, err_msg=entry["name"]
        )
        if velocity_type == "group":
            continue
        for row in refined:
            for period, velocity in zip(
                PERIODS[np.isfinite(row)], row[np.isfinite(row)], strict=True
            ):
                below, above = (
                    sigpipe_core.period_equation(
                        float(period),
                        float(velocity) * (1 + side * 1e-12),
                        *model,
                        wave_type=wave_type,
                    )
                    for side in (-1, 1)
                )
                assert np.sign(below) != np.sign(above), (entry["name"], period, velocity)


@pytest.mark.parametrize("wave_type", WAVE_TYPES)
def test_thin_layer_group_velocities_are_the_counts(wave_type: WaveType) -> None:
    # The thin layers' group velocities, of their own phase velocities by the count's formula, are
    # the count's to their accuracy, wherever both hold a mode; mode 0 at every period.
    for entry in REFERENCE["models"]:
        model = _model(entry)
        counted = sigpipe_core.mode_curves(
            SAMPLERS_PERIODS, *model, 2, wave_type=wave_type, velocity_type="group"
        )
        thin = sigpipe_core.thin_layer_curves(
            SAMPLERS_PERIODS, *model, 2, wave_type=wave_type, velocity_type="group"
        )
        both = np.isfinite(counted) & np.isfinite(thin)
        assert both[0].all(), entry["name"]
        np.testing.assert_allclose(thin[both], counted[both], rtol=1e-3, err_msg=entry["name"])


@pytest.mark.parametrize("wave_type", WAVE_TYPES)
def test_a_cut_off_mode_is_missing_below_its_cutoff_for_both_velocity_types(
    wave_type: WaveType,
) -> None:
    # Mode 1 of 4 m of 200 m/s over 450 m/s exists above its cut-off, inside 4 to 80 Hz: below it
    # (at longer periods) its phase velocity is missing, and its group velocity wherever either
    # period it is computed from, 2.5 % shorter and longer, lacks the mode: on a 0.5 Hz axis, at
    # least one period more. The located search's alike.
    model = _model(next(entry for entry in REFERENCE["models"] if entry["name"] == "two layers"))
    periods = np.sort(1.0 / np.arange(4.0, 80.5, 0.5))
    step = sigpipe_core.GROUP_PERIOD_FRACTION

    def exists(at: np.ndarray) -> np.ndarray:
        phase = sigpipe_core.mode_curves(at, *model, 1, wave_type=wave_type, velocity_type="phase")
        return np.isfinite(phase[1])

    phase = exists(periods)
    cutoff = int(np.argmin(phase))  # the first period missing it
    assert cutoff > 0 and phase[:cutoff].all() and not phase[cutoff:].any()
    group = exists(periods / (1.0 + step)) & exists(periods / (1.0 - step))
    assert group.sum() < phase.sum()
    for search in (sigpipe_core.mode_curves, sigpipe_core.located_curves):
        for velocity_type, expected in zip(VELOCITY_TYPES, (phase, group), strict=True):
            found = search(periods, *model, 1, wave_type=wave_type, velocity_type=velocity_type)
            np.testing.assert_array_equal(np.isfinite(found[1]), expected)


def test_the_core_takes_any_float_array() -> None:
    # float32 columns and periods, lists and strided views: the values, which the core takes as
    # float64, give the curves they give in float64.
    model = _model(REFERENCE["models"][1])

    def curves(periods: ArrayLike, columns: Columns) -> np.ndarray:
        return sigpipe_core.mode_curves(
            periods, *columns, 2, wave_type="rayleigh", velocity_type="phase"
        )

    as_float32 = _each(model, lambda column: column.astype(np.float32))
    expected = curves(PERIODS, model)

    np.testing.assert_array_equal(
        curves(PERIODS.astype(np.float32), as_float32),
        curves(
            PERIODS.astype(np.float32).astype(np.float64),
            _each(model, lambda column: column.astype(np.float32).astype(np.float64)),
        ),
    )
    np.testing.assert_array_equal(
        curves(PERIODS.tolist(), _each(model, lambda column: column.tolist())), expected
    )
    np.testing.assert_array_equal(
        curves(np.repeat(PERIODS, 2)[::2], _each(model, lambda column: np.repeat(column, 2)[::2])),
        expected,
    )


def test_the_core_answers_in_si_units() -> None:
    # A Poisson half-space (Vp = √3 Vs) of shear velocity 300 m/s and density 2,000 kg/m³: its
    # Rayleigh wave travels at √(2 - 2/√3) of its shear velocity whatever the period, counted and
    # located, its group velocity the same, and the period equation changes sign there.
    model = (
        np.array([1_000.0]),
        np.array([math.sqrt(3) * 300.0]),
        np.array([300.0]),
        np.array([2_000.0]),
    )
    expected = math.sqrt(2 - 2 / math.sqrt(3)) * 300.0
    for search in (sigpipe_core.mode_curves, sigpipe_core.located_curves):
        for velocity_type, rtol in zip(
            VELOCITY_TYPES, (2 * TOLERANCE, GROUP_TOLERANCE), strict=True
        ):
            found = search(PERIODS, *model, 0, wave_type="rayleigh", velocity_type=velocity_type)
            np.testing.assert_allclose(found[0], expected, rtol=rtol, atol=0.0)
    below, above = (
        sigpipe_core.period_equation(
            0.05, expected * (1 + side * 4 * TOLERANCE), *model, wave_type="rayleigh"
        )
        for side in (-1, 1)
    )
    assert np.sign(below) != np.sign(above)


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_every_rayleigh_velocity_counted_is_a_root_of_its_period_equation(mode: int) -> None:
    rng = np.random.default_rng(mode)
    for layer_count in range(1, 9):
        for _ in range(15):
            model = _random(rng, layer_count)
            row = sigpipe_core.mode_curves(
                PERIODS, *model, mode, wave_type="rayleigh", velocity_type="phase"
            )[mode]
            found = np.isfinite(row)
            for period, velocity in zip(PERIODS[found], row[found], strict=True):
                below, above = (
                    sigpipe_core.period_equation(
                        float(period),
                        float(velocity) * (1 + side * 4 * TOLERANCE),
                        *model,
                        wave_type="rayleigh",
                    )
                    for side in (-1, 1)
                )
                assert np.sign(below) != np.sign(above), (mode, layer_count, period, velocity)
