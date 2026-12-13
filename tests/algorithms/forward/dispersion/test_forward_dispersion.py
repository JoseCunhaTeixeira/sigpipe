"""sigpipe's dispersion forward (forward.dispersion), on VelocityModels of their own columns: every
mode's phase or group velocities of Rayleigh or Love waves, disba's (disba_reference.json), a mode
left out where it does not exist; Rayleigh waves' ellipticities and each mode's eigenfunctions,
disba's at its roots refined; each layer's sensitivity kernels, srfker96's there, a Love wave blind
to compressional velocities; the thin-layer method the count's; and each mode's energy integrals, Rayleigh's principle and the group velocity, and the excitation of its Rayleigh
waves by a vertical force, Lamb's on a half-space."""

import json
import math
from typing import Any

import numpy as np
import pytest
import sigpipe_core
from data_folder import DATA
from drawn_grounds import drawn
from layered_grounds import layered, ratio_column

from sigpipe.algorithms.forward.dispersion.seismic import (
    KernelParameter,
    Method,
    dispersion,
    eigenfunctions,
    ellipticities,
    energy_integrals,
    mode_curve,
    mode_velocities,
    sensitivity_kernels,
    vertical_force_excitations,
)
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import Eigenfunctions, VelocityType, WaveType
from sigpipe.objects.grounds.velocity_model import VelocityModel

REFERENCE: dict[str, Any] = json.loads((DATA / "disba_reference.json").read_text(encoding="utf-8"))
MODELS: list[dict[str, Any]] = REFERENCE["models"]
PERIODS_S = np.array(REFERENCE["periods"])  # s, increasing
KERNEL_PERIODS_S = np.array(REFERENCE["eigenfunction_periods"])  # s
TOLERANCE = sigpipe_core.TOLERANCE
# A group velocity's tolerance against disba's (test_core_dispersion's): the reference's dw/dk, a
# difference of phase velocities 2e-5 of a frequency apart, is about 1e-8 of it off.
GROUP_TOLERANCE = 1e-8
ORIGIN = Coordinate(x_m=0.0, y_m=0.0, z_m=0.0)
WAVE_TYPES: tuple[WaveType, ...] = ("rayleigh", "love")
VELOCITY_TYPES: tuple[VelocityType, ...] = ("phase", "group")
PARAMETERS: tuple[KernelParameter, ...] = (
    "shear_velocities_m_per_s",
    "compressional_velocities_m_per_s",
    "densities_kg_per_m3",
    "thicknesses_m",
)
# disba_reference.json names each parameter by its column's name before the units were in them.
REFERENCE_PARAMETERS = {
    "shear_velocities_m_per_s": "shear_velocities",
    "compressional_velocities_m_per_s": "compressional_velocities",
    "densities_kg_per_m3": "densities",
    "thicknesses_m": "thicknesses",
}
SOIL = layered((2.0, 4.0, 1_000.0), (150.0, 250.0, 600.0), (265.5, 442.5, 1_062.0), (1_700.0, 1_800.0, 2_000.0))  # fmt: skip
FREQUENCIES_HZ = np.linspace(5.0, 60.0, 56)


def _model(entry: dict[str, Any]) -> VelocityModel:
    """A reference model, as disba was given it."""
    return VelocityModel(
        thicknesses_m=np.array(entry["thicknesses"]),
        shear_velocities_m_per_s=np.array(entry["shear_velocities"]),
        compressional_velocities_m_per_s=np.array(entry["compressional_velocities"]),
        densities_kg_per_m3=np.array(entry["densities"]),
        position=ORIGIN,
    )


def _named(name: str) -> VelocityModel:
    return _model(next(entry for entry in MODELS if entry["name"] == name))


@pytest.mark.parametrize("entry", MODELS, ids=lambda entry: entry["name"])
def test_dispersion_curves_are_disbas(entry: dict[str, Any]) -> None:
    # Modes 0 to 2 of both waves, phase and group velocities, where disba finds them: within the
    # count's tolerance (a group velocity within the reference's own); each mode's curve the
    # frequencies where it exists, of the wave and velocity type asked.
    model = _model(entry)
    frequencies_hz = 1 / PERIODS_S
    for wave_type in WAVE_TYPES:
        for velocity_type, rtol in zip(
            VELOCITY_TYPES, (2 * TOLERANCE, GROUP_TOLERANCE), strict=True
        ):
            kind: dict[str, Any] = {"wave_type": wave_type, "velocity_type": velocity_type}
            velocities_m_per_s = mode_velocities(model, frequencies_hz, **kind, mode_count=3)
            assert velocities_m_per_s.shape == (3, frequencies_hz.size)
            for reference in entry["curves"]:
                if (reference["wave_type"], reference["velocity_type"]) == (
                    wave_type,
                    velocity_type,
                ):
                    theirs = np.isin(PERIODS_S, reference["periods"])
                    np.testing.assert_allclose(
                        velocities_m_per_s[reference["mode"], theirs],
                        reference["velocities"],
                        rtol=rtol,
                        atol=0.0,
                        err_msg=f"{wave_type} {velocity_type} mode {reference['mode']}",
                    )
            curves = dispersion(model, frequencies_hz, **kind, mode_count=3)
            assert curves is not None
            by_mode = {curve.mode: curve for curve in curves.curves}
            for mode, row_m_per_s in enumerate(velocities_m_per_s):
                found = np.isfinite(row_m_per_s)
                if not found.any():
                    assert mode not in by_mode
                    continue
                curve = by_mode[mode]
                assert (curve.wave_type, curve.velocity_type) == (wave_type, velocity_type)
                np.testing.assert_array_equal(curve.frequencies_hz, frequencies_hz[found])
                np.testing.assert_array_equal(curve.velocities_m_per_s, row_m_per_s[found])


def test_dispersion_leaves_out_where_a_mode_does_not_exist() -> None:
    # Mode 1 of 4 m of 200 m/s over 450 m/s exists above its cut-off, inside 4 to 80 Hz: its curve
    # holds those frequencies alone, mode 0's every one. Over a layer faster than the half-space,
    # mode 1 exists from 60 down to 18.5 Hz and again from 5.5 to 1 Hz (surf96's continuation past
    # the half-space), each velocity at its own frequency. A Poisson half-space carries Rayleigh
    # waves' mode 0 alone, and no Love wave: no curve.
    rayleigh: dict[str, Any] = {"wave_type": "rayleigh", "velocity_type": "phase"}
    for model, frequencies_hz in (
        (_named("two layers"), np.arange(4.0, 80.5, 0.5)),
        (
            ratio_column(
                (3.0, 2.0, 4.0, 1_000.0), (200.0, 470.0, 285.0, 430.0), 1.77, position=ORIGIN
            ),
            np.arange(1.0, 60.5, 0.5),
        ),
    ):
        velocities_m_per_s = mode_velocities(model, frequencies_hz, **rayleigh, mode_count=2)
        found = np.isfinite(velocities_m_per_s[1])
        assert found.any() and not found.all()
        curves = dispersion(model, frequencies_hz, **rayleigh, mode_count=2)
        assert curves is not None
        fundamental, first = curves.curves
        np.testing.assert_array_equal(fundamental.frequencies_hz, frequencies_hz)
        np.testing.assert_array_equal(first.frequencies_hz, frequencies_hz[found])
        np.testing.assert_array_equal(first.velocities_m_per_s, velocities_m_per_s[1, found])
    half_space = ratio_column((1_000.0,), (300.0,), math.sqrt(3), position=ORIGIN)
    alone = dispersion(half_space, FREQUENCIES_HZ, **rayleigh, mode_count=3)
    assert alone is not None and [curve.mode for curve in alone.curves] == [0]
    assert (
        dispersion(
            half_space, FREQUENCIES_HZ, wave_type="love", velocity_type="phase", mode_count=1
        )
        is None
    )


def test_a_modes_curve_is_its_curve_among_the_modes() -> None:
    # Mode 1 of 4 m of 200 m/s over 450 m/s above its cut-off, by the method asked; a mode found
    # nowhere has none.
    model = _named("two layers")
    frequencies_hz = np.arange(4.0, 80.5, 0.5)
    for method in ("count", "thin_layers"):
        for velocity_type in VELOCITY_TYPES:
            kind: dict[str, Any] = {"wave_type": "rayleigh", "velocity_type": velocity_type}
            curves = dispersion(model, frequencies_hz, **kind, mode_count=2, method=method)
            curve = mode_curve(model, frequencies_hz, **kind, mode=1, method=method)
            assert curves is not None and curve is not None
            expected = curves.curves[1]
            assert (curve.wave_type, curve.velocity_type, curve.mode) == (
                "rayleigh",
                velocity_type,
                1,
            )
            np.testing.assert_array_equal(curve.frequencies_hz, expected.frequencies_hz)
            np.testing.assert_array_equal(curve.velocities_m_per_s, expected.velocities_m_per_s)
    assert (
        mode_curve(model, np.array([4.0, 5.0]), wave_type="rayleigh", velocity_type="phase", mode=1)
        is None
    )


def test_a_models_modes_are_the_cores_count_of_its_own_columns() -> None:
    # Vp and densities following no ratio of Vs: the core's count of the model's own columns, a row
    # a mode, the frequencies in the order given, the same bits on two threads.
    model = VelocityModel(
        thicknesses_m=np.array([3.0, 5.0, 1_000.0]),
        shear_velocities_m_per_s=np.array([200.0, 350.0, 600.0]),
        compressional_velocities_m_per_s=np.array([520.0, 900.0, 1_400.0]),
        densities_kg_per_m3=np.array([1_700.0, 1_900.0, 2_150.0]),
        position=ORIGIN,
    )
    assert model.densities_kg_per_m3 is not None
    columns = (
        model.thicknesses_m,
        model.compressional_velocities_m_per_s,
        model.shear_velocities_m_per_s,
        model.densities_kg_per_m3,
    )
    frequencies_hz = np.array([40.0, 5.0, 20.0, 10.0])
    for wave_type in WAVE_TYPES:
        for velocity_type in VELOCITY_TYPES:
            kind: dict[str, Any] = {"wave_type": wave_type, "velocity_type": velocity_type}
            found = mode_velocities(model, frequencies_hz, **kind, mode_count=3, thread_count=2)
            expected = sigpipe_core.mode_curves(1 / frequencies_hz, *columns, 2, **kind)
            np.testing.assert_array_equal(found, expected)


@pytest.mark.parametrize("wave_type", WAVE_TYPES)
def test_the_thin_layer_method_gives_the_counts_modes(wave_type: WaveType) -> None:
    # An independent method (the eigenvalues of a banded matrix, no root search) gives every mode
    # the count finds, to its accuracy, phase and group velocities alike, at the count's
    # frequencies but up to three next to a mode's cut-off: it holds none within 0.5 % of the
    # half-space's shear velocity. The count is the default.
    half_space_m_per_s = SOIL.shear_velocities_m_per_s[-1]
    for velocity_type in VELOCITY_TYPES:
        kind: dict[str, Any] = {"wave_type": wave_type, "velocity_type": velocity_type}
        count = mode_velocities(SOIL, FREQUENCIES_HZ, **kind, mode_count=6)
        thin = mode_velocities(SOIL, FREQUENCIES_HZ, **kind, mode_count=6, method="thin_layers")
        assert np.isfinite(count).any(axis=1).sum() >= 4
        assert not (np.isfinite(thin) & np.isnan(count)).any()
        both = np.isfinite(count) & np.isfinite(thin)
        np.testing.assert_allclose(thin[both], count[both], rtol=1e-3)
        lacking = np.isfinite(count) & np.isnan(thin)
        assert (lacking.sum(axis=1) <= 3).all()
        if velocity_type == "phase":
            assert (count[lacking] >= 0.995 * half_space_m_per_s).all()
        np.testing.assert_array_equal(
            mode_velocities(SOIL, FREQUENCIES_HZ, **kind, mode_count=6, method="count"), count
        )


def test_the_thin_layer_method_finds_no_mode_above_the_half_space() -> None:
    # Under a stiff top over a softer half-space no Rayleigh wave is trapped: the count's roots
    # there lie above the half-space's shear velocity (its equation continued past the half-space),
    # and the thin-layer method finds none.
    stiff_over_soft = ratio_column((5.0, 1_000.0), (500.0, 200.0), 1.77, position=ORIGIN)
    rayleigh: dict[str, Any] = {"wave_type": "rayleigh", "velocity_type": "phase", "mode_count": 1}
    (count,) = mode_velocities(stiff_over_soft, FREQUENCIES_HZ, **rayleigh)
    found = count[np.isfinite(count)]
    assert found.size > 0 and (found > stiff_over_soft.shear_velocities_m_per_s[-1]).all()
    assert np.isnan(
        mode_velocities(stiff_over_soft, FREQUENCIES_HZ, **rayleigh, method="thin_layers")
    ).all()
    assert dispersion(stiff_over_soft, FREQUENCIES_HZ, **rayleigh, method="thin_layers") is None


def test_the_method_the_frequencies_and_the_modes_are_checked() -> None:
    rayleigh: dict[str, Any] = {"wave_type": "rayleigh", "velocity_type": "phase"}
    with pytest.raises(ValueError, match="method must be one of count, located, thin_layers"):
        mode_velocities(SOIL, FREQUENCIES_HZ, **rayleigh, mode_count=1, method="tracked")  # pyright: ignore[reportArgumentType]
    for frequencies_hz in (np.array([5.0, 0.0]), np.array([5.0, np.inf]), np.array([-5.0])):
        with pytest.raises(ValueError, match="frequencies_hz must be positive and finite"):
            mode_velocities(SOIL, frequencies_hz, **rayleigh, mode_count=1)
    with pytest.raises(ValueError, match="mode_count must be 1 or more, got 0"):
        mode_velocities(SOIL, FREQUENCIES_HZ, **rayleigh, mode_count=0)


@pytest.mark.parametrize("entry", MODELS, ids=lambda entry: entry["name"])
def test_ellipticities_are_disbas(entry: dict[str, Any]) -> None:
    # Rayleigh waves' ur/uz at the surface, modes 0 and 1, at the roots refined: disba's there,
    # within 1e-8.
    model = _model(entry)
    for reference in entry["ellipticities"]:
        found = ellipticities(model, 1 / PERIODS_S, mode=reference["mode"])
        theirs = np.isin(PERIODS_S, reference["periods"])
        np.testing.assert_allclose(found[theirs], reference["ellipticities"], rtol=1e-8, atol=0.0)


def test_an_ellipticity_is_missing_where_its_mode_is() -> None:
    # Mode 1 of 4 m of 200 m/s over 450 m/s exists above its cut-off alone.
    model = _named("two layers")
    frequencies_hz = np.arange(4.0, 80.5, 4.0)
    exists = np.isfinite(
        mode_velocities(
            model, frequencies_hz, wave_type="rayleigh", velocity_type="phase", mode_count=2
        )[1]
    )
    found = ellipticities(model, frequencies_hz, mode=1)
    assert exists.any() and not exists.all()
    np.testing.assert_array_equal(np.isfinite(found), exists)


def test_eigenfunctions_hold_their_columns_by_wave() -> None:
    # The core's rows at each layer's top, the depths those tops': Rayleigh waves' four columns;
    # Love waves' displacement and stress alone, no vertical one; none where the mode does not
    # exist.
    model = _named("three layers")
    assert model.densities_kg_per_m3 is not None  # disba's models hold theirs
    columns = (
        model.thicknesses_m,
        model.compressional_velocities_m_per_s,
        model.shear_velocities_m_per_s,
        model.densities_kg_per_m3,
    )
    for wave_type in WAVE_TYPES:
        found = eigenfunctions(model, 20.0, wave_type=wave_type, mode=0)
        core = sigpipe_core.eigenfunctions(1 / 20.0, *columns, 0, wave_type=wave_type)
        assert found is not None and core is not None
        phase_velocity_m_per_s, rows = core
        assert (found.frequency_hz, found.wave_type, found.mode) == (20.0, wave_type, 0)
        assert found.phase_velocity_m_per_s == phase_velocity_m_per_s
        np.testing.assert_array_equal(found.top_depths_m, [0.0, 2.5, 8.5])
        np.testing.assert_array_equal(found.horizontal_displacements, rows[:, 0])
        if wave_type == "rayleigh":
            assert found.vertical_displacements is not None
            assert found.vertical_stresses_pa is not None
            np.testing.assert_array_equal(found.vertical_displacements, rows[:, 1])
            np.testing.assert_array_equal(found.vertical_stresses_pa, rows[:, 2])
            np.testing.assert_array_equal(found.horizontal_stresses_pa, rows[:, 3])
        else:
            np.testing.assert_array_equal(found.horizontal_stresses_pa, rows[:, 1])
            assert found.vertical_displacements is None and found.vertical_stresses_pa is None
    assert eigenfunctions(_named("two layers"), 10.0, wave_type="rayleigh", mode=2) is None


def test_eigenfunctions_are_of_one_wave() -> None:
    columns: dict[str, Any] = {
        "frequency_hz": 20.0,
        "mode": 0,
        "phase_velocity_m_per_s": 300.0,
        "top_depths_m": np.array([0.0, 2.0]),
        "horizontal_displacements": np.array([1.0, 0.5]),
        "horizontal_stresses_pa": np.array([0.0, 10.0]),
    }
    vertical: dict[str, Any] = {
        "vertical_displacements": np.array([1.0, 0.8]),
        "vertical_stresses_pa": np.array([0.0, 5.0]),
    }
    Eigenfunctions(wave_type="rayleigh", **columns, **vertical)
    Eigenfunctions(wave_type="love", **columns)
    with pytest.raises(ValueError, match="Rayleigh eigenfunctions must hold vertical"):
        Eigenfunctions(wave_type="rayleigh", **columns)
    with pytest.raises(ValueError, match="Love eigenfunctions must hold no vertical"):
        Eigenfunctions(wave_type="love", **columns, **vertical)
    short: dict[str, Any] = columns | {"horizontal_stresses_pa": np.zeros(3)}
    with pytest.raises(ValueError, match="Each column needs one value per depth"):
        Eigenfunctions(wave_type="love", **short)


@pytest.mark.parametrize("entry", MODELS, ids=lambda entry: entry["name"])
def test_sensitivity_kernels_are_disbas(entry: dict[str, Any]) -> None:
    # Mode 0's kernels to each parameter, both waves, both velocity types, a row a frequency and a
    # column a layer: srfker96's at disba's roots refined, within 1e-8 of the largest; a group
    # velocity's within 1e-6 (the reference's dw/dk, to about 1e-8 of it, over a parameter's
    # change of 2.5 %).
    model = _model(entry)
    for wave_type in WAVE_TYPES:
        for velocity_type, fraction in zip(VELOCITY_TYPES, (1e-8, 1e-6), strict=True):
            for parameter in PARAMETERS:
                found = sensitivity_kernels(
                    model,
                    1 / KERNEL_PERIODS_S,
                    parameter,
                    wave_type=wave_type,
                    velocity_type=velocity_type,
                    mode=0,
                )
                assert found.shape == (KERNEL_PERIODS_S.size, model.layer_count)
                for row, period_s in zip(found, KERNEL_PERIODS_S, strict=True):
                    expected = np.array(
                        next(
                            reference["kernels"]
                            for reference in entry["sensitivity_kernels"]
                            if (
                                reference["wave_type"],
                                reference["velocity_type"],
                                reference["period"],
                                reference["parameter"],
                            )
                            == (wave_type, velocity_type, period_s, REFERENCE_PARAMETERS[parameter])
                        )
                    )
                    np.testing.assert_allclose(
                        row,
                        expected,
                        rtol=0.0,
                        atol=fraction * np.abs(expected).max(),
                        err_msg=f"{wave_type} {velocity_type} {parameter} at {period_s} s",
                    )


def test_a_love_wave_is_blind_to_compressional_velocities() -> None:
    # Its kernels to them 0 wherever the mode exists (mode 1 of 4 m of 200 m/s over 450 m/s, above
    # its cut-off near 28 Hz), NaN where it does not; its curves those of the same ground with
    # other compressional velocities, within the count's tolerance.
    model = _named("two layers")
    faster = model.replace(
        compressional_velocities_m_per_s=2 * model.compressional_velocities_m_per_s
    )
    for velocity_type, rtol in zip(VELOCITY_TYPES, (2 * TOLERANCE, GROUP_TOLERANCE), strict=True):
        kernels = sensitivity_kernels(
            model,
            np.array([10.0, 40.0]),
            "compressional_velocities_m_per_s",
            wave_type="love",
            velocity_type=velocity_type,
            mode=1,
        )
        assert np.isnan(kernels[0]).all()
        np.testing.assert_array_equal(kernels[1], 0.0)
        love: dict[str, Any] = {"wave_type": "love", "velocity_type": velocity_type}
        np.testing.assert_allclose(
            mode_velocities(faster, FREQUENCIES_HZ, **love, mode_count=1),
            mode_velocities(model, FREQUENCIES_HZ, **love, mode_count=1),
            rtol=rtol,
        )


# Three of the drawn families' grounds (drawn_grounds.json): a gradient, a stiff crust over a soft
# layer, a deep bedrock; and frequencies over the modes' grid.
ENERGY_GROUNDS = (("gradient", 0), ("stiff_crust", 0), ("deep_bedrock", 1))
ENERGY_FREQUENCIES_HZ = np.array([4.0, 10.0, 25.0, 60.0, 110.0])  # Hz


def _drawn(family: str, seed: int) -> VelocityModel:
    (
        thicknesses_m,
        compressional_velocities_m_per_s,
        shear_velocities_m_per_s,
        densities_kg_per_m3,
    ) = drawn(family, seed)
    return VelocityModel(
        thicknesses_m=np.array(thicknesses_m),
        shear_velocities_m_per_s=np.array(shear_velocities_m_per_s),
        compressional_velocities_m_per_s=np.array(compressional_velocities_m_per_s),
        densities_kg_per_m3=np.array(densities_kg_per_m3),
        position=ORIGIN,
    )


def _group_velocity(
    model: VelocityModel, frequency_hz: float, wave_type: WaveType, mode: int
) -> float:
    """dw/dk of mode `mode` at `frequency_hz` (Hz), from its phase velocities 2e-5 of it apart (the
    difference's error 1e-8), at the roots refined to the float (eigenfunctions'): the count's,
    within TOLERANCE of them, would be up to 5 % off over so short a step."""
    frequencies_hz = frequency_hz * np.array([1 - 1e-5, 1 + 1e-5])
    wavenumbers_rad_per_m: list[float] = []
    for each_hz in frequencies_hz.tolist():
        found = eigenfunctions(model, each_hz, wave_type=wave_type, mode=mode)
        assert found is not None
        wavenumbers_rad_per_m.append(2 * math.pi * each_hz / found.phase_velocity_m_per_s)
    return (
        2
        * math.pi
        * (frequencies_hz[1] - frequencies_hz[0])
        / (wavenumbers_rad_per_m[1] - wavenumbers_rad_per_m[0])
    )


@pytest.mark.parametrize("wave_type", WAVE_TYPES)
@pytest.mark.parametrize(("family", "seed"), ENERGY_GROUNDS)
def test_the_energy_integrals_hold_rayleighs_principle_and_give_the_group_velocity(
    family: str, seed: int, wave_type: WaveType
) -> None:
    # At a mode's root, w²·I0 = k²·I1 + k·I2 + I3 (Aki and Richards, 2002, §7.4), and its group
    # velocity is (I1 + I2 / 2k) / (c·I0): dw/dk within 1e-6 (the core's group velocities, from
    # periods 5 % apart, are up to 0.9 % off where a curve bends).
    model = _drawn(family, seed)
    checked = 0
    for mode in range(3):
        integrals = energy_integrals(model, ENERGY_FREQUENCIES_HZ, wave_type=wave_type, mode=mode)
        curve = mode_curve(
            model, ENERGY_FREQUENCIES_HZ, wave_type=wave_type, velocity_type="phase", mode=mode
        )
        # Where the mode is slower than the half-space: where a layer is faster, the count also
        # finds roots above it, leaking into it, without eigenfunctions.
        existing = (
            np.array([])
            if curve is None
            else curve.frequencies_hz[curve.velocities_m_per_s < model.shear_velocities_m_per_s[-1]]
        )
        np.testing.assert_array_equal(integrals.frequencies_hz, existing)
        wavenumbers_rad_per_m = integrals.wavenumbers_rad_per_m
        strain = (
            wavenumbers_rad_per_m**2 * integrals.horizontal_strain_energies_n_per_m
            + wavenumbers_rad_per_m * integrals.mixed_strain_energies_n_per_m2
            + integrals.vertical_strain_energies_n_per_m3
        )
        kinetic = (2 * np.pi * integrals.frequencies_hz) ** 2 * integrals.kinetic_energies_kg_per_m2
        np.testing.assert_allclose(strain, kinetic, rtol=1e-9)
        expected = [
            _group_velocity(model, frequency_hz, wave_type, mode)
            for frequency_hz in integrals.frequencies_hz.tolist()
        ]
        np.testing.assert_allclose(integrals.group_velocities_m_per_s, expected, rtol=1e-6)
        if wave_type == "love":
            np.testing.assert_array_equal(integrals.mixed_strain_energies_n_per_m2, 0.0)
        checked += integrals.frequencies_hz.size
    assert checked >= 9


# The review's grounds (2026-12-09), where surf96's difference of phase velocities 5 % of a period
# apart was off by up to 1.6 %, 15.4 % (at 8.8 Hz) and 5.1 %: m, m/s, m/s, kg/m³.
GROUP_GROUNDS = {
    "normal": layered(
        (2.0, 6.0, 1_000.0),
        (150.0, 300.0, 600.0),
        (600.0, 1_200.0, 2_000.0),
        (1_800.0, 1_900.0, 2_100.0),
    ),
    "inverted": layered(
        (3.0, 4.0, 8.0, 1_000.0),
        (250.0, 120.0, 350.0, 700.0),
        (900.0, 1_500.0, 1_600.0, 2_500.0),
        (1_900.0, 1_700.0, 2_000.0, 2_200.0),
    ),
    "stiff cap": layered(
        (1.0, 10.0, 1_000.0),
        (500.0, 180.0, 800.0),
        (1_000.0, 1_500.0, 2_600.0),
        (2_200.0, 1_800.0, 2_300.0),
    ),
}


@pytest.mark.parametrize("wave_type", WAVE_TYPES)
@pytest.mark.parametrize("name", GROUP_GROUNDS)
def test_group_velocities_are_exact(name: str, wave_type: WaveType) -> None:
    # Mode 0's group velocities, 4 to 80 Hz (8.8 Hz among them), by every method: dw/dk, a fine
    # difference of its phase velocities at the roots refined (_group_velocity), within 1e-7 for
    # the count's and the samplers' (the energy integrals at their roots refined), and within five
    # times the thin-layer method's accuracy (1e-4) for its own (its matrices' eigenvectors).
    model = GROUP_GROUNDS[name]
    frequencies_hz = np.append(np.geomspace(4.0, 80.0, 24), 8.8)
    expected = np.array(
        [_group_velocity(model, each_hz, wave_type, 0) for each_hz in frequencies_hz.tolist()]
    )
    tolerances: dict[Method, float] = {"count": 1e-7, "located": 1e-7, "thin_layers": 5e-4}
    for method, rtol in tolerances.items():
        found = mode_velocities(
            model,
            frequencies_hz,
            wave_type=wave_type,
            velocity_type="group",
            mode_count=1,
            method=method,
        )[0]
        np.testing.assert_allclose(found, expected, rtol=rtol, err_msg=f"{name}, {method}")


def test_the_energy_integrals_are_the_same_on_a_layer_split_in_two() -> None:
    # Each layer's integrals are its sub-layers' sum: a layer split in two at any depth is the
    # same, within the quadrature's 1e-11.
    assert SOIL.densities_kg_per_m3 is not None
    split = SOIL.replace(
        thicknesses_m=np.array([0.7, 1.3, 4.0, 1_000.0]),
        shear_velocities_m_per_s=np.array([150.0, 150.0, 250.0, 600.0]),
        compressional_velocities_m_per_s=SOIL.compressional_velocities_m_per_s[[0, 0, 1, 2]],
        densities_kg_per_m3=SOIL.densities_kg_per_m3[[0, 0, 1, 2]],
        shear_velocity_stds_m_per_s=np.zeros(4),
    )
    frequencies_hz = np.array([8.0, 40.0])
    whole = energy_integrals(SOIL, frequencies_hz, wave_type="rayleigh", mode=0)
    parts = energy_integrals(split, frequencies_hz, wave_type="rayleigh", mode=0)
    for name in (
        "phase_velocities_m_per_s",
        "kinetic_energies_kg_per_m2",
        "horizontal_strain_energies_n_per_m",
        "mixed_strain_energies_n_per_m2",
        "vertical_strain_energies_n_per_m3",
    ):
        np.testing.assert_allclose(getattr(parts, name), getattr(whole, name), rtol=1e-9)


def test_a_half_space_excites_its_rayleigh_wave_as_lambs_problem() -> None:
    # A vertical unit force on a Poisson half-space (lambda = mu): the Rayleigh pole of Lamb's
    # problem, k_s²·nu_p·k / (2·mu·|F'(k)|) times H0⁽²⁾(kr), F(k) = (2k² - k_s²)² - 4k²·nu_p·nu_s
    # (nu_p = √(k² - k_p²), nu_s = √(k² - k_s²)) at its root, c_R = √(2 - 2/√3)·Vs.
    shear_velocity_m_per_s, density_kg_per_m3 = 200.0, 1_800.0
    half_space = VelocityModel(
        thicknesses_m=np.array([1_000.0]),
        shear_velocities_m_per_s=np.array([shear_velocity_m_per_s]),
        compressional_velocities_m_per_s=np.array([shear_velocity_m_per_s * math.sqrt(3.0)]),
        densities_kg_per_m3=np.array([density_kg_per_m3]),
        position=ORIGIN,
    )
    frequencies_hz = np.array([5.0, 20.0, 80.0])
    angular = 2 * np.pi * frequencies_hz
    shear, compressional = (
        angular / shear_velocity_m_per_s,
        angular / (shear_velocity_m_per_s * math.sqrt(3.0)),
    )
    wavenumber_rad_per_m = angular / (
        math.sqrt(2.0 - 2.0 / math.sqrt(3.0)) * shear_velocity_m_per_s
    )
    nu_p = np.sqrt(wavenumber_rad_per_m**2 - compressional**2)
    nu_s = np.sqrt(wavenumber_rad_per_m**2 - shear**2)
    slope = (
        8 * wavenumber_rad_per_m * (2 * wavenumber_rad_per_m**2 - shear**2)
        - 8 * wavenumber_rad_per_m * nu_p * nu_s
        - 4 * wavenumber_rad_per_m**3 * (nu_s / nu_p + nu_p / nu_s)
    )
    lamb = (
        shear**2
        * nu_p
        * wavenumber_rad_per_m
        / (2 * density_kg_per_m3 * shear_velocity_m_per_s**2 * np.abs(slope))
    )
    np.testing.assert_allclose(
        vertical_force_excitations(half_space, frequencies_hz, mode=0), lamb, rtol=1e-2
    )


def test_a_mode_is_not_excited_where_its_integrals_do_not_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Near a cut-off the integrals may not converge: c·U·I0 NaN, infinite, 0 or below. The mode
    # is not excited there (0), and a record never holds NaN.
    fluxes = np.array([5.0, np.nan, np.inf, 0.0, -5.0])
    rows = np.stack(
        [np.full(5, 200.0), np.ones(5), fluxes, np.zeros(5), np.ones(5)]
    )  # c, I0, I1, I2, I3

    def integrals(*_: object, **__: object) -> np.ndarray:
        return rows

    monkeypatch.setattr(sigpipe_core, "energy_integrals", integrals)
    found = vertical_force_excitations(SOIL, np.full(5, 10.0), mode=0)
    assert np.isfinite(found).all()
    assert found[0] == pytest.approx(1 / 40) and not found[1:].any()


def test_a_mode_is_not_excited_where_it_does_not_exist() -> None:
    # Mode 1 of 4 m of 200 m/s over 450 m/s exists above its cut-off alone: 0 below it, not NaN.
    model = _named("two layers")
    frequencies_hz = np.arange(4.0, 80.5, 4.0)
    exists = np.isfinite(
        mode_velocities(
            model, frequencies_hz, wave_type="rayleigh", velocity_type="phase", mode_count=2
        )[1]
    )
    found = vertical_force_excitations(model, frequencies_hz, mode=1)
    assert exists.any() and not exists.all()
    assert np.isfinite(found).all()
    np.testing.assert_array_equal(found > 0, exists)


def test_a_column_without_densities_has_the_curves_of_any_one_density_in_every_layer() -> None:
    # The curves depend on the layers' densities' ratios alone: with none known, every layer takes
    # the same, whatever it is; so do the ellipticities, a ratio of the motion, and the kernels to
    # the velocities and the thicknesses.
    unknown = SOIL.replace(densities_kg_per_m3=None)
    for density_kg_per_m3 in (1_000.0, 2_600.0):
        equal = SOIL.replace(densities_kg_per_m3=np.full(SOIL.layer_count, density_kg_per_m3))
        for wave_type in WAVE_TYPES:
            for velocity_type in VELOCITY_TYPES:
                found, expected = (
                    mode_velocities(
                        column,
                        FREQUENCIES_HZ,
                        wave_type=wave_type,
                        velocity_type=velocity_type,
                        mode_count=3,
                    )
                    for column in (unknown, equal)
                )
                np.testing.assert_allclose(found, expected, rtol=2 * TOLERANCE)
        np.testing.assert_allclose(
            ellipticities(unknown, FREQUENCIES_HZ, mode=0),
            ellipticities(equal, FREQUENCIES_HZ, mode=0),
            rtol=1e-4,
        )
        np.testing.assert_allclose(
            sensitivity_kernels(
                unknown,
                FREQUENCIES_HZ,
                "shear_velocities_m_per_s",
                wave_type="rayleigh",
                velocity_type="phase",
                mode=0,
            ),
            sensitivity_kernels(
                equal,
                FREQUENCIES_HZ,
                "shear_velocities_m_per_s",
                wave_type="rayleigh",
                velocity_type="phase",
                mode=0,
            ),
            rtol=1e-3,
            atol=1e-6,
        )


def test_what_depends_on_the_densities_themselves_needs_them() -> None:
    # A mode's stresses, energy integrals, excitation by a force and kernels to the densities
    # scale with the densities, not their ratios: a column without them has none of these.
    unknown = SOIL.replace(densities_kg_per_m3=None)
    calls = (
        lambda: eigenfunctions(unknown, 20.0, wave_type="rayleigh", mode=0),
        lambda: energy_integrals(unknown, FREQUENCIES_HZ, wave_type="rayleigh", mode=0),
        lambda: vertical_force_excitations(unknown, FREQUENCIES_HZ, mode=0),
        lambda: sensitivity_kernels(
            unknown,
            FREQUENCIES_HZ,
            "densities_kg_per_m3",
            wave_type="rayleigh",
            velocity_type="phase",
            mode=0,
        ),
    )
    for call in calls:
        with pytest.raises(ValueError, match="no densities"):
            call()


def test_a_columns_curves_stand_at_its_position_under_no_receivers() -> None:
    model = _named("two layers").replace(position=Coordinate(x_m=12.0, y_m=0.0, z_m=3.0))

    curves = dispersion(
        model, np.arange(4.0, 40.5, 0.5), wave_type="rayleigh", velocity_type="phase", mode_count=2
    )

    assert curves is not None
    assert {(curve.position, curve.acquisition) for curve in curves.curves} == {
        (model.position, None)
    }
