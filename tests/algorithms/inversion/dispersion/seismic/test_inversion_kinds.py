"""Every kind of curve inverted, one of each (wave, velocity type, mode): Rayleigh and Love waves,
phase and group velocities, each predicted as its own kind by the samplers' forward model
(sigpipe-core's predicted_velocities_m_per_s), each checked against its own kind's modes, its spread
kept by its kind; and the chains on Rayleigh waves' phase velocities the bits they were before the
curves had kinds."""

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
import sigpipe_core
from data_folder import DATA
from layered_grounds import ratio_column

from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.inversion.dispersion.seismic.curves import HALF_SPACE_M
from sigpipe.algorithms.inversion.dispersion.seismic.mcmc import inversion_mcmc, inversion_parts
from sigpipe.algorithms.measures.model import mode_checks
from sigpipe.figures.inversion import plot_density_curves, plot_inversion_window
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.dispersion.dispersion import DispersionCurve, VelocityType, WaveType
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.inversion.inversion import (
    MODEL_NAMES,
    FixedLayers,
    InversionResult,
    LayerPrior,
    Sampling,
    ShearVelocitySpread,
)

# The chains sigpipe-core runs on Rayleigh waves' phase velocities, pinned before the curves had
# kinds (sigpipe 150c280) and again once the samplers' columns held no densities (plan 4, Task
# 5b2): each case's curves, the arguments its sampler takes and what it gives.
CHAINS = json.loads((DATA / "chains_reference.json").read_text(encoding="utf-8"))
FREQUENCIES_HZ = np.geomspace(8.0, 50.0, 20)
# disba's reference values' "three layers" (disba_reference.json): m, m/s, Vp/Vs 1.77.
THICKNESSES_M = np.array([2.5, 6.0, 1_000.0])
SHEAR_VELOCITIES_M_PER_S = np.array([180.0, 320.0, 550.0])
KINDS: tuple[tuple[WaveType, VelocityType], ...] = (
    ("rayleigh", "phase"),
    ("rayleigh", "group"),
    ("love", "phase"),
    ("love", "group"),
)
# The samplers' roots are the count's within 4 TOLERANCE (test_core_located.py); a group velocity,
# from two phase velocities 2 GROUP_PERIOD_FRACTION of its period apart, within that over
# GROUP_PERIOD_FRACTION.
PHASE_TOLERANCE = 4 * sigpipe_core.TOLERANCE
GROUP_TOLERANCE = PHASE_TOLERANCE / sigpipe_core.GROUP_PERIOD_FRACTION
# Three layers given, each Vs 100 to 1,000 m/s, each layer above the half-space 1 to 10 m thick.
THREE_LAYERS = FixedLayers(
    layers=(LayerPrior(), LayerPrior(), LayerPrior(min_thickness_m=None, max_thickness_m=None))
)


def _ground(acquisition: LinearAcquisition) -> VelocityModel:
    return ratio_column(
        THICKNESSES_M, SHEAR_VELOCITIES_M_PER_S, 1.77, position=acquisition.mid_position_m
    )


def _picked(
    acquisition: LinearAcquisition,
    wave_type: WaveType,
    velocity_type: VelocityType,
    mode: int = 0,
    noise: float = 0.02,
) -> DispersionCurve:
    """The three layers' mode `mode` of `wave_type` waves, its `velocity_type` velocities where it
    exists, with `noise` of their values (seeded) and uncertainties of 5 %."""
    row = mode_velocities(
        _ground(acquisition),
        FREQUENCIES_HZ,
        wave_type=wave_type,
        velocity_type=velocity_type,
        mode_count=mode + 1,
    )[mode]
    found = np.isfinite(row)
    velocities_m_per_s = row[found] * (
        1 + noise * np.random.default_rng(mode + 7).standard_normal(int(found.sum()))
    )
    return DispersionCurve(
        frequencies_hz=FREQUENCIES_HZ[found],
        velocities_m_per_s=velocities_m_per_s,
        wave_type=wave_type,
        velocity_type=velocity_type,
        mode=mode,
        acquisition=acquisition,
        velocity_stds_m_per_s=0.05 * velocities_m_per_s,
    )


def _invert(
    acquisition: LinearAcquisition, curves: list[DispersionCurve], sampling: Sampling
) -> InversionResult:
    return inversion_mcmc(
        curves, acquisition.mid_position_m, prior=THREE_LAYERS, sampling=sampling, seed=1
    )


def _kept(result: InversionResult, index: int, acquisition: LinearAcquisition) -> VelocityModel:
    """Kept model `index`, its half-space HALF_SPACE_M thick, as the samplers model it."""
    depths_m, shear_velocities_m_per_s = result.kept_models.model(index)
    thicknesses_m = np.append(np.diff(np.concatenate(([0.0], depths_m))), HALF_SPACE_M)
    return ratio_column(
        thicknesses_m, shear_velocities_m_per_s, 1.77, position=acquisition.mid_position_m
    )


def test_each_curve_is_inverted_as_its_own_wave(linear_acquisition: LinearAcquisition) -> None:
    # A Rayleigh and a Love curve of mode 0: each curve's spread is its kept models' curves of its
    # own wave's mode 0 at its picks (their 10th, 50th and 90th percentiles), in the curves' order.
    curves = [
        _picked(linear_acquisition, "rayleigh", "phase"),
        _picked(linear_acquisition, "love", "phase"),
    ]
    result = _invert(linear_acquisition, curves, Sampling(iteration_count=3_000, chain_count=2))

    assert len(result.dispersion_spreads) == 2
    for curve, spread in zip(curves, result.dispersion_spreads, strict=True):
        assert (spread.wave_type, spread.velocity_type, spread.mode) == (
            curve.wave_type,
            "phase",
            0,
        )
        np.testing.assert_array_equal(spread.frequencies_hz, curve.frequencies_hz)
        velocities_m_per_s = np.array(
            [
                mode_velocities(
                    _kept(result, index, linear_acquisition),
                    curve.frequencies_hz,
                    wave_type=curve.wave_type,
                    velocity_type="phase",
                    mode_count=1,
                )[0]
                for index in range(result.kept_models.misfits_m_per_s.size)
            ]
        )
        low, median, high = np.percentile(velocities_m_per_s, (10, 50, 90), axis=0)
        np.testing.assert_allclose(spread.low_velocities_m_per_s, low, rtol=PHASE_TOLERANCE)
        np.testing.assert_allclose(spread.median_velocities_m_per_s, median, rtol=PHASE_TOLERANCE)
        np.testing.assert_allclose(spread.high_velocities_m_per_s, high, rtol=PHASE_TOLERANCE)
    rayleigh, love = result.dispersion_spreads
    assert not np.allclose(
        rayleigh.median_velocities_m_per_s, love.median_velocities_m_per_s, rtol=0.01
    )


def test_an_inversion_takes_one_curve_of_each_kind(
    linear_acquisition: LinearAcquisition,
) -> None:
    phase = _picked(linear_acquisition, "rayleigh", "phase")
    position_m = linear_acquisition.mid_position_m
    # A curve of each wave, velocity type and mode: a phase and a group curve of one mode, and
    # a Love curve of it, taken in their order.
    taken = [
        phase,
        _picked(linear_acquisition, "rayleigh", "group"),
        phase.replace(wave_type="love"),
    ]
    parts = inversion_parts(
        taken, position_m, prior=THREE_LAYERS, sampling=Sampling(iteration_count=3_000), seed=1
    )
    assert parts.picked == tuple(taken)
    # Two of one kind: refused, naming it.
    with pytest.raises(
        ValueError,
        match="one curve of each wave, velocity type and mode; given twice: rayleigh_0 phase",
    ):
        inversion_parts(
            [phase, phase.replace(velocities_m_per_s=1.1 * phase.velocities_m_per_s)], position_m
        )


def test_a_love_and_a_group_curve_recover_their_ground(
    linear_acquisition: LinearAcquisition,
) -> None:
    # The three layers' Love waves' mode 0 phase velocities and Rayleigh waves' mode 0 group
    # velocities, the layers given: their shear velocities within 10 % at depths in each layer
    # the curves resolve.
    curves = [
        _picked(linear_acquisition, "love", "phase"),
        _picked(linear_acquisition, "rayleigh", "group"),
    ]
    result = _invert(linear_acquisition, curves, Sampling(iteration_count=6_000, chain_count=3))

    depths_m = np.array([1.0, 5.0, 14.0])
    median = np.median(result.kept_models.at(depths_m), axis=0)
    np.testing.assert_allclose(median, SHEAR_VELOCITIES_M_PER_S, rtol=0.1)


@pytest.mark.parametrize(("wave_type", "velocity_type"), KINDS)
def test_the_predicted_velocities_are_the_dispersion_functions(
    wave_type: WaveType, velocity_type: VelocityType, linear_acquisition: LinearAcquisition
) -> None:
    # The samplers' forward model, Vp following Vs by the ratio given and the densities not known
    # (every layer's the same), at the frequencies where modes 0 and 1 exist, against the count's
    # of a column without densities.
    expected = mode_velocities(
        _ground(linear_acquisition),
        FREQUENCIES_HZ,
        wave_type=wave_type,
        velocity_type=velocity_type,
        mode_count=2,
    )
    for mode in (0, 1):
        found = np.isfinite(expected[mode]) & np.isfinite(expected[0])
        by_period = np.argsort(1 / FREQUENCIES_HZ[found])
        periods_s, velocities_m_per_s = (
            (1 / FREQUENCIES_HZ[found])[by_period],
            expected[mode][found][by_period],
        )
        curve = (
            wave_type,
            velocity_type,
            mode,
            periods_s,
            velocities_m_per_s,
            np.ones(periods_s.size),
        )

        predicted = sigpipe_core.predicted_velocities(
            [curve], THICKNESSES_M, SHEAR_VELOCITIES_M_PER_S, 1.77
        )

        assert predicted is not None
        tolerance = PHASE_TOLERANCE if velocity_type == "phase" else GROUP_TOLERANCE
        np.testing.assert_allclose(predicted[0], velocities_m_per_s, rtol=tolerance)


def test_rayleigh_phase_chains_are_the_same_bits() -> None:
    # Seeded, a chain of the layers chosen by the data on mode 0, on modes 0 and 1, and the
    # layers given's chains on mode 0: what they kept, how they moved and the best they found.
    for name, case in CHAINS.items():
        curves = [
            (
                curve["wave_type"],
                curve["velocity_type"],
                curve["mode"],
                np.array(curve["periods_s"]),
                np.array(curve["velocities_m_per_s"]),
                np.array(curve["velocity_stds_m_per_s"]),
            )
            for curve in case["curves"]
        ]
        if "chain" in case:
            ran = sigpipe_core.transdimensional_chain(curves, **case["arguments"])
            pinned = case["chain"]
        else:
            ran = sigpipe_core.dream_chains(curves, **case["arguments"])
            pinned = case["chains"]
        _assert_same(ran, pinned, name)


def _assert_same(found: Any, pinned: Any, where: str) -> None:  # noqa: ANN401
    """`found` (a core's output: dicts, lists, arrays, numbers) holds `pinned`'s values, bit for
    bit, NaN where it is NaN."""
    if isinstance(pinned, dict):
        assert set(found) == set(pinned), where
        for key, value in pinned.items():
            _assert_same(found[key], value, f"{where}.{key}")
    elif isinstance(pinned, list) and pinned and isinstance(pinned[0], list | dict):
        assert len(found) == len(pinned), where
        for index, value in enumerate(pinned):
            _assert_same(found[index], value, f"{where}[{index}]")
    else:
        np.testing.assert_array_equal(np.asarray(found, dtype=float), pinned, err_msg=where)


def test_mode_checks_predict_each_curve_as_its_kind(
    linear_acquisition: LinearAcquisition,
) -> None:
    # A Love curve of mode 0 and a Rayleigh group curve of mode 1, as the ground gives them: each
    # fits its own kind's mode exactly, and that mode best.
    curves = [
        _picked(linear_acquisition, "love", "phase", noise=0.0),
        _picked(linear_acquisition, "rayleigh", "group", mode=1, noise=0.0),
    ]

    checks = mode_checks(_ground(linear_acquisition), curves)

    for curve, check in zip(curves, checks, strict=True):
        assert check.mode == curve.mode
        assert check.misfits[curve.mode] == 0.0
        assert check.best_mode == curve.mode
        assert all(
            value is None or value > 0
            for number, value in check.misfits.items()
            if number != curve.mode
        )


def test_a_phase_and_a_group_curve_of_one_mode_are_kept_apart(
    linear_acquisition: LinearAcquisition,
) -> None:
    # Mode 0's phase and group velocities inverted together: each curve its own spread, of its
    # kind at its picks, and each model its curve of each kind.
    curves = [
        _picked(linear_acquisition, "rayleigh", "phase"),
        _picked(linear_acquisition, "rayleigh", "group"),
    ]
    result = _invert(linear_acquisition, curves, Sampling(iteration_count=3_000, chain_count=2))

    phase, group = result.dispersion_spreads
    for curve, spread in zip(curves, (phase, group), strict=True):
        kind = (curve.wave_type, curve.velocity_type, curve.mode)
        assert (spread.wave_type, spread.velocity_type, spread.mode) == kind
        np.testing.assert_array_equal(spread.frequencies_hz, curve.frequencies_hz)
    assert not np.allclose(
        phase.median_velocities_m_per_s, group.median_velocities_m_per_s, rtol=0.01
    )
    for name in MODEL_NAMES:
        modelled = result.predicted_curves[name]
        assert [curve.velocity_type for curve in modelled] == ["phase", "group"]


def test_the_fit_figure_has_a_panel_per_wave_and_velocity_type(
    linear_acquisition: LinearAcquisition,
) -> None:
    # Rayleigh waves' phase and group velocities and Love waves' phase velocities: a fit panel
    # per kind, in the curves' order, titled by it, each curve's picks named by its mode; the
    # models' profiles last.
    curves = [
        _picked(linear_acquisition, "rayleigh", "phase"),
        _picked(linear_acquisition, "rayleigh", "group"),
        _picked(linear_acquisition, "love", "phase"),
    ]
    result = _invert(linear_acquisition, curves, Sampling(iteration_count=1_000, chain_count=2))

    figure = plot_density_curves(result)

    *fits, profiles = figure.axes
    assert [fit.get_title() for fit in fits] == [
        "Rayleigh waves, phase velocities",
        "Rayleigh waves, group velocities",
        "Love waves, phase velocities",
    ]
    assert [fit.get_ylabel() for fit in fits] == [
        "Phase velocity [m/s]",
        "Group velocity [m/s]",
        "Phase velocity [m/s]",
    ]
    for fit, name in zip(fits, ("rayleigh_0", "rayleigh_0", "love_0"), strict=True):
        _, labels = fit.get_legend_handles_labels()
        assert [label for label in labels if label.endswith(" picked")] == [f"{name} picked"]
    assert profiles.get_ylabel() == "Depth [m]"
    plt.close(figure)


def test_a_windows_figure_says_its_curves_velocity_type(
    linear_acquisition: LinearAcquisition,
) -> None:
    # A window of group velocities: its curve's axis says so.
    curve = _picked(linear_acquisition, "rayleigh", "group", noise=0.0)
    depths_m = np.arange(0.25, 20.0, 0.5)
    shear_velocities_m_per_s = _ground(linear_acquisition).shear_velocities_m_per_s[
        np.searchsorted(np.cumsum(THICKNESSES_M), depths_m)
    ]
    spread = ShearVelocitySpread(
        depths_m=depths_m,
        low_shear_velocities_m_per_s=0.9 * shear_velocities_m_per_s,
        median_shear_velocities_m_per_s=shear_velocities_m_per_s,
        high_shear_velocities_m_per_s=1.1 * shear_velocities_m_per_s,
    )

    figure = plot_inversion_window([curve], [curve], {}, _ground(linear_acquisition), spread, None)

    assert figure.axes[0].get_ylabel() == "Group velocity [m/s]"
    plt.close(figure)
