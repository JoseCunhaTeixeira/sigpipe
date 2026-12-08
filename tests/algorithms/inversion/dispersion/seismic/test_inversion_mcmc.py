"""The seismic inversion's samplers on curves with a known answer: the layers given (DREAM) and
the layers chosen by the data (reversible jump), the prior they sample without data, and the
ratio they warn of."""

import math
import warnings

import numpy as np
import pytest
from data_folder import DATA
from layered_grounds import ratio_column

from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.inversion.dispersion.seismic.curves import (
    MAX_POINTS,
    NOISE_BOUNDS,
    Curve,
    curves_of,
)
from sigpipe.algorithms.inversion.dispersion.seismic.mcmc import (
    TEMPERATURE_COUNT,
    inversion_mcmc,
    inversion_parts,
    inversion_result,
)
from sigpipe.algorithms.inversion.dispersion.seismic.posterior import sampled_values
from sigpipe.algorithms.inversion.dispersion.seismic.transdimensional import (
    MIN_THICKNESS_RATIO,
    Settings,
    Space,
    run_chain,
)
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.inversion.inversion import (
    MODEL_NAMES,
    SAVE_EVERY,
    AnyPrior,
    FixedLayers,
    FreeLayers,
    InversionResult,
    LayerPrior,
    Sampling,
)

# The spreads the CSV writers gave before plan 1d on the seeded inversion
# test_a_seeded_result_holds_its_models_curves_and_the_spreads_written_before runs, to their 6
# significant digits.
# A soft layer over a stiffer one, and its mode 0 from 10 to 40 Hz with 2 % noise.
TRUTH_THICKNESS, TRUTH_VS = 4.0, (200.0, 450.0)
FREQUENCIES = np.geomspace(10.0, 40.0, 16)


def _truth(depths: np.ndarray) -> np.ndarray:
    return np.where(depths < TRUTH_THICKNESS, TRUTH_VS[0], TRUTH_VS[1])


def _picked(acquisition: LinearAcquisition, point_count: int = FREQUENCIES.size) -> DispersionCurve:
    frequencies = np.geomspace(10.0, 40.0, point_count)
    truth = ratio_column(
        (TRUTH_THICKNESS, 1_000.0), TRUTH_VS, 1.77, position=acquisition.mid_position
    )
    (clean,) = mode_velocities(
        truth, frequencies, wave_type="rayleigh", velocity_type="phase", mode_count=1
    )
    noisy = clean * (1 + 0.02 * np.random.default_rng(3).standard_normal(point_count))
    return DispersionCurve(
        frequencies=frequencies,
        velocities=noisy,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=acquisition,
        velocity_stds=0.25 * noisy,  # as wide as an array's resolving power makes them
    )


def _invert(
    acquisition: LinearAcquisition,
    prior: AnyPrior,
    sampling: Sampling,
    chain_jobs: int = 1,
) -> InversionResult:
    return inversion_mcmc(
        [_picked(acquisition)],
        position=acquisition.mid_position,
        prior=prior,
        sampling=sampling,
        chain_jobs=chain_jobs,
        seed=1,
    )


# Two layers given, each Vs 100 to 1,000 m/s, the top one 1 to 10 m thick.
FIXED = FixedLayers(layers=(LayerPrior(), LayerPrior(min_thickness=None, max_thickness=None)))


def test_chain_jobs_are_one_at_least(linear_acquisition: LinearAcquisition) -> None:
    with pytest.raises(ValueError, match="chain_jobs must be at least 1"):
        inversion_mcmc(
            [_picked(linear_acquisition)],
            position=linear_acquisition.mid_position,
            chain_jobs=0,
        )


def test_the_ratio_chosen_is_the_inversions_one_above_the_highest_checked_said_risky(
    linear_acquisition: LinearAcquisition,
) -> None:
    sampling = Sampling(iteration_count=3_000, chain_count=2)
    # Up to the highest the samplers' forward model is checked at (test_core_located.py): said
    # nothing of.
    with warnings.catch_warnings(action="error", category=UserWarning):
        checked = _invert(
            linear_acquisition, FIXED.replace(compressional_to_shear_ratio=2.25), sampling
        )
    # A higher one: the samplers model with it, and so do the models made of their outputs; said
    # to risk modes misidentified where Vs drops with depth.
    with pytest.warns(UserWarning, match=r"Vp/Vs 3 is above 2\.25: modes may be misidentified"):
        chosen = _invert(
            linear_acquisition, FIXED.replace(compressional_to_shear_ratio=3.0), sampling
        )

    assert not np.array_equal(chosen.kept_models.misfits, checked.kept_models.misfits)
    median = chosen.median
    assert np.allclose(median.compressional_velocities / median.shear_velocities, 3.0)
    assert chosen.prior.compressional_to_shear_ratio == 3.0


def test_the_layers_given_are_found(linear_acquisition: LinearAcquisition) -> None:
    result = _invert(linear_acquisition, FIXED, Sampling(iteration_count=8_000, chain_count=3))

    kept_models = result.kept_models
    # The truth, at the depths the curve resolves.
    at = np.array([1.5, 3.0, 6.0])
    median = np.median(kept_models.at(at), axis=0)
    assert np.all(np.abs(np.log(median / _truth(at))) < 0.15)
    # The named values; the noise factor at its floor, a third of the picks' 25 %, for 2 % of
    # noise: no further, the models' curves stay spread within the uncertainties.
    samples = sampled_values(kept_models, result.prior)
    assert set(samples) == {"vs1", "vs2", "thick1", "noise"}
    assert NOISE_BOUNDS[0] <= float(np.median(samples["noise"])) < 0.4
    assert len(result.acceptance_rates) == 3 and set(result.steps) == {"vs1", "vs2", "thick1"}
    # As many kept from each chain, a layer over the half-space each.
    kept = (8_000 - 2_000) // SAVE_EVERY
    assert kept_models.shear_velocities.shape == (3 * kept, 2)
    assert kept_models.interface_depths.shape == (3 * kept, 1)
    assert kept_models.noise_factors.shape == kept_models.misfits.shape == (3 * kept,)
    assert isinstance(result.prior, FixedLayers)


def test_an_inversions_columns_hold_no_densities(linear_acquisition: LinearAcquisition) -> None:
    # A curve tells the layers' densities' ratios at most, the inversion takes them equal: its
    # columns hold none, none made up.
    result = _invert(linear_acquisition, FIXED, Sampling(iteration_count=3_000, chain_count=2))

    columns = (
        result.best,
        result.smooth_best,
        result.median,
        result.smooth_median,
        result.ensemble,
    )
    assert all(column.densities is None for column in columns)


def test_the_data_choose_the_layers(linear_acquisition: LinearAcquisition) -> None:
    result = _invert(
        linear_acquisition,
        FreeLayers(),
        Sampling(iteration_count=12_000, chain_count=2),
        chain_jobs=2,
    )

    kept_models = result.kept_models
    at = np.array([1.5, 3.0, 6.0])
    median = np.median(kept_models.at(at), axis=0)
    assert np.all(np.abs(np.log(median / _truth(at))) < 0.15)
    # A few layers at most: two do.
    assert float(np.median(kept_models.layer_counts)) <= 4
    # The bounds left out, found from the picks.
    free = result.prior
    assert isinstance(free, FreeLayers)
    wavelengths = _picked(linear_acquisition).velocities / FREQUENCIES
    assert free.max_depth == round(float(wavelengths.max()) / 2, 2)
    assert free.min_shear_velocity is not None and free.max_shear_velocity is not None
    assert 0 < free.min_shear_velocity < free.max_shear_velocity
    assert len(result.acceptance_rates) == 2
    # How the chains moved: each move's step after the burn-in and its acceptance, and the
    # exchanges between tempered copies (the chains' medians).
    assert set(result.steps) == {"interface", "vs", "noise", "shift", "stretch"}
    assert all(step > 0 for step in result.steps.values())
    assert {"birth", "death", "vs", "noise"} <= set(result.move_acceptance_rates)
    assert all(0 <= rate <= 100 for rate in result.move_acceptance_rates.values())
    assert result.exchange_rate is not None and 0 < result.exchange_rate <= 100
    # Two chains of their own, as many kept each.
    first, second = np.split(kept_models.shear_velocities[:, 0], 2)
    assert first.size == second.size > 1 and not np.array_equal(first, second)


@pytest.mark.parametrize("layering", ["free", "fixed"])
def test_the_parts_run_apart_make_the_same_inversion(
    linear_acquisition: LinearAcquisition, layering: str
) -> None:
    # The free layering's chains a part each, the fixed layering's chains one (DREAM's propose
    # from each other's states). Run in any order, as a line's workers run them, their outputs
    # handed back in the parts' order: inversion_mcmc's inversion for the same seed.
    prior = FIXED if layering == "fixed" else FreeLayers()
    sampling = Sampling(iteration_count=3_000, chain_count=3)
    expected = _invert(linear_acquisition, prior, sampling)
    parts = inversion_parts(
        [_picked(linear_acquisition)],
        position=linear_acquisition.mid_position,
        prior=prior,
        sampling=sampling,
        seed=1,
    )
    ran = {index: parts.parts[index]() for index in reversed(range(len(parts.parts)))}
    result = inversion_result(parts, [ran[index] for index in range(len(ran))])

    assert len(parts.parts) == (3 if layering == "free" else 1)
    assert result.model_dump_json() == expected.model_dump_json()
    # A part's cost, the forward models it computes: its curve's points at each iteration of
    # each tempered copy of its chain, or of each chain DREAM runs together.
    copies = TEMPERATURE_COUNT if layering == "free" else 3
    assert parts.cost == 3_000 * copies * FREQUENCIES.size
    with pytest.raises(ValueError, match="One output for each of the"):
        inversion_result(parts, [ran[0]] * (len(ran) + 1))


def test_a_value_fixed_is_not_sampled(linear_acquisition: LinearAcquisition) -> None:
    layer, half_space = FIXED.layers
    result = _invert(
        linear_acquisition,
        FIXED.replace(layers=(layer, half_space.replace(fixed_shear_velocity=450.0))),
        Sampling(iteration_count=3_000, chain_count=2),
    )

    samples = sampled_values(result.kept_models, result.prior)
    assert np.all(samples["vs2"] == 450.0)
    assert np.ptp(samples["vs1"]) > 0 and np.ptp(samples["thick1"]) > 0
    assert set(result.steps) == {"vs1", "thick1"}


def test_without_data_the_chains_sample_the_prior() -> None:
    # Picks no model can miss (uncertainties of 10^9 m/s), Vs increasing: the number of layers
    # follows the prior's, uniform before the constraints (sorted Vs: 1/k!; layers thick enough:
    # the gaps' share), which the reversible jumps' acceptance must keep exactly.
    frequencies = np.array([10.0, 20.0, 30.0])
    by_period = np.argsort(1 / frequencies)
    curve = Curve(
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        periods=(1 / frequencies)[by_period],
        velocities=np.full(3, 300.0),
        velocity_stds=np.full(3, 1e9),
        order=np.argsort(by_period),
    )
    space = Space(
        curves=(curve,),
        min_shear_velocity=100.0,
        max_shear_velocity=1_000.0,
        min_depth=1.0,
        max_depth=30.0,
        max_layer_count=4,
        min_shear_velocity_ratio=1.0,
        compressional_to_shear_ratio=1.77,
    )
    settings = Settings(
        iteration_count=60_000,
        burn_in_count=5_000,
        save_every=10,
        temperature_count=1,
        max_temperature=1.0,
    )
    chain = run_chain(space, settings, seed=5)

    span, gap = math.log(30.0), math.log(1 + MIN_THICKNESS_RATIO)
    expected = np.array(
        [((span - max(0, k - 2) * gap) / span) ** (k - 1) / math.factorial(k) for k in range(1, 5)]
    )
    shares = np.bincount(chain.layer_counts, minlength=5)[1:] / chain.layer_counts.size
    assert np.allclose(shares, expected / expected.sum(), atol=0.04)


def test_a_dense_curve_is_inverted_on_fewer_points(linear_acquisition: LinearAcquisition) -> None:
    # 90 picks: averaged by bands of wavelength, their uncertainties kept (errors that go
    # together do not average out).
    picked = _picked(linear_acquisition, point_count=90)
    (curve,) = curves_of([picked])

    assert curve.velocities.size <= MAX_POINTS
    assert np.all(np.diff(curve.periods) > 0)
    assert picked.velocity_stds is not None
    assert float(curve.velocity_stds.mean()) == pytest.approx(
        float(np.mean(picked.velocity_stds)), rel=0.1
    )
    # Every pick, in the picked order, when asked.
    (whole,) = curves_of([picked], max_points=None)
    assert np.allclose(whole.velocities[whole.order], picked.velocities)


def test_a_seeded_result_holds_its_models_curves_and_the_spreads_written_before(
    linear_acquisition: LinearAcquisition,
) -> None:
    result = _invert(
        linear_acquisition, FreeLayers(), Sampling(iteration_count=3_000, chain_count=2)
    )

    (observed,) = result.observed_curves
    assert observed.model_dump_json() == _picked(linear_acquisition).model_dump_json()
    # Each model's curve at the observed frequencies.
    for name in MODEL_NAMES:
        (predicted,) = result.predicted_curves[name]
        assert (predicted.wave_type, predicted.velocity_type, predicted.mode) == (
            "rayleigh",
            "phase",
            0,
        )
        np.testing.assert_array_equal(predicted.frequencies, observed.frequencies)
    (spread,) = result.dispersion_spreads
    written = np.loadtxt(
        DATA / "dispersion_spread_reference.csv", delimiter=",", skiprows=1, usecols=(3, 4, 5, 6)
    )
    np.testing.assert_allclose(
        np.column_stack(
            (
                spread.frequencies,
                spread.low_velocities,
                spread.median_velocities,
                spread.high_velocities,
            )
        ),
        written,
        rtol=1e-5,
    )
    shear_velocities = result.shear_velocity_spread
    written = np.loadtxt(DATA / "shear_velocity_spread_reference.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(
        np.column_stack(
            (
                shear_velocities.depths,
                shear_velocities.low_shear_velocities,
                shear_velocities.median_shear_velocities,
                shear_velocities.high_shear_velocities,
            )
        ),
        written,
        rtol=1e-5,
    )
