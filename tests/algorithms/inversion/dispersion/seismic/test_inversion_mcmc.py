"""The seismic inversion's samplers on curves with a known answer: the layers given (DREAM) and
the layers chosen by the data (reversible jump), the prior they sample without data, and the
ratio they warn of."""

import math
import tracemalloc
import warnings

import numpy as np
import pytest
import sigpipe_core
from data_folder import DATA
from layered_grounds import ratio_column

from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.inversion.dispersion.seismic.curves import (
    MAX_POINT_COUNT,
    NOISE_BOUNDS,
    Curve,
    core_curves,
    curves_of,
)
from sigpipe.algorithms.inversion.dispersion.seismic.mcmc import (
    TEMPERATURE_COUNT,
    _layered,  # pyright: ignore[reportPrivateUsage]
    inversion_mcmc,
    inversion_parts,
    inversion_result,
)
from sigpipe.algorithms.inversion.dispersion.seismic.posterior import sampled_values
from sigpipe.algorithms.inversion.dispersion.seismic.transdimensional import (
    MIN_THICKNESS_RATIO,
    STEPPED_PARAMETERS,
    Settings,
    Space,
    run_chain,
    whole_range_moves,
)
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.inversion.inversion import (
    MODEL_DEPTH_STEP_M,
    MODEL_NAMES,
    SAVE_EVERY,
    AnyPrior,
    FixedLayers,
    FreeLayers,
    InversionResult,
    KeptModels,
    LayerPrior,
    Sampling,
)

# The spreads the CSV writers gave, before an inversion's result became one HDF5 file, on the
# seeded inversion test_a_seeded_result_holds_its_models_curves_and_the_spreads_written_before
# runs, to their 6 significant digits.
# A soft layer over a stiffer one, and its mode 0 from 10 to 40 Hz with 2 % noise.
TRUTH_THICKNESS_M, TRUTH_VS = 4.0, (200.0, 450.0)
FREQUENCIES_HZ = np.geomspace(10.0, 40.0, 16)


def _truth(depths_m: np.ndarray) -> np.ndarray:
    return np.where(depths_m < TRUTH_THICKNESS_M, TRUTH_VS[0], TRUTH_VS[1])


def _picked(
    acquisition: LinearAcquisition, point_count: int = FREQUENCIES_HZ.size
) -> DispersionCurve:
    frequencies_hz = np.geomspace(10.0, 40.0, point_count)
    truth = ratio_column(
        (TRUTH_THICKNESS_M, 1_000.0), TRUTH_VS, 1.77, position=acquisition.mid_position_m
    )
    (clean,) = mode_velocities(
        truth, frequencies_hz, wave_type="rayleigh", velocity_type="phase", mode_count=1
    )
    noisy = clean * (1 + 0.02 * np.random.default_rng(3).standard_normal(point_count))
    return DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=noisy,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=acquisition,
        position=acquisition.mid_position_m,
        velocity_stds_m_per_s=0.25 * noisy,  # as wide as an array's resolving power makes them
    )


def _invert(
    acquisition: LinearAcquisition,
    prior: AnyPrior,
    sampling: Sampling,
    chain_jobs: int = 1,
) -> InversionResult:
    return inversion_mcmc(
        [_picked(acquisition)],
        position=acquisition.mid_position_m,
        prior=prior,
        sampling=sampling,
        chain_jobs=chain_jobs,
        seed=1,
    )


# Two layers given, each Vs 100 to 1,000 m/s, the top one 1 to 10 m thick.
FIXED = FixedLayers(layers=(LayerPrior(), LayerPrior(min_thickness_m=None, max_thickness_m=None)))


def test_chain_jobs_are_one_at_least(linear_acquisition: LinearAcquisition) -> None:
    with pytest.raises(ValueError, match="chain_jobs must be at least 1"):
        inversion_mcmc(
            [_picked(linear_acquisition)],
            position=linear_acquisition.mid_position_m,
            chain_jobs=0,
        )


@pytest.mark.parametrize("velocity_stds_m_per_s", [None, 0.0, np.nan])
def test_a_curve_without_uncertainties_is_refused_saying_how_to_give_them(
    linear_acquisition: LinearAcquisition, velocity_stds_m_per_s: float | None
) -> None:
    # Each pick weighs by its own uncertainty: none (a group curve, one made by code), or one not
    # above 0, is no weight to make up.
    picked = _picked(linear_acquisition)
    stds = (
        None
        if velocity_stds_m_per_s is None
        else np.full(picked.frequencies_hz.size, velocity_stds_m_per_s)
    )
    with pytest.raises(ValueError, match=r"velocity_stds_m_per_s.*lorentzian_uncertainty"):
        inversion_mcmc(
            [picked.replace(velocity_stds_m_per_s=stds)],
            position=linear_acquisition.mid_position_m,
            sampling=Sampling(iteration_count=1_000, chain_count=2),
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

    assert not np.array_equal(chosen.kept_models.rms_m_per_s, checked.kept_models.rms_m_per_s)
    median = chosen.models["median"]
    assert np.allclose(
        median.compressional_velocities_m_per_s / median.shear_velocities_m_per_s, 3.0
    )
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
    assert set(samples) == {
        "shear_velocity_m_per_s_of_layer_1",
        "shear_velocity_m_per_s_of_layer_2",
        "thickness_m_of_layer_1",
        "noise_factor",
    }
    assert NOISE_BOUNDS[0] <= float(np.median(samples["noise_factor"])) < 0.4
    assert len(result.acceptance_fractions) == 3 and set(result.step_sizes) == {
        "shear_velocity_m_per_s_of_layer_1",
        "shear_velocity_m_per_s_of_layer_2",
        "thickness_m_of_layer_1",
    }
    # As many kept from each chain, a layer over the half-space each.
    kept = (8_000 - 2_000) // SAVE_EVERY
    assert kept_models.shear_velocities_m_per_s.shape == (3 * kept, 2)
    assert kept_models.interface_depths_m.shape == (3 * kept, 1)
    assert kept_models.noise_factors.shape == kept_models.rms_m_per_s.shape == (3 * kept,)
    assert isinstance(result.prior, FixedLayers)


def test_an_inversions_columns_hold_no_densities(linear_acquisition: LinearAcquisition) -> None:
    # A curve tells the layers' densities' ratios at most, the inversion takes them equal: its
    # columns hold none, none made up.
    result = _invert(linear_acquisition, FIXED, Sampling(iteration_count=3_000, chain_count=2))

    columns = (
        result.models["best"],
        result.models["smooth_best"],
        result.models["median"],
        result.models["smooth_median"],
        result.models["ensemble"],
    )
    assert all(column.densities_kg_per_m3 is None for column in columns)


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
    wavelengths_m = _picked(linear_acquisition).velocities_m_per_s / FREQUENCIES_HZ
    assert free.max_depth_m == round(float(wavelengths_m.max()) / 2, 2)
    assert (
        free.min_shear_velocity_m_per_s is not None and free.max_shear_velocity_m_per_s is not None
    )
    assert 0 < free.min_shear_velocity_m_per_s < free.max_shear_velocity_m_per_s
    assert len(result.acceptance_fractions) == 2
    # How the chains moved: each move's step after the burn-in and its acceptance, and the
    # exchanges between tempered copies (the chains' medians).
    # Each move by its label in full: a layer's shear velocity, the noise factor.
    assert set(result.step_sizes) == {
        "interface",
        "shear_velocity",
        "noise_factor",
        "shift",
        "stretch",
    }
    assert all(step > 0 for step in result.step_sizes.values())
    # Each move's parameter known: whether its step spans that parameter's whole range is told.
    assert set(result.step_sizes) <= set(STEPPED_PARAMETERS)
    assert set(result.move_acceptance_fractions) == {
        "birth",
        "death",
        "interface",
        "relocate",
        "shear_velocity",
        "noise_factor",
        "shift",
        "stretch",
    }
    assert all(0 <= fraction <= 1 for fraction in result.move_acceptance_fractions.values())
    assert result.exchange_fraction is not None and 0 < result.exchange_fraction <= 1
    # Two chains of their own, as many kept each.
    first, second = np.split(kept_models.shear_velocities_m_per_s[:, 0], 2)
    assert first.size == second.size > 1 and not np.array_equal(first, second)


@pytest.mark.parametrize("layering", ["free", "fixed"])
def test_the_parts_run_apart_make_the_same_inversion(
    linear_acquisition: LinearAcquisition, layering: str
) -> None:
    # The free layering's chains a part each, the fixed layering's chains one (DREAM's propose
    # from each other's states). Run in any order, as a profile's workers run them, their outputs
    # handed back in the parts' order: inversion_mcmc's inversion for the same seed.
    prior = FIXED if layering == "fixed" else FreeLayers()
    sampling = Sampling(iteration_count=3_000, chain_count=3)
    expected = _invert(linear_acquisition, prior, sampling)
    parts = inversion_parts(
        [_picked(linear_acquisition)],
        position=linear_acquisition.mid_position_m,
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
    assert parts.cost == 3_000 * copies * FREQUENCIES_HZ.size
    with pytest.raises(ValueError, match="There must be one output for each of the"):
        inversion_result(parts, [ran[0]] * (len(ran) + 1))


def test_a_deep_windows_kept_models_are_read_a_block_at_a_time(
    linear_acquisition: LinearAcquisition, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The kept models' Vs on the 1 cm grid, models x depths, under a deep bottom: picks 2.5 km
    # long put a profile's at 1.8 km, 5_000 models on 180_000 cells, GBs read whole, which ran six
    # workers out of memory. Here 120 models on a 100 m bottom's 10_000 cells: read
    # MAX_READ_VALUE_COUNT values at a time, the inversion read whole, never holding one
    # models x depths array.
    read_count = "sigpipe.algorithms.inversion.dispersion.seismic.posterior.MAX_READ_VALUE_COUNT"
    parts = inversion_parts(
        [_picked(linear_acquisition)],
        position=linear_acquisition.mid_position_m,
        prior=FreeLayers(max_depth_m=80.0),
        sampling=Sampling(iteration_count=12_000, chain_count=2),
        seed=1,
    )
    ran = [part() for part in parts.parts]
    monkeypatch.setattr(read_count, 10**12)
    whole = inversion_result(parts, ran)
    model_count = whole.kept_models.rms_m_per_s.size
    cell_count = round(whole.prior.bottom_depth_m / MODEL_DEPTH_STEP_M)
    monkeypatch.setattr(read_count, 1_000)

    tracemalloc.start()
    in_blocks = inversion_result(parts, ran)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert (model_count, cell_count) == (120, 10_000)
    assert in_blocks.model_dump_json() == whole.model_dump_json()
    assert peak_bytes < model_count * cell_count * np.dtype(float).itemsize


def test_a_value_fixed_is_not_sampled(linear_acquisition: LinearAcquisition) -> None:
    layer, half_space = FIXED.layers
    result = _invert(
        linear_acquisition,
        FIXED.replace(layers=(layer, half_space.replace(fixed_shear_velocity_m_per_s=450.0))),
        Sampling(iteration_count=3_000, chain_count=2),
    )

    samples = sampled_values(result.kept_models, result.prior)
    assert np.all(samples["shear_velocity_m_per_s_of_layer_2"] == 450.0)
    assert (
        np.ptp(samples["shear_velocity_m_per_s_of_layer_1"]) > 0
        and np.ptp(samples["thickness_m_of_layer_1"]) > 0
    )
    assert set(result.step_sizes) == {"shear_velocity_m_per_s_of_layer_1", "thickness_m_of_layer_1"}


def test_a_layer_thinner_than_the_spreads_grid_takes_the_models_spread_at_its_middle() -> None:
    # Two kept models; the first's middle layer, 2.000 to 2.004 m, holds no depth of the 1 cm grid
    # (1.995 and 2.005 m about it): its spread is the models' Vs spread at its middle, 2.002 m
    # (300 and 320 m/s there), measured as the others' are, never 0.
    kept_models = KeptModels(
        interface_depths_m=np.array([[2.0, 2.004], [1.9, 2.5]]),
        shear_velocities_m_per_s=np.array([[200.0, 300.0, 500.0], [210.0, 320.0, 520.0]]),
        noise_factors=np.ones(2),
        rms_m_per_s=np.ones(2),
        chain_count=1,
    )
    grid_m = (np.arange(400) + 0.5) * MODEL_DEPTH_STEP_M  # 4 m, as an inversion's
    spread_m_per_s = np.std(kept_models.at(grid_m), axis=0)

    model = _layered(
        *kept_models.layers(0),
        kept_models,
        spread_m_per_s,
        grid_m,
        4.0,
        1.77,
        Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )

    assert model.shear_velocity_stds_m_per_s is not None
    assert model.shear_velocity_stds_m_per_s[1] == pytest.approx(10.0)
    # the other layers' the mean over their depths, as before
    assert model.shear_velocity_stds_m_per_s[0] == pytest.approx(
        np.mean(spread_m_per_s[grid_m < 2.0])
    )


def test_without_data_the_chains_sample_the_prior() -> None:
    # Picks no model can miss (uncertainties of 10^9 m/s), Vs increasing: the number of layers
    # follows the prior's, uniform before the constraints (sorted Vs: 1/k!; layers thick enough:
    # the gaps' fraction), which the reversible jumps' acceptance must keep exactly.
    frequencies_hz = np.array([10.0, 20.0, 30.0])
    by_period = np.argsort(1 / frequencies_hz)
    curve = Curve(
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        periods_s=(1 / frequencies_hz)[by_period],
        velocities_m_per_s=np.full(3, 300.0),
        velocity_stds_m_per_s=np.full(3, 1e9),
        order=np.argsort(by_period),
    )
    space = Space(
        curves=(curve,),
        min_shear_velocity_m_per_s=100.0,
        max_shear_velocity_m_per_s=1_000.0,
        min_depth_m=1.0,
        max_depth_m=30.0,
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
    fractions = np.bincount(chain.layer_counts, minlength=5)[1:] / chain.layer_counts.size
    assert np.allclose(fractions, expected / expected.sum(), atol=0.04)


def test_a_dense_curve_is_inverted_on_fewer_points(linear_acquisition: LinearAcquisition) -> None:
    # 90 picks: averaged by bands of wavelength, their uncertainties kept (errors that go
    # together do not average out).
    picked = _picked(linear_acquisition, point_count=90)
    (curve,) = curves_of([picked])

    assert curve.velocities_m_per_s.size <= MAX_POINT_COUNT
    assert np.all(np.diff(curve.periods_s) > 0)
    assert picked.velocity_stds_m_per_s is not None
    assert float(curve.velocity_stds_m_per_s.mean()) == pytest.approx(
        float(np.mean(picked.velocity_stds_m_per_s)), rel=0.1
    )
    # Every pick, in the picked order, when asked.
    (whole,) = curves_of([picked], max_point_count=None)
    assert np.allclose(whole.velocities_m_per_s[whole.order], picked.velocities_m_per_s)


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
        np.testing.assert_array_equal(predicted.frequencies_hz, observed.frequencies_hz)
    (spread,) = result.dispersion_spreads
    written = np.loadtxt(
        DATA / "dispersion_spread_reference.csv", delimiter=",", skiprows=1, usecols=(3, 4, 5, 6)
    )
    np.testing.assert_allclose(
        np.column_stack(
            (
                spread.frequencies_hz,
                spread.low_velocities_m_per_s,
                spread.median_velocities_m_per_s,
                spread.high_velocities_m_per_s,
            )
        ),
        written,
        rtol=1e-5,
    )
    shear_velocities_m_per_s = result.shear_velocity_spread
    written = np.loadtxt(DATA / "shear_velocity_spread_reference.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(
        np.column_stack(
            (
                shear_velocities_m_per_s.depths_m,
                shear_velocities_m_per_s.low_shear_velocities_m_per_s,
                shear_velocities_m_per_s.median_shear_velocities_m_per_s,
                shear_velocities_m_per_s.high_shear_velocities_m_per_s,
            )
        ),
        written,
        rtol=1e-5,
    )


def test_the_best_and_median_models_curves_are_the_samplers_own(
    linear_acquisition: LinearAcquisition,
) -> None:
    # Two of the models kept, their curves found as the samplers found theirs (sigpipe-core's
    # located roots), bit for bit: the chi-square of each is the one its chain found.
    result = _invert(linear_acquisition, FIXED, Sampling(iteration_count=3_000, chain_count=2))

    (curve,) = curves_of(result.observed_curves, max_point_count=None)
    for model, (predicted,) in (
        (result.models["best"], result.predicted_curves["best"]),
        (result.models["median"], result.predicted_curves["median"]),
    ):
        samplers = sigpipe_core.predicted_velocities(
            core_curves([curve]),
            model.thicknesses_m,
            model.shear_velocities_m_per_s,
            result.prior.compressional_to_shear_ratio,
        )
        assert samplers is not None
        np.testing.assert_array_equal(predicted.velocities_m_per_s, samplers[0][curve.order])


def test_a_step_past_its_parameter_s_whole_range_is_said_so() -> None:
    # Vs 100 to 1 000 m/s (ln 10, 2.3), interfaces 1 to 30 m (ln 30, 3.4), the noise factor
    # 1/3 to 1 (ln 3, 1.1): steps in the logarithm of the value. Past its range, a move's draws
    # are as good as uniform in it, its step no fraction of the value.
    prior = FreeLayers(
        min_shear_velocity_m_per_s=100.0,
        max_shear_velocity_m_per_s=1_000.0,
        min_depth_m=1.0,
        max_depth_m=30.0,
    )
    steps = {
        "noise_factor": 82.9,
        "shear_velocity": 0.2,
        "shift": 2.4,
        "interface": 0.5,
        "stretch": 0.3,
    }

    assert whole_range_moves(prior, steps) == ("noise_factor", "shift")
    # A range not known (the bounds found from the picks, not yet): no step spans it.
    assert whole_range_moves(FreeLayers(), steps) == ("noise_factor",)
