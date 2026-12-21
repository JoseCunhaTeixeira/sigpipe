"""What G5 measures of an inversion, each measure on inputs with a known answer: chains that agree
or not, samples piled at a bound, the depth informed read from the kept models' band, fits by
band."""

import tracemalloc

import numpy as np
import pytest
from layered_grounds import ratio_column

from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.inversion.dispersion.seismic.posterior import shear_velocity_spread
from sigpipe.algorithms.measures.model import (
    bound_fractions,
    effective_sample_size,
    fit_by_band,
    informed_depth,
    interface_fractions,
    lag1_autocorrelation,
    mode_checks,
    report_depths,
    shear_velocities_at,
    split_rhat,
)
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.inversion.inversion import FixedLayers, KeptModels, LayerPrior

RNG = np.random.default_rng(7)
# A layer 1 to 5 m thick over the half-space, each Vs 100 to 500 m/s.
PRIOR = FixedLayers(
    layers=(
        LayerPrior(max_shear_velocity_m_per_s=500.0, max_thickness_m=5.0),
        LayerPrior(max_shear_velocity_m_per_s=500.0, min_thickness_m=None, max_thickness_m=None),
    )
)


def _informed(
    samples: dict[str, np.ndarray], max_uncertainty: float = 0.25, prior: FixedLayers = PRIOR
) -> float | None:
    """The depth informed of two-layer samples, read from their relative uncertainty U(z)."""
    profiles = _profiles(samples)
    return informed_depth(
        shear_velocity_spread(profiles, prior.bottom_depth_m), profiles, max_uncertainty
    )


def _kept(interface_depths_m: np.ndarray, shear_velocities_m_per_s: np.ndarray) -> KeptModels:
    """Models kept by one chain, their noise factors and RMS of no matter here."""
    count = shear_velocities_m_per_s.shape[0]
    return KeptModels(
        interface_depths_m=interface_depths_m,
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        noise_factors=np.ones(count),
        rms_m_per_s=np.ones(count),
        chain_count=1,
    )


def _profiles(samples: dict[str, np.ndarray]) -> KeptModels:
    """Two-layer samples, as the samplers keep them."""
    return _kept(
        samples["thickness_m_of_layer_1"][:, None],
        np.column_stack(
            [
                samples["shear_velocity_m_per_s_of_layer_1"],
                samples["shear_velocity_m_per_s_of_layer_2"],
            ]
        ),
    )


def _curve(
    velocities_m_per_s: np.ndarray, frequencies_hz: np.ndarray, errors: np.ndarray | None = None
) -> DispersionCurve:
    return DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=None,
        position=None,
        velocity_stds_m_per_s=errors,
    )


def test_chains_sampling_the_same_distribution_agree() -> None:
    chains = RNG.normal(200.0, 10.0, size=(5, 600))

    rhat = split_rhat(chains)
    assert rhat is not None and rhat < 1.01


def test_chains_stuck_apart_do_not() -> None:
    chains = RNG.normal(200.0, 10.0, size=(5, 600)) + np.arange(5)[:, None] * 30.0

    rhat = split_rhat(chains)
    assert rhat is not None and rhat > 2.0


def test_a_chain_drifting_within_itself_is_caught_by_the_split() -> None:
    # Each chain climbs from 150 to 250: its two halves disagree, though all chains agree.
    chains = np.tile(np.linspace(150.0, 250.0, 600), (5, 1)) + RNG.normal(0.0, 5.0, (5, 600))

    rhat = split_rhat(chains)
    assert rhat is not None and rhat > 1.5


def test_too_few_samples_or_no_spread_say_what_they_can() -> None:
    assert split_rhat(RNG.normal(size=(5, 3))) is None
    assert split_rhat(np.full((5, 10), 200.0)) == 1.0


def test_chains_that_never_moved_are_told_whatever_their_means_rounding() -> None:
    # Held at 0.1, a chain's variance is its mean's rounding, near 1e-33, never 0.
    held = np.full((4, 100), 0.1)
    assert split_rhat(held) == 1.0
    assert lag1_autocorrelation(held) is None
    # Held at two values: not measurable, no R-hat of 2e15.
    assert split_rhat(np.concatenate([held[:2], np.full((2, 100), 0.7)])) is None


def test_a_flat_posterior_puts_its_fraction_at_each_bound() -> None:
    samples = {
        "shear_velocity_m_per_s_of_layer_1": RNG.uniform(100.0, 500.0, 20_000),
        "shear_velocity_m_per_s_of_layer_2": RNG.uniform(100.0, 500.0, 20_000),
        "thickness_m_of_layer_1": RNG.uniform(1.0, 5.0, 20_000),
    }

    fractions = bound_fractions(samples, PRIOR, 0.02)
    assert len(fractions) == 6
    assert all(fraction.fraction == pytest.approx(0.02, abs=0.005) for fraction in fractions)


def test_a_posterior_piled_at_a_bound_is_found_first() -> None:
    samples = {
        "shear_velocity_m_per_s_of_layer_1": RNG.normal(250.0, 10.0, 3_000),
        # The half-space wants to be slower than the prior allows.
        "shear_velocity_m_per_s_of_layer_2": np.clip(RNG.normal(90.0, 20.0, 3_000), 100.0, 500.0),
        "thickness_m_of_layer_1": RNG.normal(3.0, 0.2, 3_000),
    }

    first = bound_fractions(samples, PRIOR, 0.02)[0]
    assert (first.parameter, first.bound, first.value) == (
        "shear_velocity_m_per_s_of_layer_2",
        "min",
        100.0,
    )
    assert first.fraction > 0.5


def test_the_informed_depth_ends_where_the_data_stop_informing_vs() -> None:
    # A well-resolved layer of 3 m over a half-space the data say nothing about.
    samples = {
        "shear_velocity_m_per_s_of_layer_1": RNG.normal(250.0, 5.0, 3_000),
        "thickness_m_of_layer_1": RNG.normal(3.0, 0.05, 3_000),
        "shear_velocity_m_per_s_of_layer_2": RNG.uniform(100.0, 500.0, 3_000),
    }

    depth_m = _informed(samples)
    assert depth_m is not None and 2.8 <= depth_m <= 3.1


def test_a_thin_top_layer_the_data_cannot_resolve_does_not_end_the_informed_depth() -> None:
    # The top 0.5 to 1 m spans the prior; the layer below it is well resolved down to 3 m.
    samples = {
        "shear_velocity_m_per_s_of_layer_1": RNG.uniform(100.0, 500.0, 3_000),
        "thickness_m_of_layer_1": RNG.uniform(1.0, 1.05, 3_000),
        "shear_velocity_m_per_s_of_layer_2": RNG.normal(250.0, 5.0, 3_000),
    }
    layer, half_space = PRIOR.layers
    prior = PRIOR.replace(layers=(layer.replace(max_thickness_m=1.05), half_space))

    # Informed below the top layer, to the models' bottom.
    assert _informed(samples, prior=prior) is None
    # Nothing informed at all: 0.
    samples["shear_velocity_m_per_s_of_layer_2"] = RNG.uniform(100.0, 500.0, 3_000)
    assert _informed(samples, prior=prior) == 0.0


def test_a_model_informed_to_its_bottom_has_none_for_its_informed_depth() -> None:
    samples = {
        "shear_velocity_m_per_s_of_layer_1": RNG.normal(250.0, 5.0, 3_000),
        "thickness_m_of_layer_1": RNG.normal(3.0, 0.05, 3_000),
        "shear_velocity_m_per_s_of_layer_2": RNG.normal(350.0, 5.0, 3_000),
    }

    assert _informed(samples) is None


def test_an_interface_the_models_place_at_depths_apart_does_not_end_the_depth_informed() -> None:
    # A layer over a half-space they agree on, the interface between them anywhere from 2 to
    # 4 m: U is high there only because each model's Vs is the layer's or the half-space's.
    samples = {
        "shear_velocity_m_per_s_of_layer_1": RNG.normal(250.0, 5.0, 3_000),
        "thickness_m_of_layer_1": RNG.uniform(2.0, 4.0, 3_000),
        "shear_velocity_m_per_s_of_layer_2": RNG.normal(800.0, 20.0, 3_000),
    }

    assert _informed(samples) is None


def test_a_layer_the_models_disagree_on_ends_the_depth_informed_though_they_agree_below() -> None:
    # Sharp interfaces at 3 and 6 m around a layer whose Vs they leave anywhere, slower than the
    # layers either side or between them, over a half-space they agree on: its interfaces do not
    # explain the stretch where U is high.
    for middle in (RNG.uniform(100.0, 500.0, 3_000), RNG.uniform(250.0, 800.0, 3_000)):
        profiles = _kept(
            np.column_stack([RNG.normal(3.0, 0.05, 3_000), RNG.normal(6.0, 0.05, 3_000)]),
            np.column_stack(
                [RNG.normal(250.0, 5.0, 3_000), middle, RNG.normal(800.0, 20.0, 3_000)]
            ),
        )

        depth_m = informed_depth(shear_velocity_spread(profiles, 10.0), profiles, 0.25)
        assert depth_m is not None and 2.9 <= depth_m <= 3.05


def test_a_long_stretch_is_read_a_block_of_depths_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Stretches where U is high, 3 m (a layer the models disagree on, ending the depth informed)
    # and 6 m long (an interface they place anywhere from 2 to 8 m, not ending it): their models'
    # Vs read MAX_READ_VALUE_COUNT values at a time, the depths read whole, never holding the
    # longest stretch's 3_000 models x 120 depths.
    read_count = "sigpipe.algorithms.inversion.dispersion.seismic.posterior.MAX_READ_VALUE_COUNT"
    disagreeing = _kept(
        np.column_stack([RNG.normal(3.0, 0.05, 3_000), RNG.normal(6.0, 0.05, 3_000)]),
        np.column_stack(
            [
                RNG.normal(250.0, 5.0, 3_000),
                RNG.uniform(100.0, 500.0, 3_000),
                RNG.normal(800.0, 20.0, 3_000),
            ]
        ),
    )
    anywhere = _profiles(
        {
            "shear_velocity_m_per_s_of_layer_1": RNG.normal(250.0, 5.0, 3_000),
            "thickness_m_of_layer_1": RNG.uniform(2.0, 8.0, 3_000),
            "shear_velocity_m_per_s_of_layer_2": RNG.normal(800.0, 20.0, 3_000),
        }
    )
    spreads = [shear_velocity_spread(profiles, 10.0) for profiles in (disagreeing, anywhere)]
    monkeypatch.setattr(read_count, 10**12)
    whole = [
        informed_depth(spread, profiles, 0.25)
        for spread, profiles in zip(spreads, (disagreeing, anywhere), strict=True)
    ]
    monkeypatch.setattr(read_count, 1_000)

    tracemalloc.start()
    in_blocks = [
        informed_depth(spread, profiles, 0.25)
        for spread, profiles in zip(spreads, (disagreeing, anywhere), strict=True)
    ]
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert whole[0] is not None and 2.9 <= whole[0] <= 3.05 and whole[1] is None
    assert in_blocks == whole
    assert peak_bytes < 3_000 * 120 * np.dtype(float).itemsize


def test_a_layer_whose_vs_is_the_one_above_to_rounding_is_explained_by_an_interface() -> None:
    # 250 m/s down to 2 m; under it, a fifth of the models at 800 m/s, the others at 250 m/s a
    # rounding faster down to 4 m, then 800 m/s: each model's Vs is its own above or below.
    count = 3_000
    profiles = _kept(
        np.column_stack([np.full(count, 2.0), np.where(np.arange(count) < count // 5, 2.0, 4.0)]),
        np.column_stack(
            [
                np.full(count, 250.0),
                np.full(count, np.nextafter(250.0, 300.0)),
                np.full(count, 800.0),
            ]
        ),
    )

    assert informed_depth(shear_velocity_spread(profiles, 10.0), profiles, 0.25) is None


def test_an_interface_the_models_place_alike_does_not_end_the_depth_informed() -> None:
    # A sharp contrast at 3 m give or take 5 cm: the band is wide over those centimetres only.
    samples = {
        "shear_velocity_m_per_s_of_layer_1": RNG.normal(250.0, 5.0, 3_000),
        "thickness_m_of_layer_1": RNG.normal(3.0, 0.05, 3_000),
        "shear_velocity_m_per_s_of_layer_2": RNG.normal(800.0, 20.0, 3_000),
    }

    assert _informed(samples) is None


def test_the_limit_sets_how_uncertain_a_vs_still_informs() -> None:
    # A half-space whose U(z) = (P90 - P10) / (2 P50) is about 14 %.
    samples = {
        "shear_velocity_m_per_s_of_layer_1": RNG.normal(250.0, 5.0, 3_000),
        "thickness_m_of_layer_1": RNG.normal(3.0, 0.05, 3_000),
        "shear_velocity_m_per_s_of_layer_2": RNG.normal(400.0, 45.0, 3_000),
    }

    assert _informed(samples, max_uncertainty=0.25) is None
    depth_m = _informed(samples, max_uncertainty=0.125)
    assert depth_m is not None and 2.8 <= depth_m <= 3.1


def test_the_fit_is_judged_by_band_of_wavelength() -> None:
    frequencies_hz = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    picked = _curve(
        np.array([300.0, 260.0, 240.0, 230.0, 225.0, 220.0]), frequencies_hz, np.full(6, 10.0)
    )
    # The model is right at long wavelengths, 20 m/s too fast at the short ones, and 10 m/s at
    # 5.75 m.
    predicted = _curve(np.array([300.0, 260.0, 240.0, 240.0, 245.0, 240.0]), frequencies_hz)

    fit = fit_by_band("smooth_median", picked, predicted, 3)

    assert fit.missing_point_count == 0
    # Short wavelengths first: 3.67 and 4.5 m, then 5.75 and 8 m, then 13 and 30 m.
    assert [band.normalized_rms for band in fit.bands] == [2.0, 0.707, 0.0]
    assert fit.bands[0].wavelength_band_m == (3.67, 4.5)
    assert fit.bands[0].residual == pytest.approx(0.0825, abs=0.001)  # 20/240 and 20/245
    assert fit.normalized_rms == pytest.approx(np.sqrt((4 + 4 + 1) / 6), abs=0.001)


def test_points_without_a_mode_are_counted_not_fitted() -> None:
    # The model's curve holds the frequencies where its mode exists (a missing one NaN in the
    # curves saved before 2026-12-07): nothing is read off it beyond them.
    frequencies_hz = np.array([10.0, 20.0, 30.0])
    picked = _curve(np.array([300.0, 260.0, 240.0]), frequencies_hz, np.full(3, 10.0))
    for predicted in (
        _curve(np.array([300.0, 260.0]), frequencies_hz[:2]),
        _curve(np.array([300.0, 260.0, np.nan]), frequencies_hz),
    ):
        fit = fit_by_band("median", picked, predicted, 3)
        assert (fit.missing_point_count, fit.normalized_rms) == (1, 0.0)
        assert fit.bands[0].normalized_rms is None  # 240 m/s at 8 m, the shortest wavelength
        assert fit.lowest_missing_frequency_hz == 30.0
    assert fit_by_band("median", picked, None, 3).normalized_rms is None


def test_a_models_frequency_off_by_float_noise_is_the_picked_one() -> None:
    # The model's curve is computed at the picked frequencies: one read back a hair off (a file's
    # round trip, a sum) is still that pick's, within FREQUENCY_MARGIN_FRACTION.
    frequencies_hz = np.array([10.0, 20.0, 30.0])
    picked = _curve(np.array([300.0, 260.0, 240.0]), frequencies_hz, np.full(3, 10.0))
    predicted = _curve(np.array([300.0, 260.0, 240.0]), frequencies_hz * (1 + 1e-15))

    fit = fit_by_band("median", picked, predicted, 3)

    assert (fit.missing_point_count, fit.normalized_rms) == (0, 0.0)


def test_points_without_an_uncertainty_weigh_nothing() -> None:
    # A pick's end point can carry no uncertainty, which would make the whole band's normalized
    # RMS NaN.
    frequencies_hz = np.array([10.0, 20.0, 30.0])
    picked = _curve(np.array([300.0, 260.0, 240.0]), frequencies_hz, np.array([10.0, 10.0, np.nan]))
    predicted = _curve(np.array([310.0, 260.0, 250.0]), frequencies_hz)

    fit = fit_by_band("petro", picked, predicted, 3)

    assert (fit.missing_point_count, fit.normalized_rms) == (
        0,
        pytest.approx(np.sqrt(1 / 2), abs=0.001),
    )
    assert fit.bands[0].normalized_rms is None and fit.bands[0].residual is not None


def test_a_curve_without_uncertainties_has_no_normalized_rms() -> None:
    # Nothing weighs its points (a group curve, one made by code): its fit's normalized RMS, overall
    # and by band, is not known; its residuals are.
    frequencies_hz = np.array([10.0, 20.0, 30.0])
    picked = _curve(np.array([300.0, 260.0, 240.0]), frequencies_hz)
    predicted = _curve(np.array([310.0, 260.0, 250.0]), frequencies_hz)

    fit = fit_by_band("median", picked, predicted, 3)

    assert fit.normalized_rms is None
    assert all(band.normalized_rms is None for band in fit.bands)
    assert all(band.residual is not None for band in fit.bands)


def test_a_curve_without_uncertainties_is_on_no_mode() -> None:
    # Its normalized RMS to each mode is not known: no mode is its best.
    origin = Coordinate(x_m=0.0, y_m=0.0, z_m=0.0)
    model = ratio_column((5.0, 0.0), (180.0, 600.0), 1.77, position=origin)
    frequencies_hz = np.linspace(15.0, 60.0, 10)
    (mode_0,) = mode_velocities(
        model, frequencies_hz, wave_type="rayleigh", velocity_type="phase", mode_count=1
    )

    (check,) = mode_checks(model, [_curve(mode_0, frequencies_hz)])

    assert check.best_mode is None
    assert set(check.normalized_rms_by_mode.values()) == {None}


def test_a_layered_model_is_read_at_depths() -> None:
    # A depth on an interface belongs to the layer below, as in sigpipe's models.
    assert shear_velocities_at((2.0, 1_000.0), (200.0, 400.0), (1.0, 2.0, 3.0)) == (
        200.0,
        400.0,
        400.0,
    )
    # Whatever the sums' rounding: 0.1 + 0.2 sums to 0.30000000000000004.
    assert shear_velocities_at((0.1, 0.2, 1.0), (100.0, 200.0, 300.0), (0.3,)) == (300.0,)


@pytest.mark.parametrize(
    ("longest", "depths_m"),
    [
        ([11.0, 11.0, 10.0], (1.0, 2.0, 3.0, 4.0, 5.0)),
        ([7.0], (1.0, 2.0, 3.0)),
        ([21.0], (2.0, 4.0, 6.0, 8.0, 10.0)),
        ([3.0], (0.5, 1.0, 1.5)),
        ([5.999999999999999], (1.0, 2.0, 3.0)),  # a reach of 3 m, to rounding
        ([], ()),
    ],
)
def test_report_depths_are_round_and_within_reach(
    longest: list[float], depths_m: tuple[float, ...]
) -> None:
    assert report_depths(longest) == depths_m


def test_the_effective_sample_size_counts_independent_samples() -> None:
    rng = np.random.default_rng(3)
    independent = rng.normal(size=(4, 500))
    # Each sample 0.9 times the one before, and noise: about 1/19 of them are independent.
    correlated = np.zeros((4, 500))
    for t in range(1, 500):
        correlated[:, t] = 0.9 * correlated[:, t - 1] + rng.normal(size=4)

    many = effective_sample_size(independent)
    assert many is not None and 1_600 <= many <= 2_400
    few = effective_sample_size(correlated)
    assert few is not None and 50 <= few <= 200
    assert lag1_autocorrelation(correlated) == pytest.approx(0.9, abs=0.05)
    assert abs(lag1_autocorrelation(independent) or 0) < 0.05
    assert effective_sample_size(independent[:, :6]) is None


def test_values_fixed_are_left_out_of_the_measures() -> None:
    prior = FixedLayers(
        layers=(
            LayerPrior(fixed_thickness_m=3.0),
            LayerPrior(
                fixed_shear_velocity_m_per_s=400.0, min_thickness_m=None, max_thickness_m=None
            ),
        )
    )
    samples = {
        "shear_velocity_m_per_s_of_layer_1": np.linspace(150.0, 250.0, 50),
        "shear_velocity_m_per_s_of_layer_2": np.full(50, 400.0),
        "thickness_m_of_layer_1": np.full(50, 3.0),
    }

    # Not sampled: no prior to pile against; the models end under the fixed thickness.
    assert {fraction.parameter for fraction in bound_fractions(samples, prior, 0.02)} == {
        "shear_velocity_m_per_s_of_layer_1"
    }
    assert prior.bottom_depth_m == 4.0
    assert prior.fixed_values() == {
        "shear_velocity_m_per_s_of_layer_2": 400.0,
        "thickness_m_of_layer_1": 3.0,
    }


def test_the_interfaces_are_counted_once_a_model_by_depth() -> None:
    # Four models: interfaces near 3 m in three, one at 8 m, two in one bin in the last.
    depths_m = np.array(
        [[3.1, np.nan], [3.2, 8.0], [2.9, np.nan], [6.1, 6.3]],
    )
    profiles = _kept(depths_m, np.full((4, 3), 300.0))

    fractions = interface_fractions(profiles, bottom_depth_m=10.0, depth_step_m=0.5)

    assert len(fractions) == 20
    assert (fractions[5], fractions[6], fractions[12], fractions[16]) == (0.25, 0.5, 0.25, 0.25)
    assert sum(fractions) == 1.25


def test_an_interface_on_a_bins_top_to_rounding_is_in_that_bin() -> None:
    # 0.7 - 0.4 is 0.29999999999999993 m: on the top of the fourth 0.1 m bin.
    profiles = _kept(np.array([[0.7 - 0.4]]), np.full((1, 2), 300.0))
    assert interface_fractions(profiles, bottom_depth_m=0.5, depth_step_m=0.1) == (
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
    )
    # Models 0.1 + 0.2 (0.30000000000000004) m deep hold three bins and cells, not four.
    assert len(interface_fractions(profiles, bottom_depth_m=0.1 + 0.2, depth_step_m=0.1)) == 3
    assert shear_velocity_spread(profiles, 0.1 + 0.2, 0.1).depths_m.size == 3


def test_a_curve_on_another_mode_of_the_model_is_found_on_it() -> None:
    from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
    from sigpipe.algorithms.measures.model import mode_checks
    from sigpipe.objects.acquisition.acquisition import LinearAcquisition
    from sigpipe.objects.coordinate import Coordinate
    from sigpipe.objects.dispersion.dispersion import DispersionCurve

    origin = Coordinate(x_m=0.0, y_m=0.0, z_m=0.0)
    model = ratio_column((5.0, 10.0, 0.0), (180.0, 350.0, 600.0), 1.77, position=origin)
    frequencies_hz = np.linspace(15.0, 60.0, 25)
    profile = LinearAcquisition(
        source=origin,
        receivers=tuple(Coordinate(x_m=float(k), y_m=0.0, z_m=0.0) for k in range(24)),
    )
    mode_0, mode_1 = mode_velocities(
        model, frequencies_hz, wave_type="rayleigh", velocity_type="phase", mode_count=2
    )
    known = np.isfinite(mode_1)
    # Mode 1's points labelled mode 0, beside a true mode 0.
    curves = [
        DispersionCurve(
            frequencies_hz=frequencies_hz, velocities_m_per_s=mode_0, wave_type="rayleigh",
            velocity_type="phase", mode=0, acquisition=profile, position=profile.mid_position_m, velocity_stds_m_per_s=0.03 * mode_0,
        ),
        DispersionCurve(
            frequencies_hz=frequencies_hz[known], velocities_m_per_s=mode_1[known],
            wave_type="rayleigh", velocity_type="phase", mode=1, acquisition=profile, position=profile.mid_position_m,
            velocity_stds_m_per_s=0.03 * mode_1[known],
        ),
        DispersionCurve(
            frequencies_hz=frequencies_hz[known], velocities_m_per_s=mode_1[known],
            wave_type="rayleigh", velocity_type="phase", mode=2, acquisition=profile, position=profile.mid_position_m,
            velocity_stds_m_per_s=0.03 * mode_1[known],
        ),
    ]  # fmt: skip

    checks = mode_checks(model, curves)

    assert [check.mode for check in checks] == [0, 1, 2]
    assert [check.best_mode for check in checks] == [0, 1, 1]
    assert (
        checks[2].normalized_rms_by_mode[1] is not None
        and checks[2].normalized_rms_by_mode[1] < 0.1
    )
