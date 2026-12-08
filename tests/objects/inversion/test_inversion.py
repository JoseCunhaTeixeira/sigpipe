"""The seismic inversion's prior and sampling: the layers the data choose (FreeLayers) or given
(FixedLayers, of LayerPrior, the half-space last), read back as their kind; the chains' effort
(Sampling)."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

from sigpipe.applications.line.inversion import RESULT_FILE
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, VelocityType, WaveType
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.inversion.inversion import (
    MODEL_NAMES,
    SAVE_EVERY,
    AnyPrior,
    DispersionSpread,
    FixedLayers,
    FreeLayers,
    InversionResult,
    KeptModels,
    LayerPrior,
    Sampling,
    ShearVelocitySpread,
)

HALF_SPACE = LayerPrior(min_thickness=None, max_thickness=None)
ACQUISITION = LinearAcquisition(
    source=Coordinate(x=0.0, y=0.0, z=0.0),
    receivers=tuple(Coordinate(x=float(x), y=0.0, z=0.0) for x in range(1, 5)),
)


def test_a_fixed_layering_ends_with_its_half_space() -> None:
    with pytest.raises(ValidationError, match="half-space"):
        FixedLayers(layers=(LayerPrior(), LayerPrior()))
    with pytest.raises(ValidationError, match="layer 1"):
        FixedLayers(layers=(LayerPrior(min_thickness=None, max_thickness=None), HALF_SPACE))
    with pytest.raises(ValidationError, match="two layers at least"):
        FixedLayers(layers=(HALF_SPACE,))
    # By default, PAC's starting values: a layer over a half-space up to 2,000 m/s.
    layer, half_space = FixedLayers().layers
    assert (layer.max_shear_velocity, layer.max_thickness) == (1_000.0, 10.0)
    assert (half_space.max_shear_velocity, half_space.max_thickness) == (2_000.0, None)


def test_a_layers_bounds_are_ordered() -> None:
    with pytest.raises(ValidationError, match="max_shear_velocity must be greater"):
        LayerPrior(min_shear_velocity=500.0, max_shear_velocity=400.0)
    with pytest.raises(ValidationError, match="max_thickness must be greater"):
        LayerPrior(min_thickness=5.0, max_thickness=2.0)
    with pytest.raises(ValidationError, match="max_depth must be greater"):
        FreeLayers(min_depth=5.0, max_depth=2.0)


def test_nothing_left_to_sample_is_refused() -> None:
    fixed = LayerPrior(fixed_shear_velocity=200.0, fixed_thickness=3.0)
    with pytest.raises(ValidationError, match="nothing is left to sample"):
        FixedLayers(layers=(fixed, HALF_SPACE.replace(fixed_shear_velocity=400.0)))
    # A value fixed is said by its name, as the samplers' values are.
    prior = FixedLayers(layers=(fixed, HALF_SPACE))
    assert prior.fixed_values() == {"vs1": 200.0, "thick1": 3.0}


def test_a_prior_is_read_back_as_its_kind() -> None:
    adapter = TypeAdapter(AnyPrior)
    for prior in (FixedLayers(max_shear_velocity_drop=0.5), FreeLayers(max_depth=12.0)):
        read = adapter.validate_json(prior.model_dump_json())
        assert type(read) is type(prior)
        assert read == prior


def test_free_layers_found_from_the_picks() -> None:
    found = FreeLayers().resolved(np.array([10.0, 40.0]), np.array([400.0, 200.0]))

    assert (found.min_shear_velocity, found.max_shear_velocity) == (100.0, 1_200.0)
    assert (found.min_depth, found.max_depth) == (1.67, 20.0)
    assert found.bottom == 25.0
    with pytest.raises(ValueError, match="resolve"):
        _ = FreeLayers().bottom


def test_the_models_bottom_is_below_the_deepest_interface_allowed() -> None:
    layers = (LayerPrior(max_thickness=4.0), LayerPrior(fixed_thickness=2.5), HALF_SPACE)
    assert FixedLayers(layers=layers).bottom == 4.0 + 2.5 + 1.0


def test_the_ratio_is_chosen_above_the_square_root_of_two() -> None:
    # 1.77 unless chosen, as every run saved before it was a setting ran with; above √2, a
    # positive Poisson's ratio, as an elastic material's (Elastic).
    assert FreeLayers().compressional_to_shear_ratio == 1.77
    with pytest.raises(ValidationError, match=r"greater than 1\.414"):
        FixedLayers(compressional_to_shear_ratio=1.4)
    assert FreeLayers(max_shear_velocity_drop=0.25).min_shear_velocity_ratio == 0.75


def test_the_burn_in_is_a_quarter_unless_given() -> None:
    assert Sampling(iteration_count=2_000).burn_in_count == 500
    assert Sampling(iteration_count=2_000, burn_in_count=100).burn_in_count == 100
    with pytest.raises(ValidationError, match="chain_count"):
        Sampling(chain_count=1)
    with pytest.raises(ValidationError, match=f"by at least {SAVE_EVERY}"):
        Sampling(iteration_count=1_000, burn_in_count=900)


def _kept_models() -> KeptModels:
    """Four models of two chains, chain after chain: two layers, three, a half-space alone, two
    (NaN beyond a model's layers)."""
    return KeptModels(
        interface_depths=np.array([[2.0, np.nan], [1.5, 4.0], [np.nan, np.nan], [3.0, np.nan]]),
        shear_velocities=np.array(
            [
                [150.0, 300.0, np.nan],
                [140.0, 220.0, 400.0],
                [250.0, np.nan, np.nan],
                [160.0, 320.0, np.nan],
            ]
        ),
        noise_factors=np.array([1.0, 1.2, 0.9, 1.1]),
        misfits=np.array([0.5, 0.4, 0.9, 0.6]),
        chain_count=2,
    )


def test_kept_models_by_depth_and_chain() -> None:
    kept = _kept_models()

    np.testing.assert_array_equal(kept.layer_counts, [2, 3, 1, 2])
    depths, shear_velocities = kept.model(1)
    np.testing.assert_array_equal(depths, [1.5, 4.0])
    np.testing.assert_array_equal(shear_velocities, [140.0, 220.0, 400.0])
    # A depth on an interface belongs to the layer below; below the deepest, the half-space.
    np.testing.assert_array_equal(
        kept.at(np.array([1.0, 2.0, 10.0])),
        [
            [150.0, 300.0, 300.0],
            [140.0, 220.0, 400.0],
            [250.0, 250.0, 250.0],
            [160.0, 160.0, 320.0],
        ],
    )
    # As many from each chain, chain after chain.
    np.testing.assert_array_equal(kept.per_chain(kept.misfits), [[0.5, 0.4], [0.9, 0.6]])
    with pytest.raises(ValidationError, match="one value per kept model"):
        kept.replace(misfits=np.array([0.5, 0.4]))
    with pytest.raises(ValidationError, match="one interface fewer"):
        kept.replace(interface_depths=np.zeros((4, 3)))


def _curve(
    wave_type: WaveType, velocity_type: VelocityType, mode: int, velocities: list[float]
) -> DispersionCurve:
    return DispersionCurve(
        frequencies=np.array([10.0, 20.0, 40.0]),
        velocities=np.array(velocities),
        wave_type=wave_type,
        velocity_type=velocity_type,
        mode=mode,
        acquisition=ACQUISITION,
        velocity_stds=0.1 * np.array(velocities),
    )


def _spread(curve: DispersionCurve) -> DispersionSpread:
    return DispersionSpread(
        wave_type=curve.wave_type,
        velocity_type=curve.velocity_type,
        mode=curve.mode,
        frequencies=curve.frequencies,
        low_velocities=0.9 * curve.velocities,
        median_velocities=curve.velocities,
        # A frequency no kept model reaches.
        high_velocities=np.append(1.1 * curve.velocities[:-1], np.nan),
    )


def _result() -> InversionResult:
    """A small result of the fixed layering: two observed curves of two kinds; the best model's
    curves none, none of their modes existing in it."""
    observed = (
        _curve("rayleigh", "phase", 0, [300.0, 250.0, 200.0]),
        _curve("love", "group", 1, [320.0, 260.0, 210.0]),
    )
    model = VelocityModel.from_shear_velocities(
        np.array([2.0, 5.0]), np.array([150.0, 300.0]), 1.77, position=ACQUISITION.mid_position
    )
    predicted = tuple(curve.replace(velocity_stds=None) for curve in observed)
    return InversionResult(
        observed_curves=observed,
        prior=FixedLayers(),
        sampling=Sampling(iteration_count=2_000, chain_count=2),
        best=model,
        smooth_best=model,
        median=model,
        smooth_median=model,
        ensemble=model,
        predicted_curves={name: () if name == "best" else predicted for name in MODEL_NAMES},
        kept_models=_kept_models(),
        dispersion_spreads=tuple(_spread(curve) for curve in observed),
        shear_velocity_spread=ShearVelocitySpread(
            depths=np.array([0.025, 0.075]),
            low_shear_velocities=np.array([140.0, 145.0]),
            median_shear_velocities=np.array([150.0, 155.0]),
            high_shear_velocities=np.array([160.0, 165.0]),
        ),
        acceptance_rates=(23.5, 25.0),
        move_acceptance_rates={},
        exchange_rate=None,
        steps={"vs1": 12.5, "thick1": 0.4},
    )


def test_a_result_is_read_back_as_saved(tmp_path: Path) -> None:
    result = _result()

    result.save(tmp_path / RESULT_FILE)
    loaded = InversionResult.load(tmp_path / RESULT_FILE)

    assert loaded.model_dump_json() == result.model_dump_json()
    assert isinstance(loaded.prior, FixedLayers)
    assert loaded.predicted_curves["best"] == ()
    arrays = (
        loaded.kept_models.interface_depths,
        loaded.kept_models.misfits,
        loaded.dispersion_spreads[1].high_velocities,
        loaded.shear_velocity_spread.depths,
        loaded.ensemble.shear_velocities,
        loaded.observed_curves[1].velocities,
    )
    assert all(not array.flags.writeable for array in arrays)


def test_a_result_holds_one_curve_of_each_kind_and_mode() -> None:
    result = _result()
    with pytest.raises(ValidationError, match="one curve of each"):
        result.replace(observed_curves=(*result.observed_curves, result.observed_curves[0]))
