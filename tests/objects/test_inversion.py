"""The seismic inversion's prior and sampling: the layers the data choose (FreeLayers) or given
(FixedLayers, of LayerPrior, the half-space last), read back as their kind; the chains' effort
(Sampling)."""

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

from sigpipe.objects.inversion import (
    SAVE_EVERY,
    AnyPrior,
    FixedLayers,
    FreeLayers,
    LayerPrior,
    Sampling,
)

HALF_SPACE = LayerPrior(min_thickness=None, max_thickness=None)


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
