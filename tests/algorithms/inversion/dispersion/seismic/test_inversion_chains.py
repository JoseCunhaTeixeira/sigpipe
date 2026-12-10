"""What an inversion's chains sampled, as its figures draw them: each series by its name, its
label given where it is drawn."""

import numpy as np

from sigpipe.algorithms.inversion.dispersion.seismic.chains import marginals
from sigpipe.algorithms.inversion.dispersion.seismic.mcmc import inversion_mcmc
from sigpipe.figures.inversion import series_label
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.inversion.inversion import (
    AnyPrior,
    FixedLayers,
    FreeLayers,
    InversionResult,
    LayerPrior,
    Sampling,
)


def _inverted(acquisition: LinearAcquisition, prior: AnyPrior) -> InversionResult:
    """A short seeded inversion of a curve slowing from 400 to 200 m/s over 10 to 40 Hz."""
    velocities_m_per_s = np.linspace(400.0, 200.0, 12)
    curve = DispersionCurve(
        frequencies_hz=np.geomspace(10.0, 40.0, 12),
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=acquisition,
        position=acquisition.mid_position_m,
        velocity_stds_m_per_s=0.25 * velocities_m_per_s,
    )
    sampling = Sampling(iteration_count=1_000, chain_count=2)
    return inversion_mcmc(
        [curve], acquisition.mid_position_m, prior=prior, sampling=sampling, seed=1
    )


def test_the_marginals_are_each_series_by_its_name(
    linear_acquisition: LinearAcquisition,
) -> None:
    two_layers = FixedLayers(
        layers=(LayerPrior(), LayerPrior(min_thickness_m=None, max_thickness_m=None))
    )
    free = FreeLayers(min_depth_m=1.0, max_depth_m=16.0)

    given = marginals(_inverted(linear_acquisition, two_layers))
    chosen = marginals(_inverted(linear_acquisition, free))

    assert list(given) == [
        "shear_velocity_m_per_s_of_layer_1",
        "shear_velocity_m_per_s_of_layer_2",
        "thickness_m_of_layer_1",
        "noise_factor",
    ]
    assert [series_label(name) for name in given] == [
        "Vs1 [m/s]",
        "Vs2 [m/s]",
        "H1 [m]",
        "Noise factor",
    ]
    assert list(chosen) == [
        "layer_count",
        "shear_velocity_m_per_s_at_1_m",
        "shear_velocity_m_per_s_at_4_m",
        "shear_velocity_m_per_s_at_16_m",
        "noise_factor",
    ]
    assert [series_label(name) for name in chosen] == [
        "Layers",
        "Vs at 1 m [m/s]",
        "Vs at 4 m [m/s]",
        "Vs at 16 m [m/s]",
        "Noise factor",
    ]
