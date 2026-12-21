"""Each object's figure (sigpipe.pipelines.steps.files.figure, by the object's kind), drawn by the Plot
step."""

from collections.abc import Callable
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from layered_grounds import ratio_column
from matplotlib.figure import Figure

from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.inversion.dispersion.seismic.mcmc import inversion_mcmc
from sigpipe.algorithms.records.processing.selection import selection_scores
from sigpipe.algorithms.records.spectra import stream_spectra
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, PlanarAcquisition
from sigpipe.objects.beams.beam import Beam
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionCurves, DispersionImage
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType
from sigpipe.objects.inversion.inversion import FixedLayers, LayerPrior, Sampling
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.files import Plot, figure

PROFILE = LinearAcquisition(
    source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    receivers=tuple(Coordinate(x_m=2.0 + k, y_m=0.0, z_m=0.0) for k in range(5)),
)
FREQUENCIES_HZ = np.geomspace(8.0, 50.0, 12)
GROUND = ratio_column((3.0, 1_000.0), (200.0, 450.0), 1.77, position=PROFILE.mid_position_m)


def _stream(sample_count: int = 200) -> Stream:
    """Five traces of a 20 Hz sine, the n-th n times the first."""
    times_s = np.arange(sample_count) / 500.0
    amplitudes = np.sin(2 * np.pi * 20.0 * times_s)[None, :] * np.arange(1.0, 6.0)[:, None]
    return Stream(
        amplitudes=amplitudes, times_s=times_s, sampling_frequency_hz=500.0, acquisition=PROFILE
    )


def _curve() -> DispersionCurve:
    (velocities_m_per_s,) = mode_velocities(
        GROUND, FREQUENCIES_HZ, wave_type="rayleigh", velocity_type="phase", mode_count=1
    )
    return DispersionCurve(
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=PROFILE,
        position=PROFILE.mid_position_m,
        velocity_stds_m_per_s=0.05 * velocities_m_per_s,
    )


def _image() -> DispersionImage:
    velocities_m_per_s = np.arange(100.0, 600.0, 5.0)
    ridge = np.exp(-(((velocities_m_per_s[None, :] - 300.0) / 40.0) ** 2))
    return DispersionImage(
        energies=np.repeat(ridge, FREQUENCIES_HZ.size, axis=0),
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=PROFILE,
        position=PROFILE.mid_position_m,
    )


def _beam() -> Beam:
    return Beam(
        powers=np.ones((2, 3)),
        x_positions_m=np.array([0.1, 0.2]),
        y_positions_m=np.array([0.1, 0.2, 0.3]),
        acquisition=PlanarAcquisition(
            source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
            receivers=(
                Coordinate(x_m=3.0, y_m=4.0, z_m=0.0),
                Coordinate(x_m=0.0, y_m=5.0, z_m=0.0),
            ),
        ),
    )


def _petro_model() -> PetroModel:
    return PetroModel(
        thicknesses_m=np.array([2.0, 2.0]),
        soils=(SoilType.SAND, SoilType.CLAY),
        coordination_numbers=np.array([9, 9]),
        non_slipping_fractions=np.array([0.3, 0.3]),
        water_table_depth_m=1.5,
        position=PROFILE.mid_position_m,
    )


@cache
def _inversion():  # noqa: ANN202 - the result, sampled once for every test that draws it
    two_layers = FixedLayers(
        layers=(LayerPrior(), LayerPrior(min_thickness_m=None, max_thickness_m=None))
    )
    return inversion_mcmc(
        [_curve()],
        PROFILE.mid_position_m,
        prior=two_layers,
        sampling=Sampling(iteration_count=1_000, chain_count=2),
        seed=1,
    )


# Each kind of object with a figure, made small.
KINDS: dict[str, Callable[[], object]] = {
    "Stream": _stream,
    "TraceSpectra": lambda: stream_spectra(_stream()),
    "Selection": lambda: selection_scores([(-0.6, True), (0.1, False), (0.5, True)], 0.2, True),
    "Beam": _beam,
    "DispersionImage": _image,
    "DispersionCurves": lambda: DispersionCurves(curves=(_curve(),)),
    "VelocityModel": lambda: GROUND,
    "PetroModel": _petro_model,
    "InversionResult": _inversion,
}


@pytest.mark.parametrize("kind", KINDS)
def test_every_object_with_a_figure_draws_it(kind: str) -> None:
    item = KINDS[kind]()
    assert type(item).__name__ == kind
    drawn = figure(item)
    assert isinstance(drawn, Figure)
    plt.close(drawn)


def test_an_object_without_a_figure_is_refused_by_its_kind() -> None:
    with pytest.raises(TypeError, match="No figure draws a Sampling"):
        figure(Sampling())


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("kind", KINDS)
def test_plot_draws_every_kind_whether_it_normalizes_or_not(
    kind: str, normalize: bool, tmp_path: Path
) -> None:
    # Normalizing is a gather's and an image's: the other kinds are drawn as they are.
    item = KINDS[kind]()
    assert Pipeline(steps=(Plot(normalize=normalize),)).run([item], tmp_path) == [item]
    assert [path.name for path in tmp_path.iterdir()] == [f"{kind}_0000.png"]


def test_plot_writes_each_objects_figure(tmp_path: Path) -> None:
    images = [_image(), _image()]
    assert Pipeline(steps=(Plot(normalize=True),)).run(images, tmp_path) == images
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "DispersionImage_0000.png",
        "DispersionImage_0001.png",
    ]
