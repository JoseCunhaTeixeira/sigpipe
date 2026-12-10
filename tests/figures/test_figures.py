"""Each object's figure (sigpipe.pipelines.steps.files.figure, by the object's kind), drawn by the Plot
step, and a gather as a person sees it (gather_view)."""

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
from sigpipe.figures.records import gather_view
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, PlanarAcquisition
from sigpipe.objects.beams.beam import Beam
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionCurves, DispersionImage
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType
from sigpipe.objects.inversion.inversion import FixedLayers, LayerPrior, Sampling
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.files import Plot, figure

LINE = LinearAcquisition(
    source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    receivers=tuple(Coordinate(x_m=2.0 + k, y_m=0.0, z_m=0.0) for k in range(5)),
)
FREQUENCIES_HZ = np.geomspace(8.0, 50.0, 12)
GROUND = ratio_column((3.0, 1_000.0), (200.0, 450.0), 1.77, position=LINE.mid_position_m)


def _stream(sample_count: int = 200) -> Stream:
    """Five traces of a 20 Hz sine, the n-th n times the first."""
    times_s = np.arange(sample_count) / 500.0
    amplitudes = np.sin(2 * np.pi * 20.0 * times_s)[None, :] * np.arange(1.0, 6.0)[:, None]
    return Stream(
        amplitudes=amplitudes, times_s=times_s, sampling_frequency_hz=500.0, acquisition=LINE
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
        acquisition=LINE,
        position=LINE.mid_position_m,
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
        acquisition=LINE,
        position=LINE.mid_position_m,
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
        position=LINE.mid_position_m,
    )


@cache
def _inversion():  # noqa: ANN202 - the result, sampled once for every test that draws it
    two_layers = FixedLayers(
        layers=(LayerPrior(), LayerPrior(min_thickness_m=None, max_thickness_m=None))
    )
    return inversion_mcmc(
        [_curve()],
        LINE.mid_position_m,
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


def test_plot_writes_each_objects_figure(tmp_path: Path) -> None:
    images = [_image(), _image()]
    assert Pipeline(steps=(Plot(normalize=True),)).run(images, tmp_path) == images
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "DispersionImage_0000.png",
        "DispersionImage_0001.png",
    ]


def test_a_gather_view_keeps_one_sample_in_n_scaled_by_trace() -> None:
    stream = _stream(1_000)
    view = gather_view(stream, max_sample_count=800, per_trace=True)
    assert view.sample_count == 500
    assert np.abs(view.amplitudes).max(axis=1).tolist() == [1.0] * view.trace_count
    # The times of the samples kept, and the sampling they make.
    assert np.array_equal(view.times_s, stream.times_s[::2])
    assert view.sampling_frequency_hz == stream.sampling_frequency_hz / 2


def test_a_gather_view_scaled_whole_keeps_its_traces_ratios() -> None:
    view = gather_view(_stream(), max_sample_count=800, per_trace=False)
    peaks = np.abs(view.amplitudes).max(axis=1)
    assert view.sample_count == 200  # under the most kept: all of them
    assert peaks.max() == 1.0
    assert np.allclose(peaks / peaks[0], np.arange(1.0, 6.0))


def test_a_gather_view_filters_what_the_fewer_samples_would_alias() -> None:
    # One sample in two of a gather at 500 Hz keeps up to 125 Hz: a 200 Hz tone, which taking
    # every second sample would fold onto 50 Hz at full strength, is filtered away; a 20 Hz one
    # stays (the middle of the traces, the filter's ends apart).
    times_s = np.arange(1_000) / 500.0
    tones_hz = (20.0, 200.0, 20.0, 200.0, 20.0)
    amplitudes = np.array([np.sin(2 * np.pi * tone_hz * times_s) for tone_hz in tones_hz])
    stream = _stream(1_000).replace(amplitudes=amplitudes)

    view = gather_view(stream, max_sample_count=800, per_trace=False)

    middle = np.abs(view.amplitudes[:, 100:-100]).max(axis=1)
    assert view.sample_count == 500
    assert middle[[0, 2, 4]].min() > 0.95  # the 20 Hz tone kept
    assert middle[[1, 3]].max() < 0.02  # the 200 Hz tone filtered away...
    assert np.abs(stream.amplitudes[1, ::2][100:-100]).max() > 0.95  # ...where taking keeps it


def test_a_dead_trace_stays_flat_in_a_gather_view() -> None:
    stream = _stream()
    amplitudes = stream.amplitudes.copy()
    amplitudes[2] = 0.0
    view = gather_view(stream.replace(amplitudes=amplitudes), max_sample_count=800, per_trace=True)
    assert np.isfinite(view.amplitudes).all()
    assert not view.amplitudes[2].any()


def test_a_trace_with_gaps_is_taken_as_without_signal_there_whatever_the_scaling() -> None:
    stream = _stream()
    gaps = stream.amplitudes.copy()
    gaps[2, 10:20] = np.nan
    zeros = stream.amplitudes.copy()
    zeros[2, 10:20] = 0.0

    for per_trace in (True, False):
        view = gather_view(
            stream.replace(amplitudes=gaps), max_sample_count=800, per_trace=per_trace
        )
        as_zeros = gather_view(
            stream.replace(amplitudes=zeros), max_sample_count=800, per_trace=per_trace
        )
        assert np.isfinite(view.amplitudes).all()
        assert np.abs(view.amplitudes).max() == 1.0  # the gather is not blanked
        assert np.array_equal(view.amplitudes, as_zeros.amplitudes)


def test_a_gather_without_samples_has_an_empty_view() -> None:
    view = gather_view(_stream(0), max_sample_count=800, per_trace=True)
    assert (view.trace_count, view.sample_count) == (5, 0)


def test_a_gather_view_keeping_no_sample_is_refused() -> None:
    with pytest.raises(ValueError, match=r"max_sample_count \(0\) must be at least 1"):
        gather_view(_stream(), max_sample_count=0, per_trace=True)
