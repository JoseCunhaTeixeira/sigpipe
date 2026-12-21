"""The modeling step (pipelines.steps.forward.FullWaveShots): a profile's acquisitions to
SPECFEM2D's records as Streams, its runs the stub's (conftest's specfem_runs), the shots modeled a
few at once."""

import threading

import numpy as np
import pytest
from layered_grounds import ABRUPT_GROUNDS
from small_profile import (
    ACQUISITIONS,
    DURATION_S,
    QUALITY_FACTOR,
    RECEIVERS,
    SAMPLING_FREQUENCY_HZ,
    SHOTS,
    SOIL,
    WAVELET,
)
from specfem2d_settings import PLANE_STRAIN

from sigpipe.algorithms.forward.waveform.fullwave.runs import Run
from sigpipe.algorithms.forward.waveform.fullwave.shots import full_wave_shots, synthesize_shots
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.forward.mesh import MeshedRun
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.steps.forward import FullWaveShots
from sigpipe.running.tasks import Stopped, running


def _shots(
    step: FullWaveShots, acquisitions: list[LinearAcquisition]
) -> tuple[list[Stream], list[MeshedRun]]:
    """`step`'s function on `acquisitions`: its streams and its runs' meshes."""
    settings = {name: getattr(step, name) for name in FullWaveShots.model_fields if name != "step"}
    return full_wave_shots(acquisitions, **settings)


@pytest.mark.usefixtures("specfem_runs")
def test_specfem2d_shots_are_the_full_wave_algorithm_as_streams() -> None:
    modeled, meshed = _shots(SHOTS, ACQUISITIONS)
    expected, expected_meshed = synthesize_shots(
        SOIL, [-4.0, 26.0], [0.0, 0.0], RECEIVERS, np.zeros(RECEIVERS.size),
        SAMPLING_FREQUENCY_HZ, DURATION_S, WAVELET, QUALITY_FACTOR, [0.0, 0.004], PLANE_STRAIN,
        quantity="displacement",
    )  # fmt: skip

    for stream, traces, given in zip(modeled, expected, ACQUISITIONS, strict=True):
        np.testing.assert_array_equal(stream.amplitudes, traces.astype(np.float32))
        np.testing.assert_array_equal(
            stream.times_s, np.arange(traces.shape[1]) / SAMPLING_FREQUENCY_HZ
        )
        assert stream.sampling_frequency_hz == SAMPLING_FREQUENCY_HZ and stream.acquisition == given
        assert stream.arrivals is None
    assert meshed == expected_meshed and [run.shot_indices for run in meshed] == [(0, 1)]
    assert [stream.amplitudes.tolist() for stream in SHOTS.run(ACQUISITIONS)] == [
        stream.amplitudes.tolist() for stream in modeled
    ]
    elsewhere = ACQUISITIONS[1].replace(receivers=ACQUISITIONS[0].receivers[1:])
    with pytest.raises(ValueError, match="receivers"):
        SHOTS.run([ACQUISITIONS[0], elsewhere])


def test_specfem2d_shots_stand_at_their_places_depths_below_the_surface(
    specfem_runs: list[Run],
) -> None:
    # The first shot 2 m down, the fourth receiver 1.5 m down (SOIL's surface at 0): a run each
    # depth of shot, its SOURCE and STATIONS at them, the records the algorithm's at those depths.
    receivers = tuple(
        place.replace(z_m=-1.5) if place.x_m == RECEIVERS[3] else place
        for place in ACQUISITIONS[0].receivers
    )
    buried = [
        ACQUISITIONS[0].replace(
            source=ACQUISITIONS[0].source.replace(z_m=-2.0), receivers=receivers
        ),
        ACQUISITIONS[1].replace(receivers=receivers),
    ]
    modeled = SHOTS.run(buried)

    depths_m = np.zeros(RECEIVERS.size)
    depths_m[3] = 1.5
    expected, _ = synthesize_shots(
        SOIL, [-4.0, 26.0], [2.0, 0.0], RECEIVERS, depths_m, SAMPLING_FREQUENCY_HZ, DURATION_S,
        WAVELET, QUALITY_FACTOR, [0.0, 0.004], PLANE_STRAIN, quantity="displacement",
    )  # fmt: skip
    for stream, traces in zip(modeled, expected, strict=True):
        np.testing.assert_array_equal(stream.amplitudes, traces.astype(np.float32))
    source_rows = specfem_runs[0].files["DATA/SOURCE"].decode().splitlines()
    assert "zs = -2.0" in source_rows
    stations = [row.split() for row in specfem_runs[0].files["DATA/STATIONS"].decode().splitlines()]
    assert {float(row[3]) for row in stations} == {0.0, -1.5}
    above = buried[1].replace(source=buried[1].source.replace(z_m=0.5))
    with pytest.raises(ValueError, match=r"0\.5 m above the ground's surface"):
        SHOTS.run([buried[0], above])


@pytest.mark.usefixtures("specfem_runs")
def test_specfem2d_shots_record_their_quantity() -> None:
    modeled = SHOTS.replace(quantity="acceleration", shot_times_s=(0.0,)).run(ACQUISITIONS[:1])[0]

    (traces,), _ = synthesize_shots(
        SOIL, [-4.0], [0.0], RECEIVERS, np.zeros(RECEIVERS.size), SAMPLING_FREQUENCY_HZ,
        DURATION_S, WAVELET, QUALITY_FACTOR, [0.0], PLANE_STRAIN, quantity="acceleration",
    )  # fmt: skip
    np.testing.assert_array_equal(modeled.amplitudes, traces.astype(np.float32))
    assert modeled.quantity == "acceleration"


def test_specfem2d_shots_damp_their_waves_by_the_quality_factor(specfem_runs: list[Run]) -> None:
    SHOTS.replace(quality_factor=12.0).run(ACQUISITIONS)

    assert " 12.0 12.0 0 0" in specfem_runs[0].files["DATA/Par_file"].decode()


def test_an_elastic_profile_has_elastic_runs_and_takes_no_bulk_quality_factor(
    specfem_runs: list[Run],
) -> None:
    # No quality factor: no attenuation, every Q SPECFEM2D's none (9999), no files of Q.
    SHOTS.replace(quality_factor=None).run(ACQUISITIONS)

    run = specfem_runs[0]
    assert "ATTENUATION_VISCOELASTIC = .false." in run.files["DATA/Par_file"].decode()
    assert " 9999.0 9999.0 0 0" in run.files["DATA/Par_file"].decode()
    assert not [name for name in run.files if "Qmu" in name or "Qkappa" in name]
    bulk = PLANE_STRAIN.replace(bulk_quality_factor=50.0)
    SHOTS.replace(settings=bulk)  # a bulk one is the attenuation's: a profile that has one
    with pytest.raises(ValueError, match="takes no bulk_quality_factor"):
        SHOTS.replace(quality_factor=None, settings=bulk)


def test_specfem2d_shots_take_one_shot_time_an_acquisition() -> None:
    with pytest.raises(ValueError, match="2 shot times for 1 acquisitions"):
        SHOTS.run(ACQUISITIONS[:1])


@pytest.mark.usefixtures("specfem_runs")
def test_specfem2d_shots_modeled_a_few_at_once_are_those_modeled_one_by_one_progress_told() -> None:
    # A step that runs long takes the workers, tells the progress and hears the stop its caller
    # set around it (running), as every step would.
    told: list[tuple[int, int]] = []
    fault = SHOTS.replace(ground=ABRUPT_GROUNDS["a fault"])  # a run each: two to wait for

    with running(workers=2, on_progress=lambda done, total: told.append((done, total))):
        together = fault.run(ACQUISITIONS)

    for stream, alone in zip(together, fault.run(ACQUISITIONS), strict=True):
        np.testing.assert_array_equal(stream.amplitudes, alone.amplitudes)
    assert told == [(0, 2), (1, 2), (2, 2)]
    stop = threading.Event()
    stop.set()
    with running(stop=stop), pytest.raises(Stopped):
        fault.run(ACQUISITIONS)
