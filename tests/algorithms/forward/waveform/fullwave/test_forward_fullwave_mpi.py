"""SPECFEM2D's runs split over several processes (runs: a build with Open MPI), by SPECFEM2D
itself (slow; skipped without it, or where it is built without Open MPI): a split run records and
dumps what one process does, to float32's last digits (a one-process run's dumps cut to its points,
SPECFEM2D padding them there), under C-PML elastic and damped (whose start SPECFEM2D stops without
build.sh's fix), under Stacey's edges damped and axisymmetric, and a split run's trial times it.
Each run split is modeled split: one modeled on one process (stopped at its start twice:
runs._executed) fails them."""

from pathlib import Path

import numpy as np
import pytest
from layered_grounds import layered
from specfem2d_settings import AXISYMMETRIC, PLANE_STRAIN

from sigpipe.algorithms.forward.waveform.fullwave import mesh, programs, runs
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet

pytestmark = [
    pytest.mark.slow,
    pytest.mark.usefixtures("specfem2d_cache"),
    pytest.mark.filterwarnings("error:SPECFEM2D stopped at its start"),
]

SAMPLING_FREQUENCY_HZ = 1_000.0
QUALITY_FACTOR = 30.0
STACEY = PLANE_STRAIN.replace(absorbing_boundary="stacey")
WAVELET = BandWavelet(min_frequency_hz=5.0, max_frequency_hz=50.0)
LAYER = layered(
    thicknesses_m=(5.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
STATION_POSITIONS_M = np.arange(-11.0, 12.0, 2.0)  # none at the shot, at x = 0
# How near a split run's records and waves (its displacement) lie to one process's, as a fraction of
# their peak: its float32 sums are summed in another order (2e-6 and 5.7e-6 measured on two
# processes; its waves' velocity 3.7e-4, the time steps' rounding magnified).
SPLIT_MARGIN = 1e-5
# How near a split run's dumped points lie to one process's (m): the same points, gathered in
# another order.
POINT_MARGIN_M = 1e-6


@pytest.fixture(autouse=True)
def open_mpi() -> None:
    """The test skipped where SPECFEM2D is built without Open MPI."""
    if not programs.find_programs().mpi:
        pytest.skip("SPECFEM2D is built without Open MPI")


def _run(settings: Specfem2D = PLANE_STRAIN, quality_factor: float | None = None) -> runs.Run:
    """A shot over LAYER by `settings` (C-PML: PLANE_STRAIN; in plane strain the stations of its
    section, axisymmetric those of one side), damped by `quality_factor` (None: elastic), its waves
    (displacement) dumped."""
    axisymmetric = settings.geometry == "axisymmetric"
    station_positions_m = (
        STATION_POSITIONS_M[STATION_POSITIONS_M > 0.0] if axisymmetric else STATION_POSITIONS_M
    )
    places = (
        LAYER,
        0.0,
        0.0,
        station_positions_m,
        np.zeros(station_positions_m.size),
        WAVELET.highest_frequency_hz,
        WAVELET.min_frequency_hz,
    )
    return runs.prepare(
        mesh.side_mesh(*places) if axisymmetric else mesh.section_mesh(*places),
        0.0,
        station_positions_m,
        np.zeros(station_positions_m.size),
        WAVELET,
        quality_factor,
        SAMPLING_FREQUENCY_HZ,
        0.4,
        settings,
        runs.Frames(frame_count=4, quantity="displacement"),
    )


def _modeled(
    run: runs.Run, cores: int, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`run` modeled on `cores` in a cache of its own: its record, and its dumped points and their
    motion as simulate hands them over."""
    monkeypatch.setenv(runs.CACHE_VARIABLE, str(cache))
    dumped: list[tuple[np.ndarray, np.ndarray]] = []
    (record,) = runs.simulate(
        [run], cores, on_frames=lambda _index, points, frames: dumped.append((points, frames))
    )
    ((points_m, frames),) = dumped
    return record, points_m, frames


def _each_once(points_m: np.ndarray, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The points `points_m` each once (a split run's pieces dump those they share twice), sorted,
    and their motion in `frames`."""
    points_m, first = np.unique(points_m, axis=0, return_index=True)
    return points_m, frames[:, first]


@pytest.mark.parametrize(
    ("settings", "quality_factor"),
    [
        (PLANE_STRAIN, None),
        (PLANE_STRAIN, QUALITY_FACTOR),
        (STACEY, QUALITY_FACTOR),
        (AXISYMMETRIC, None),
    ],
    ids=["c-pml", "c-pml-damped", "stacey-damped", "axisymmetric"],
)
def test_a_run_split_over_two_processes_records_what_one_process_does(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    settings: Specfem2D,
    quality_factor: float | None,
) -> None:
    run = _run(settings, quality_factor)

    record, points_m, frames = _modeled(run, 1, tmp_path / "one", monkeypatch)
    split_record, split_points_m, split_frames = _modeled(run, 2, tmp_path / "two", monkeypatch)

    assert len(np.unique(points_m, axis=0)) == len(points_m)  # one process's each once: unpadded
    points_m, frames = _each_once(points_m, frames)
    split_points_m, split_frames = _each_once(split_points_m, split_frames)
    peak = float(np.abs(record).max())
    assert peak > 0.0
    assert float(np.abs(split_record - record).max()) <= SPLIT_MARGIN * peak
    np.testing.assert_allclose(split_points_m, points_m, rtol=0.0, atol=POINT_MARGIN_M)
    frame_peak = float(np.abs(frames).max())
    assert float(np.abs(split_frames - frames).max()) <= SPLIT_MARGIN * frame_peak


def test_a_trial_times_a_split_run() -> None:
    run = _run()

    timed = runs.time_runs([run], 2)

    (tried,) = timed.rounds
    assert tried.processes == (2,)
    assert tried.step_s > 0.0 and tried.start_s > 0.0
    assert tried.step_count == int(
        next(
            row.split("=")[1]
            for row in run.files["DATA/Par_file"].decode().splitlines()
            if row.startswith("NSTEP ")
        )
    )
    assert (timed.run_count, timed.kept_count, timed.cores) == (1, 0, 2)
