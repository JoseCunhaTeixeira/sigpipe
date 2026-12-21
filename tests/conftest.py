import io
import json
import shutil
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from synthetic import write_profiles

from sigpipe.algorithms.forward.waveform.fullwave import checks, programs, runs, shots
from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    CARD_FILE,
    bundled_silex_model_folder,
)
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.forward.modeling import ModelingTime
from sigpipe.objects.records.stream import Stream
from sigpipe.running.tasks import ProgressCallback, threaded


@pytest.fixture
def linear_acquisition() -> LinearAcquisition:
    return LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=float(i), y_m=0.0, z_m=0.0) for i in range(1, 5)),
    )


@pytest.fixture
def stream(linear_acquisition: LinearAcquisition) -> Stream:
    sampling_frequency_hz = 100.0
    nt = 50
    rng = np.random.default_rng(0)
    xt = rng.standard_normal((len(linear_acquisition.receivers), nt))
    times_s = np.arange(nt) / sampling_frequency_hz
    return Stream(
        amplitudes=xt,
        times_s=times_s,
        sampling_frequency_hz=sampling_frequency_hz,
        acquisition=linear_acquisition,
    )


@pytest.fixture
def site_model(tmp_path: Path) -> Path:
    """A site's own Silex model, to change: the bundled Grand Est model's folder copied, its card
    named `own_model` as its folder is."""
    folder = tmp_path / "own_model"
    shutil.copytree(bundled_silex_model_folder("grand_est_15-50hz_193-415mps"), folder)
    card = json.loads((folder / CARD_FILE).read_text())
    (folder / CARD_FILE).write_text(json.dumps({**card, "name": folder.name}))
    return folder


# A records folder holding the synthetic profiles (synthetic.py), written once.
@pytest.fixture(scope="session")
def records_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("records")
    write_profiles(root)
    return root


# The processing folder of a test's runs: one folder a profile, each holding its runs.
@pytest.fixture
def processing_folder(tmp_path: Path) -> Path:
    return tmp_path / "processing"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--slow", action="store_true", help="also run the slow tests: SPECFEM2D's own runs"
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """The tests marked slow left out, unless --slow."""
    if config.getoption("--slow"):
        return
    slow = [item for item in items if item.get_closest_marker("slow") is not None]
    if slow:
        config.hook.pytest_deselected(items=slow)
        items[:] = [item for item in items if item.get_closest_marker("slow") is None]


@pytest.fixture
def nowhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No SPECFEM2D anywhere: the variable unset, the install folder missing, an empty PATH;
    tmp_path itself."""
    monkeypatch.delenv(programs.VARIABLE, raising=False)
    monkeypatch.setattr(programs, "INSTALL_FOLDER", tmp_path / "installed")
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    return tmp_path


@pytest.fixture
def specfem2d_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The folder SPECFEM2D's runs are kept in, the test's own; the test is skipped where sigpipe
    finds no SPECFEM2D."""
    try:
        programs.find_programs()
    except programs.ProgramsMissing:
        pytest.skip("SPECFEM2D is not found")
    monkeypatch.setenv(runs.CACHE_VARIABLE, str(tmp_path / "specfem2d"))
    return tmp_path / "specfem2d"


# When the stub's wavelet peaks after the shot (s).
STUB_DELAY_S = 0.06
# The stub's dumps: a ring of upward motion this wide (m) leaving the source at this speed (m/s).
STUB_RING_WIDTH_M = 2.0
STUB_RING_VELOCITY_M_PER_S = 50.0


def stub_seismograms(run: runs.Run) -> np.ndarray:
    """A stand-in for SPECFEM2D's seismograms of `run`: a 20 Hz Ricker wavelet 60 ms after the
    shot (2e-5 of its peak at the shot: causal, as SPECFEM2D's), arriving at 200 m/s, falling as
    1/√r, at its stations' distances r and its rate."""
    rows = run.files["DATA/STATIONS"].decode().splitlines()
    r = np.abs([float(row.split()[2]) for row in rows])[:, None]  # a section's either way
    par_file_rows = run.files["DATA/Par_file"].decode().splitlines()
    par_file = {key: value for key, _, value in (row.partition(" = ") for row in par_file_rows)}
    sample_interval_s = float(par_file["DT"]) * int(par_file["NTSTEP_BETWEEN_OUTPUT_SAMPLE"])
    times_s = np.arange(run.sample_count)[None, :] * sample_interval_s
    squared_argument = (np.pi * 20.0 * (times_s - STUB_DELAY_S - r / 200.0)) ** 2
    return ((1 - 2 * squared_argument) * np.exp(-squared_argument) / np.sqrt(r)).astype(np.float32)


def stub_dumps(run: runs.Run) -> tuple[np.ndarray, np.ndarray]:
    """A stand-in for the dumps of `run` (prepared with runs.Frames), as simulate hands them over:
    its mesh's nodes (n, 2; m, float64), and at each of its frames a ring of upward motion
    STUB_RING_WIDTH_M wide leaving the source at STUB_RING_VELOCITY_M_PER_S, at the frame's time
    from the run's start (frames, n, 2; float32)."""
    points_m = np.loadtxt(io.StringIO(run.files["DATA/nodes_coords_file"].decode()), skiprows=1)
    source = dict(row.split(" = ") for row in run.files["DATA/SOURCE"].decode().splitlines())
    distances_m = np.hypot(points_m[:, 0], points_m[:, 1] - float(source["zs"]))
    times_s = (np.array(run.frame_steps) - 1) * run.time_step_s
    rings = np.exp(
        -(
            ((distances_m[None, :] - STUB_RING_VELOCITY_M_PER_S * times_s[:, None])
             / STUB_RING_WIDTH_M) ** 2
        )
    )  # fmt: skip
    return points_m, np.stack((np.zeros_like(rings), rings), axis=-1).astype(np.float32)


@pytest.fixture
def specfem_stub() -> Callable[[runs.Run], np.ndarray]:
    """The stub's seismograms of a run (stub_seismograms)."""
    return stub_seismograms


@pytest.fixture
def specfem_runs(monkeypatch: pytest.MonkeyPatch) -> list[runs.Run]:
    """The runs asked of SPECFEM2D, the stub's seismograms standing for its, and the stub's dumps
    for the frames of those with frames (stub_dumps); a modeling's trials taking no time
    (stub_time_runs)."""
    asked: list[runs.Run] = []

    def simulate(
        given: list[runs.Run],
        workers: int = 1,
        on_progress: ProgressCallback | None = None,
        stop: threading.Event | None = None,
        on_frames: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
    ) -> list[np.ndarray]:
        asked.extend(given)
        seismograms = threaded(stub_seismograms, given, workers, on_progress, stop)
        for index, run in enumerate(given):
            if on_frames is not None and run.frame_steps:
                on_frames(index, *stub_dumps(run))
        return seismograms

    monkeypatch.setattr(shots, "simulate", simulate)
    monkeypatch.setattr(checks, "time_runs", stub_time_runs)
    return asked


def stub_time_runs(
    given: list[runs.Run],
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,  # noqa: ARG001
) -> ModelingTime:
    """The modeling of `given` on `workers` cores as the stub tries it: no trial, no time."""
    if on_progress is not None:
        on_progress(0, 0)
    return runs.modeling_time(workers, len({run.key for run in given}), 0, [], mpi=False)
