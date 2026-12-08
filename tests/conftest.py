import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from synthetic import write_profiles

from sigpipe.algorithms.forward.waveform.fullwave import programs, runs, shots
from sigpipe.algorithms.tasks import ProgressCallback, threaded
from sigpipe.base.workspace import Folders
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.stream import Stream


@pytest.fixture
def linear_acquisition() -> LinearAcquisition:
    return LinearAcquisition(
        source=Coordinate(x=0.0, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=float(i), y=0.0, z=0.0) for i in range(1, 5)),
    )


@pytest.fixture
def stream(linear_acquisition: LinearAcquisition) -> Stream:
    sampling_frequency = 100.0
    nt = 50
    rng = np.random.default_rng(0)
    xt = rng.standard_normal((len(linear_acquisition.receivers), nt))
    ts = np.arange(nt) / sampling_frequency
    return Stream(
        amplitudes=xt,
        times=ts,
        sampling_frequency=sampling_frequency,
        acquisition=linear_acquisition,
    )


# A workspace whose input folder holds the synthetic profiles (synthetic.py), written once.
@pytest.fixture(scope="session")
def input_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("input")
    write_profiles(root)
    return root


@pytest.fixture
def workspace(input_dir: Path, tmp_path: Path) -> Folders:
    return Folders(input_dir=input_dir, output_dir=tmp_path / "output", workers=2)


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


# When the stub's wavelet peaks after the shot (s).
STUB_DELAY = 0.06


def stub_seismograms(run: runs.Run) -> np.ndarray:
    """A stand-in for SPECFEM2D's seismograms of `run`: a 20 Hz Ricker wavelet 60 ms after the
    shot (2e-5 of its peak at the shot: causal, as SPECFEM2D's), arriving at 200 m/s, falling as
    1/√r, at its stations' distances r and its rate."""
    rows = run.files["DATA/STATIONS"].decode().splitlines()
    r = np.abs([float(row.split()[2]) for row in rows])[:, None]  # a section's either way
    par_file_rows = run.files["DATA/Par_file"].decode().splitlines()
    par_file = {key: value for key, _, value in (row.partition(" = ") for row in par_file_rows)}
    sample_interval = float(par_file["DT"]) * int(par_file["NTSTEP_BETWEEN_OUTPUT_SAMPLE"])
    times = np.arange(run.sample_count)[None, :] * sample_interval
    squared_argument = (np.pi * 20.0 * (times - STUB_DELAY - r / 200.0)) ** 2
    return ((1 - 2 * squared_argument) * np.exp(-squared_argument) / np.sqrt(r)).astype(np.float32)


@pytest.fixture
def specfem_stub() -> Callable[[runs.Run], np.ndarray]:
    """The stub's seismograms of a run (stub_seismograms)."""
    return stub_seismograms


@pytest.fixture
def specfem_runs(monkeypatch: pytest.MonkeyPatch) -> list[runs.Run]:
    """The runs asked of SPECFEM2D, the stub's seismograms standing for its."""
    asked: list[runs.Run] = []

    def simulate(
        given: list[runs.Run],
        workers: int = 1,  # noqa: ARG001
        on_progress: ProgressCallback | None = None,
        stop: threading.Event | None = None,
    ) -> list[np.ndarray]:
        asked.extend(given)
        return threaded(stub_seismograms, given, 1, on_progress, stop)

    monkeypatch.setattr(shots, "simulate", simulate)
    return asked
