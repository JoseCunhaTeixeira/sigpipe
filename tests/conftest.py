from pathlib import Path

import numpy as np
import pytest
from synthetic import write_profiles

from sigpipe.base.stream import Stream
from sigpipe.base.workspace import Folders
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate


@pytest.fixture
def linear_acquisition() -> LinearAcquisition:
    return LinearAcquisition(
        source=Coordinate(x=0.0, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=float(i), y=0.0, z=0.0) for i in range(1, 5)),
    )


@pytest.fixture
def stream(linear_acquisition: LinearAcquisition) -> Stream:
    sampling_freq = 100.0
    nt = 50
    rng = np.random.default_rng(0)
    xt = rng.standard_normal((len(linear_acquisition.receivers), nt))
    ts = np.arange(nt) / sampling_freq
    return Stream(
        xt=xt,
        ts=ts,
        sampling_freq=sampling_freq,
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
