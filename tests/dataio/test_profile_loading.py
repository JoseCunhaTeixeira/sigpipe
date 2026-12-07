"""A profile read from its folder: its records, named by their files, and its receivers; a
profile whose records differ refused."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from obspy import Stream as ObspyStream
from obspy import Trace
from synthetic import N_RECEIVERS, SAMPLING, SOURCES

from sigpipe.base.workspace import Folders
from sigpipe.dataio.profile import ProfileError, list_profiles, load_profile
from sigpipe.objects.profile import ProfileKind


def test_load_profile_names_each_record_by_its_file(workspace: Folders) -> None:
    profile = load_profile("shots", workspace)
    assert [record.name for record in profile.records] == ["1.mseed", "2.mseed"]
    saved = profile.model_dump_json()
    assert str(workspace.input_dir) not in saved and "/" not in saved


def test_profiles_are_read_from_their_folders(workspace: Folders) -> None:
    assert list_profiles(workspace) == ["noise", "shots"]
    shots = load_profile("shots", workspace)
    assert shots.kind == ProfileKind.ACTIVE
    assert [record.name for record in shots.records] == sorted(SOURCES)
    assert len(shots.receivers) == N_RECEIVERS
    assert shots.sampling_frequency == SAMPLING
    assert load_profile("noise", workspace).kind == ProfileKind.PASSIVE
    with pytest.raises(ProfileError, match="Unknown profile 'nope'"):
        load_profile("nope", workspace)


def test_a_profile_whose_records_differ_is_refused(input_dir: Path, tmp_path: Path) -> None:
    # A line's records share their sampling rate and its receivers: one at another rate, or with
    # a trace fewer than the receivers, and the profile is refused, saying which.
    def record(path: Path, trace_count: int, sampling: float) -> None:
        traces = [
            Trace(
                np.zeros(100, dtype=np.float32),
                header={"sampling_rate": sampling, "station": f"R{i:02d}"},
            )
            for i in range(trace_count)
        ]
        ObspyStream(traces).write(str(path), format="MSEED")

    root = tmp_path / "input"
    for name, (trace_count, sampling) in {
        "rates": (N_RECEIVERS, SAMPLING / 2),
        "traces": (N_RECEIVERS - 1, SAMPLING),
    }.items():
        shutil.copytree(input_dir / "shots", root / name)
        record(root / name / "2.mseed", trace_count, sampling)
    workspace = Folders(input_dir=root, output_dir=tmp_path / "output", workers=1)

    with pytest.raises(ProfileError, match="share one sampling frequency, found 500 Hz, 1000 Hz"):
        load_profile("rates", workspace)
    with pytest.raises(ProfileError, match=f"2.mseed \\(it has {N_RECEIVERS - 1} traces\\)"):
        load_profile("traces", workspace)
