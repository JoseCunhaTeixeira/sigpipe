"""A profile read from its folder (read_profile), named by it or as its caller names it: its
records, named by their files, and its receivers, listed in the records' trace order and read
sorted by x, each with its trace; a record read in that order (read_stream); a profile whose
records differ, or whose files are missing or malformed, refused, saying which; the profiles of a
records folder by their folders' names (profile_names), and a profile's folder found by its name
there (profile_folder), any other name refused."""

import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from obspy import Stream as ObspyStream
from obspy import Trace
from synthetic import N_RECEIVERS, SAMPLING_FREQUENCY_HZ, SOURCES, SPACING_M

from sigpipe.io.profile_folder import (
    RECEIVER_POSITIONS_FILE,
    SOURCE_POSITIONS_FILE,
    check_empty,
    profile_folder,
    profile_names,
    read_profile,
    read_stream,
    write_profile,
)
from sigpipe.io.seismic_files import write_stream
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, known_acquisition
from sigpipe.objects.acquisition.profile import ProfileKind
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.records.stream import Stream


def test_a_profile_folder_is_read_by_its_folder(records_folder: Path) -> None:
    assert read_profile(records_folder / "shots").name == "shots"
    assert profile_names(records_folder) == ["noise", "shots"]


def test_a_profile_is_found_by_its_name_in_the_records_folder(records_folder: Path) -> None:
    assert profile_folder(records_folder, "shots") == records_folder / "shots"


# A name of no folder of the records folder's, or one reaching out of it: no profile.
@pytest.mark.parametrize("name", ["nope", "../records", "shots/..", "/tmp", ""])
def test_a_name_of_no_profile_in_the_records_folder_is_refused(
    records_folder: Path, name: str
) -> None:
    with pytest.raises(
        ValueError, match=r"^Unknown profile '.*'\. Available profiles: noise, shots\.$"
    ):
        profile_folder(records_folder, name)


def test_read_profile_names_each_record_by_its_file(records_folder: Path) -> None:
    profile = read_profile(records_folder / "shots")
    assert [record.name for record in profile.records] == ["1.mseed", "2.mseed"]
    saved = profile.model_dump_json()
    assert str(records_folder) not in saved and "/" not in saved


def test_profiles_are_read_from_their_folders(records_folder: Path) -> None:
    assert profile_names(records_folder) == ["noise", "shots"]
    shots = read_profile(records_folder / "shots")
    assert shots.kind == ProfileKind.ACTIVE
    assert [record.name for record in shots.records] == sorted(SOURCES)
    assert len(shots.receivers) == N_RECEIVERS
    assert shots.sampling_frequency_hz == SAMPLING_FREQUENCY_HZ
    assert read_profile(records_folder / "noise").kind == ProfileKind.PASSIVE
    with pytest.raises(ValueError, match="Unknown profile 'nope'"):
        read_profile(records_folder / "nope")


def test_a_profile_is_named_as_its_caller_names_it(records_folder: Path, tmp_path: Path) -> None:
    # A profile in a folder named otherwise (a drawing's records, say): named as asked, and so in
    # what refuses it.
    folder = shutil.copytree(records_folder / "shots", tmp_path / "records")

    assert read_profile(folder, "modeled").name == "modeled"
    assert read_profile(folder).name == "records"
    (folder / RECEIVER_POSITIONS_FILE).unlink()
    with pytest.raises(ValueError, match=f"^Profile 'modeled' has no {RECEIVER_POSITIONS_FILE}"):
        read_profile(folder, "modeled")
    # Its folder gone: refused by its folder, the folder beside it no records folder to list.
    gone = tmp_path / "gone"
    with pytest.raises(
        ValueError, match=f"^Profile 'modeled' has no folder: {gone} does not exist\\.$"
    ):
        read_profile(gone, "modeled")


def test_a_profile_whose_records_differ_is_refused(records_folder: Path, tmp_path: Path) -> None:
    # A profile's records share their sampling rate and its receivers: one at another rate, or with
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

    root = tmp_path / "records"
    for name, (trace_count, sampling) in {
        "rates": (N_RECEIVERS, SAMPLING_FREQUENCY_HZ / 2),
        "traces": (N_RECEIVERS - 1, SAMPLING_FREQUENCY_HZ),
    }.items():
        shutil.copytree(records_folder / "shots", root / name)
        record(root / name / "2.mseed", trace_count, sampling)

    with pytest.raises(ValueError, match=r"share one sampling frequency\. Found 500 Hz, 1000 Hz\."):
        read_profile(root / "rates")
    with pytest.raises(ValueError, match=f"2.mseed has {N_RECEIVERS - 1} traces"):
        read_profile(root / "traces")


def test_a_record_whose_traces_are_not_aligned_is_listed_and_refused_when_read(
    records_folder: Path, tmp_path: Path
) -> None:
    # One receiver's trace cut short: the profile still lists the record (a run leaves it out,
    # saying why: a profile is not lost to one bad file), and reading it is refused.
    folder = tmp_path / "records" / "cut"
    shutil.copytree(records_folder / "shots", folder)
    traces = [
        Trace(
            np.zeros(10 if i == 0 else 100, dtype=np.float32),
            header={"sampling_rate": SAMPLING_FREQUENCY_HZ, "station": f"R{i:02d}"},
        )
        for i in range(N_RECEIVERS)
    ]
    ObspyStream(traces).write(str(folder / "2.mseed"), format="MSEED")

    profile = read_profile(folder)

    record = next(one for one in profile.records if one.name == "2.mseed")
    assert record.source is not None
    acquisition = LinearAcquisition(source=record.source, receivers=profile.receivers)
    with pytest.raises(ValueError, match=r"^2\.mseed: its traces hold 10 and 100 samples"):
        read_stream(folder, profile, record, acquisition)


def test_profile_names_skip_files_and_hidden_folders(tmp_path: Path) -> None:
    (tmp_path / "p1").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "notes.txt").write_text("not a profile", encoding="utf-8")

    assert profile_names(tmp_path) == ["p1"]


def test_the_active_profile_says_its_rate_nyquist_and_spacing(records_folder: Path) -> None:
    profile = read_profile(records_folder / "shots")

    assert profile.kind == ProfileKind.ACTIVE
    assert (len(profile.records), len(profile.receivers)) == (len(SOURCES), N_RECEIVERS)
    assert profile.receiver_spacing_m == pytest.approx(SPACING_M)
    assert (profile.sampling_frequency_hz, profile.nyquist_frequency_hz) == (
        SAMPLING_FREQUENCY_HZ,
        SAMPLING_FREQUENCY_HZ / 2,
    )


def test_the_passive_profile_says_its_rate_and_nyquist(records_folder: Path) -> None:
    profile = read_profile(records_folder / "noise")

    assert profile.kind == ProfileKind.PASSIVE
    assert (len(profile.records), len(profile.receivers)) == (1, N_RECEIVERS)
    assert (profile.sampling_frequency_hz, profile.nyquist_frequency_hz) == (
        SAMPLING_FREQUENCY_HZ,
        SAMPLING_FREQUENCY_HZ / 2,
    )
    assert all(record.source is None for record in profile.records)
    # 4 s at 1,000 Hz: 3.999 s from the first sample to the last.
    assert profile.records[0].duration_s == pytest.approx(3.999, abs=1e-6)


def test_a_profile_has_sigpipe_coordinates(records_folder: Path) -> None:
    profile = read_profile(records_folder / "shots")

    assert all(isinstance(receiver, Coordinate) for receiver in profile.receivers)
    assert all(receiver.y_m == 0.0 for receiver in profile.receivers)
    assert [record.name for record in profile.records] == ["1.mseed", "2.mseed"]
    assert [record.source for record in profile.records] == [
        Coordinate(x_m=x, y_m=0.0, z_m=0.0) for x in SOURCES.values()
    ]
    assert profile.records[0].trace_count == N_RECEIVERS
    # 1,000 samples at 1,000 Hz: 0.999 s from the first to the last.
    assert profile.records[0].duration_s == pytest.approx(0.999, abs=1e-6)


# A copy of the active profile, to be broken by a test.
@pytest.fixture
def broken(records_folder: Path, tmp_path: Path) -> Path:
    return shutil.copytree(records_folder / "shots", tmp_path / "p1")


def test_a_profile_without_source_file_is_passive(broken: Path) -> None:
    (broken / SOURCE_POSITIONS_FILE).unlink()

    profile = read_profile(broken)

    assert profile.kind == ProfileKind.PASSIVE
    assert all(record.source is None for record in profile.records)


def test_a_profile_without_records_is_refused(broken: Path) -> None:
    for record in broken.glob("*.mseed"):
        record.unlink()

    with pytest.raises(ValueError, match="has no record files"):
        read_profile(broken)


def test_a_profile_without_receiver_file_is_refused(broken: Path) -> None:
    (broken / RECEIVER_POSITIONS_FILE).unlink()

    with pytest.raises(ValueError, match=f"has no {RECEIVER_POSITIONS_FILE}"):
        read_profile(broken)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("x_m: [unclosed", "is not valid YAML"),
        ("x_m: 0.0\nz_m: 0.0\n", "must be a list"),
        ("- x_m: 0.0\n  z_m: 0.0\n- x_m: 1.0\n", "needs numeric 'x_m' and 'z_m'"),
        ("- x_m: 0.0\n  z_m: 0.0\n- x_m: one\n  z_m: 0.0\n", "needs numeric 'x_m' and 'z_m'"),
        ("- x_m: 0.0\n  z_m: 0.0\n", "needs at least 2 receivers. Found 1."),
    ],
)
def test_a_malformed_receiver_file_is_refused(broken: Path, content: str, message: str) -> None:
    (broken / RECEIVER_POSITIONS_FILE).write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        read_profile(broken)


def _wired(folder: Path, positions_m: tuple[float, ...]) -> Path:
    """A profile of two records of one trace a receiver, each trace holding its own index, its
    positions file listing the receivers at `positions_m` in the records' trace order (each one
    0.1 m lower than the one before: told apart where they share an x)."""
    receivers = tuple(
        Coordinate(x_m=x_m, y_m=0.0, z_m=-0.1 * index) for index, x_m in enumerate(positions_m)
    )
    records = {
        name: Stream(
            amplitudes=np.tile(np.arange(len(positions_m), dtype=np.float32)[:, None], (1, 50)),
            times_s=np.arange(50) / 250.0,
            sampling_frequency_hz=250.0,
            acquisition=LinearAcquisition(
                source=Coordinate(x_m=-2.0 - index, y_m=0.0, z_m=0.0), receivers=receivers
            ),
        )
        for index, name in enumerate(("1.mseed", "2.mseed"))
    }
    write_profile(folder, records)
    return folder


def test_a_profile_reads_its_receivers_in_any_order(tmp_path: Path) -> None:
    # The last two wired the other way: the positions file lists x 0, 1, 3, 2 m.
    profile = read_profile(_wired(tmp_path / "wired", (0.0, 1.0, 3.0, 2.0)))

    assert [receiver.x_m for receiver in profile.receivers] == [0.0, 1.0, 2.0, 3.0]
    assert profile.trace_indices == (0, 1, 3, 2)


def test_receivers_at_one_x_keep_the_files_order(tmp_path: Path) -> None:
    profile = read_profile(_wired(tmp_path / "tied", (0.0, 2.0, 1.0, 1.0)))

    assert profile.trace_indices == (0, 2, 3, 1)
    assert [receiver.z_m for receiver in profile.receivers] == pytest.approx(
        [0.0, -0.2, -0.3, -0.1]
    )


def test_a_record_is_read_in_its_receivers_order(tmp_path: Path) -> None:
    folder = _wired(tmp_path / "wired", (0.0, 1.0, 3.0, 2.0))
    profile = read_profile(folder)
    record = profile.records[0]
    assert record.source is not None
    acquisition = LinearAcquisition(source=record.source, receivers=profile.receivers)

    stream = read_stream(folder, profile, record, acquisition)

    assert stream.amplitudes[:, 0].tolist() == [0.0, 1.0, 3.0, 2.0]
    assert [receiver.x_m for receiver in known_acquisition(stream.acquisition).receivers] == [
        0.0,
        1.0,
        2.0,
        3.0,
    ]


def test_a_source_file_not_matching_the_records_is_refused(broken: Path) -> None:
    path = broken / SOURCE_POSITIONS_FILE
    sources = yaml.safe_load(path.read_text(encoding="utf-8"))
    # The last shot's position under the name of a record the profile does not have.
    sources["3.mseed"] = sources.pop("2.mseed")
    path.write_text(yaml.safe_dump(sources), encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=r"no source position for 2\.mseed; positions for unknown records 3\.mseed",
    ):
        read_profile(broken)


def test_a_source_file_that_is_not_a_mapping_is_refused(broken: Path) -> None:
    (broken / SOURCE_POSITIONS_FILE).write_text("- x_m: 0.0\n  z_m: 0.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must map each record file name"):
        read_profile(broken)


def test_fewer_receivers_than_traces_are_refused(broken: Path) -> None:
    path = broken / RECEIVER_POSITIONS_FILE
    path.write_text(
        yaml.safe_dump(yaml.safe_load(path.read_text(encoding="utf-8"))[:10]), encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match=r"record 1\.mseed has 12 traces, but receiver_positions\.yaml lists 10 receivers",
    ):
        read_profile(broken)


def test_a_file_sigpipe_cannot_read_is_refused(broken: Path) -> None:
    (broken / SOURCE_POSITIONS_FILE).unlink()
    (broken / "notes.txt").write_text("field notes", encoding="utf-8")

    with pytest.raises(ValueError, match=r"record notes\.txt cannot be loaded"):
        read_profile(broken)


def _shots(count: int = 2, receiver_count: int = 4) -> dict[str, Stream]:
    """`count` shots, one past the receivers' start each, as records `01.mseed`, `02.mseed`..."""
    receivers = tuple(
        Coordinate(x_m=float(x), y_m=0.0, z_m=-0.1 * x) for x in range(receiver_count)
    )
    rng = np.random.default_rng(0)
    return {
        f"{shot + 1:02d}.mseed": Stream(
            amplitudes=rng.normal(size=(receiver_count, 50)).astype(np.float32),
            times_s=np.arange(50) / 250.0,
            sampling_frequency_hz=250.0,
            acquisition=LinearAcquisition(
                source=Coordinate(x_m=-2.0 - shot, y_m=0.0, z_m=0.0), receivers=receivers
            ),
        )
        for shot in range(count)
    }


def test_a_written_profile_is_read_back_as_written(tmp_path: Path) -> None:
    shots = _shots(3)

    write_profile(tmp_path / "a" / "b" / "profile", shots)  # folders made where missing

    profile = read_profile(tmp_path / "a" / "b" / "profile")
    assert profile.kind is ProfileKind.ACTIVE
    assert [record.name for record in profile.records] == list(shots)
    first = next(iter(shots.values()))
    assert [(r.x_m, r.z_m) for r in profile.receivers] == [
        (r.x_m, r.z_m) for r in known_acquisition(first.acquisition).receivers
    ]
    for record, stream in zip(profile.records, shots.values(), strict=True):
        assert record.source == known_acquisition(stream.acquisition).source
        assert record.trace_count == 4 and record.sampling_frequency_hz == 250.0
    assert sorted(path.name for path in (tmp_path / "a" / "b" / "profile").iterdir()) == sorted(
        [*shots, RECEIVER_POSITIONS_FILE, SOURCE_POSITIONS_FILE]
    )
    sources = yaml.safe_load((tmp_path / "a" / "b" / "profile" / SOURCE_POSITIONS_FILE).read_text())
    assert sources == {name: {"x_m": -2.0 - shot, "z_m": 0.0} for shot, name in enumerate(shots)}


def test_a_profile_is_written_into_a_new_or_empty_folder_only(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    write_profile(empty, _shots())
    before = {path: path.read_bytes() for path in empty.iterdir()}

    with pytest.raises(FileExistsError, match="not empty"):
        write_profile(empty, _shots(3))
    with pytest.raises(FileExistsError, match="not empty"):
        check_empty(empty)  # asked before the records are made
    check_empty(tmp_path / "new")  # a folder to make: nothing said

    assert {path: path.read_bytes() for path in empty.iterdir()} == before


def test_a_profile_of_nothing_or_of_records_that_differ_is_not_written(tmp_path: Path) -> None:
    shots = _shots()
    with pytest.raises(ValueError, match="needs at least one record"):
        write_profile(tmp_path / "none", {})
    moved = shots["02.mseed"].acquisition
    assert moved is not None
    shifted = tuple(r.replace(x_m=r.x_m + 1.0) for r in moved.receivers)
    other = {
        **shots,
        "02.mseed": shots["02.mseed"].replace(acquisition=moved.replace(receivers=shifted)),
    }
    with pytest.raises(ValueError, match="share their receivers"):
        write_profile(tmp_path / "other", other)
    unplaced = shots["01.mseed"].replace(acquisition=None)
    with pytest.raises(ValueError, match="needs its shot's place"):
        write_profile(tmp_path / "unplaced", {"01.mseed": unplaced})
    assert not any((tmp_path / name).exists() for name in ("none", "other", "unplaced"))


def test_a_profile_interrupted_while_written_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[Path] = []

    def failing(stream: Stream, path: Path) -> None:  # the disk full at the second record
        if written:
            raise OSError("disk full")
        written.append(path)
        write_stream(stream, path)

    monkeypatch.setattr("sigpipe.io.profile_folder.write_stream", failing)
    empty = tmp_path / "empty"
    empty.mkdir()

    for folder in (tmp_path / "new", empty):
        written.clear()
        with pytest.raises(OSError, match="disk full"):
            write_profile(folder, _shots(3))

    assert sorted(path.name for path in tmp_path.iterdir()) == ["empty"]
    assert list(empty.iterdir()) == []


def test_a_profile_off_its_line_is_not_written(tmp_path: Path) -> None:
    # Its positions files hold x_m and z_m: a profile at y_m 2 would be moved to 0.
    off: dict[str, Stream] = {}
    for name, shot in _shots().items():
        acquisition = known_acquisition(shot.acquisition)
        moved = acquisition.replace(
            source=acquisition.source.replace(y_m=2.0),
            receivers=tuple(receiver.replace(y_m=2.0) for receiver in acquisition.receivers),
        )
        off[name] = shot.replace(acquisition=moved)

    said = (
        r"01\.mseed's shot at y_m 2, 02\.mseed's shot at y_m 2, receiver 0 at y_m 2, .* and 1 more"
    )
    with pytest.raises(ValueError, match=said):
        write_profile(tmp_path / "off", off)
    assert not (tmp_path / "off").exists()
