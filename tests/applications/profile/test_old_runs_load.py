"""The classes of a profile's run on Model: its manifest, its profile's processing and the profile
refuse keys they don't know (the script for people converts older runs); a run's files from
before its objects saved their own read as absent."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from synthetic import profile_processing

from sigpipe.applications.profile.inversion import is_inverted, load_result
from sigpipe.applications.profile.manifest import RunManifest
from sigpipe.applications.profile.petro import load_petro_model, load_rock_physics
from sigpipe.applications.profile.processing import ProfileProcessing
from sigpipe.objects.acquisition.profile import Profile, ProfileKind, Record
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.inversion.inversion import MODEL_NAMES


def _record(name: str, source: float) -> Record:
    return Record(
        name=name,
        trace_count=10,
        sampling_frequency_hz=1_000.0,
        duration_s=1.0,
        source=Coordinate(x_m=source, y_m=0.0, z_m=0.0),
        trigger_time_s=0.02,
    )


def _manifest() -> RunManifest:
    profile = Profile(
        name="profile",
        kind=ProfileKind.ACTIVE,
        records=(_record("1.dat", -1.0), _record("2.dat", 10.0)),
        receivers=tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in range(10)),
        trace_indices=tuple(range(10)),
    )
    moment = datetime(2026, 12, 4, tzinfo=UTC)
    return RunManifest(
        run_id="run",
        profile=profile,
        processing=profile_processing("active"),
        versions={"sigpipe": "0"},
        started_at=moment,
        finished_at=moment,
        position_count=0,
        windows=(),
    )


def test_a_runs_manifest_holds_its_profile() -> None:
    manifest = _manifest()
    read = RunManifest.model_validate_json(manifest.model_dump_json(indent=2))
    assert read == manifest
    assert [record.name for record in read.profile.records] == ["1.dat", "2.dat"]


def test_a_manifest_refuses_keys_it_does_not_know() -> None:
    manifest = json.loads(_manifest().model_dump_json())
    manifest["gone_since"] = 1
    with pytest.raises(ValidationError, match="gone_since"):
        RunManifest.model_validate_json(json.dumps(manifest))


def test_a_profile_processing_refuses_keys_it_does_not_know() -> None:
    values = profile_processing("active").model_dump() | {"filtering": {"method": "iir"}}
    with pytest.raises(ValidationError, match="filtering"):
        ProfileProcessing.model_validate(values)


def test_profiles_refuse_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        Record(
            name="0.dat",
            trace_count=10,
            sampling_frequency_hz=1_000.0,
            duration_s=1.0,
            source=None,
            trigger_time_s=None,
            unknown=1,  # pyright: ignore[reportCallIssue]
        )


def test_a_window_of_a_run_from_before_reads_as_not_inverted(tmp_path: Path) -> None:
    # Its models as the files sigpipe wrote before its inversion was one: their CSVs, then their
    # JSON beside the kept models' samples.
    for name in MODEL_NAMES:
        (tmp_path / f"SeismicInversion_Model_0000_{name}.csv").write_text("position: [0, 0, 0]\n")
        (tmp_path / f"SeismicInversion_Model_0000_{name}.json").write_text("{}")
    (tmp_path / "SeismicInversion_Samples_0000.npz").write_bytes(b"")
    assert not is_inverted(tmp_path)
    assert load_result(tmp_path) is None


def test_a_window_of_a_run_from_before_has_no_soil_column(tmp_path: Path) -> None:
    (tmp_path / "PetroInversion_Model_0000.csv").write_text(
        "position: [0, 0, 0]\nwater_table_depth_m: 1.5\nsoil,thickness_m,N\nclay,2.0,9\n"
    )
    (tmp_path / "PetroInversion_Vs_0000.csv").write_text("position: [0, 0, 0]\n")
    assert load_petro_model(tmp_path) is None and load_rock_physics(tmp_path) is None
