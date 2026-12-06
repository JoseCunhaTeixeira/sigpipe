"""The classes of a line on Model: the files older runs wrote still load, the presets and profiles
refuse keys they don't know; a run's files from before its objects saved their own read as
absent."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from sigpipe.algorithms.presets import PRESETS, PresetError, make_preset
from sigpipe.base.profile import ProcessingMode, ProfileKind, ProfileSummary, Record
from sigpipe.dataio.inversion.forward import MODEL_NAMES
from sigpipe.dataio.inversion.line import is_inverted, window_model
from sigpipe.dataio.petro_model.files import load_petro_model, load_rock_physics
from sigpipe.dataio.run import RunManifest
from sigpipe.objects.model import Model


def _manifest() -> RunManifest:
    profile = ProfileSummary(
        name="line",
        kind=ProfileKind.ACTIVE,
        n_records=1,
        n_receivers=10,
        receiver_x_range_m=(0.0, 9.0),
        receiver_spacing_m=1.0,
        sampling_rate_hz=1_000.0,
        nyquist_hz=500.0,
        record_duration_range_s=(1.0, 1.0),
        source_x_range_m=(-1.0, -1.0),
        modes=(ProcessingMode.ACTIVE, ProcessingMode.PASSIVE_ACTIVE),
    )
    moment = datetime(2026, 12, 4, tzinfo=UTC)
    return RunManifest(
        run_id="run",
        profile=profile,
        preset=make_preset("active"),
        versions={"sigpipe": "0"},
        started_at=moment,
        finished_at=moment,
        n_positions=0,
        windows=(),
    )


def test_old_run_files_with_unknown_keys_load() -> None:
    manifest = json.loads(_manifest().model_dump_json())
    manifest["gone_since"] = 1
    assert isinstance(RunManifest.model_validate_json(json.dumps(manifest)), Model)


def test_presets_derive_from_model_and_refuse_unknown_keys() -> None:
    assert all(issubclass(preset, Model) for preset in PRESETS.values())
    with pytest.raises(PresetError):
        make_preset("active", {"not_a_stage": {}})


def test_profiles_refuse_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        Record(
            path=Path("0.dat"),
            n_traces=10,
            sampling_rate_hz=1_000.0,
            duration_s=1.0,
            source=None,
            unknown=1,  # pyright: ignore[reportCallIssue]
        )


def test_a_window_of_a_run_from_before_reads_as_not_inverted(tmp_path: Path) -> None:
    # Its models as the CSVs sigpipe wrote before its objects saved their own files.
    for name in MODEL_NAMES:
        (tmp_path / f"SeismicInversion_Model_0000_{name}.csv").write_text("position: [0, 0, 0]\n")
    assert not is_inverted(tmp_path)
    assert window_model(tmp_path) is None


def test_a_window_of_a_run_from_before_has_no_soil_column(tmp_path: Path) -> None:
    (tmp_path / "PetroInversion_Model_0000.csv").write_text(
        "position: [0, 0, 0]\nwater_table_depth_m: 1.5\nsoil,thickness_m,N\nclay,2.0,9\n"
    )
    (tmp_path / "PetroInversion_Vs_0000.csv").write_text("position: [0, 0, 0]\n")
    assert load_petro_model(tmp_path) is None and load_rock_physics(tmp_path) is None
