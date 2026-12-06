"""The classes of a line on Model: the files older runs wrote still load, the presets and profiles
refuse keys they don't know."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from sigpipe.algorithms.presets import PRESETS, PresetError, make_preset
from sigpipe.base.profile import ProfileKind, ProfileSummary, Record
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
