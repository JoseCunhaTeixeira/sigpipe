"""MASW's pipelines are composite transformers built from a preset: written as a config and read
back, the same."""

from pathlib import Path

import pytest

from sigpipe.base.transformer import Pipeline
from sigpipe.base.workspace import Folders
from sigpipe.dataio.profile import load_profile
from sigpipe.dataio.run import find_run
from sigpipe.dataio.run.finding import RECORDS_FOLDER
from sigpipe.objects.window import Window
from sigpipe.runs.processing import run_processing
from sigpipe.transformers import read_config, write_config
from sigpipe.transformers.composites import RecordPreprocessing, record_folder, window_imaging

WINDOWS = {"windowing": {"length": 6, "step": 3}}


@pytest.mark.parametrize(
    ("profile", "mode"), [("shots", "active"), ("shots", "passive-active"), ("noise", "passive")]
)
def test_a_run_s_composites_written_as_a_config_and_read_back_are_the_same(
    workspace: Folders, tmp_path: Path, profile: str, mode: str
) -> None:
    manifest = run_processing(profile, mode, WINDOWS, workspace, wave_type="rayleigh", packages=())
    folder = find_run(manifest.run_id, workspace)
    window_folder = folder / manifest.windows[1].folder
    window = Window.load(window_folder / "window.json")
    line = load_profile(profile, workspace)
    pipeline = Pipeline(
        steps=[
            RecordPreprocessing(
                preset=manifest.preset,
                record=line.records[0],
                profile=line,
                input_dir=workspace.input_dir,
                output_folder=tmp_path / "record",
            ),
            window_imaging(
                manifest.preset,
                window,
                folder / RECORDS_FOLDER,
                tmp_path / "image",
                wave_type="rayleigh",
            ),
        ]
    )
    path = tmp_path / "run.yaml"
    write_config(pipeline, path)
    assert read_config(path) == pipeline


def test_a_records_preprocessed_folder_is_its_names_stem() -> None:
    assert record_folder(Path("records"), "shot.1.sg2") == Path("records/shot.1")
