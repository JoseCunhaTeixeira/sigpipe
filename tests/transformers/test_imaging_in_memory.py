"""A window's image made in memory: what the run's image pipeline saves, without a file written."""

from pathlib import Path

import numpy as np
import pytest

from sigpipe.base.window import MASWWindow
from sigpipe.base.workspace import Folders
from sigpipe.dataio.run import find_run, load_image
from sigpipe.dataio.run.finding import RECORDS_FOLDER
from sigpipe.runs.processing import run_processing
from sigpipe.transformers.composites import image_of

WINDOWS = {"masw": {"length": 6, "step": 3}}


def _files(folder: Path) -> set[Path]:
    return {path for path in folder.rglob("*") if path.is_file()}


@pytest.mark.parametrize(
    ("profile", "mode"), [("shots", "active"), ("shots", "passive-active"), ("noise", "passive")]
)
def test_an_image_made_in_memory_is_the_one_the_run_saved(
    workspace: Folders, profile: str, mode: str
) -> None:
    manifest = run_processing(profile, mode, WINDOWS, workspace, wave_type="rayleigh", packages=())
    folder = find_run(manifest.run_id, workspace)
    window_folder = folder / manifest.windows[1].folder
    window = MASWWindow.model_validate_json((window_folder / "window.json").read_text())
    before = _files(folder)

    image = image_of(manifest.preset, window, folder / RECORDS_FOLDER, wave_type="rayleigh")

    assert _files(folder) == before
    saved = load_image(window_folder)
    assert np.allclose(image.energies, saved.energies, atol=1e-6)
    assert np.allclose(image.frequencies, saved.frequencies) and np.allclose(
        image.velocities, saved.velocities
    )
