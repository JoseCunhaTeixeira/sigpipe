"""Finding a run from its ID, and reading what it holds, for the tools that work on a run once
it is processed."""

import re
from pathlib import Path

from sigpipe.base.workspace import Workspace
from sigpipe.objects.dispersion import DispersionImage
from sigpipe.pipelines.line.folder import IMAGE_FILE, MANIFEST_FILE
from sigpipe.pipelines.line.manifest import RunError, RunManifest

# Only names shaped like run IDs are looked up, so an ID can never reach outside the output
# directory (e.g. "../x").
_RUN_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}")
_LISTED_RUNS = 5


def find_run(run_id: str, workspace: Workspace) -> Path:
    """The folder of run `run_id`, in `<output_dir>/<profile>/<run_id>/`."""
    matches = (
        sorted(workspace.output_dir.glob(f"*/{run_id}/{MANIFEST_FILE}"))
        if _RUN_ID.fullmatch(run_id)
        else []
    )
    if not matches:
        latest = sorted(
            workspace.output_dir.glob(f"*/*/{MANIFEST_FILE}"), key=lambda path: path.parent.name
        )
        listed = ", ".join(
            f"{path.parent.name} ({path.parent.parent.name})"
            for path in reversed(latest[-_LISTED_RUNS:])
        )
        raise RunError(f"Unknown run '{run_id}'. Latest runs: {listed or 'none'}.")
    return matches[0].parent


def list_runs(workspace: Workspace) -> list[str]:
    """Every run of the output directory, as <profile>/<run_id>, the newest first."""
    manifests = workspace.output_dir.glob(f"*/*/{MANIFEST_FILE}")
    runs = [path.parent for path in manifests if _RUN_ID.fullmatch(path.parent.name)]
    runs.sort(key=lambda run: run.name, reverse=True)
    return [f"{run.parent.name}/{run.name}" for run in runs]


def load_manifest(run_id: str, workspace: Workspace) -> RunManifest:
    """The manifest of run `run_id`."""
    return RunManifest.load(find_run(run_id, workspace) / MANIFEST_FILE)


def window_length(run_folder: Path) -> float | None:
    """A window's length along the line (m), from its first receiver to its last, as run folder
    `run_folder`'s manifest (run.json) says; None without one."""
    path = run_folder / MANIFEST_FILE
    if not path.exists():
        return None
    manifest = RunManifest.load(path)
    return (manifest.processing.windowing.length - 1) * manifest.profile.receiver_spacing


def load_image(folder: Path) -> DispersionImage:
    """The dispersion image a window's pipeline saved in `folder`."""
    return DispersionImage.load(folder / IMAGE_FILE)
