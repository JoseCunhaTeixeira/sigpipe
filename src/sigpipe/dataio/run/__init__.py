"""A run's folder, <output_dir>/<profile>/<run_id>/: its record (run.json), with everything needed
to understand or reproduce it, one xmid_<x>/ folder per window, and what each holds; each
window's history, the curves' origin, locks and atomic writes."""

from .finding import (
    find_run,
    list_runs,
    load_image,
    load_manifest,
    window_folders,
    window_length,
    xmid_of,
)
from .models import InputFile, RecordOutcome, RunError, RunManifest, WindowOutcome

__all__ = [
    "InputFile",
    "RecordOutcome",
    "RunError",
    "RunManifest",
    "WindowOutcome",
    "find_run",
    "list_runs",
    "load_image",
    "load_manifest",
    "window_folders",
    "window_length",
    "xmid_of",
]
