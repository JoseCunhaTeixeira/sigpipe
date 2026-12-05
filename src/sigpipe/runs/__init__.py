"""Runs: a composite run over many items into a folder, in worker processes. A profile processed
with a preset: each record preprocessed once, then each window imaged, into a run folder
(sigpipe.dataio.run); the images cached, the work scheduled on the workers, stopped between
items; a line's windows inverted petrophysically."""

from .processing import package_versions, run_processing, start_worker
from .stopping import Stopped

__all__ = ["Stopped", "package_versions", "run_processing", "start_worker"]
