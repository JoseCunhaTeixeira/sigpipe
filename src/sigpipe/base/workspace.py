"""Where profiles are read and runs written, and how many items a run processes at once: what
sigpipe needs of an application's settings."""

from pathlib import Path
from typing import Protocol

from sigpipe.objects.model import Model


class Workspace(Protocol):
    """An application's settings, as sigpipe reads them: these three values."""

    @property
    def input_dir(self) -> Path:
        """One folder per profile."""
        ...

    @property
    def output_dir(self) -> Path:
        """One folder per profile, holding one folder per run."""
        ...

    @property
    def workers(self) -> int:
        """Records or windows processed at once, one worker process each."""
        ...


class Folders(Model):
    """A Workspace from its values."""

    input_dir: Path
    output_dir: Path
    workers: int = 1
