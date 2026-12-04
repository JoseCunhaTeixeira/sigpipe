"""Where the MASW layer reads profiles and writes runs, and how many windows it processes at
once: what it needs of an application's settings."""

from pathlib import Path
from typing import Protocol

from sigpipe.base.model import Model


class Workspace(Protocol):
    """An application's settings, as the MASW layer reads them: these three values."""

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
