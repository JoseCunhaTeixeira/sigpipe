"""A cache of files that cost long to make and are made again alike (a profile's windows' images,
made again by each trial of its settings).

Files are kept under a key their caller makes of all that decides them: what they are made of
(`file_hash` of its files), the steps that make them, and the code's version (`code_version`:
sigpipe's sources and the versions of the libraries it computes with; `KEY_VERSION`, the keys'
format). They are taken back only under the same key: the same files, byte for byte.

The cache is used where `CACHE` holds one (`using`): its caller's choice, none by default. It
holds at most its `max_bytes`, the entries used longest ago removed first."""

import hashlib
import os
import secrets
import shutil
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import sigpipe
from sigpipe.objects.model import Model

# The libraries sigpipe computes and draws with: their versions are the code's (sigpipe-core sums
# the images, torch a beam).
LIBRARIES = ("numpy", "scipy", "h5py", "matplotlib", "obspy", "sigpipe-core", "torch")
# The format of the keys: a change of what goes into them changes it.
KEY_VERSION = 3


class Cache(Model):
    folder: Path
    max_bytes: int

    def take(self, key: str, into: Path) -> bool:
        """The files kept under `key` copied into folder `into`, with their times (a file made of
        another stays as new as it); False, nothing copied, when none are kept."""
        entry = self.folder / key
        copied: list[Path] = []
        try:
            for path in entry.iterdir():
                copied.append(into / path.name)
                shutil.copy2(path, copied[-1])
            os.utime(entry)  # used now: the last to go
        except FileNotFoundError:  # never kept, or removed meanwhile by another trim
            for path in copied:
                path.unlink(missing_ok=True)
            return False
        return True

    def keep(self, key: str, folder: Path, names: Iterable[str]) -> None:
        """Files `names` of `folder` kept under `key`, with their times; kept already (by
        another process), left as they are."""
        entry = self.folder / key
        if entry.exists():
            return
        partial = self.folder / f".{key}.{secrets.token_hex(4)}"
        partial.mkdir(parents=True)
        for name in names:
            shutil.copy2(folder / name, partial / name)
        try:
            partial.rename(entry)
        except OSError:
            shutil.rmtree(partial, ignore_errors=True)
            if not entry.exists():
                raise
            # Kept meanwhile by another process: the same files.

    def trim(self) -> None:
        """The entries used longest ago removed, until the cache holds at most `max_bytes`; one
        another process removes meanwhile (a backend tidying after its conversation) left
        uncounted."""
        entries: list[tuple[float, int, Path]] = []
        for entry in self.folder.glob("*"):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            try:
                entries.append((entry.stat().st_mtime, _size(entry), entry))
            except FileNotFoundError:
                continue
        total = sum(size for _, size, _ in entries)
        for _, size, entry in sorted(entries):
            if total <= self.max_bytes:
                break
            shutil.rmtree(entry, ignore_errors=True)
            total -= size


CACHE: ContextVar[Cache | None] = ContextVar("CACHE", default=None)


@contextmanager
def using(cache: Cache | None) -> Generator[None]:
    """The work within the block takes and keeps its files in `cache` (None: none)."""
    token = CACHE.set(cache)
    try:
        yield
    finally:
        CACHE.reset(token)


@cache
def code_version() -> str:
    """sigpipe's sources and the versions of the libraries it computes with, hashed: any change
    of the code makes other keys."""
    digest = hashlib.sha256()
    root = Path(sigpipe.__file__).parent
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    for name in LIBRARIES:
        try:
            digest.update(f"{name}=={version(name)}".encode())
        except PackageNotFoundError:
            digest.update(f"{name} absent".encode())
    return digest.hexdigest()


def file_hash(path: Path) -> str:
    """The SHA-256 of `path`'s content."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _size(folder: Path) -> int:
    return sum(path.stat().st_size for path in folder.iterdir() if path.is_file())
