"""sigpipe's wheel holds every file it reads: pyproject's package-data names each of its package's
files that is not Python (SPECFEM2D's build script and Dockerfile, the presets, the bundled Silex
model)."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "sigpipe"


def test_the_wheel_holds_every_file_the_package_reads() -> None:
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]
    shipped = {
        path
        for pattern in settings["package-data"]["sigpipe"]
        for path in PACKAGE.glob(pattern)
        if path.is_file()
    }
    files = {
        path
        for path in PACKAGE.rglob("*")
        if path.is_file() and path.suffix not in (".py", ".pyc") and "__pycache__" not in path.parts
    }
    assert sorted(str(path.relative_to(PACKAGE)) for path in files - shipped) == []
