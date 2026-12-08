"""sigpipe's wheel holds every file it reads: pyproject's package-data names each of its package's
files that is not Python (SPECFEM2D's build script and Dockerfile, the presets, the bundled Silex
model); what needs no extra imports without it."""

import subprocess
import sys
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


# keras blocked: an import of it, or of any module of it, fails.
WITHOUT_KERAS = """
import sys


class Blocked:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] == "keras":
            raise ImportError("keras is blocked")


sys.meta_path.insert(0, Blocked())
import sigpipe.algorithms.registries
import sigpipe.algorithms.measures.soil
import sigpipe.objects.report
"""


def test_the_registries_and_measures_import_without_keras() -> None:
    # keras is the silex extra's, imported when Silex runs: the registries, the soil's measures and
    # the reports need none of it.
    done = subprocess.run(
        [sys.executable, "-c", WITHOUT_KERAS], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
