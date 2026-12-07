"""The algorithms laid out by what they compute: a forward model gives a ground's curves, an
inversion a ground from its curves, each in its own folder."""

import ast
import importlib
import importlib.util
from pathlib import Path

import pytest

import sigpipe.algorithms

ALGORITHMS = Path(sigpipe.algorithms.__file__).parent


def _imported(path: Path) -> set[str]:
    """The modules a source file imports, relative imports resolved within its package."""
    package = ".".join(("sigpipe", *path.relative_to(ALGORITHMS.parent).parent.parts))
    modules: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package.rsplit(".", node.level - 1)[0] if node.level else ""
            modules.add(".".join(part for part in (base, node.module or "") if part))
    return modules


def test_the_forward_models_are_no_inversion() -> None:
    sources = sorted((ALGORITHMS / "forward").glob("*.py"))
    assert sources
    for source in sources:
        inversions = {m for m in _imported(source) if m.startswith("sigpipe.algorithms.inversion")}
        assert not inversions, f"{source.name} imports {inversions}"


@pytest.mark.parametrize(
    "module",
    [
        "sigpipe.algorithms.forward.dispersion",
        "sigpipe.algorithms.forward.rock_physics",
        "sigpipe.algorithms.inversion.seismic.mcmc",
        "sigpipe.algorithms.inversion.petro.silex_catalog",
    ],
)
def test_the_inversions_are_named_by_their_ground(module: str) -> None:
    assert importlib.util.find_spec("sigpipe.algorithms.inversion.rayleigh") is None
    importlib.import_module(module)


@pytest.mark.parametrize(
    "folder",
    [
        *("apodization", "beamforming", "correlation", "detrending", "dispersion", "filtering"),
        *("flipping", "mutting", "normalization", "padding", "residual_phase", "segmentation"),
        *("selection", "shifting", "stacking", "whitening"),
    ],
)
def test_the_old_folders_are_gone(folder: str) -> None:
    # Processing and imaging laid out by what they compute (plan 3): no folder of a family left
    # beside them.
    assert importlib.util.find_spec(f"sigpipe.algorithms.{folder}") is None
