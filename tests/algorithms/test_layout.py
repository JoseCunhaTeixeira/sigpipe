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
        "sigpipe.algorithms.inversion.petro.catalog",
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
        *("selection", "shifting", "stacking", "whitening", "picking.dispersion"),
        *("picking.stream", "quality", "inversion.measuring", "inversion.seismic.data"),
        "inversion.petro.silex_catalog",
    ],
)
def test_the_old_folders_are_gone(folder: str) -> None:
    # Processing, imaging and picking laid out by what they compute (plan 3): no folder of a
    # family left beside them, a picker a module.
    assert importlib.util.find_spec(f"sigpipe.algorithms.{folder}") is None


PICKERS = ("box", "lasso", "tracking")


def _sources(place: Path) -> list[Path]:
    return sorted(place.rglob("*.py")) if place.is_dir() else [place.with_suffix(".py")]


def test_each_picker_is_one_module_and_the_measures_read_curves() -> None:
    # What the pickers share is its own module (peaks), each picker one module, importing it and
    # never another picker; a measure reads a curve and its image, never the tracker's own.
    picking = ALGORITHMS / "picking"
    for picker in PICKERS:
        imported = set().union(*(_imported(one) for one in _sources(picking / picker)))
        assert "sigpipe.algorithms.picking.peaks" in imported, picker
        others = [f"sigpipe.algorithms.picking.{other}" for other in PICKERS if other != picker]
        crossed = {one for one in imported for other in others if one.startswith(other)}
        assert not crossed, f"{picker} imports {crossed}"
    for source in _sources(ALGORITHMS / "measures"):
        tracker = {one for one in _imported(source) if "picking.tracking" in one}
        assert not tracker, f"{source.name} imports {tracker}"


def test_an_inversion_is_measured_in_one_place() -> None:
    # The measures in algorithms/measures (plan 3): nothing imports the old quality folder nor the
    # inversion's measuring, and one module measures an inversion's models.
    sources = sorted(ALGORITHMS.parent.rglob("*.py"))
    old = ("sigpipe.algorithms.quality", "sigpipe.algorithms.inversion.measuring")
    importing = sorted(
        f"{source.relative_to(ALGORITHMS.parent)}: {one}"
        for source in sources
        for one in _imported(source)
        if one.startswith(old)
    )
    assert importing == []
    measuring = [
        source.relative_to(ALGORITHMS.parent).as_posix()
        for source in sources
        if "\ndef measure_inversion(" in source.read_text(encoding="utf-8")
    ]
    assert measuring == ["algorithms/measures/model.py"]
