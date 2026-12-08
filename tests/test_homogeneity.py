"""sigpipe is homogeneous: one kind of data class (no dataclass, no NamedTuple, no pydantic base
but Model), its layers, each importing only itself and those below, and no word of a workflow
built on it."""

import ast
import re
from pathlib import Path

import sigpipe

SOURCE = Path(sigpipe.__file__).parent
MODEL = SOURCE / "objects" / "model.py"
# sigpipe's layers, lowest first: the packages of one layer may import each other (dataio and
# pipelines, until dataio dissolves into the others).
LAYERS = (("objects",), ("algorithms",), ("dataio", "pipelines"))
RANKS = {package: rank for rank, layer in enumerate(LAYERS) for package in layer}
# What sigpipe dissolved into its layers.
DISSOLVED = (
    "masw",
    "transformers",
    "runs",
    "algorithms/presets",
    "algorithms/registries.py",
    "base",
)
# The words of the workflows built on sigpipe: their assistant or agent, their QC process and its
# gates (G1, G2, ...), the applications themselves.
WORKFLOW = re.compile(r"\b(assistant|agents?|qc|gates?|workflows?|pac|paco)\b", re.IGNORECASE)
GATE = re.compile(r"\bG[0-9]\b")


def _other_kinds(path: Path) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module == "dataclasses":
            found.append(f"{node.lineno} from dataclasses import")
        elif isinstance(node, ast.Import) and any(one.name == "dataclasses" for one in node.names):
            found.append(f"{node.lineno} import dataclasses")
        elif isinstance(node, ast.ClassDef):
            decorators = {ast.unparse(one).split("(")[0] for one in node.decorator_list}
            bases = {ast.unparse(one) for one in node.bases}
            if decorators & {"dataclass", "dataclasses.dataclass"}:
                found.append(f"{node.lineno} {node.name}, a dataclass")
            if bases & {"NamedTuple", "typing.NamedTuple"}:
                found.append(f"{node.lineno} {node.name}, a NamedTuple")
            if bases & {"BaseModel", "pydantic.BaseModel"} and path != MODEL:
                found.append(f"{node.lineno} {node.name}, a BaseModel")
    return [f"{path.relative_to(SOURCE)}:{one}" for one in found]


# The folders laid out a file per method, each listing its files in its docstring (the user's
# survey, 2026-12-07): forward/ in plan 2b; plan 3 lays out the rest of algorithms, plan 4 pipelines.
LAID_OUT = (
    "algorithms/forward",
    "algorithms/processing",
    "algorithms/imaging",
    "algorithms/picking",
    "algorithms/measures",
    "algorithms/inversion",
    "algorithms/sections",
    "pipelines",
)
# The folders and files named in full (the spec's Names): every folder plan 3 lays out and all of
# objects/. No parameter of a public function nor field of a class there is a name of the
# table's old column, says its unit by an abbreviation or counts by an n_.
NAMED_IN_FULL = (
    *("algorithms/processing", "algorithms/imaging", "algorithms/picking"),
    *("algorithms/measures", "algorithms/inversion", "algorithms/resolution.py", "objects"),
    *("algorithms/sections", "pipelines"),
)
SHORT = frozenset(
    {
        *("f", "fs", "freqs", "f0", "f0s", "fmin", "fmax", "fmins", "fmaxs", "nf", "n_freqs"),
        *("vs", "vp", "rho", "vs_err", "vs_std", "vp_vs", "vmin", "vmax", "vmins", "vmaxs", "nv"),
        *("xt", "ts", "t", "t0", "dt", "nt", "tmin", "tmax", "tmins", "tmaxs", "sampling_freq"),
        *("fv_map", "xy_map", "nx", "nz", "xs", "ys", "zs", "dz", "dx", "vs_min", "depth_max"),
        *("distance_min", "lambdas", "lam", "wl", "k", "omega", "n", "nu", "frac", "alpha"),
        *("dc", "disp", "img", "obs", "pred", "corr", "seg", "src", "rec", "dist", "amp", "pos"),
        *("idx", "params", "cfg", "arr", "val", "tmp", "res", "info", "fig", "ax"),
    }
)
ABBREVIATED = re.compile(r"(_hz|_Hz|_m|_s|_sec|_pts)$|^n_")


def test_a_folder_lists_its_files_and_what_to_call_in_each() -> None:
    for top in LAID_OUT:
        for init in sorted((SOURCE / top).rglob("__init__.py")):
            folder = init.parent
            # Its modules, its packages and its folders of data (pipelines' presets).
            files = {
                path.name + ("/" if path.is_dir() else "")
                for path in folder.iterdir()
                if path.name not in ("__init__.py", "__pycache__")
                and (path.suffix == ".py" or path.is_dir())
            }
            listed = re.findall(
                r"^- (\S+): ", ast.get_docstring(ast.parse(init.read_text())) or "", re.M
            )
            assert sorted(listed) == sorted(files), folder.relative_to(SOURCE)


def test_the_algorithms_folder_lists_its_contents() -> None:
    folder = SOURCE / "algorithms"
    contents = {
        path.name + ("/" if path.is_dir() else "")
        for path in folder.iterdir()
        if path.name != "__init__.py" and (path.suffix == ".py" or (path / "__init__.py").is_file())
    }
    init = ast.parse((folder / "__init__.py").read_text())
    listed = re.findall(r"^- (\S+): ", ast.get_docstring(init) or "", re.M)
    assert sorted(listed) == sorted(contents)
    assert all(isinstance(node, ast.Expr) for node in init.body)  # no exports: one import path


def _names(path: Path) -> list[tuple[int, str]]:
    """The parameters of `path`'s public functions and methods, and the fields of its classes."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            arguments = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            found += [(node.lineno, one.arg) for one in arguments]
        elif isinstance(node, ast.ClassDef):
            found += [
                (one.lineno, one.target.id)
                for one in node.body
                if isinstance(one, ast.AnnAssign) and isinstance(one.target, ast.Name)
            ]
    return found


def test_names_are_in_full() -> None:
    missing = [name for name in NAMED_IN_FULL if not (SOURCE / name).exists()]
    assert missing == []
    places = [SOURCE / name for name in NAMED_IN_FULL]
    paths = [
        path
        for place in places
        for path in (sorted(place.rglob("*.py")) if place.is_dir() else [place])
    ]
    found = [
        f"{path.relative_to(SOURCE)}:{line} {name}"
        for path in paths
        for line, name in _names(path)
        if name in SHORT or ABBREVIATED.search(name)
    ]
    assert found == []


def test_one_kind_of_data_class() -> None:
    found = [one for path in sorted(SOURCE.rglob("*.py")) for one in _other_kinds(path)]
    assert found == []


def _imported(path: Path) -> list[tuple[int, str]]:
    """The packages of sigpipe a module imports (`sigpipe.<package>`), with their lines."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module == "sigpipe":
            found += [(node.lineno, one.name) for one in node.names]
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("sigpipe."):
            found.append((node.lineno, (node.module or "").split(".")[1]))
        elif isinstance(node, ast.Import):
            found += [
                (node.lineno, one.name.split(".")[1])
                for one in node.names
                if one.name.startswith("sigpipe.")
            ]
    return found


def test_a_layer_imports_none_above_it() -> None:
    found: list[str] = []
    for path in sorted(SOURCE.rglob("*.py")):
        layer = path.relative_to(SOURCE).parts[0]
        if layer not in RANKS:
            continue
        found += [
            f"{path.relative_to(SOURCE)}:{line} imports sigpipe.{package}"
            for line, package in _imported(path)
            if package in RANKS and RANKS[package] > RANKS[layer]
        ]
    assert found == []


def test_what_was_dissolved_into_the_layers_is_gone() -> None:
    assert [name for name in DISSOLVED if (SOURCE / name).exists()] == []


def test_no_word_of_a_workflow() -> None:
    found = [
        f"{path.relative_to(SOURCE)}:{number}: {line.strip()}"
        for path in sorted([*SOURCE.rglob("*.py"), *SOURCE.rglob("*.yaml")])
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if WORKFLOW.search(line) or GATE.search(line)
    ]
    assert found == []
