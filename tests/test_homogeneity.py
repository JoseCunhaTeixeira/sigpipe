"""sigpipe is homogeneous: one kind of data class (no dataclass, no NamedTuple, no pydantic base
but Model), its layers, each importing only itself and those below, and no word of a workflow
built on it."""

import ast
import re
from pathlib import Path

import sigpipe

SOURCE = Path(sigpipe.__file__).parent
MODEL = SOURCE / "objects" / "model.py"
# sigpipe's layers, lowest first.
LAYERS = ("objects", "base", "algorithms", "dataio", "transformers", "runs")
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
# survey, 2026-12-07): forward/ in plan 2b; plan 3 lays out the rest of algorithms.
LAID_OUT = ("algorithms/forward", "algorithms/processing")


def test_a_folder_lists_its_files_and_what_to_call_in_each() -> None:
    for top in LAID_OUT:
        for init in sorted((SOURCE / top).rglob("__init__.py")):
            folder = init.parent
            files = {
                path.name + ("/" if path.is_dir() else "")
                for path in folder.iterdir()
                if path.name != "__init__.py"
                and (path.suffix == ".py" or (path / "__init__.py").is_file())
            }
            listed = re.findall(
                r"^- (\S+): ", ast.get_docstring(ast.parse(init.read_text())) or "", re.M
            )
            assert sorted(listed) == sorted(files), folder.relative_to(SOURCE)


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
        if layer not in LAYERS:
            continue
        found += [
            f"{path.relative_to(SOURCE)}:{line} imports sigpipe.{package}"
            for line, package in _imported(path)
            if package in LAYERS and LAYERS.index(package) > LAYERS.index(layer)
        ]
    assert found == []


def test_masw_is_dissolved_into_the_layers() -> None:
    assert not (SOURCE / "masw").exists()


def test_no_word_of_a_workflow() -> None:
    found = [
        f"{path.relative_to(SOURCE)}:{number}: {line.strip()}"
        for path in sorted([*SOURCE.rglob("*.py"), *SOURCE.rglob("*.yaml")])
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if WORKFLOW.search(line) or GATE.search(line)
    ]
    assert found == []
