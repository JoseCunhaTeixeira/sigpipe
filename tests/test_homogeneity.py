"""sigpipe keeps one kind of data class: no dataclass, no NamedTuple, no pydantic base but Model."""

import ast
from pathlib import Path

import sigpipe

SOURCE = Path(sigpipe.__file__).parent
MODEL = SOURCE / "base" / "model.py"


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


def test_one_kind_of_data_class() -> None:
    found = [one for path in sorted(SOURCE.rglob("*.py")) for one in _other_kinds(path)]
    assert found == []
