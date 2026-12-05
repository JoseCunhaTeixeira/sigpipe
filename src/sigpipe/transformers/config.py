"""A pipeline written as a YAML file, and read back: the list of its steps, each its
transformer's name and settings, e.g.

    - Filter: {method: iir, params: {fmin: 5.0, fmax: 50.0}}
    - Plot: {folder_path: figures}
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import TypeAdapter, ValidationError

from sigpipe.base.explaining import did_you_mean, explain_errors
from sigpipe.base.transformer import Pipeline, Transformer
from sigpipe.transformers.registry import TRANSFORMERS

# A file's steps: each a transformer's name and its settings (none: its defaults).
_STEPS = TypeAdapter(list[dict[str, dict[str, Any] | None]])


class ConfigError(ValueError):
    """Settings that cannot be built: one line per problem, saying what to write instead."""


def write_config(pipeline: Pipeline, path: Path) -> None:
    """`pipeline` written to `path`: each step's transformer and the settings not left to their
    default."""
    steps = [
        {step.name: step.model_dump(mode="json", exclude_defaults=True)} for step in pipeline.steps
    ]
    path.write_text(yaml.safe_dump(steps, sort_keys=False), encoding="utf-8")


def read_config(path: Path) -> Pipeline:
    """The pipeline written in `path` (as write_config writes it), each step checked as it is
    built."""
    try:
        steps = _STEPS.validate_python(yaml.safe_load(path.read_text(encoding="utf-8")))
    except ValidationError:
        raise ConfigError(
            f"Invalid config {path}: a list of steps, each `- Name: {{settings}}`."
        ) from None
    built: list[Transformer[Any, Any]] = []
    problems: list[str] = []
    for index, step in enumerate(steps):
        where = f"steps[{index}]"
        if len(step) != 1:
            problems.append(f"{where}: one transformer and its settings, `- Name: {{...}}`.")
            continue
        ((name, settings),) = step.items()
        transformer = TRANSFORMERS.get(name)
        if transformer is None:
            problems.append(
                f"{where}: unknown transformer '{name}'.{did_you_mean(name, list(TRANSFORMERS))}"
            )
            continue
        try:
            built.append(transformer.model_validate(settings or {}))
        except ValidationError as error:
            problems += explain_errors(error, transformer, f"{where}.{name}")
    if problems:
        raise ConfigError(f"Invalid config {path}:\n" + "\n".join(f"- {line}" for line in problems))
    return Pipeline(steps=built)
