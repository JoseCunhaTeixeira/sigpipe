"""The stages of each preset, read from presets.yaml, on top of sigpipe's registries.

Method names, parameter names and parameter types come from sigpipe's functions themselves
(generation.py). What their signatures cannot say is in the file: which methods are offered,
defaults, bounds, units, and the parameters a pipeline sets on its own.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import Field, model_validator

from sigpipe.algorithms import registries
from sigpipe.objects.model import Model
from sigpipe.objects.profile import ProcessingMode

# The registries a stage takes its methods from, by name.
REGISTRIES: dict[str, Mapping[str, Callable[..., Any]]] = {
    name: value for name, value in vars(registries).items() if name.endswith("_METHODS")
}


class Parameter(Model):
    """What a sigpipe signature cannot say about one parameter."""

    # int | float: a number kept as given (as float, an int bound reads 0.0 in the schema).
    unit: str  # "" for none
    default: int | float | None = None  # None keeps sigpipe's own default
    derived: bool = False  # left to None, then filled from the profile by resolve_preset
    # Left to None, what None means (no bound; each record's own): the value may stay None.
    null_means: str = ""
    ge: int | float | None = None
    gt: int | float | None = None
    le: int | float | None = None


class Stage(Model):
    """One tunable stage of a preset, run by one transformer on methods of one registry."""

    registry: str  # its name in sigpipe.algorithms.registries
    methods: tuple[str, ...]  # those offered
    parameters: dict[str, dict[str, Parameter]] = Field(default_factory=dict)  # per method
    default: str = "none"  # the method presets start with
    none: bool = True  # "none", sigpipe's pass-through, is a value the stage takes
    optional: bool = True  # False: always on in a new run; "none" is read in older runs only
    selectable: bool = True  # False: one method, set by the pipeline, and no `method` field
    fixed: frozenset[str] = frozenset()  # parameters the pipeline sets itself

    @model_validator(mode="after")
    def _offered(self) -> Self:
        registry = REGISTRIES.get(self.registry)
        if registry is None:
            raise ValueError(f"no registry {self.registry} (registries: {', '.join(REGISTRIES)})")
        if missing := [method for method in self.methods if method not in registry]:
            raise ValueError(
                f"{self.registry} has no method {', '.join(missing)} (it has "
                f"{', '.join(registry)}): update sigpipe/algorithms/presets/presets.yaml"
            )
        return self

    @property
    def functions(self) -> dict[str, Callable[..., Any]]:
        """The methods offered, each the function it runs."""
        registry = REGISTRIES[self.registry]
        return {method: registry[method] for method in self.methods}


class _Presets(Model):
    """presets.yaml: each mode's stages, in pipeline order, and the stages."""

    presets: dict[ProcessingMode, tuple[str, ...]]
    stages: dict[str, Stage]

    @model_validator(mode="after")
    def _defined(self) -> Self:
        names = {name for stages in self.presets.values() for name in stages}
        if missing := sorted(names - set(self.stages)):
            raise ValueError(f"presets use stages the file does not define: {', '.join(missing)}")
        return self


_FILE = _Presets.model_validate(
    yaml.safe_load((Path(__file__).parent / "presets.yaml").read_text(encoding="utf-8"))
)
# Each mode's stages, by name, in pipeline order.
STAGES: dict[ProcessingMode, dict[str, Stage]] = {
    mode: {name: _FILE.stages[name] for name in names} for mode, names in _FILE.presets.items()
}
# Every stage, by name, whichever mode uses it.
ALL_STAGES: dict[str, Stage] = dict(_FILE.stages)
