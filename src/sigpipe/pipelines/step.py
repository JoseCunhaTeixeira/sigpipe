"""A step of a pipeline: one function's settings, applied to the objects that reach it.

Its fields are its function's parameters, with their defaults, their bounds and their units (in
their descriptions); its `step` field, a literal of its name, tags it in a pipeline's file. Its
name is its function's in CamelCase (`filter_iir`: `FilterIIR`). A value the data give is left to
None and computed when the step runs, on the object it gets."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self, override

from pydantic import model_validator

from sigpipe.objects.model import Model


class Step(Model, ABC):
    """One function's settings. `run` is what a pipeline calls: the objects reaching the step,
    and what it makes of them; `folder`, where the pipeline writes (None: in memory). Each
    max_<x> given must be above its min_<x>."""

    @abstractmethod
    def run(self, items: Sequence[Any], folder: Path | None = None) -> list[Any]:
        """What the step makes of `items`."""

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        fields = type(self).model_fields
        for low in fields:
            high = f"max_{low.removeprefix('min_')}"
            if not low.startswith("min_") or high not in fields:
                continue
            low_value, high_value = getattr(self, low), getattr(self, high)
            numbers = isinstance(low_value, int | float) and isinstance(high_value, int | float)
            if numbers and high_value <= low_value:
                raise ValueError(
                    f"{high} ({high_value:g}) must be greater than {low} ({low_value:g})"
                )
        return self


class EachStep[In, Out](Step, ABC):
    """A step whose function takes one object at a time. Called on an object, it is its
    function (`DetrendLinear()(stream)`); in a pipeline, it is called on each."""

    @abstractmethod
    def __call__(self, item: In) -> Out:
        """Its function on `item`."""

    @override
    def run(self, items: Sequence[In], folder: Path | None = None) -> list[Out]:
        return [self(item) for item in items]
